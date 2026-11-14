"""Shared stochastic displacement and noise regression with bidirectional bridges."""
from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F
from .bridge import endpoint, corrected_endpoint, gamma, time_grid, transition
from .networks import VelocityGenerator, ConditionalDiscriminator, PatchProjector, initialize
from .losses_sesim import MINDLoss, NormalizedSobelLoss
from util.image_range import out_of_range_metrics


def set_grad(networks, enabled):
    for network in networks:
        network.requires_grad_(enabled)


def entropy_statistics(estimator, joint, independent, time):
    positive = estimator(joint, time, joint).mean()
    # Preserve UNSB's unnormalized logsumexp proxy and quadratic E regularizer.
    negative = torch.logsumexp(estimator(joint, time, independent).flatten(), dim=0)
    return positive, negative


@contextmanager
def capture_gradients(parameters):
    """Observe a direction's backward passes without changing accumulated .grad."""
    gradients = {}

    def accumulate(index, gradient):
        if index in gradients:
            gradients[index].add_(gradient.detach())
        else:
            gradients[index] = gradient.detach().clone()

    handles = [p.register_hook(lambda gradient, index=i: accumulate(index, gradient))
               for i, p in enumerate(parameters) if p.requires_grad]
    try:
        yield gradients
    finally:
        for handle in handles:
            handle.remove()


class FlowSBModel(nn.Module):
    def __init__(self, opt, training=True):
        super().__init__()
        self.opt = opt
        self.device = torch.device(opt.device)
        self.G = initialize(VelocityGenerator(1, opt.ngf, opt.blocks, opt.latent_layers,
                                              opt.noise_blocks)).to(self.device)
        self.times = time_grid(opt.num_timesteps, self.device)
        if training:
            self.D = nn.ModuleDict({d: initialize(ConditionalDiscriminator(1, opt.ndf))
                                    for d in ('AtoB', 'BtoA')}).to(self.device)
            self.E = nn.ModuleDict({d: initialize(ConditionalDiscriminator(4, opt.ndf))
                                    for d in ('AtoB', 'BtoA')}).to(self.device)
            self.mind = MINDLoss().to(self.device)
            self.edge = NormalizedSobelLoss().to(self.device)
            g_parameters = list(self.G.parameters())
            if opt.lambda_NCE:
                self.projector = initialize(PatchProjector(self.G.feature_channels)).to(self.device)
                g_parameters += list(self.projector.parameters())
            self.optimizer_G = torch.optim.Adam(g_parameters, lr=opt.lr, betas=(0.5, 0.999))
            self.optimizer_D = torch.optim.Adam(self.D.parameters(), lr=opt.lr, betas=(0.5, 0.999))
            self.optimizer_E = torch.optim.Adam(self.E.parameters(), lr=opt.lr, betas=(0.5, 0.999))
            self.optimizers = [self.optimizer_G, self.optimizer_D, self.optimizer_E]

    def latent(self, image):
        return torch.randn(image.size(0), self.G.latent_dim, device=image.device)

    def time_batch(self, value, image):
        return torch.as_tensor(value, device=image.device).expand(image.size(0))

    @torch.no_grad()
    def sample(self, source, forward=True, stop=None, deterministic=False, z=None,
               return_states=False):
        """One sampler for training prefixes, validation and test.

        Random bridges resample z independently each step. Deterministic integration
        uses one fixed z and corrected endpoints; it is not a probability-flow ODE.
        All returned states are actual integration states.
        """
        grid = self.times if forward else self.times.flip(0)
        steps = self.opt.num_timesteps if stop is None else stop
        state = source
        states = [source]
        if deterministic and z is None:
            z = self.latent(source)
        for i in range(steps):
            time = self.time_batch(grid[i], state)
            next_time = self.time_batch(grid[i + 1], state)
            displacement, prediction = self.G.forward_fields(
                state, time, z if deterministic else self.latent(state))
            target = corrected_endpoint(state, time, displacement, prediction, self.opt.tau, forward)
            noise = torch.zeros_like(state) if deterministic else torch.randn_like(state)
            state = transition(state, time, next_time, target, self.opt.tau, noise)
            if return_states:
                states.append(state)
        return (state, states) if return_states else state

    @torch.no_grad()
    def prepare_direction(self, source, independent, target, forward):
        # Uniform node sampling includes each direction's source boundary.
        index = torch.randint(self.opt.num_timesteps, ()).item()
        grid = self.times if forward else self.times.flip(0)
        state = self.sample(source, forward, stop=index)
        state2 = self.sample(independent, forward, stop=index)
        time = self.time_batch(grid[index], source)
        z, z2, boundary_z = self.latent(source), self.latent(source), self.latent(source)
        start = self.time_batch(0. if forward else 1., source)
        fake = corrected_endpoint(state, time, *self.G.forward_fields(state, time, z),
                                  self.opt.tau, forward)
        fake2 = corrected_endpoint(state2, time, *self.G.forward_fields(state2, time, z2),
                                   self.opt.tau, forward)
        boundary = endpoint(source, start, self.G(source, start, boundary_z), forward)
        return dict(source=source, target=target, state=state, state2=state2, time=time,
                    z=z, z2=z2, boundary_z=boundary_z, start=start, fake=fake,
                    fake2=fake2, boundary=boundary, forward=forward)

    def update_critics(self, batches):
        set_grad([self.D, self.E], True)
        self.optimizer_D.zero_grad(set_to_none=True)
        self.optimizer_E.zero_grad(set_to_none=True)
        logs = {}
        for direction, batch in batches.items():
            d, e = self.D[direction], self.E[direction]
            t, start = batch['time'], batch['start']
            real = 0.5 * ((d(batch['target'], t) - 1).square().mean()
                          + (d(batch['target'], start) - 1).square().mean())
            fake = 0.5 * (d(batch['fake'], t).square().mean()
                          + d(batch['boundary'], start).square().mean())
            d_loss = 0.5 * (real + fake)
            d_loss.backward()
            joint = torch.cat([batch['state'], batch['fake']], dim=1)
            independent = torch.cat([batch['state2'], batch['fake2']], dim=1)
            positive, negative = entropy_statistics(e, joint, independent, t)
            e_loss = -positive + negative + negative.square()
            e_loss.backward()
            logs.update({direction + '/D': d_loss.item(), direction + '/E': e_loss.item()})
        self.optimizer_D.step()
        self.optimizer_E.step()
        set_grad([self.D, self.E], False)
        return logs

    def nce_loss(self, source, fake, z):
        # A fixed feature-conditioning time is used for both images, as in UNSB.
        time = self.time_batch(0., source)
        keys, ids = self.projector(self.G(source, time, z, encode_only=True), self.opt.num_patches)
        queries, _ = self.projector(self.G(fake, time, z, encode_only=True), self.opt.num_patches, ids)
        losses = []
        for query, key in zip(queries, keys):
            logits = torch.bmm(query, key.detach().transpose(1, 2)) / self.opt.nce_temperature
            labels = torch.arange(logits.size(1), device=source.device).expand(logits.size(0), -1)
            losses.append(F.cross_entropy(logits.flatten(0, 1), labels.flatten()))
        return torch.stack(losses).mean()

    def generator_loss(self, direction, batch):
        source, t, start = batch['source'], batch['time'], batch['start']
        forward, z = batch['forward'], batch['boundary_z']
        displacement, prediction = self.G.forward_fields(batch['state'], t, batch['z'])
        fake = corrected_endpoint(batch['state'], t, displacement, prediction, self.opt.tau, forward)
        boundary_velocity = self.G(source, start, z)
        boundary = endpoint(source, start, boundary_velocity, forward)
        losses = {}
        losses['GAN'] = 0.5 * ((self.D[direction](fake, t) - 1).square().mean()
                              + (self.D[direction](boundary, start) - 1).square().mean())
        if self.opt.lambda_SB:
            fake2 = corrected_endpoint(batch['state2'], t,
                                       *self.G.forward_fields(batch['state2'], t, batch['z2']),
                                       self.opt.tau, forward)
            joint = torch.cat([batch['state'], fake], dim=1)
            independent = torch.cat([batch['state2'], fake2], dim=1)
            positive, negative = entropy_statistics(self.E[direction], joint, independent, t)
            remaining = 1 - t[0] if forward else t[0]
            losses['transport'] = (batch['state'] - fake).square().mean()
            losses['entropy_proxy'] = positive - negative
            losses['SB'] = losses['transport']
            # Ablate only the objective term; keep the proxy and its estimator for logging.
            # Older V2 checkpoint options omit this flag and retain the original objective.
            if not getattr(self.opt, 'no_sb_entropy', False):
                losses['SB'] = losses['SB'] - 2 * self.opt.tau * remaining * losses['entropy_proxy']
        if self.opt.lambda_MIND:
            losses['MIND'] = self.mind(fake, source)
        if self.opt.lambda_FM:
            s = torch.rand(source.size(0), device=source.device)
            teacher = boundary_velocity.detach()
            interpolated = source + (s - start)[:, None, None, None] * teacher
            losses['FM'] = F.l1_loss(self.G(interpolated, s, z), teacher)
        if self.opt.lambda_cyc:
            opposite = 1 - start
            returned = endpoint(boundary, opposite, self.G(boundary, opposite, z), not forward)
            losses['cyc'] = F.l1_loss(returned, source)
        if self.opt.lambda_edge:
            losses['edge'] = self.edge(fake, source)
        if self.opt.lambda_NCE:
            losses['NCE'] = self.nce_loss(source, fake, batch['z'])
        total = sum(getattr(self.opt, 'lambda_' + name) * value
                    for name, value in losses.items() if name not in ('transport', 'entropy_proxy'))
        logs = {direction + '/' + name: value.detach().item() for name, value in losses.items()}
        with torch.no_grad():
            logs.update({direction + '/time': t[0].item(),
                         direction + '/velocity_rms': displacement.square().mean().sqrt().item(),
                         direction + '/correction_rms':
                             (gamma(t, self.opt.tau)[:, None, None, None] * prediction)
                             .square().mean().sqrt().item(),
                         direction + '/fake_min': fake.min().item(),
                         direction + '/fake_max': fake.max().item()})
            logs.update({direction + '/' + name: value
                         for name, value in out_of_range_metrics(fake).items()})
        return total, logs

    def interpolant_loss(self, batch, time):
        """Regress the shared coupling's displacement mean and interpolation noise."""
        with torch.no_grad():
            x0, x1 = ((batch['source'], batch['boundary']) if batch['forward']
                      else (batch['boundary'], batch['source']))
            xi = torch.randn_like(x0)
            t = time[:, None, None, None]
            state = (1 - t) * x0 + t * x1 + gamma(time, self.opt.tau)[:, None, None, None] * xi
            target_displacement = x1 - x0
        first, prediction = self.G.forward_fields(state, time, self.latent(state))
        second = self.G(state, time, self.latent(state))
        mean = ((first - target_displacement) * (second - target_displacement)).mean()
        noise = F.mse_loss(prediction, xi)
        loss = 0.5 * (self.opt.lambda_mean * mean + self.opt.lambda_noise * noise)
        with torch.no_grad():
            variance = 0.5 * (first - second).square().mean()
        return loss, dict(mean=mean.detach().item(), noise=noise.detach().item(),
                          displacement_variance=variance.item())

    def optimize(self, first, second):
        self.train()
        a, b = (first[k].to(self.device) for k in ('A', 'B'))
        a2, b2 = (second[k].to(self.device) for k in ('A', 'B'))
        batches = {'AtoB': self.prepare_direction(a, a2, b, True),
                   'BtoA': self.prepare_direction(b, b2, a, False)}
        logs = self.update_critics(batches)
        self.optimizer_G.zero_grad(set_to_none=True)
        total = 0.
        auxiliary_times = self.times[1:-1] if self.opt.num_timesteps > 1 else self.times.new_tensor([0.5])
        time = auxiliary_times[torch.randint(len(auxiliary_times), (a.size(0),), device=self.device)]
        statistics = []
        # Accumulate both directions, releasing each graph before constructing the next.
        for direction, batch in batches.items():
            # Includes weighted generation and SI losses, over G parameters only.
            with capture_gradients(self.G.parameters()) as gradients:
                loss, metrics = self.generator_loss(direction, batch)
                loss.backward()
                total += loss.item()
                logs.update(metrics)
                loss, metrics = self.interpolant_loss(batch, time)
                loss.backward()
                total += loss.item()
            logs[direction + '/grad_norm'] = torch.stack(
                [g.square().sum() for g in gradients.values()]).sum().sqrt().item()
            del gradients
            logs.update({direction + '/' + key: metrics[key] for key in ('mean', 'noise')})
            statistics.append(metrics)
        logs.update({'SI/' + key: sum(row[key] for row in statistics) / 2
                     for key in ('mean', 'noise', 'displacement_variance')})
        logs['SI/time'] = time.mean().item()
        logs['G'] = total
        self.optimizer_G.step()
        return logs

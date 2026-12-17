"""FlowSB V3 objectives. Only the critic update sees detached input pairs."""
import torch
from torch.nn import functional as F

from .data import NEGATIVE_KINDS
from .paths import index, grad_scale, weights
from .scorers import source_bce, pair_logits


def energy(e, main, auxiliary, fake, other):
    p = torch.cat([main.x, fake], 1)
    q = torch.cat([auxiliary.x, other], 1)
    k = index(p, main.i)
    a = e(p, k, p).float().mean()
    c = torch.logsumexp(e(p, k, q).float().flatten(), 0)
    return a, c


def domain_loss(d, real, main, rec):
    def score(x, i):
        return d(x, index(x, i)).float()
    k, l = main.i, rec.i
    real_k = (score(real, k)-1).square().mean()
    real_l = real_k if k == l else (score(real, l)-1).square().mean()
    parts = dict(real_k=real_k, real_l=real_l, fake=score(main.endpoint, k).square().mean(),
                 rec=score(rec.endpoint, l).square().mean())
    return sum(parts.values()) / 4, parts


def source_loss(dc, groups, batch, cfg, ratio, world, logs):
    """Equal real classes, globally count-normalized generated examples per path type."""
    real = []
    for d, group in groups.items():
        p, n = pair_logits(dc, group.source, batch[d+'_neg'].to(world.device, non_blocking=True))
        real.append(source_bce(p, n).mean())
        logs[d+'/real_pos'] = (p >= 0).float().mean()
        logs[d+'/real_neg'] = (n < 0).float().mean()
        kinds = ('slice',) if batch[d+'_kind'][0] == 'slice' else NEGATIVE_KINDS
        mask = torch.tensor([[v == kind for v in batch[d+'_kind']] for kind in kinds],
                            device=world.device)
        counts = world.sum(torch.stack([mask.sum(1), ((n < 0) & mask).sum(1)])).float()
        for i, kind in enumerate(kinds):
            logs[d+'/'+kind+'_count'] = counts[0, i]
            logs[d+'/'+kind+'_correct'] = counts[1, i]
    real = torch.stack(real).mean()
    logs['real'] = real
    if not ratio:
        return real
    losses = []
    for d, group in groups.items():
        mask = batch[d+'_valid'].to(world.device)
        count = int(world.sum(mask.sum()))
        logs[d+'/valid'] = count
        if not count:
            continue
        types = ['anchor_f', 'anchor_b']
        if group.main.i < cfg.num_timesteps-1:
            types.append('joint')
        valid = bool(mask.any())
        if valid:
            x, y, x2, y2 = [v.successor(cfg)[mask] for v in
                             (group.main, group.rev, group.aux, group.aux_rev)]
            pairs = [(group.source[mask], x, x2), (group.source[mask], y, y2), (x, y, y2)]
        for i, label in enumerate(types):
            key = d+'/'+label
            local = real.new_zeros(())
            pos, neg = local, local
            if valid:
                a, b, c = pairs[i]
                p, n = dc(torch.cat([a, a]).detach(), torch.cat([b, c]).detach()).chunk(2)
                local = source_bce(p, n).sum()
                pos, neg = (p >= 0).float().sum(), (n < 0).float().sum()
            # Later gradient averaging divides by world size exactly once.
            scale = world.size / count
            losses.append(local * scale)
            logs[key+'_pos'] = pos * scale
            logs[key+'_neg'] = neg * scale
    if not losses:
        logs['generated_skipped'] = 1
        return real
    generated = torch.stack(losses).mean()
    logs['generated'] = generated
    return (1-ratio)*real + ratio*generated


def patch_loss(g, projector, source, fake, cfg):
    t = index(source, 0)
    with torch.no_grad():
        keys, ids = projector(g(source, t, encode_only=True), cfg.num_patches)
    queries, _ = projector(g(fake, t, encode_only=True), cfg.num_patches, ids)
    losses = []
    for query, key in zip(queries, keys):
        logits = torch.bmm(query.float(), key.float().transpose(1, 2)).float() / cfg.nce_temperature
        labels = torch.arange(logits.size(1), device=source.device).expand(logits.size(0), -1)
        losses.append(F.cross_entropy(logits.flatten(0, 1), labels.flatten()))
    return torch.stack(losses).mean()


def path_terms(cfg, group, fake, rec, dt, dc, margin, log):
    """Return raw state losses with separate domain and identity Jacobians on each side."""
    terms = {}
    internal = group.main.i < cfg.num_timesteps-1
    use_t = cfg.lambda_prog or (internal and cfg.lambda_pi)
    use_c = cfg.lambda_anchor or (internal and cfg.lambda_id)
    scores, images = [], []
    for side, call, endpoint, sign in [('f', group.main, fake, group.sign),
                                        ('b', group.rev, rec, -group.sign)]:
        if call is None:
            continue
        r = call.i / cfg.num_timesteps
        if side == 'b':
            r = 1-r
        wd, wc = (1.,1.) if cfg.no_time_weights else weights(r, cfg.gamma, cfg.delta)
        b = 1 / (cfg.num_timesteps-call.i)
        inverse = b**(-cfg.bridge_grad_alpha)
        log.update({side+'/'+key: val for key, val in dict(r=r, wD=wd, wC=wc, b=b,
                    inverse=inverse, domain_factor=wd*b*inverse, sample_factor=wc*b*inverse).items()})
        if not (use_t or use_c):
            continue
        state = call.successor(cfg, endpoint)
        if use_t:
            score = dt(grad_scale(state, wd*inverse))
            scores.append(score)
            log[side+'/logit'] = score.detach().mean()
            if cfg.lambda_prog:
                with torch.no_grad():
                    before = dt(call.x)
                violation = margin - sign*(score-before)
                terms['prog_'+side] = F.relu(violation).mean()
                log[side+'/violation'] = (violation > 0).float().mean()
                log[side+'/before'] = before.mean()
        if use_c:
            image = grad_scale(state, wc*inverse)
            images.append(image)
            if cfg.lambda_anchor:
                terms['anchor_'+side] = F.softplus(-dc(group.source, image)).mean()
    if internal and cfg.lambda_pi:
        terms['pi'] = F.l1_loss(*scores)
    if internal and cfg.lambda_id:
        terms['id'] = F.softplus(-dc(*images)).mean()
    return terms


def cycle_vjp(loss, f, b, wf, wb, retain):
    """The gradient entering f never passes through the parameter weight of b."""
    first, second = tuple(f.parameters()), tuple(b.parameters())
    params = first + second
    grads = torch.autograd.grad(loss, params, retain_graph=retain, allow_unused=True)
    with torch.no_grad():
        for i, (p, grad) in enumerate(zip(params, grads)):
            if grad is None:
                continue
            factor = wf if i < len(first) else wb
            if p.grad is None:
                p.grad = grad.mul_(factor)
            else:
                p.grad.add_(grad, alpha=factor)


def gradient_diagnostics(terms, fake, rec, log):
    # Low-frequency VJPs at the endpoints. Undo only known scalar coefficients for raw norms.
    for i, (side, y) in enumerate([('f', fake), ('b', rec)]):
        if y is None:
            continue
        classes = [torch.zeros_like(y), torch.zeros_like(y)]
        for name, value in terms.items():
            if not value.requires_grad:
                continue
            grad, = torch.autograd.grad(value, y, retain_graph=True, allow_unused=True)
            if grad is None:
                continue
            key = name.split('_')[0]
            domain = key in ('GAN', 'pi', 'prog')
            category = key in ('id', 'anchor', 'rec')
            factor = 1.
            if domain or category:
                factor = log[side+('/wD' if domain else '/wC')]
                if key not in ('GAN', 'rec'):
                    factor *= log[side+'/inverse']
                classes[int(category)].add_(grad)
            norm = grad.float().norm()
            log[side+'/grad/'+name] = norm
            if factor:
                log[side+'/raw_grad/'+name] = norm / factor
        log[side+'/cosine'] = F.cosine_similarity(*[g.flatten() for g in classes], dim=0)

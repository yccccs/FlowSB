import os
import torch
from collections import OrderedDict
from abc import ABC, abstractmethod
from . import networks
import random
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


class BaseModel(ABC):
    """This class is an abstract base class (ABC) for models.
    To create a subclass, you need to implement the following five functions:
        -- <__init__>:                      initialize the class; first call BaseModel.__init__(self, opt).
        -- <set_input>:                     unpack data from dataset and apply preprocessing.
        -- <forward>:                       produce intermediate results.
        -- <optimize_parameters>:           calculate losses, gradients, and update network weights.
        -- <modify_commandline_options>:    (optionally) add model-specific options and set default options.
    """

    def __init__(self, opt):
        """Initialize the BaseModel class.

        Parameters:
            opt (Option class)-- stores all the experiment flags; needs to be a subclass of BaseOptions

        When creating your custom class, you need to implement your own initialization.
        In this fucntion, you should first call <BaseModel.__init__(self, opt)>
        Then, you need to define four lists:
            -- self.loss_names (str list):          specify the training losses that you want to plot and save.
            -- self.model_names (str list):         specify the images that you want to display and save.
            -- self.visual_names (str list):        define networks used in our training.
            -- self.optimizers (optimizer list):    define and initialize optimizers. You can define one optimizer for each network. If two networks are updated at the same time, you can use itertools.chain to group them. See cycle_gan_model.py for an example.
        """
        self.opt = opt
        self.gpu_ids = opt.gpu_ids
        self.isTrain = opt.isTrain
        self.device = torch.device('cuda:{}'.format(self.gpu_ids[0])) if self.gpu_ids else torch.device('cpu')  # get device name: CPU or GPU
        self.save_dir = os.path.join(opt.checkpoints_dir, opt.name)  # save all the checkpoints to save_dir
        if opt.preprocess != 'scale_width':  # with [scale_width], input images might have different sizes, which hurts the performance of cudnn.benchmark.
            torch.backends.cudnn.benchmark = True
        self.loss_names = []
        self.model_names = []
        self.visual_names = []
        self.optimizers = []
        self.image_paths = []
        self.metric = 0  # used for learning rate policy 'plateau'

    @staticmethod
    def dict_grad_hook_factory(add_func=lambda x: x):
        saved_dict = dict()

        def hook_gen(name):
            def grad_hook(grad):
                saved_vals = add_func(grad)
                saved_dict[name] = saved_vals
            return grad_hook
        return hook_gen, saved_dict

    @staticmethod
    def modify_commandline_options(parser, is_train):
        """Add new model-specific options, and rewrite default values for existing options.

        Parameters:
            parser          -- original option parser
            is_train (bool) -- whether training phase or test phase. You can use this flag to add training-specific or test-specific options.

        Returns:
            the modified parser.
        """
        return parser

    @abstractmethod
    def set_input(self, input):
        """Unpack input data from the dataloader and perform necessary pre-processing steps.

        Parameters:
            input (dict): includes the data itself and its metadata information.
        """
        pass

    @abstractmethod
    def forward(self):
        """Run forward pass; called by both functions <optimize_parameters> and <test>."""
        pass

    @abstractmethod
    def optimize_parameters(self):
        """Calculate losses, gradients, and update network weights; called in every training iteration"""
        pass

    def setup(self, opt):
        """Load and print networks; create schedulers

        Parameters:
            opt (Option class) -- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        if self.isTrain:
            self.schedulers = [networks.get_scheduler(optimizer, opt) for optimizer in self.optimizers]
        if not self.isTrain or opt.continue_train:
            load_suffix = opt.epoch
            self.load_networks(load_suffix)

        self.print_networks(opt.verbose)

    def parallelize(self):
        for name in self.model_names:
            if isinstance(name, str):
                net = getattr(self, 'net' + name)
                setattr(self, 'net' + name, torch.nn.DataParallel(net, self.opt.gpu_ids))

    def data_dependent_initialize(self, data):
        pass

    def eval(self):
        """Make models eval mode during test time"""
        for name in self.model_names:
            if isinstance(name, str):
                net = getattr(self, 'net' + name)
                net.eval()

    def test(self, dataset, result_callback=None):
        """Evaluate a dataset and optionally deliver each batch's images to a callback."""
        return self.validate(dataset, result_callback=result_callback)

    def validation_inference(self, batch, visuals=None):
        """Return matching NCHW prediction/target tensors without changing training inputs.

        Subclasses can override this method for other models. If visuals is supplied,
        fill it with the first sample's source, predictions and target for display.
        validate() manages evaluation mode and gradients; the default implements SB.
        """
        if self.opt.model.lower() == 'sb':
            a_to_b = self.opt.direction == 'AtoB'
            source = batch['A' if a_to_b else 'B'].to(self.device)
            target = batch['B' if a_to_b else 'A'].to(self.device)
            if visuals is not None:
                visuals['val_source'] = source[:1].detach().cpu().clone()
            steps = self.opt.num_timesteps
            times = np.cumsum([0] + [1 / (i + 1) for i in range(steps - 1)])
            times = np.concatenate(([0.0], 0.5 + 0.5 * times / times[-1]))
            times = torch.tensor(times, dtype=torch.float32, device=source.device)
            state = source
            for t in range(steps):
                if t > 0:
                    delta = times[t] - times[t - 1]
                    fraction = delta / (times[-1] - times[t - 1])
                    scale = delta * (1 - fraction)
                    state = ((1 - fraction) * state + fraction * prediction
                             + (scale * self.opt.tau).sqrt() * torch.randn_like(state))
                time_idx = torch.full((source.size(0),), t, dtype=torch.long, device=source.device)
                z = torch.randn(source.size(0), 4 * self.opt.ngf, device=source.device)
                prediction = self.netG(state, time_idx, z)
                if visuals is not None:
                    visuals[f'val_step_{t + 1}'] = prediction[:1].detach().cpu().clone()
            if visuals is not None:
                visuals['val_target'] = target[:1].detach().cpu().clone()
        else:
            raise NotImplementedError(f'尚未实现 {self.opt.model} 的验证推理')
        return prediction, target

    def compute_image_metrics(self, prediction, target, value_range=(-1.0, 1.0)):
        """Return one {'PSNR': float, 'SSIM': float} entry per NCHW image pair.

        Map the fixed value_range to [0, 1] without clipping or per-image scaling.
        PSNR covers all channels; SSIM is computed per channel and averaged using
        an 11x11 Gaussian window, sigma=1.5 and population covariance.
        """
        low, high = map(float, value_range)
        pred = prediction.detach().to(device='cpu', dtype=torch.float64)
        ref = target.detach().to(device='cpu', dtype=torch.float64)
        pred = (pred - low) / (high - low)
        ref = (ref - low) / (high - low)
        metrics = []
        for pred_image, ref_image in zip(pred, ref):
            pred_image, ref_image = pred_image.numpy(), ref_image.numpy()
            psnr = float(peak_signal_noise_ratio(ref_image, pred_image, data_range=1.0))
            ssim = float(np.mean([
                structural_similarity(
                    ref_channel, pred_channel, data_range=1.0,
                    win_size=11, gaussian_weights=True, sigma=1.5,
                    use_sample_covariance=False,
                )
                for pred_channel, ref_channel in zip(pred_image, ref_image)
            ]))
            metrics.append({'PSNR': psnr, 'SSIM': ssim})
        return metrics

    def validate(self, val_dataset, value_range=(-1.0, 1.0), seed=0, visuals=None,
                 result_callback=None):
        """Return mean per-image PSNR/SSIM for this model's current weights.

        Integration contract:
            val_dataset: iterable of paired validation batches with deterministic,
                spatially aligned preprocessing. This method does not build a loader.
            value_range: fixed intensity bounds shared by prediction and target.
                Defaults to this project's [-1, 1]. Values are mapped to [0, 1]
                without clipping or per-image min/max normalization. For medical
                images, apply the agreed intensity window in validation_inference if needed.
            seed: reproducible Python/NumPy/PyTorch RNG seed, or None to avoid reseeding.
                Caller RNG states and every registered network's mode are restored.
                Worker-local RNG state is outside this method; prefer num_workers=0.
            visuals: optional caller-owned dictionary collecting the first sample's
                source, timestep predictions and target.
            result_callback: optional callable (batch, batch_visuals), invoked for
                each batch with its own image dictionary, e.g. for test image saving.

        Returns {'PSNR': float, 'SSIM': float, 'num_images': int}, weighting each
        image equally. Exact matches have infinite PSNR.

        Model-specific generation is delegated to self.validation_inference().
        """
        nets = [getattr(self, 'net' + name) for name in self.model_names
                if isinstance(name, str)]
        # Preserve mixed train/eval modes, including individual child modules.
        modes = {module: module.training for net in nets for module in net.modules()}
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        psnr_sum, ssim_sum, count = 0.0, 0.0, 0
        try:
            with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
                if seed is not None:
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                for net in nets:
                    net.eval()
                for batch in val_dataset:
                    if visuals is not None and count == 0:
                        batch_visuals = visuals
                    else:
                        batch_visuals = {} if result_callback is not None else None
                    prediction, target = self.validation_inference(batch, visuals=batch_visuals)
                    if result_callback is not None:
                        result_callback(batch, batch_visuals)

                    for metrics in self.compute_image_metrics(prediction, target, value_range):
                        psnr_sum += metrics['PSNR']
                        ssim_sum += metrics['SSIM']
                        count += 1
        finally:
            for module, training in modes.items():
                module.training = training
            random.setstate(python_state)
            np.random.set_state(numpy_state)

        if count == 0:
            raise ValueError('Validation dataset is empty')
        return {'PSNR': psnr_sum / count, 'SSIM': ssim_sum / count, 'num_images': count}

    def compute_visuals(self):
        """Calculate additional output images for visdom and HTML visualization"""
        pass

    def get_image_paths(self):
        """ Return image paths that are used to load current data"""
        return self.image_paths

    def update_learning_rate(self):
        """Update learning rates for all the networks; called at the end of every epoch"""
        for scheduler in self.schedulers:
            if self.opt.lr_policy == 'plateau':
                scheduler.step(self.metric)
            else:
                scheduler.step()

        lr = self.optimizers[0].param_groups[0]['lr']
        print('learning rate = %.7f' % lr)

    def get_current_visuals(self):
        """Return visualization images. train.py will display these images with visdom, and save the images to a HTML"""
        visual_ret = OrderedDict()
        for name in self.visual_names:
            if isinstance(name, str):
                visual_ret[name] = getattr(self, name)
        return visual_ret

    def get_current_losses(self):
        """Return traning losses / errors. train.py will print out these errors on console, and save them to a file"""
        errors_ret = OrderedDict()
        for name in self.loss_names:
            if isinstance(name, str):
                errors_ret[name] = float(getattr(self, 'loss_' + name))  # float(...) works for both scalar tensor and float number
        return errors_ret

    def save_networks(self, epoch):
        """Save all the networks to the disk.

        Parameters:
            epoch (int) -- current epoch; used in the file name '%s_net_%s.pth' % (epoch, name)
        """
        for name in self.model_names:
            if isinstance(name, str):
                save_filename = '%s_net_%s.pth' % (epoch, name)
                save_path = os.path.join(self.save_dir, save_filename)
                net = getattr(self, 'net' + name)

                if len(self.gpu_ids) > 0 and torch.cuda.is_available():
                    torch.save(net.module.cpu().state_dict(), save_path)
                    net.cuda(self.gpu_ids[0])
                else:
                    torch.save(net.cpu().state_dict(), save_path)

    def __patch_instance_norm_state_dict(self, state_dict, module, keys, i=0):
        """Fix InstanceNorm checkpoints incompatibility (prior to 0.4)"""
        key = keys[i]
        if i + 1 == len(keys):  # at the end, pointing to a parameter/buffer
            if module.__class__.__name__.startswith('InstanceNorm') and \
                    (key == 'running_mean' or key == 'running_var'):
                if getattr(module, key) is None:
                    state_dict.pop('.'.join(keys))
            if module.__class__.__name__.startswith('InstanceNorm') and \
               (key == 'num_batches_tracked'):
                state_dict.pop('.'.join(keys))
        else:
            self.__patch_instance_norm_state_dict(state_dict, getattr(module, key), keys, i + 1)

    def load_networks(self, epoch):
        """Load all the networks from the disk.

        Parameters:
            epoch (int) -- current epoch; used in the file name '%s_net_%s.pth' % (epoch, name)
        """
        for name in self.model_names:
            if isinstance(name, str):
                load_filename = '%s_net_%s.pth' % (epoch, name)
                if self.opt.isTrain and self.opt.pretrained_name is not None:
                    load_dir = os.path.join(self.opt.checkpoints_dir, self.opt.pretrained_name)
                else:
                    load_dir = self.save_dir

                load_path = os.path.join(load_dir, load_filename)
                net = getattr(self, 'net' + name)
                if isinstance(net, torch.nn.DataParallel):
                    net = net.module
                print('loading the model from %s' % load_path)
                # if you are using PyTorch newer than 0.4 (e.g., built from
                # GitHub source), you can remove str() on self.device
                state_dict = torch.load(load_path, map_location=str(self.device))
                if hasattr(state_dict, '_metadata'):
                    del state_dict._metadata

                # patch InstanceNorm checkpoints prior to 0.4
                # for key in list(state_dict.keys()):  # need to copy keys here because we mutate in loop
                #    self.__patch_instance_norm_state_dict(state_dict, net, key.split('.'))
                net.load_state_dict(state_dict)

    def print_networks(self, verbose):
        """Print the total number of parameters in the network and (if verbose) network architecture

        Parameters:
            verbose (bool) -- if verbose: print the network architecture
        """
        print('---------- Networks initialized -------------')
        for name in self.model_names:
            if isinstance(name, str):
                net = getattr(self, 'net' + name)
                num_params = 0
                for param in net.parameters():
                    num_params += param.numel()
                if verbose:
                    print(net)
                print('[Network %s] Total number of parameters : %.3f M' % (name, num_params / 1e6))
        print('-----------------------------------------------')

    def set_requires_grad(self, nets, requires_grad=False):
        """Set requies_grad=Fasle for all the networks to avoid unnecessary computations
        Parameters:
            nets (network list)   -- a list of networks
            requires_grad (bool)  -- whether the networks require gradients or not
        """
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad

    def generate_visuals_for_evaluation(self, data, mode):
        return {}

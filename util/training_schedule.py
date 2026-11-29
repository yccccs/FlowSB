"""Learning-rate phases that retain the experiment's global epoch and step."""
from argparse import Namespace


def final_epoch(opt):
    phase = getattr(opt, 'lr_restart', None)
    if phase:
        return phase['start_epoch'] - 1 + phase['constant_epochs'] + phase['decay_epochs']
    return opt.epochs + opt.decay_epochs


def learning_rate(opt, epoch):
    phase = getattr(opt, 'lr_restart', None)
    if phase:
        elapsed = epoch - phase['start_epoch'] + 1
        decay = max(0, elapsed - phase['constant_epochs'])
        # The last epoch of the new phase reaches exactly zero.
        scale = max(0., 1 - decay / phase['decay_epochs'])
    else:
        # Keep the original schedule unchanged for existing experiments.
        scale = 1 - max(0, epoch - opt.epochs) / (opt.decay_epochs + 1)
    return opt.lr * scale


def resume_options(opt, checkpoint):
    constant = getattr(opt, 'resume_constant_epochs', None)
    decay = getattr(opt, 'resume_decay_epochs', None)
    restart = constant is not None or decay is not None
    if restart and (constant is None or decay is None or constant < 1 or decay < 1):
        raise ValueError('Supply positive --resume_constant_epochs and --resume_decay_epochs together.')
    if checkpoint is None:
        if restart:
            raise ValueError('A new learning-rate phase requires --resume.')
        return opt
    overrides = {key: getattr(opt, key) for key in
                 ('resume', 'device', 'max_steps', 'print_freq', 'save_freq', 'val_freq', 'val_limit')}
    saved = Namespace(**dict(checkpoint['options'], **overrides))
    if getattr(opt, 'val_seed', None) is not None:
        saved.val_seed = opt.val_seed
    if restart:
        if checkpoint['epoch'] != final_epoch(saved) + 1 or checkpoint['batch'] != 0:
            raise ValueError('A new learning-rate phase requires a completed final epoch checkpoint (batch=0).')
        saved.lr_restart = dict(start_epoch=checkpoint['epoch'], constant_epochs=constant, decay_epochs=decay)
    return saved

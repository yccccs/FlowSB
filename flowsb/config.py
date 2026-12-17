"""Initial research settings, not tuned hyperparameters."""
import argparse
import os


def parse(task, args=None):
    p = argparse.ArgumentParser(description='FlowSB V3 ' + task,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add = p.add_argument
    add('--local-rank', '--local_rank', type=int, help=argparse.SUPPRESS)
    add('--device', choices=['cuda', 'cpu'], default='cuda')
    add('--dataroot', default='dataset/IXI_APPEND')
    add('--name', default='flowsb_v3')
    add('--seed', type=int, default=0)
    add('--batch_size', type=int, default=1, help='per rank')
    add('--num_workers', type=int, default=0)
    add('--timeout_minutes', type=int, default=60)
    add('--amp_mode', choices=['off', 'fp16', 'bf16'], default='off')
    add('--fast_kernels', action='store_true', help='Allow nondeterministic CUDA backward kernels')
    if task != 'test':
        add('--size', type=int, default=256)
        add('--lr', type=float, default=.0002)
        add('--epochs', type=int, default=200 if task == 'train' else 5)
        add('--checkpoints_dir', default='checkpoints')
        add('--resume')
    if task == 'pretrain':
        add('scorer', nargs='?', choices=['both', 'dt', 'dc'], default='both')
        add('--width', type=int, default=16)
        add('--depth', type=int, default=4)
        add('--holdout', type=float, default=.2)
        add('--split_seed', type=int, default=0)
        add('--no_adjacent', action='store_true',
            help='DC ablation only. Exclude adjacent negatives during fitting, keep the same evaluation.')
    else:
        add('--eval_seeds', type=int, nargs='+', default=[0])
        add('--no_save_states', action='store_true')
    if task == 'test':
        add('--checkpoint', required=True)
        add('--phase', choices=['test', 'val'], default='test')
        add('--direction', choices=['both', 'AtoB', 'BtoA'], default='both')
        add('--results_dir', default='results')
        add('--num_test', type=int, default=0)
    if task == 'train':
        for key, default in dict(ngf=64, ndf=64, n_downsample=2, enc_resblocks=4, dec_resblocks=4,
                                 num_timesteps=5, latent_queue_size=9, mmd_warmup=0,
                                 dc_freeze_epochs=5, dc_generated_ramp_epochs=10,
                                 num_patches=256, decay_epochs=200, max_steps=0,
                                 print_freq=20, save_freq=1000, val_freq=1000, val_limit=0,
                                 val_samples=4, dc_probe_samples=8, diagnostics_freq=500).items():
            add('--'+key, type=int, default=default)
        for key, default in dict(tau=.005, gamma=1., delta=.1, bridge_grad_alpha=1.,
                                 progress_eta=.1, dc_generated_ratio=.5, nce_temperature=.07).items():
            add('--'+key, type=float, default=default)
        for loss, weight in dict(GAN=1.2, SB=.1, Z=1., prog=1., pi=1., id=1., anchor=1.,
                                 rec=1., cyc=1., NCE=0., edge=0., MIND=0.).items():
            add('--lambda_'+loss, type=float, default=weight)
        add('--progress_margin', type=float)
        add('--mmd_scales', type=float, nargs='+', default=[.5, 1., 2.])
        add('--share_epsilon', action='store_true')
        add('--no_time_weights', action='store_true', help='Ablation: unit coefficients on both classes')
        add('--no_flip', action='store_true')
        add('--reset_queue', action='store_true')
        add('--dt_pretrain_checkpoint')
        add('--dc_pretrain_checkpoint')
    cfg = p.parse_args(args)
    local = vars(cfg).pop('local_rank')
    if local is not None:
        os.environ.setdefault('LOCAL_RANK', str(local))
    if task == 'pretrain' and cfg.scorer == 'both' and cfg.resume:
        p.error('Specify dt or dc when resuming an individual checkpoint')
    if cfg.batch_size < 1 or (task != 'test' and (cfg.epochs < 1 or cfg.size < 32)):
        p.error('Need a positive batch size, at least one epoch and images >= 32')
    if task == 'pretrain' and (not 0 < cfg.holdout < 1 or cfg.width < 4 or cfg.width % 4 or cfg.depth < 1):
        p.error('Need 0 < holdout < 1, width divisible by four and positive depth')
    if task == 'train':
        if not (cfg.num_timesteps >= 2 and cfg.tau >= 0 and cfg.gamma > 0 and 0 <= cfg.delta < .5
                and 0 <= cfg.bridge_grad_alpha <= 1 and cfg.latent_queue_size >= 1
                and min(cfg.mmd_scales) > 0 and 0 <= cfg.dc_generated_ratio < 1
                and cfg.dc_generated_ramp_epochs >= 1 and cfg.dc_freeze_epochs >= 0):
            p.error('Invalid bridge, time weighting, queue or DC schedule')
        if (cfg.ngf < 4 or cfg.ngf % 2 or cfg.ndf < 1 or cfg.n_downsample < 1
                or min(cfg.enc_resblocks, cfg.dec_resblocks) < 1
                or cfg.size % (2**cfg.n_downsample) or cfg.size // (2**cfg.n_downsample) < 2):
            p.error('Check image size, even generator width and encoder/decoder shape')
        if min(cfg.val_samples,cfg.dc_probe_samples,cfg.val_freq,cfg.save_freq,cfg.decay_epochs) < 0 or cfg.print_freq < 1:
            p.error('Invalid monitoring or decay interval')
        losses = [v for k, v in vars(cfg).items() if k.startswith('lambda_')]
        if min(losses) < 0 or not any(v for k,v in vars(cfg).items() if k.startswith('lambda_') and k!='lambda_Z'):
            p.error('Use nonnegative losses and a gradient source while the latent queues fill')
    return cfg

"""Command-line configuration for the single FlowSB model."""
import argparse


def parse_options(training=True, args=None):
    parser = argparse.ArgumentParser(description='FlowSB V2 stochastic-interpolant bridges')
    parser.add_argument('--dataroot', default='./dataset/IXI_png_cut')
    parser.add_argument('--name', default='flowsb_v2_si')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--num_threads', type=int, default=0)
    if training:
        parser.add_argument('--val_seed', type=int, default=None,
                            help='Independent validation RNG seed; default uses the training seed')
        parser.add_argument('--crop_size', type=int, default=256)
        parser.add_argument('--load_size', type=int, default=256)
        parser.add_argument('--no_flip', action='store_true')
        parser.add_argument('--ngf', type=int, default=64)
        parser.add_argument('--ndf', type=int, default=64)
        parser.add_argument('--blocks', type=int, default=9)
        parser.add_argument('--noise_blocks', type=int, default=2)
        parser.add_argument('--latent_layers', type=int, default=3)
        parser.add_argument('--num_timesteps', type=int, default=5)
        parser.add_argument('--tau', type=float, default=0.01)
        parser.add_argument('--checkpoints_dir', default='./checkpoints')
        parser.add_argument('--batch_size', type=int, default=1)
        parser.add_argument('--epochs', type=int, default=200)
        parser.add_argument('--decay_epochs', type=int, default=200)
        parser.add_argument('--lr', type=float, default=0.0002)
        parser.add_argument('--lambda_GAN', type=float, default=1.)
        parser.add_argument('--lambda_SB', type=float, default=0.1)
        parser.add_argument('--no_sb_entropy', action='store_true',
                            help='Use transport-only SB; keep entropy logging, E training and tau unchanged')
        parser.add_argument('--lambda_MIND', type=float, default=0.1)
        parser.add_argument('--lambda_FM', type=float, default=1.)
        parser.add_argument('--lambda_cyc', type=float, default=1.)
        parser.add_argument('--lambda_mean', type=float, default=1.)
        parser.add_argument('--lambda_noise', type=float, default=1.)
        parser.add_argument('--lambda_edge', type=float, default=0.)
        parser.add_argument('--lambda_NCE', type=float, default=0.)
        parser.add_argument('--num_patches', type=int, default=256)
        parser.add_argument('--nce_temperature', type=float, default=0.07)
        parser.add_argument('--print_freq', type=int, default=20)
        parser.add_argument('--save_freq', type=int, default=1000)
        parser.add_argument('--val_freq', type=int, default=1000)
        parser.add_argument('--val_limit', type=int, default=0, help='0 evaluates the full validation split')
        parser.add_argument('--max_steps', type=int, default=0, help='0 runs the configured epochs')
        parser.add_argument('--resume', default=None, help='Full FlowSB checkpoint')
        parser.add_argument('--resume_constant_epochs', type=int, default=None,
                            help='After a completed --resume run, hold its original LR for this many new epochs')
        parser.add_argument('--resume_decay_epochs', type=int, default=None,
                            help='Then decay to zero over this many new epochs; use with --resume_constant_epochs')
    else:
        parser.add_argument('--checkpoint', required=True)
        parser.add_argument('--results_dir', default='./results')
        parser.add_argument('--direction', choices=['both', 'AtoB', 'BtoA'], default='both')
        parser.add_argument('--phase', choices=['val', 'test'], default='test')
        parser.add_argument('--num_test', type=int, default=0, help='0 evaluates the full split')
        parser.add_argument('--deterministic', action='store_true',
                            help='Fixed z, no bridge noise; retains endpoint correction (not probability-flow ODE)')
    return parser.parse_args(args)

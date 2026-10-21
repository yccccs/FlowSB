"""Evaluate both directions, clipping final predictions to [-1, 1] for metrics."""
import json
from argparse import Namespace
from pathlib import Path
from data.ixi_dataset import create_loader
from models.flow_sb_model import FlowSBModel
from options.flow_options import parse_options
from util.evaluation import evaluate
from util.runtime import seed_everything, load_checkpoint


def test(opt):
    checkpoint = load_checkpoint(opt.checkpoint)
    config = Namespace(**checkpoint['options'])
    # Network architecture and bridge parameters come from the training checkpoint.
    config.device, config.dataroot = opt.device, opt.dataroot
    config.num_threads = opt.num_threads
    seed_everything(opt.seed)
    model = FlowSBModel(config, training=False)
    model.G.load_state_dict({key[2:]: value for key, value in checkpoint['model'].items()
                             if key.startswith('G.')})
    step = checkpoint['step']
    del checkpoint
    loader = create_loader(config, opt.phase)
    directions = ('AtoB', 'BtoA') if opt.direction == 'both' else (opt.direction,)
    mode = 'deterministic' if opt.deterministic else 'bridge'
    output = Path(opt.results_dir) / opt.name / ('%s_step_%d_%s' % (opt.phase, step, mode))
    metrics = evaluate(model, loader, opt.num_test, output, directions,
                       opt.deterministic, save_all=True, seed=opt.seed, clip_prediction=True)
    report = dict(checkpoint=str(Path(opt.checkpoint).absolute()), step=step, mode=mode,
                  seed=opt.seed, metric_prediction_range=[-1, 1], metrics=metrics)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    test(parse_options(training=False))

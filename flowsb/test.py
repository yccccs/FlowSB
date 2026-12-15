"""Independent one- or two-direction stochastic path evaluation."""
from argparse import Namespace
from pathlib import Path

from .config import parse
from .data import Catalog
from .distributed import environment, launch
from .evaluation import evaluate
from .storage import load, strip_module, write_json
from .unit import SpatialVAE


def generators(state, cfg, device, direction):
    result = {}
    for d in ('AtoB', 'BtoA') if direction == 'both' else (direction,):
        prefix = 'G_'+d[0]+d[-1]+'.'
        net = SpatialVAE(cfg)
        net.load_state_dict({k[len(prefix):]: v for k,v in state.items() if k.startswith(prefix)})
        result[d] = net.to(device).eval()
    return result


def run(opt, world):
    machines = world.gather(environment(world, opt.amp_mode))
    checkpoint = load(opt.checkpoint, 'flowsb')
    cfg = Namespace(**checkpoint['options'])
    step = checkpoint['step']
    nets = generators(strip_module(checkpoint['model']), cfg, world.device, opt.direction)
    catalog = Catalog(opt.dataroot)
    if catalog.digest != checkpoint['manifest']:
        raise ValueError('Evaluation must use the checked split used at training time')
    del checkpoint
    out = Path(opt.results_dir)/opt.name/(Path(opt.checkpoint).stem+f'_{step}')/opt.phase
    report = evaluate(nets, cfg, catalog, opt.phase, world, out, opt.checkpoint, opt.eval_seeds,
                      opt.batch_size, opt.num_workers, opt.num_test, 0 if opt.no_save_states else None,
                      opt.amp_mode)
    if not world.rank:
        write_json(out/'environment.json', machines)
        print(report)


if __name__ == '__main__':
    opt = parse('test')
    with launch(opt) as world:
        run(opt, world)

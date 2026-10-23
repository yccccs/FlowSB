"""Train the one shared FlowSB generator in both directions."""
import json
import math
import time
from argparse import Namespace
from pathlib import Path
import torch
from data.ixi_dataset import create_loader
from models.flow_sb_model import FlowSBModel
from options.flow_options import parse_options
from util.evaluation import evaluate
from util.runtime import seed_everything, restore_rng, save_checkpoint, load_checkpoint, append_json


def train(opt):
    checkpoint = load_checkpoint(opt.resume) if opt.resume else None
    if checkpoint is not None:
        # Architecture, losses, data and RNG seed follow the saved experiment.
        overrides = {key: getattr(opt, key) for key in
                     ('resume', 'device', 'max_steps', 'print_freq', 'save_freq', 'val_freq', 'val_limit')}
        opt = Namespace(**dict(checkpoint['options'], **overrides))
    seed_everything(opt.seed)
    directory = Path(opt.checkpoints_dir) / opt.name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'options.json').write_text(json.dumps(vars(opt), indent=2), encoding='utf-8')
    model = FlowSBModel(opt)
    epoch_start, batch_start, step, best_score = 1, 0, 0, -float('inf')
    if checkpoint is not None:
        model.load_state_dict(checkpoint['model'])
        for optimizer, state in zip(model.optimizers, checkpoint['optimizers']):
            optimizer.load_state_dict(state)
        epoch_start, batch_start, step = checkpoint['epoch'], checkpoint['batch'], checkpoint['step']
        # Raw and clipped validation scores are not comparable across resume.
        if checkpoint.get('metric_prediction_range') == [-1, 1]:
            best_score = checkpoint['best_score']
        restore_rng(checkpoint['rng'])
        del checkpoint
    val_loader = create_loader(opt, 'val')
    print('FlowSB V2 SI device=%s G_parameters=%d data=%s' %
          (model.device, sum(p.numel() for p in model.G.parameters()), opt.dataroot), flush=True)
    last_validation = -1

    def validate(epoch, batch):
        nonlocal best_score, last_validation
        metrics = evaluate(model, val_loader, opt.val_limit,
                           output=directory / 'validation' / ('step_%06d' % step), seed=opt.seed)
        append_json(directory / 'validation.jsonl', dict(step=step, epoch=epoch,
                    metric_prediction_range=[-1, 1], metrics=metrics))
        print('VALIDATION step=%d %s' % (step, json.dumps(metrics)), flush=True)
        score = sum(m['PSNR'] + 20 * m['SSIM'] for m in metrics.values()) / 2
        if score > best_score:
            best_score = score
            save_checkpoint(model, directory / 'best.pt', epoch, batch, step, best_score)
        last_validation = step

    for epoch in range(epoch_start, opt.epochs + opt.decay_epochs + 1):
        first = create_loader(opt, 'train', epoch, stream=0)
        second = create_loader(opt, 'train', epoch, stream=1)
        lr_scale = 1 - max(0, epoch - opt.epochs) / (opt.decay_epochs + 1)
        for optimizer in model.optimizers:
            for group in optimizer.param_groups:
                group['lr'] = opt.lr * lr_scale
        for batch_index, (data, independent) in enumerate(zip(first, second)):
            if epoch == epoch_start and batch_index < batch_start:
                continue
            started = time.perf_counter()
            losses = model.optimize(data, independent)
            # A numerical failure must stop the run before another optimizer iteration.
            if not all(math.isfinite(value) for value in losses.values()):
                raise FloatingPointError('Nonfinite training statistics: %s' % losses)
            step += 1
            next_batch = batch_index + 1
            record = dict(step=step, epoch=epoch, batch=next_batch,
                          seconds=time.perf_counter() - started, lr=opt.lr * lr_scale, **losses)
            if model.device.type == 'cuda':
                record['peak_memory_mib'] = torch.cuda.max_memory_allocated(model.device) / 2**20
            append_json(directory / 'train.jsonl', record)
            if step % opt.print_freq == 0 or step == 1:
                print(json.dumps(record), flush=True)
            if step % opt.val_freq == 0:
                validate(epoch, next_batch)
            if step % opt.save_freq == 0:
                save_checkpoint(model, directory / 'latest.pt', epoch, next_batch, step, best_score)
            if opt.max_steps and step >= opt.max_steps:
                if last_validation != step:
                    validate(epoch, next_batch)
                save_checkpoint(model, directory / 'latest.pt', epoch, next_batch, step, best_score)
                print('Completed requested verification steps: %d' % step, flush=True)
                return
        if last_validation != step:
            validate(epoch + 1, 0)
        save_checkpoint(model, directory / 'latest.pt', epoch + 1, 0, step, best_score)


if __name__ == '__main__':
    train(parse_options(training=True))

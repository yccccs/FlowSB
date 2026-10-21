"""Bidirectional metrics with optional clipping; saved predictions remain raw."""
from pathlib import Path
from itertools import islice
import numpy as np
from PIL import Image
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from .runtime import rng_state, restore_rng, seed_everything


def image_metrics(prediction, target, clip_prediction=False):
    prediction = prediction.detach().cpu().double().numpy()[0, 0]
    out_of_range = float(np.mean((prediction < -1) | (prediction > 1)))
    if clip_prediction:
        prediction = np.clip(prediction, -1, 1)
    prediction = (prediction + 1) / 2
    target = (target.detach().cpu().double().numpy()[0, 0] + 1) / 2
    return dict(PSNR=float(peak_signal_noise_ratio(target, prediction, data_range=1)),
                SSIM=float(structural_similarity(target, prediction, data_range=1,
                           win_size=11, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)),
                out_of_range=out_of_range)


def save_image(tensor, path):
    values = tensor[0, 0].detach().cpu().clamp(-1, 1).numpy()
    Image.fromarray(np.rint((values + 1) * 127.5).astype(np.uint8)).save(path)


@torch.no_grad()
def evaluate(model, loader, limit=0, output=None, directions=('AtoB', 'BtoA'),
             deterministic=False, save_all=False, seed=0, clip_prediction=False):
    """Optionally clip PSNR/SSIM inputs; retain raw range diagnostics and NPYs."""
    random_state = rng_state()
    training = model.training
    result = {direction: [] for direction in directions}
    try:
        seed_everything(seed)
        model.eval()
        for index, batch in enumerate(islice(loader, limit or None)):
            for direction in directions:
                forward = direction == 'AtoB'
                source_key, target_key = ('A', 'B') if forward else ('B', 'A')
                source, target = (batch[k].to(model.device) for k in (source_key, target_key))
                prediction, states = model.sample(source, forward, deterministic=deterministic,
                                                   return_states=True)
                result[direction].append(image_metrics(prediction, target, clip_prediction))
                if output is not None and (save_all or index == 0):
                    directory = Path(output) / direction / Path(batch[source_key + '_path'][0]).stem
                    directory.mkdir(parents=True, exist_ok=True)
                    for i, state in enumerate(states):
                        save_image(state, directory / ('state_%02d.png' % i))
                    save_image(target, directory / 'target.png')
                    np.save(directory / 'prediction.npy', prediction[0].cpu().numpy())
    finally:
        model.train(training)
        restore_rng(random_state)
    return {direction: dict({name: float(np.mean([row[name] for row in rows]))
                              for name in ('PSNR', 'SSIM', 'out_of_range')}, num_images=len(rows))
            for direction, rows in result.items()}

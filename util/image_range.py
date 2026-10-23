"""Magnitude of raw image values outside the normalized [-1, 1] range."""


def out_of_range_metrics(image):
    """Mean excess over all pixels and maximum excess, in original intensity units."""
    excess = (image.detach().abs() - 1).clamp_min(0)
    return dict(out_of_range_mean=excess.mean().item(),
                out_of_range_max=excess.max().item())

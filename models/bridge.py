"""Canonical time is A=0, B=1; displacement always points from A to B."""
import math
import torch


def time_grid(steps, device):
    """Cosine-spaced nodes, symmetric about 0.5 and denser at both endpoints."""
    uniform = torch.linspace(0., 1., steps + 1, device=device)
    return 0.5 * (1 - torch.cos(math.pi * uniform))


def endpoint(state, time, velocity, forward):
    distance = 1 - time if forward else -time
    return state + distance[:, None, None, None] * velocity


def gamma(time, tau):
    return (tau * time * (1 - time)).sqrt()


def corrected_endpoint(state, time, displacement, noise_prediction, tau, forward):
    return (endpoint(state, time, displacement, forward)
            - gamma(time, tau)[:, None, None, None] * noise_prediction)


def transition(state, time, next_time, target_endpoint, tau, noise):
    """Conditional Brownian bridge step; both endpoint variances are zero."""
    delta = next_time - time
    remaining = torch.where(delta > 0, 1 - time, time)
    alpha = delta.abs() / remaining
    variance = tau * delta.abs() * (1 - alpha)
    return (state + alpha[:, None, None, None] * (target_endpoint - state)
            + variance.clamp_min(0).sqrt()[:, None, None, None] * noise)

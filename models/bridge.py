"""Canonical time is A=0, B=1; velocity always points from A to B."""
import torch


def time_grid(steps, device):
    if steps == 1:
        return torch.tensor([0., 1.], device=device)
    increments = torch.tensor([0.] + [1 / i for i in range(1, steps)], device=device)
    cumulative = increments.cumsum(0)
    return torch.cat([cumulative.new_zeros(1), 0.5 + 0.5 * cumulative / cumulative[-1]])


def endpoint(state, time, velocity, forward):
    distance = 1 - time if forward else -time
    return state + distance[:, None, None, None] * velocity


def transition(state, time, next_time, velocity, tau, noise):
    """Conditional Brownian bridge step; both endpoint variances are zero."""
    delta = next_time - time
    remaining = torch.where(delta > 0, 1 - time, time)
    variance = tau * delta.abs() * (1 - delta.abs() / remaining)
    return (state + delta[:, None, None, None] * velocity
            + variance.clamp_min(0).sqrt()[:, None, None, None] * noise)

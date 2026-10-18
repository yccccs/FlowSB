"""Canonical time is A=0, B=1; displacement always points from A to B."""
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

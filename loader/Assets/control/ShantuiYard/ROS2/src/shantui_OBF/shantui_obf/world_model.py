"""LSTM mixture-density world model from Eriksson et al. (2024)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import torch
    from torch import Tensor, nn
except ImportError:  # Keep ROS 2 build and non-training tools usable without torch.
    torch = None
    Tensor = object
    nn = object


def require_torch():
    if torch is None:
        raise RuntimeError("World-model training requires PyTorch. Install requirements-obf.txt")


@dataclass
class MDNOutput:
    weights: Tensor
    means: Tensor
    scales: Tensor
    hidden: tuple[Tensor, Tensor]


class LSTMMixtureWorldModel(nn.Module if torch is not None else object):
    """Predict next observation and terminal bucket mass as diagonal MDN."""

    def __init__(self, observation_dim: int = 6, action_dim: int = 3,
                 hidden_size: int = 512, mixtures: int = 3):
        require_torch()
        super().__init__()
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.output_dim = observation_dim + 1
        self.hidden_size = hidden_size
        self.mixtures = mixtures
        self.lstm = nn.LSTM(observation_dim + action_dim, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, mixtures * (1 + 2 * self.output_dim))

    def forward(self, observation: Tensor, action: Tensor,
                hidden: tuple[Tensor, Tensor] | None = None) -> MDNOutput:
        sequence = torch.cat((observation, action), dim=-1)
        encoded, hidden = self.lstm(sequence, hidden)
        raw = self.head(encoded).view(encoded.shape[0], encoded.shape[1],
                                      self.mixtures, 1 + 2 * self.output_dim)
        weights = torch.softmax(raw[..., 0], dim=-1)
        means = raw[..., 1:1 + self.output_dim]
        scales = torch.nn.functional.softplus(raw[..., 1 + self.output_dim:]) + 1e-4
        return MDNOutput(weights, means, scales, hidden)

    def step(self, observation: Tensor, action: Tensor,
             hidden: tuple[Tensor, Tensor] | None = None) -> MDNOutput:
        if observation.ndim == 2:
            observation = observation[:, None, :]
        if action.ndim == 2:
            action = action[:, None, :]
        return self.forward(observation, action, hidden)


def mdn_log_probability(output: MDNOutput, target: Tensor) -> Tensor:
    """Return log p(target) for each batch and time step."""
    require_torch()
    target = target[..., None, :]
    log_scale = torch.log(output.scales)
    quadratic = -.5 * ((target - output.means) / output.scales).pow(2)
    log_normal = quadratic - log_scale - .5 * np.log(2. * np.pi)
    log_component = log_normal.sum(dim=-1) + torch.log(output.weights.clamp_min(1e-8))
    return torch.logsumexp(log_component, dim=-1)


def mdn_loss(output: MDNOutput, target: Tensor, terminal: Tensor | None = None) -> Tensor:
    """Negative log likelihood for observations and terminal material mass.

    ``target`` has shape [batch, time, 7].  The first six channels are trained
    at every step.  The final channel is trained only on the last valid step,
    matching the paper's terminal-mass objective.
    """
    require_torch()
    target = target.clone()
    obs_logp = mdn_log_probability(
        MDNOutput(output.weights, output.means[..., :6], output.scales[..., :6], output.hidden),
        target[..., :6])
    if terminal is None:
        terminal = torch.zeros(target.shape[:2], dtype=torch.bool, device=target.device)
        terminal[:, -1] = True
    mass_logp = mdn_log_probability(
        MDNOutput(output.weights, output.means[..., 6:7], output.scales[..., 6:7], output.hidden),
        target[..., 6:7])
    obs_loss = -obs_logp.mean()
    mass_loss = -mass_logp.masked_select(terminal).mean()
    return obs_loss + mass_loss


def sample_mdn(output: MDNOutput, temperature: float = 1.1) -> Tensor:
    """Sample the next vector, using the paper's deterministic kappa=0 mode."""
    require_torch()
    weights = output.weights[:, -1]
    means = output.means[:, -1]
    scales = output.scales[:, -1]
    if temperature <= 0.:
        index = weights.argmax(dim=-1)
        return means[torch.arange(means.shape[0], device=means.device), index]
    component = torch.multinomial(weights, num_samples=1).squeeze(-1)
    index = torch.arange(means.shape[0], device=means.device)
    return means[index, component] + torch.randn_like(means[index, component]) * scales[index, component] * temperature

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

from .config import DEBBirthNetConfig
from ...formulations import output_to_logit, boundary_margin, validate_temperature

# Parameter-free modules, so the state-dict layout does not depend on the activation.
_ACTIVATION_LAYERS = {"relu": lambda: nn.ReLU(inplace=True), "silu": lambda: nn.SiLU(inplace=True),
                      "tanh": nn.Tanh}


class DEBBirthNet(nn.Module):

    def __init__(self, cfg: DEBBirthNetConfig):
        super().__init__()
        layers: List[nn.Module] = []

        self.activation = cfg.activation
        in_dim = cfg.input_dim
        for h in cfg.hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(_ACTIVATION_LAYERS[cfg.activation]())
            if cfg.dropout and cfg.dropout > 0:
                layers.append(nn.Dropout(p=cfg.dropout))
            in_dim = h

        layers.append(nn.Linear(in_dim, 1))  # unrestricted score, or F = log(Psi)
        self.net = nn.Sequential(*layers)

        # store threshold from config
        self.threshold = cfg.threshold

        # Optional: mild init
        self._init_weights()

    def _init_weights(self) -> None:
        # relu (historical) and silu: Kaiming-uniform with the ReLU gain; SiLU is ReLU-like for
        # large inputs, and the gain is the common choice. tanh: Xavier-uniform with the tanh gain.
        # Every Linear, including the output layer, uses the same rule, as before.
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if self.activation == "tanh":
                    nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain("tanh"))
                else:
                    nn.init.kaiming_uniform_(m.weight, a=0.0, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, D]
        logits = self.net(x).squeeze(-1)  # [B]
        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return probabilities in [0, 1] by applying sigmoid to logits."""
        logits = self.forward(x)
        probs = torch.sigmoid(logits)
        return probs

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return binary class predictions (0 or 1) by thresholding probabilities using config.threshold."""
        probs = self.predict_proba(x)
        return (probs >= self.threshold).to(torch.int64)


class DEBBirthBoundaryNet(DEBBirthNet):
    """forward(x) returns unrestricted F; maturity never enters the network.

    x is already prepared/scaled. Probability requires an explicit, unscaled
    log_nu_b offset. The inherited state-dict layout preserves the NN format.
    """

    def __init__(self, cfg: DEBBirthNetConfig, temperature=1.0):
        super().__init__(cfg)
        validate_temperature(temperature)
        self.temperature = temperature

    def predict_margin(self, x, log_nu_b):
        return boundary_margin(self(x), log_nu_b)

    def predict_proba(self, x, log_nu_b):
        return torch.sigmoid(output_to_logit(
            self(x), formulation="boundary", log_nu_b=log_nu_b, temperature=self.temperature))

    def predict(self, x, log_nu_b):
        return (self.predict_margin(x, log_nu_b) > 0).to(torch.int64)


def build_net(config):
    if config.data_spec.formulation == "boundary":
        return DEBBirthBoundaryNet(config.net_config, config.boundary_temperature)
    return DEBBirthNet(config.net_config)

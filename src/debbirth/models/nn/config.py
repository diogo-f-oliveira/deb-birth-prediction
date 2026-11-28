from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List, Optional, Any
from pathlib import Path

import numpy as np

from ...data.schema import DatasetSpec
from ...utils.paths import resolve_repo_path
from ...utils.config import save_config_json
from ...formulations import validate_temperature
from ...evaluate.operating_point import validate_recall_target, validate_threshold_delta
from ...data.load import SPLIT_TYPES

# Hidden-layer activations (T08H). relu and silu use Kaiming init; tanh uses Xavier init.
NN_ACTIVATIONS = ("relu", "silu", "tanh")
# Learning-rate schedules (T08G); see lr_factor in train.py.
LR_SCHEDULES = ("constant", "cosine")


@dataclass
class TrainDEBBirthNetConfig:
    # Data
    data_spec: DatasetSpec
    data_splits: str = "train_val_test"  # train_val_test | train_test
    data_dir: Path = Path("data/processed")

    # Training
    epochs: int = 50
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-2
    # Learning-rate schedule (T08G), stepped per batch. "constant" with no warmup is the
    # historical training. "cosine" decays from lr to min_lr_fraction * lr over the
    # post-warmup batches. warmup_epochs > 0 ramps linearly from lr/warmup_batches to lr.
    lr_schedule: str = "constant"  # constant | cosine
    warmup_epochs: int = 0
    min_lr_fraction: float = 0.0
    # Clip the global gradient L2 norm to this value; None disables clipping.
    grad_clip_norm: Optional[float] = None

    # Model architecture
    net_config: DEBBirthNetConfig = None
    scaling_type: str = "standardize"  # none | standardize | log_standardize

    # Imbalance handling: unweighted BCE by default (T06C); weighting is an explicit opt-in.
    use_pos_weight: bool = False
    pos_weight: float = None

    # Run settings
    seed: int = 42
    num_workers: int = 0
    device: str = "auto"  # auto | cpu | cuda

    # Output
    outdir: Optional[Path] = None
    # Optional suffix for the auto-created run directory (as in TrainGPConfig).
    run_name: Optional[str] = None
    boundary_temperature: float = 1.0
    checkpoint_selection: str = "final_epoch"  # final_epoch | best_val_loss
    # Validation row every n epochs (and the last); 0 disables (T08D). Validation still runs every epoch.
    progress_every: int = 1
    # High-recall validation metrics and the frozen operating threshold (T08E, docs/tuning_metrics.md).
    recall_target: float = 0.99
    threshold_delta: float = 0.05

    def __post_init__(self):
        validate_recall_target(self.recall_target)
        validate_threshold_delta(self.threshold_delta)
        object.__setattr__(self, "data_dir", resolve_repo_path(self.data_dir))
        if self.outdir is not None:
            object.__setattr__(self, "outdir", resolve_repo_path(self.outdir))
        if self.data_splits not in SPLIT_TYPES:
            raise ValueError(f"Unknown data_splits {self.data_splits!r}; expected {SPLIT_TYPES}.")
        if self.scaling_type not in (None, "none", "standardize", "log_standardize"):
            raise ValueError(f"Unknown scaling_type {self.scaling_type!r}.")
        validate_temperature(self.boundary_temperature)
        if self.checkpoint_selection not in ("final_epoch", "best_val_loss"):
            raise ValueError("checkpoint_selection must be final_epoch or best_val_loss.")
        if isinstance(self.progress_every, bool) or not isinstance(self.progress_every, int) \
                or self.progress_every < 0:
            raise ValueError("progress_every must be a nonnegative integer (0 disables progress logging).")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive.")
        if self.lr_schedule not in LR_SCHEDULES:
            raise ValueError(f"lr_schedule must be one of {LR_SCHEDULES}, got {self.lr_schedule!r}.")
        if isinstance(self.warmup_epochs, bool) or not isinstance(self.warmup_epochs, int) \
                or not 0 <= self.warmup_epochs < self.epochs:
            raise ValueError("warmup_epochs must be an integer with 0 <= warmup_epochs < epochs.")
        if not 0.0 <= self.min_lr_fraction < 1.0:
            raise ValueError("min_lr_fraction must be in [0, 1).")
        if self.lr_schedule != "cosine" and self.min_lr_fraction != 0.0:
            raise ValueError("min_lr_fraction applies only to lr_schedule='cosine'.")
        if self.grad_clip_norm is not None and not (np.isfinite(self.grad_clip_norm) and self.grad_clip_norm > 0):
            raise ValueError("grad_clip_norm must be None or a finite positive number.")
        if self.pos_weight is not None:
            validate_temperature(self.pos_weight)
            if not self.use_pos_weight:
                raise ValueError("pos_weight is set but use_pos_weight is false; enable it explicitly or remove it.")
        if self.data_spec.formulation != "boundary" and self.boundary_temperature != 1.0:
            raise ValueError("boundary_temperature applies only to boundary formulations.")
        if self.data_spec.formulation == "boundary" and self.net_config is not None and self.net_config.threshold != 0.5:
            raise ValueError("Boundary training uses strict margin > 0; use an explicit inference threshold override.")

    def save_json(self, path) -> None:
        save_config_json(self, path)

    @classmethod
    def load_json(cls, path: Any) -> TrainDEBBirthNetConfig:
        """
        Load a TrainDEBBirthNetConfig from a JSON file, converting nested structures.

        Raises for malformed settings; no output directories are created.
        """
        p = Path(path)

        raw = json.loads(p.read_text(encoding="utf-8"))

        # Convert nested 'net_config' dict to DEBBirthNetConfig if present
        net = raw.get("net_config")
        if isinstance(net, dict):
            raw["net_config"] = DEBBirthNetConfig(**net)

        # Convert 'data_spec' dict to DatasetSpec if present
        ds = raw.get("data_spec")
        if isinstance(ds, dict):
            raw["data_spec"] = DatasetSpec.from_dict(ds)

        # Instantiate TrainDEBBirthNetConfig (post-init will coerce paths)
        return cls(**raw)


@dataclass(frozen=True)
class DEBBirthNetConfig:
    input_dim: int
    hidden_dims: List[int] = None
    dropout: float = 0.1
    threshold: float = 0.5  # new hyperparameter: decision threshold for predict
    # Hidden-layer activation (T08H). The default reproduces historical nets; configs saved
    # without the field load as "relu". The init follows the activation (see structure.py).
    activation: str = "relu"

    def __post_init__(self):
        if self.hidden_dims is None:
            object.__setattr__(self, "hidden_dims", [64, 32])
        if self.activation not in NN_ACTIVATIONS:
            raise ValueError(f"activation must be one of {NN_ACTIVATIONS}, got {self.activation!r}.")
        # validate threshold is in (0,1)
        if not (0.0 < self.threshold < 1.0):
            raise ValueError(f"threshold must be between 0 and 1 (exclusive), got {self.threshold}")

    def save_json(self, path) -> None:
        save_config_json(self, path)

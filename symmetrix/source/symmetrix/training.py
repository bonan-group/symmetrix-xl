"""Fine-tuning on the staged two-interaction MH-0 walk."""

from __future__ import annotations

import copy
import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import symmetrix as native
from ._training_replay import TrainingBatch, TrainingReplay
from .calculator import Symmetrix

_TRAINING_STATE_SCHEMA_VERSION = 1

_LEGACY_OPTIMIZER_DEFAULTS = {
    "optimizer": "adam",
    "learning_rate": 1.0e-4,
    "beta1": 0.9,
    "beta2": 0.999,
    "epsilon": 1.0e-8,
}


class TrainingHistory:
    """Read-only snapshots of trainer history records."""

    def __init__(self, records: list[dict[str, Any]]):
        self._records = records

    @property
    def records(self) -> tuple[dict[str, Any], ...]:
        return tuple(copy.deepcopy(self._records))

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self):
        return iter(self.records)


class DirectMACEEnergyTrainer:
    """Fine-tune the ``easily-trainable-v1`` direct-MACE parameter subset.

    The learned atomic-energy baseline, compact-radial inputs, H0/A0, Bessel
    and Agnesi values, and ZBL parameters are deliberately fixed. Only direct
    post-spline MACE tensors are exposed to the optimizer.
    """

    def __init__(
        self,
        model_file: str | Path,
        *,
        dtype: str = "float64",
        neighbor_skin: float = 0.5,
        jit_cache: str | Path | None = None,
        head: str | None = None,
        execution_pipeline: str = "staged",
        trainable: str = "easily-trainable-v1",
    ):
        if dtype not in ("float32", "float64"):
            raise ValueError("dtype must be 'float32' or 'float64'.")
        model_file = Path(model_file)
        self.model_data = json.loads(model_file.read_text(encoding="utf-8"))
        if self.model_data.get("model_type", "MACE") != "MACE":
            raise ValueError(
                "DirectMACEEnergyTrainer currently requires ordinary MACE JSON."
            )
        if self.model_data.get("has_field_coupling", False):
            raise ValueError(
                "DirectMACEEnergyTrainer does not support MACEField models."
            )
        if execution_pipeline != "staged":
            raise ValueError("Training requires execution_pipeline='staged'.")
        if trainable not in ("readout-only", "easily-trainable-v1"):
            raise ValueError("Unknown trainable parameter profile.")
        if (
            self.model_data.get("num_interactions") != 2
            or "foundation_pipeline" not in self.model_data
            or self.model_data.get("first_interaction_residual")
            or self.model_data.get("h1_affine_mode") not in (None, "m0_composite")
        ):
            raise ValueError(
                "Training requires a two-layer compact MH-0 model with a staged product basis."
            )
        import os

        from .prediction_heads import select_prediction_head

        previous = os.environ.get("SYMMETRIX_JIT_CACHE")
        if jit_cache is not None:
            os.environ["SYMMETRIX_JIT_CACHE"] = str(jit_cache)
        try:
            self.calculator = Symmetrix(
                str(model_file),
                dtype=dtype,
                execution_pipeline="staged",
                execution_staged={"state_policy": "full-retention-v1"},
                neighbor_skin=neighbor_skin,
                head=head,
            )
        finally:
            if jit_cache is not None:
                if previous is None:
                    os.environ.pop("SYMMETRIX_JIT_CACHE", None)
                else:
                    os.environ["SYMMETRIX_JIT_CACHE"] = previous
        self.evaluator = self.calculator.evaluator
        self._head = self.calculator.head
        self._dtype = dtype
        self._neighbor_skin = float(neighbor_skin)
        self._batch = TrainingBatch(self.calculator)
        selected = select_prediction_head(self.model_data, self._head)
        self._replay = TrainingReplay(selected, trainable == "readout-only")
        self._replay.bind(self.evaluator)
        self._param_buffer = self._replay.full_buffer[
            : self._replay.trainable_size
        ].copy()
        self._parameters = {
            name: self._param_buffer[self._replay.slices[name]]
            for name in self._replay.trainable_names
        }
        self._optimizer_config: dict[str, Any] | None = None
        self._optimizer_source: str | None = None
        self._optimizer_state: dict[str, dict[str, np.ndarray]] = {}
        self._opt_buffers: dict[str, np.ndarray] = {}
        self._opt_slices: list[tuple[int, int, float, float]] = []
        self._optimizer_step_count = 0
        self._device_state_dirty = False
        self._parameter_groups: list[dict[str, Any]] = []
        self._scheduler_config: dict[str, Any] | None = None
        self._scheduler_state: dict[str, Any] = {}
        self._history_records: list[dict[str, Any]] = []
        self._history = TrainingHistory(self._history_records)
        self._global_step = 0
        self._epoch = 0
        self._best_validation: dict[str, Any] | None = None
        self._report_console = False
        self._report_interval = 1
        self._jsonl_path: Path | None = None

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return tuple(self._parameters)

    @property
    def history(self) -> TrainingHistory:
        return self._history

    @property
    def global_step(self) -> int:
        return self._global_step

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def learning_rates(self) -> tuple[float, ...]:
        return tuple(group["learning_rate"] for group in self._parameter_groups)

    @property
    def optimizer_config(self) -> dict[str, Any] | None:
        return copy.deepcopy(self._optimizer_config)

    def set_epoch(self, epoch: int) -> None:
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer.")
        self._epoch = epoch

    @staticmethod
    def _finite_positive(name: str, value: float) -> float:
        value = float(value)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive.")
        return value

    @staticmethod
    def _finite_non_negative(name: str, value: float) -> float:
        value = float(value)
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative.")
        return value

    def _normalize_parameter_groups(
        self,
        parameter_groups: Sequence[Mapping[str, Any]] | None,
        learning_rate: float,
        weight_decay: float,
    ) -> list[dict[str, Any]]:
        if parameter_groups is None:
            return [
                {
                    "names": list(self.parameter_names),
                    "learning_rate": learning_rate,
                    "weight_decay": weight_decay,
                }
            ]
        if not parameter_groups:
            raise ValueError("parameter_groups must not be empty.")
        known = set(self.parameter_names)
        assigned: set[str] = set()
        normalized = []
        for index, raw_group in enumerate(parameter_groups):
            if not isinstance(raw_group, Mapping):
                raise TypeError(f"Parameter group {index} must be a mapping.")
            unknown_keys = set(raw_group) - {
                "names",
                "learning_rate",
                "weight_decay",
            }
            if unknown_keys:
                keys = ", ".join(sorted(unknown_keys))
                raise ValueError(f"Parameter group {index} has unknown keys: {keys}")
            names = list(raw_group.get("names", ()))
            if not names or any(not isinstance(name, str) for name in names):
                raise ValueError(
                    f"Parameter group {index} must contain non-empty string names."
                )
            duplicates = assigned.intersection(names)
            if len(set(names)) != len(names):
                duplicates.update(name for name in names if names.count(name) > 1)
            if duplicates:
                values = ", ".join(sorted(duplicates))
                raise ValueError(f"Parameter names occur in multiple groups: {values}")
            unknown = set(names) - known
            if unknown:
                values = ", ".join(sorted(unknown))
                raise ValueError(f"Unknown direct training parameters: {values}")
            group_learning_rate = self._finite_positive(
                f"parameter_groups[{index}].learning_rate",
                raw_group.get("learning_rate", learning_rate),
            )
            group_weight_decay = self._finite_non_negative(
                f"parameter_groups[{index}].weight_decay",
                raw_group.get("weight_decay", weight_decay),
            )
            normalized.append(
                {
                    "names": names,
                    "learning_rate": group_learning_rate,
                    "weight_decay": group_weight_decay,
                }
            )
            assigned.update(names)
        missing = known - assigned
        if missing:
            values = ", ".join(sorted(missing))
            raise ValueError(f"Parameter groups do not cover parameters: {values}")
        return normalized

    def configure_optimizer(
        self,
        *,
        optimizer: str = "adam",
        learning_rate: float = 1.0e-4,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1.0e-8,
        amsgrad: bool = False,
        momentum: float = 0.0,
        nesterov: bool = False,
        weight_decay: float = 0.0,
        gradient_clip_norm: float | None = None,
        parameter_groups: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        """Configure persistent optimizer state for subsequent training calls."""
        optimizer = str(optimizer).lower()
        if optimizer not in ("sgd", "adam", "adamw"):
            raise ValueError("optimizer must be 'sgd', 'adam', or 'adamw'.")
        learning_rate = self._finite_positive("learning_rate", learning_rate)
        weight_decay = self._finite_non_negative("weight_decay", weight_decay)
        if gradient_clip_norm is not None:
            gradient_clip_norm = self._finite_positive(
                "gradient_clip_norm", gradient_clip_norm
            )
        if not isinstance(amsgrad, bool):
            raise TypeError("amsgrad must be a boolean.")
        if not isinstance(nesterov, bool):
            raise TypeError("nesterov must be a boolean.")
        beta1 = float(beta1)
        beta2 = float(beta2)
        epsilon = self._finite_positive("epsilon", epsilon)
        momentum = float(momentum)
        if not 0.0 <= beta1 < 1.0 or not np.isfinite(beta1):
            raise ValueError("beta1 must be finite and in [0, 1).")
        if not 0.0 <= beta2 < 1.0 or not np.isfinite(beta2):
            raise ValueError("beta2 must be finite and in [0, 1).")
        if not 0.0 <= momentum < 1.0 or not np.isfinite(momentum):
            raise ValueError("momentum must be finite and in [0, 1).")
        if optimizer == "sgd" and amsgrad:
            raise ValueError("amsgrad is only valid for Adam and AdamW.")
        if optimizer != "sgd" and (momentum != 0.0 or nesterov):
            raise ValueError("momentum and nesterov are only valid for SGD.")
        if nesterov and momentum <= 0.0:
            raise ValueError("nesterov requires positive SGD momentum.")
        groups = self._normalize_parameter_groups(
            parameter_groups, learning_rate, weight_decay
        )
        self._optimizer_config = {
            "optimizer": optimizer,
            "learning_rate": learning_rate,
            "beta1": beta1,
            "beta2": beta2,
            "epsilon": epsilon,
            "amsgrad": amsgrad,
            "momentum": momentum,
            "nesterov": nesterov,
            "weight_decay": weight_decay,
            "gradient_clip_norm": gradient_clip_norm,
            "parameter_groups": copy.deepcopy(groups),
        }
        self._optimizer_source = "configured"
        self._parameter_groups = groups
        self._optimizer_state = {}
        self._opt_buffers = {}
        self.evaluator._staged_training_reset_optimizer_state()
        self._rebuild_opt_slices()
        self._optimizer_step_count = 0
        self._scheduler_config = None
        self._scheduler_state = {}

    def _resolve_optimizer(
        self,
        *,
        optimizer: str | None,
        learning_rate: float | None,
        beta1: float | None,
        beta2: float | None,
        epsilon: float | None,
    ) -> None:
        overrides = {
            "optimizer": optimizer,
            "learning_rate": learning_rate,
            "beta1": beta1,
            "beta2": beta2,
            "epsilon": epsilon,
        }
        supplied = [name for name, value in overrides.items() if value is not None]
        if self._optimizer_source == "configured":
            if supplied:
                names = ", ".join(supplied)
                raise ValueError(
                    "Per-call optimizer arguments conflict with the configured "
                    f"optimizer: {names}."
                )
            return
        legacy = {
            name: defaults if overrides[name] is None else overrides[name]
            for name, defaults in _LEGACY_OPTIMIZER_DEFAULTS.items()
        }
        candidate = self._validated_optimizer_configuration(**legacy)
        if self._optimizer_config != candidate:
            self.configure_optimizer(**legacy)
            self._optimizer_source = "legacy"

    def _validated_optimizer_configuration(self, **legacy) -> dict[str, Any]:
        optimizer = str(legacy["optimizer"]).lower()
        if optimizer not in ("sgd", "adam"):
            raise ValueError("optimizer must be 'sgd' or 'adam'.")
        learning_rate = self._finite_positive("learning_rate", legacy["learning_rate"])
        beta1 = float(legacy["beta1"])
        beta2 = float(legacy["beta2"])
        epsilon = self._finite_positive("epsilon", legacy["epsilon"])
        if not 0.0 <= beta1 < 1.0 or not np.isfinite(beta1):
            raise ValueError("beta1 must be finite and in [0, 1).")
        if not 0.0 <= beta2 < 1.0 or not np.isfinite(beta2):
            raise ValueError("beta2 must be finite and in [0, 1).")
        groups = self._normalize_parameter_groups(None, learning_rate, 0.0)
        return {
            "optimizer": optimizer,
            "learning_rate": learning_rate,
            "beta1": beta1,
            "beta2": beta2,
            "epsilon": epsilon,
            "amsgrad": False,
            "momentum": 0.0,
            "nesterov": False,
            "weight_decay": 0.0,
            "gradient_clip_norm": None,
            "parameter_groups": copy.deepcopy(groups),
        }

    def configure_lr_scheduler(self, scheduler: str | None, **kwargs) -> None:
        """Configure an explicitly stepped learning-rate scheduler."""
        if self._optimizer_config is None:
            raise RuntimeError("Configure an optimizer before its scheduler.")
        if scheduler is None:
            if kwargs:
                raise ValueError("A disabled scheduler accepts no options.")
            self._scheduler_config = None
            self._scheduler_state = {}
            return
        scheduler = str(scheduler).lower()
        if scheduler == "exponential":
            unknown = set(kwargs) - {"gamma"}
            if unknown:
                raise ValueError(f"Unknown exponential scheduler options: {unknown}")
            gamma = self._finite_positive("gamma", kwargs.get("gamma", 0.99))
            self._scheduler_config = {"scheduler": scheduler, "gamma": gamma}
            self._scheduler_state = {"step_count": 0}
            return
        if scheduler != "reduce_on_plateau":
            raise ValueError(
                "scheduler must be 'exponential', 'reduce_on_plateau', or None."
            )
        allowed = {
            "mode",
            "factor",
            "patience",
            "threshold",
            "threshold_mode",
            "cooldown",
            "min_lr",
        }
        unknown = set(kwargs) - allowed
        if unknown:
            raise ValueError(f"Unknown plateau scheduler options: {unknown}")
        mode = kwargs.get("mode", "min")
        threshold_mode = kwargs.get("threshold_mode", "rel")
        factor = float(kwargs.get("factor", 0.1))
        patience = kwargs.get("patience", 10)
        threshold = self._finite_non_negative(
            "threshold", kwargs.get("threshold", 1.0e-4)
        )
        cooldown = kwargs.get("cooldown", 0)
        min_lr = self._finite_non_negative("min_lr", kwargs.get("min_lr", 0.0))
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'.")
        if threshold_mode not in ("rel", "abs"):
            raise ValueError("threshold_mode must be 'rel' or 'abs'.")
        if not np.isfinite(factor) or not 0.0 < factor < 1.0:
            raise ValueError("factor must be finite and in (0, 1).")
        for name, value in (("patience", patience), ("cooldown", cooldown)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        self._scheduler_config = {
            "scheduler": scheduler,
            "mode": mode,
            "factor": factor,
            "patience": patience,
            "threshold": threshold,
            "threshold_mode": threshold_mode,
            "cooldown": cooldown,
            "min_lr": min_lr,
        }
        self._scheduler_state = {
            "step_count": 0,
            "best": None,
            "bad_epochs": 0,
            "cooldown_counter": 0,
        }

    def scheduler_step(self, metric: float | None = None) -> tuple[float, ...]:
        if self._scheduler_config is None:
            raise RuntimeError("No learning-rate scheduler is configured.")
        config = self._scheduler_config
        state = self._scheduler_state
        if config["scheduler"] == "exponential":
            if metric is not None:
                raise ValueError("The exponential scheduler does not accept a metric.")
            for group in self._parameter_groups:
                group["learning_rate"] *= config["gamma"]
        else:
            if metric is None or not np.isfinite(metric):
                raise ValueError("A finite metric is required for reduce_on_plateau.")
            metric = float(metric)
            best = state["best"]
            improved = best is None or self._plateau_metric_improved(metric, best)
            if improved:
                state["best"] = metric
                state["bad_epochs"] = 0
            else:
                state["bad_epochs"] += 1
            if state["cooldown_counter"] > 0:
                state["cooldown_counter"] -= 1
                state["bad_epochs"] = 0
            if state["bad_epochs"] > config["patience"]:
                for group in self._parameter_groups:
                    old_learning_rate = group["learning_rate"]
                    reduced = max(
                        old_learning_rate * config["factor"], config["min_lr"]
                    )
                    group["learning_rate"] = min(old_learning_rate, reduced)
                state["cooldown_counter"] = config["cooldown"]
                state["bad_epochs"] = 0
        state["step_count"] += 1
        self._epoch += 1
        self._rebuild_opt_slices()
        return self.learning_rates

    def _plateau_metric_improved(self, metric: float, best: float) -> bool:
        config = self._scheduler_config
        if config["mode"] == "min":
            boundary = (
                best * (1.0 - config["threshold"])
                if config["threshold_mode"] == "rel"
                else best - config["threshold"]
            )
            return metric < boundary
        boundary = (
            best * (1.0 + config["threshold"])
            if config["threshold_mode"] == "rel"
            else best + config["threshold"]
        )
        return metric > boundary

    def enable_reporting(
        self,
        *,
        console: bool = False,
        jsonl_path: str | Path | None = None,
        interval: int = 1,
    ) -> None:
        if not isinstance(console, bool):
            raise TypeError("console must be a boolean.")
        if isinstance(interval, bool) or not isinstance(interval, int) or interval <= 0:
            raise ValueError("interval must be a positive integer.")
        self._report_console = console
        self._report_interval = interval
        self._jsonl_path = None if jsonl_path is None else Path(jsonl_path)
        if self._jsonl_path is not None:
            self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    def _append_record(self, record: Mapping[str, Any]) -> dict[str, Any]:
        if record.get("type") == "train":
            stored = {
                k: (list(v) if isinstance(v, list) else v) for k, v in record.items()
            }
        else:
            stored = copy.deepcopy(dict(record))
        self._history_records.append(stored)
        if self._jsonl_path is not None:
            with self._jsonl_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(stored, separators=(",", ":")) + "\n")
                stream.flush()
        if self._report_console and (
            stored.get("type") != "train"
            or int(stored.get("step", 0)) % self._report_interval == 0
        ):
            fields = [
                f"type={stored['type']}",
                f"step={stored.get('step', self._global_step)}",
                f"epoch={stored.get('epoch', self._epoch)}",
            ]
            for name in ("loss", "mean_loss", "learning_rate"):
                if name in stored:
                    fields.append(f"{name}={stored[name]:.8g}")
            print("symmetrix training: " + " ".join(fields), flush=True)
        if stored.get("type") == "train":
            return {
                k: (list(v) if isinstance(v, list) else v) for k, v in stored.items()
            }
        return copy.deepcopy(stored)

    def export_history_jsonl(self, path: str | Path, *, append: bool = False) -> int:
        """Write a snapshot of all current history records as JSON Lines."""
        if not isinstance(append, bool):
            raise TypeError("append must be a boolean.")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with destination.open(mode, encoding="utf-8") as stream:
            for record in self._history_records:
                stream.write(json.dumps(record, separators=(",", ":")) + "\n")
            stream.flush()
        return len(self._history_records)

    def record_validation(
        self,
        *,
        metrics: Mapping[str, float],
        count: int,
    ) -> dict[str, Any]:
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError("count must be a positive integer.")
        if not metrics:
            raise ValueError("metrics must not be empty.")
        normalized = {}
        for name, value in metrics.items():
            if not isinstance(name, str) or not name:
                raise ValueError("metric names must be non-empty strings.")
            value = float(value)
            if not np.isfinite(value):
                raise ValueError(f"Validation metric {name!r} must be finite.")
            normalized[name] = value
        record = {
            "type": "validation",
            "step": self._global_step,
            "epoch": self._epoch,
            "count": count,
            "metrics": normalized,
        }
        if "loss" in normalized and (
            self._best_validation is None
            or normalized["loss"] < self._best_validation["loss"]
        ):
            self._best_validation = {
                "loss": normalized["loss"],
                "step": self._global_step,
                "epoch": self._epoch,
            }
        return self._append_record(record)

    def _ensure_host_state(self) -> None:
        if not self._device_state_dirty:
            return
        self.evaluator._staged_training_read_params(
            self._replay.readout_only, self._param_buffer
        )
        self._replay.full_buffer[: self._replay.trainable_size] = self._param_buffer
        for state_name in self._active_optimizer_state_names():
            buf = self._flat_state_buffer(state_name)
            self.evaluator._staged_training_get_optimizer_buffer(state_name, buf)
        self._device_state_dirty = False

    def _active_optimizer_state_names(self) -> tuple[str, ...]:
        if self._optimizer_config is None or self._optimizer_step_count == 0:
            return ()
        opt = self._optimizer_config["optimizer"]
        if opt == "sgd":
            return ("momentum",) if self._optimizer_config["momentum"] else ()
        if self._optimizer_config["amsgrad"]:
            return ("first_moment", "second_moment", "max_second_moment")
        return ("first_moment", "second_moment")

    def get_parameters(self) -> dict[str, np.ndarray]:
        self._ensure_host_state()
        return {name: value.copy() for name, value in self._parameters.items()}

    def set_parameters(self, parameters: Mapping[str, np.ndarray]) -> None:
        self._ensure_host_state()
        unknown = set(parameters) - set(self._parameters)
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"Unknown direct training parameters: {names}")
        staged: list[tuple[slice, np.ndarray]] = []
        for name, value in parameters.items():
            array = np.asarray(value, dtype=np.float64)
            if array.shape != self._parameters[name].shape:
                raise ValueError(
                    f"Parameter {name!r} has shape {array.shape}; expected "
                    f"{self._parameters[name].shape}."
                )
            if not np.all(np.isfinite(array)):
                raise ValueError(f"Parameter {name!r} contains non-finite values.")
            staged.append((self._replay.slices[name], array))
        for sl, array in staged:
            self._param_buffer[sl] = array
        self._replay.sync_flat(self.evaluator, self._param_buffer)
        self.calculator.reset()

    def _sync_parameters(self):
        self._replay.sync_flat(self.evaluator, self._param_buffer)
        self.calculator.reset()

    def _rebuild_opt_slices(self) -> None:
        raw: list[tuple[int, int, float, float]] = []
        for group in self._parameter_groups:
            lr = float(group["learning_rate"])
            wd = float(group["weight_decay"])
            for name in group["names"]:
                sl = self._replay.slices[name]
                raw.append((sl.start, sl.stop - sl.start, lr, wd))
        raw.sort(key=lambda item: item[0])
        merged: list[tuple[int, int, float, float]] = []
        for off, length, lr, wd in raw:
            if (
                merged
                and merged[-1][0] + merged[-1][1] == off
                and merged[-1][2] == lr
                and merged[-1][3] == wd
            ):
                prev_off, prev_len, prev_lr, prev_wd = merged[-1]
                merged[-1] = (prev_off, prev_len + length, prev_lr, prev_wd)
            else:
                merged.append((off, length, lr, wd))
        self._opt_slices = merged

    def _flat_state_buffer(self, state_name: str) -> np.ndarray:
        buf = self._opt_buffers.get(state_name)
        if buf is None:
            buf = np.zeros(self._replay.trainable_size, dtype=np.float64)
            self._opt_buffers[state_name] = buf
            self._optimizer_state[state_name] = {
                name: buf[self._replay.slices[name]]
                for name in self._replay.trainable_names
            }
        return buf

    def _optimizer_step_device(self) -> dict[str, float | bool | None]:
        config = self._optimizer_config
        self._optimizer_step_count += 1
        maximum = config["gradient_clip_norm"]
        clip_norm = 0.0 if maximum is None else float(maximum)
        grad_norm, clip_coeff = self.evaluator._staged_training_device_optimizer_step(
            config["optimizer"],
            self._replay.readout_only,
            self._opt_slices,
            self._optimizer_step_count,
            float(config["beta1"]),
            float(config["beta2"]),
            float(config["epsilon"]),
            bool(config["amsgrad"]),
            float(config["momentum"]),
            bool(config["nesterov"]),
            clip_norm,
        )
        self._device_state_dirty = True
        self.calculator.reset()
        return {
            "gradient_norm": float(grad_norm),
            "clipped": bool(clip_coeff < 1.0),
            "clip_coefficient": float(clip_coeff),
            "gradient_clip_norm": maximum,
        }

    def _optimizer_step_flat(
        self, flat_grad: np.ndarray
    ) -> dict[str, float | bool | None]:
        self._ensure_host_state()
        config = self._optimizer_config
        optimizer = config["optimizer"]
        self._optimizer_step_count += 1
        first_moment = None
        second_moment = None
        max_second_moment = None
        momentum_buf = None
        if optimizer == "sgd":
            if config["momentum"]:
                momentum_buf = self._flat_state_buffer("momentum")
        else:
            first_moment = self._flat_state_buffer("first_moment")
            second_moment = self._flat_state_buffer("second_moment")
            if config["amsgrad"]:
                max_second_moment = self._flat_state_buffer("max_second_moment")
        maximum = config["gradient_clip_norm"]
        clip_norm = 0.0 if maximum is None else float(maximum)
        grad_norm, clip_coeff = native._staged_training_optimizer_step(
            optimizer,
            self._param_buffer,
            flat_grad,
            first_moment,
            second_moment,
            max_second_moment,
            momentum_buf,
            self._opt_slices,
            self._optimizer_step_count,
            float(config["beta1"]),
            float(config["beta2"]),
            float(config["epsilon"]),
            bool(config["amsgrad"]),
            float(config["momentum"]),
            bool(config["nesterov"]),
            clip_norm,
        )
        for state_name in self._active_optimizer_state_names():
            self.evaluator._staged_training_set_optimizer_buffer(
                state_name, self._opt_buffers[state_name]
            )
        self._sync_parameters()
        return {
            "gradient_norm": float(grad_norm),
            "clipped": bool(clip_coeff < 1.0),
            "clip_coefficient": float(clip_coeff),
            "gradient_clip_norm": maximum,
        }

    def _validate_gradients(
        self, gradients: Mapping[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        missing = set(self._parameters) - set(gradients)
        unknown = set(gradients) - set(self._parameters)
        if missing or unknown:
            raise ValueError(
                "Gradient parameter names do not match the trainable parameter set."
            )
        normalized = {}
        for name, value in gradients.items():
            gradient = np.asarray(value, dtype=np.float64)
            if gradient.shape != self._parameters[name].shape:
                raise ValueError(
                    f"Gradient {name!r} has shape {gradient.shape}; expected "
                    f"{self._parameters[name].shape}."
                )
            if not np.all(np.isfinite(gradient)):
                raise ValueError(f"Gradient {name!r} contains non-finite values.")
            normalized[name] = gradient
        return normalized

    def _optimizer_step(
        self, gradients: Mapping[str, np.ndarray] | np.ndarray
    ) -> dict[str, float | bool | None]:
        if isinstance(gradients, np.ndarray):
            return self._optimizer_step_flat(gradients)
        normalized = self._validate_gradients(gradients)
        flat = np.empty(self._replay.trainable_size, dtype=np.float64)
        for name in self._replay.trainable_names:
            flat[self._replay.slices[name]] = normalized[name]
        return self._optimizer_step_flat(flat)

    def _training_record(
        self,
        diagnostics: Mapping[str, Any],
        *,
        batch_size: int,
        batch_mode: str,
        elapsed_seconds: float,
    ) -> dict[str, Any]:
        self._global_step += 1
        record = {
            "type": "train",
            "step": self._global_step,
            "epoch": self._epoch,
            "optimizer": self._optimizer_config["optimizer"],
            "learning_rate": self._parameter_groups[0]["learning_rate"],
            "learning_rates": list(self.learning_rates),
            "batch_size": batch_size,
            "batch_mode": batch_mode,
            "dtype": self._dtype,
            "elapsed_seconds": float(elapsed_seconds),
            **dict(diagnostics),
        }
        return self._append_record(record)

    def _accumulate_mixed(
        self,
        structures,
        *,
        force_dirs=None,
        stress_dirs=None,
        displacement=None,
        strain=None,
    ):
        """Accumulate force and/or stress parameter gradients via central differences.

        When both force and stress are active, combines their tangent directions
        into a single central-difference pair normalized by the L1 sum of the
        per-structure step ratios (nf + ns) so candidate-edge motion stays
        strictly within neighbor_skin while preserving per-structure stencil
        independence for native-vs-sequential parity.
        """
        positions = np.concatenate([a.positions for a in structures])
        cells = self._batch._joined_graph.cells.reshape(-1, 3, 3)
        stop_cp = self._replay.stop_checkpoint
        has_force = force_dirs is not None
        has_stress = stress_dirs is not None

        if has_force and has_stress:
            sd_arr = stress_dirs
            ns_arr = np.linalg.norm(sd_arr, ord=2, axis=(1, 2)) / strain
            d_pos_parts = []
            d_cells = np.empty_like(cells)
            scales = np.empty(len(structures), dtype=np.float64)
            for idx, (a, fd) in enumerate(zip(structures, force_dirs, strict=True)):
                nf = (
                    float(np.sqrt(np.max(np.einsum("ij,ij->i", fd, fd)))) / displacement
                )
                sc = nf + float(ns_arr[idx])
                scales[idx] = sc
                if sc > 0.0:
                    inv_sc = 1.0 / sc
                    sd = sd_arr[idx]
                    pos_a = a.positions
                    pos_c = pos_a - pos_a.mean(axis=0, keepdims=True)
                    d_pos_parts.append((-fd + pos_c @ sd) * inv_sc)
                    d_cells[idx] = (cells[idx] @ sd) * inv_sc
                else:
                    d_pos_parts.append(np.zeros_like(fd))
                    d_cells[idx] = 0.0
            if not scales.any():
                return
            delta = np.concatenate(d_pos_parts)
            try:
                self._batch.perturb(
                    positions + delta, cells + d_cells, stop_checkpoint=stop_cp
                )
                self._replay.accumulate_gradients(self._batch, scales, 0.5)
                self._batch.perturb(
                    positions - delta, cells - d_cells, stop_checkpoint=stop_cp
                )
                self._replay.accumulate_gradients(self._batch, scales, -0.5)
            finally:
                self._batch.restore_cells()
            return

        if has_force:
            norms = np.array(
                [np.sqrt(np.max(np.einsum("ij,ij->i", d, d))) for d in force_dirs],
                dtype=np.float64,
            )
            if not norms.any():
                return
            delta = np.concatenate(
                [
                    d * (displacement / n if n else 0.0)
                    for d, n in zip(force_dirs, norms, strict=True)
                ]
            )
            factor = -0.5 / displacement
            self._batch.perturb(positions + delta, None, stop_checkpoint=stop_cp)
            self._replay.accumulate_gradients(self._batch, norms, factor)
            self._batch.perturb(positions - delta, None, stop_checkpoint=stop_cp)
            self._replay.accumulate_gradients(self._batch, norms, -factor)
            return

        # Pure stress
        sd_arr = stress_dirs
        norms = np.linalg.norm(sd_arr, ord=2, axis=(1, 2))
        if not norms.any():
            return
        inv_norms = np.where(
            norms > 0.0, strain / np.where(norms > 0.0, norms, 1.0), 0.0
        )
        normalized = sd_arr * inv_norms[:, None, None]
        delta = np.concatenate(
            [a.positions @ g for a, g in zip(structures, normalized, strict=True)]
        )
        dc = cells @ normalized
        factor = 0.5 / strain
        try:
            self._batch.perturb(positions + delta, cells + dc, stop_checkpoint=stop_cp)
            self._replay.accumulate_gradients(self._batch, norms, factor)
            self._batch.perturb(positions - delta, cells - dc, stop_checkpoint=stop_cp)
            self._replay.accumulate_gradients(self._batch, norms, -factor)
        finally:
            self._batch.restore_cells()

    def _loss_and_flat_gradients(
        self,
        batch,
        reference_energies=None,
        reference_forces=None,
        reference_stresses=None,
        *,
        energy_weight=1.0,
        force_weight=1.0,
        stress_weight=1.0,
        energy_normalization="structure",
        displacement=None,
        strain=None,
        batch_mode="native",
        read_gradients=True,
    ):
        atoms = list(batch)
        if not atoms or any(a is None or not len(a) for a in atoms):
            raise ValueError("Training requires non-empty structures.")
        if batch_mode not in ("native", "sequential"):
            raise ValueError("batch_mode must be native or sequential.")
        if energy_normalization not in ("structure", "per_atom"):
            raise ValueError("Invalid energy_normalization.")
        sizes = np.array([len(a) for a in atoms])
        b = len(atoms)
        labels = {}
        weights = {}
        for name, refs, weight in (
            ("energy", reference_energies, energy_weight),
            ("force", reference_forces, force_weight),
            ("stress", reference_stresses, stress_weight),
        ):
            weight = self._finite_non_negative(name + "_weight", weight)
            if refs is None or weight == 0:
                continue
            refs = list(refs)
            if len(refs) != b:
                raise ValueError(f"Missing {name} labels for batch.")
            values = [np.asarray(r, dtype=float) for r in refs]
            for a, value in zip(atoms, values, strict=True):
                shape = {"energy": (), "force": (len(a), 3), "stress": (6,)}[name]
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError(
                        f"Expected finite {name} labels with shape {shape}."
                    )
            labels[name] = values
            weights[name] = weight
        if not labels:
            raise ValueError("Supply labels with at least one positive weight.")
        fp32 = self._dtype == "float32"
        if "force" in labels:
            if displacement is None:
                displacement = 2e-3 if fp32 else 3e-4
            displacement = self._finite_positive("displacement", displacement)
            if 4 * displacement > self._neighbor_skin:
                raise ValueError("Require 4*displacement <= neighbor_skin.")
        properties = ["energy", "forces"]
        if "stress" in labels:
            if any(not a.pbc.all() or not a.cell.volume > 0 for a in atoms):
                raise ValueError(
                    "Stress requires fully periodic cells with positive volume."
                )
            properties.append("stress")
            if strain is None:
                strain = 1e-3 if fp32 else 1e-4
            strain = self._finite_positive("strain", strain)
            # The spectral norm bounds every candidate and prevents a pair
            # outside the candidate shell from entering the physical cutoff.
            if (
                strain * (self.calculator.cutoff + self._neighbor_skin)
                >= self._neighbor_skin
            ):
                raise ValueError("Strain moves candidate edges beyond neighbor_skin.")

        self._replay.zero_gradients(self.evaluator)
        predictions = []
        errors = {k: [] for k in labels}
        width = b if batch_mode == "native" else 1
        total_atoms = int(sizes.sum())
        has_energy = "energy" in labels
        has_force = "force" in labels
        has_stress = "stress" in labels

        for start in range(0, b, width):
            sl = slice(start, start + width)
            segment = atoms[sl]
            result = self._batch.evaluate(segment, properties)
            predictions.extend(result)
            if has_energy:
                scale = (
                    sizes[sl]
                    if energy_normalization == "per_atom"
                    else np.ones(len(segment))
                )
                e_res = (
                    np.array(
                        [
                            r["energy"] - target
                            for r, target in zip(
                                result, labels["energy"][sl], strict=True
                            )
                        ]
                    )
                    / scale
                )
                errors["energy"].extend(np.ravel(r) for r in e_res)
                self._replay.accumulate_gradients(
                    self._batch, e_res / (scale * b), weights["energy"]
                )
            force_dirs = None
            if has_force:
                f_res = [
                    r["forces"] - target
                    for r, target in zip(result, labels["force"][sl], strict=True)
                ]
                errors["force"].extend(np.ravel(r) for r in f_res)
                wf_scale = weights["force"] / (3 * total_atoms)
                force_dirs = [r * wf_scale for r in f_res]
            stress_dirs = None
            if has_stress:
                s_res = np.asarray(
                    [
                        r["stress"] - target
                        for r, target in zip(result, labels["stress"][sl], strict=True)
                    ],
                    dtype=np.float64,
                )
                errors["stress"].append(s_res.ravel())
                # Vectorized ASE Voigt-6 -> symmetric 3x3 strain minus I:
                # off-diagonals split 0.5 to each symmetric entry.
                vols = self._batch._joined_graph.volumes
                if vols is None or len(vols) != len(segment):
                    vols = np.array([a.get_volume() for a in segment], dtype=np.float64)
                s_scale = weights["stress"] / (6.0 * b * vols)
                sd = np.empty((len(segment), 3, 3), dtype=np.float64)
                sd[:, 0, 0] = s_res[:, 0] * s_scale
                sd[:, 1, 1] = s_res[:, 1] * s_scale
                sd[:, 2, 2] = s_res[:, 2] * s_scale
                half_yz = 0.5 * s_res[:, 3] * s_scale
                half_xz = 0.5 * s_res[:, 4] * s_scale
                half_xy = 0.5 * s_res[:, 5] * s_scale
                sd[:, 1, 2] = half_yz
                sd[:, 2, 1] = half_yz
                sd[:, 0, 2] = half_xz
                sd[:, 2, 0] = half_xz
                sd[:, 0, 1] = half_xy
                sd[:, 1, 0] = half_xy
                stress_dirs = sd
            if has_force or has_stress:
                self._accumulate_mixed(
                    segment,
                    force_dirs=force_dirs,
                    stress_dirs=stress_dirs,
                    displacement=displacement,
                    strain=strain,
                )

        flat_grad = (
            self._replay.read_gradients_flat(self.evaluator) if read_gradients else None
        )
        energies = [float(r["energy"]) for r in predictions]
        info = {
            "energies": energies,
            "forces": [r["forces"] for r in predictions],
            "mean_energy": float(np.mean(energies)),
            "loss": 0.0,
            "num_atoms": total_atoms,
            "batch_size": b,
        }
        if has_stress:
            info["stresses"] = [r["stress"] for r in predictions]
        for name, values in errors.items():
            error = np.concatenate(values)
            mse = float(np.mean(error**2))
            info[name + "_loss"] = 0.5 * mse
            info[name + "_rmse"] = mse**0.5
            info[name + "_mae"] = float(np.mean(abs(error)))
            info["loss"] += weights[name] * 0.5 * mse
            if name == "force":
                info.update(
                    displacement=displacement,
                    max_abs_residual=float(abs(error).max()),
                    zero_residual=not error.any(),
                    num_force_components=error.size,
                )
        info["mean_loss"] = info["loss"]
        info["objective"] = (
            "mean-half-squared-" if len(labels) == 1 else "weighted-"
        ) + "-".join(labels)
        return info, flat_grad

    def loss_and_gradients(
        self,
        batch,
        reference_energies=None,
        reference_forces=None,
        reference_stresses=None,
        *,
        energy_weight=1.0,
        force_weight=1.0,
        stress_weight=1.0,
        energy_normalization="structure",
        displacement=None,
        strain=None,
        batch_mode="native",
    ):
        """Return predictions, mean half-squared losses and the weighted gradient.

        An omitted label disables that term. Stresses use ASE Voigt order.
        """
        info, flat_grad = self._loss_and_flat_gradients(
            batch,
            reference_energies=reference_energies,
            reference_forces=reference_forces,
            reference_stresses=reference_stresses,
            energy_weight=energy_weight,
            force_weight=force_weight,
            stress_weight=stress_weight,
            energy_normalization=energy_normalization,
            displacement=displacement,
            strain=strain,
            batch_mode=batch_mode,
        )
        return info, self._replay.unpack_gradients(flat_grad)

    def energy_and_loss_gradients(self, atoms, reference_energy=None):
        if reference_energy is None:
            energy = self._batch.evaluate([atoms])[0]["energy"]
            return energy, None, self._replay.gradients(self._batch, [1.0])
        info, grad = self.loss_and_gradients([atoms], [reference_energy])
        return info["energies"][0], info["loss"], grad

    def force_and_loss_gradients(self, structures, reference_forces, **kwargs):
        return self.loss_and_gradients(
            structures, reference_forces=reference_forces, **kwargs
        )

    def stress_and_loss_gradients(self, structures, reference_stresses, **kwargs):
        return self.loss_and_gradients(
            structures, reference_stresses=reference_stresses, **kwargs
        )

    def _step(
        self,
        batch,
        *,
        batch_mode="native",
        learning_rate=None,
        optimizer=None,
        beta1=None,
        beta2=None,
        epsilon=None,
        **kwargs,
    ):
        started = time.perf_counter()
        for label in ("energies", "forces", "stresses"):
            if "reference_" + label in kwargs and kwargs["reference_" + label] is None:
                raise ValueError(f"Missing reference {label}.")
        if "reference_energies" in kwargs:
            kwargs["reference_energies"] = list(kwargs["reference_energies"])
        info, _ = self._loss_and_flat_gradients(
            batch, batch_mode=batch_mode, read_gradients=False, **kwargs
        )
        self._resolve_optimizer(
            learning_rate=learning_rate,
            optimizer=optimizer,
            beta1=beta1,
            beta2=beta2,
            epsilon=epsilon,
        )
        info.update(self._optimizer_step_device())
        info.pop("forces")
        info.pop("stresses", None)
        if "energy_loss" in info and info["batch_size"] == 1:
            info.update(
                energy=info["energies"][0],
                error=info["energies"][0] - float(kwargs["reference_energies"][0]),
            )
        return self._training_record(
            info,
            batch_size=info["batch_size"],
            batch_mode=batch_mode,
            elapsed_seconds=time.perf_counter() - started,
        )

    def train_step(self, atoms, reference_energy, **kwargs):
        return self.step_batch([atoms], [reference_energy], **kwargs)

    def step_batch(self, batch, reference_energies, **kwargs):
        return self._step(batch, reference_energies=reference_energies, **kwargs)

    def step_force_batch(self, structures, reference_forces, **kwargs):
        return self._step(structures, reference_forces=reference_forces, **kwargs)

    def step_stress_batch(self, batch, reference_stresses, **kwargs):
        return self._step(batch, reference_stresses=reference_stresses, **kwargs)

    def step_energy_force_batch(
        self, structures, reference_energies, reference_forces, **kwargs
    ):
        return self._step(
            structures,
            reference_energies=reference_energies,
            reference_forces=reference_forces,
            **kwargs,
        )

    def step_energy_force_stress_batch(
        self, batch, reference_energies, reference_forces, reference_stresses, **kwargs
    ):
        return self._step(
            batch,
            reference_energies=reference_energies,
            reference_forces=reference_forces,
            reference_stresses=reference_stresses,
            **kwargs,
        )

    def _model_with_parameters(self, parameters):
        return self._replay.export(parameters, self._head)

    def _model_signature(self) -> str:
        zero_parameters = {
            name: np.zeros_like(values) for name, values in self._parameters.items()
        }
        canonical = json.dumps(
            self._model_with_parameters(zero_parameters),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def save_model(self, path: str | Path) -> None:
        """Write compact JSON with only the easy-subset values changed."""
        model = self._model_with_parameters(self.get_parameters())

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(model, separators=(",", ":")), encoding="utf-8"
        )

    def save_training_state(self, path: str | Path) -> None:
        """Save model parameters and complete training state to an NPZ file."""
        if self._optimizer_config is None:
            raise RuntimeError("No optimizer state is available to checkpoint.")
        destination = Path(path)
        if destination.suffix != ".npz":
            raise ValueError("Training-state checkpoints must use the .npz suffix.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        parameter_arrays = {}
        parameters = self.get_parameters()
        optimizer_state = self._optimizer_state
        for index, (name, values) in enumerate(parameters.items()):
            key = f"parameter_{index}"
            arrays[key] = np.asarray(values, dtype=np.float64)
            parameter_arrays[name] = key
        optimizer_arrays = []
        for state_name, state in sorted(optimizer_state.items()):
            for name in parameters:
                if name not in state:
                    continue
                key = f"optimizer_{len(optimizer_arrays)}"
                arrays[key] = np.asarray(state[name], dtype=np.float64)
                optimizer_arrays.append(
                    {"state": state_name, "parameter": name, "array": key}
                )
        metadata = {
            "schema_version": _TRAINING_STATE_SCHEMA_VERSION,
            "model_signature": self._model_signature(),
            "dtype": self._dtype,
            "neighbor_skin": self._neighbor_skin,
            "streamed_edges": "staged",
            "parameter_arrays": parameter_arrays,
            "optimizer_config": self._optimizer_config,
            "optimizer_source": self._optimizer_source,
            "optimizer_step_count": self._optimizer_step_count,
            "parameter_groups": self._parameter_groups,
            "optimizer_arrays": optimizer_arrays,
            "scheduler_config": self._scheduler_config,
            "scheduler_state": self._scheduler_state,
            "global_step": self._global_step,
            "epoch": self._epoch,
            "best_validation": self._best_validation,
            "history_records": self._history_records,
        }
        arrays["metadata"] = np.asarray(
            json.dumps(metadata, separators=(",", ":"), sort_keys=True)
        )
        with destination.open("wb") as stream:
            np.savez_compressed(stream, **arrays)

    def load_training_state(self, path: str | Path) -> None:
        """Restore parameters and optimizer state after strict identity checks."""
        source = Path(path)
        with np.load(source, allow_pickle=False) as archive:
            if "metadata" not in archive:
                raise ValueError("Training-state checkpoint has no metadata.")
            try:
                metadata = json.loads(str(archive["metadata"].item()))
            except (TypeError, ValueError, json.JSONDecodeError) as error:
                raise ValueError(
                    "Training-state checkpoint metadata is invalid."
                ) from error
            if metadata.get("schema_version") != _TRAINING_STATE_SCHEMA_VERSION:
                raise ValueError("Unsupported training-state checkpoint schema.")
            if metadata.get("model_signature") != self._model_signature():
                raise ValueError(
                    "Training-state checkpoint does not match this model layout "
                    "and frozen-input signature."
                )
            if metadata.get("dtype") != self._dtype:
                raise ValueError("Training-state checkpoint evaluator dtype differs.")
            if metadata.get("streamed_edges") != "staged":
                raise ValueError("Training-state checkpoint graph mode differs.")
            if float(metadata.get("neighbor_skin")) != self._neighbor_skin:
                raise ValueError("Training-state checkpoint neighbor skin differs.")

            parameter_arrays = metadata.get("parameter_arrays", {})
            if set(parameter_arrays) != set(self._parameters):
                raise ValueError("Training-state checkpoint parameters differ.")
            restored_parameters = {}
            for name, key in parameter_arrays.items():
                if key not in archive:
                    raise ValueError(f"Training-state array {key!r} is missing.")
                values = np.asarray(archive[key], dtype=np.float64)
                if values.shape != self._parameters[name].shape:
                    raise ValueError(
                        f"Training-state parameter {name!r} has the wrong shape."
                    )
                if not np.all(np.isfinite(values)):
                    raise ValueError(
                        f"Training-state parameter {name!r} is non-finite."
                    )
                restored_parameters[name] = values.copy()

            optimizer_config = metadata.get("optimizer_config")
            if not isinstance(optimizer_config, dict):
                raise ValueError(  # noqa: TRY004
                    "Training-state optimizer configuration is invalid."
                )
            self.configure_optimizer(
                optimizer=optimizer_config["optimizer"],
                learning_rate=optimizer_config["learning_rate"],
                beta1=optimizer_config["beta1"],
                beta2=optimizer_config["beta2"],
                epsilon=optimizer_config["epsilon"],
                amsgrad=optimizer_config["amsgrad"],
                momentum=optimizer_config["momentum"],
                nesterov=optimizer_config["nesterov"],
                weight_decay=optimizer_config["weight_decay"],
                gradient_clip_norm=optimizer_config["gradient_clip_norm"],
                parameter_groups=optimizer_config["parameter_groups"],
            )
            groups = metadata.get("parameter_groups")
            if not isinstance(groups, list) or len(groups) != len(
                self._parameter_groups
            ):
                raise ValueError("Training-state parameter groups are invalid.")
            for restored, current in zip(groups, self._parameter_groups, strict=True):
                if restored.get("names") != current["names"]:
                    raise ValueError("Training-state parameter-group names differ.")
                current["learning_rate"] = self._finite_positive(
                    "checkpoint learning_rate", restored.get("learning_rate")
                )
                current["weight_decay"] = self._finite_non_negative(
                    "checkpoint weight_decay", restored.get("weight_decay")
                )

            optimizer_step_count = metadata.get("optimizer_step_count", 0)
            if (
                isinstance(optimizer_step_count, bool)
                or not isinstance(optimizer_step_count, int)
                or optimizer_step_count < 0
            ):
                raise ValueError("Training-state optimizer step is invalid.")
            expected_state_names = set()
            if optimizer_config["optimizer"] == "sgd":
                if optimizer_config["momentum"]:
                    expected_state_names.add("momentum")
            else:
                expected_state_names.update(("first_moment", "second_moment"))
                if optimizer_config["amsgrad"]:
                    expected_state_names.add("max_second_moment")
            restored_state: dict[str, dict[str, np.ndarray]] = {}
            for entry in metadata.get("optimizer_arrays", []):
                state_name = entry.get("state")
                name = entry.get("parameter")
                key = entry.get("array")
                if name not in self._parameters or key not in archive:
                    raise ValueError("Training-state optimizer array is invalid.")
                values = np.asarray(archive[key], dtype=np.float64)
                if values.shape != self._parameters[name].shape:
                    raise ValueError("Training-state optimizer shape differs.")
                if not np.all(np.isfinite(values)):
                    raise ValueError("Training-state optimizer array is non-finite.")
                if name in restored_state.get(state_name, {}):
                    raise ValueError("Training-state optimizer array is duplicated.")
                restored_state.setdefault(state_name, {})[name] = values.copy()
            if set(restored_state) != (
                expected_state_names if optimizer_step_count else set()
            ) or any(
                set(state) != set(self._parameters) for state in restored_state.values()
            ):
                raise ValueError("Training-state optimizer buffers are incomplete.")

            scheduler_config = metadata.get("scheduler_config")
            if scheduler_config is not None:
                scheduler_name = scheduler_config["scheduler"]
                scheduler_options = {
                    name: value
                    for name, value in scheduler_config.items()
                    if name != "scheduler"
                }
                self.configure_lr_scheduler(scheduler_name, **scheduler_options)
            # A restored checkpoint is authoritative persistent state even when
            # it originated from legacy per-call optimizer arguments.
            self._optimizer_source = "configured"
            self._opt_buffers = {}
            self._optimizer_state = {}
            self.evaluator._staged_training_reset_optimizer_state()
            for state_name, state in restored_state.items():
                buf = self._flat_state_buffer(state_name)
                for name, values in state.items():
                    buf[self._replay.slices[name]] = values
                self.evaluator._staged_training_set_optimizer_buffer(state_name, buf)
            self._rebuild_opt_slices()
            self._optimizer_step_count = optimizer_step_count
            self._device_state_dirty = False
            self._scheduler_config = copy.deepcopy(scheduler_config)
            self._scheduler_state = copy.deepcopy(metadata.get("scheduler_state", {}))
            self._global_step = int(metadata.get("global_step", 0))
            self._epoch = int(metadata.get("epoch", 0))
            self._best_validation = copy.deepcopy(metadata.get("best_validation"))
            history = metadata.get("history_records", [])
            if not isinstance(history, list):
                raise ValueError("Training-state history is invalid.")  # noqa: TRY004
            self._history_records.clear()
            self._history_records.extend(copy.deepcopy(history))
        self.set_parameters(restored_parameters)

"""Native fine-tuning of MACE-POLAR-1 models on energies and forces.

:class:`MacePolarTrainer` trains the local-electron-energy MLP of a
MACE-POLAR-1 model, the readout that maps each atom's charge and field
invariants to its electronic energy. Every other weight is frozen.

The loss of a batch of ``B`` structures with ``N`` atoms in total is::

    L = w_E / B * sum_s 1/2 ((E_s - E_s^ref) / N_s)^2
        + w_F / (3 N) * sum_i 1/2 |F_i - F_i^ref|^2

The energy term's weight gradient comes from one reverse pass with each
structure's atoms seeded by its energy residual. The force term needs the
weight gradient of the forces. With ``r = F - F^ref`` held fixed,
``sum_i r_i . dF_i/dtheta`` is the derivative of ``-dE/dtheta`` along ``r``,
which is taken as a central difference of the energy's weight gradient at
the positions displaced by ``+-h r / max|r|``. A step therefore costs three
batched evaluations: the reference geometry with forces, and the two
displaced geometries with energies only. Each evaluation joins all
structures into one native batch, and every structure keeps its neighbor
topology across the evaluations and steps until it leaves the neighbor skin.
"""

from __future__ import annotations

import copy
import json
import weakref
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from ase.calculators.calculator import all_changes

from .batch import JoinedBatchEvaluator, Source
from .calculator import _ATOMBATCH_SOURCE_KEY, Symmetrix

# Central-difference displacement along the normalized force residual, in A.
_DISPLACEMENT = {"float64": 3e-4, "float32": 2e-3}


def _reference(atoms, key, kind):
    if kind == "info" and key in atoms.info:
        return atoms.info[key]
    if kind == "arrays" and key in atoms.arrays:
        return atoms.arrays[key]
    results = getattr(atoms.calc, "results", None) or {}
    name = "energy" if kind == "info" else "forces"
    if name in results:
        return results[name]
    raise KeyError(
        f"Structure has no reference {name}: set atoms.{kind}[{key!r}] or "
        "attach a calculator with stored results."
    )


class MacePolarTrainer:
    """Fine-tune the local-electron-energy MLP of a MACE-POLAR-1 model.

    ``structures`` passed to :meth:`step` and :meth:`loss` carry reference
    energies in ``atoms.info[energy_key]`` and forces in
    ``atoms.arrays[forces_key]``, or in the results of an attached calculator
    (for example from ``ase.io.read`` of an extended XYZ file). Graph inputs
    such as ``total_charge`` and ``total_spin`` are read from ``atoms.info``
    as in :class:`~symmetrix.Symmetrix`; mace-torch's default spin
    multiplicity is ``total_spin=1``.
    """

    def __init__(
        self,
        model_file: str | Path,
        *,
        dtype: str = "float64",
        learning_rate: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        epsilon: float = 1e-8,
        energy_weight: float = 1.0,
        forces_weight: float = 1.0,
        displacement: float | None = None,
        energy_key: str = "REF_energy",
        forces_key: str = "REF_forces",
        **calculator_options,
    ):
        self.model_file = Path(model_file)
        self.calculator = Symmetrix(
            str(self.model_file), dtype=dtype, **calculator_options
        )
        if self.calculator._native_model_type != "MACE_Polar":
            raise ValueError("MacePolarTrainer requires a MACE_Polar model.")
        self.evaluator = self.calculator.evaluator
        # Keep every batch segment's MLP inputs for the parameter gradient.
        self.evaluator.retain_local_electron_inputs = True
        self._batch = JoinedBatchEvaluator(self.calculator)
        self.dtype = dtype
        self.learning_rate = float(learning_rate)
        self.betas = tuple(float(b) for b in betas)
        self.epsilon = float(epsilon)
        self.energy_weight = float(energy_weight)
        self.forces_weight = float(forces_weight)
        self.displacement = float(
            _DISPLACEMENT[dtype] if displacement is None else displacement
        )
        self.energy_key = energy_key
        self.forces_key = forces_key
        self._parameters = np.asarray(
            self.evaluator._local_electron_mlp_parameters(), dtype=np.float64
        )
        self._first_moment = np.zeros_like(self._parameters)
        self._second_moment = np.zeros_like(self._parameters)
        self.step_count = 0
        self.history: list[dict[str, float]] = []
        # One source per training structure, keyed by object identity (ASE
        # Atoms are not hashable) and checked through a weak reference, so the
        # three evaluations of a step and every later step reuse that
        # structure's neighbor topology until atoms leave the neighbor skin.
        self._sources: dict[int, tuple[weakref.ref, Source]] = {}

    @property
    def parameters(self) -> np.ndarray:
        """Trainable parameters in the MLP's packed order (a copy)."""

        return self._parameters.copy()

    def set_parameters(self, parameters: np.ndarray) -> None:
        parameters = np.asarray(parameters, dtype=np.float64)
        if parameters.shape != self._parameters.shape:
            raise ValueError("Parameter vector has the wrong shape.")
        self._parameters = parameters.copy()
        self.evaluator._set_local_electron_mlp_parameters(self._parameters)
        # Results cached for the previous weights are stale.
        self.calculator.reset()

    def _evaluate(self, structures, properties):
        if len(structures) > 1:
            return self._batch.evaluate(structures, properties)
        # Joined batches need at least two structures.
        self.calculator.calculate(structures[0], list(properties), all_changes)
        return [dict(self.calculator.results)]

    def _source(self, atoms):
        entry = self._sources.get(id(atoms))
        if entry is not None and entry[0]() is atoms:
            return entry[1]
        source = Source()
        key = id(atoms)
        self._sources[key] = (
            weakref.ref(atoms, lambda _, k=key: self._sources.pop(k, None)),
            source,
        )
        return source

    def loss_and_gradient(
        self, structures: Sequence, gradient: bool = True
    ) -> tuple[dict, np.ndarray | None]:
        """Return the loss terms of ``structures`` and the loss gradient.

        With ``gradient=False`` only the reference geometries are evaluated
        and the gradient is ``None``.
        """
        want_gradient = gradient
        if len(structures) == 0:
            raise ValueError("Training needs at least one structure.")

        # Atoms.copy() drops an attached calculator and its stored results.
        references = [
            (
                float(_reference(atoms, self.energy_key, "info")),
                np.asarray(_reference(atoms, self.forces_key, "arrays"), float),
            )
            for atoms in structures
        ]
        sources = [self._source(atoms) for atoms in structures]
        structures = [atoms.copy() for atoms in structures]
        for atoms, source in zip(structures, sources):
            atoms.info[_ATOMBATCH_SOURCE_KEY] = source
        batch_size = len(structures)
        total_atoms = sum(len(atoms) for atoms in structures)
        gradient = np.zeros_like(self._parameters)
        energy_loss = force_loss = 0.0
        energy_squares = force_squares = 0.0
        results = self._evaluate(structures, ["energy", "forces"])
        seeds, residuals = [], []
        for atoms, result, (reference_energy, reference_forces) in zip(
            structures, results, references
        ):
            per_atom = (result["energy"] - reference_energy) / len(atoms)
            energy_loss += 0.5 * self.energy_weight * per_atom**2 / batch_size
            energy_squares += per_atom**2
            seeds.append(
                np.full(
                    len(atoms),
                    self.energy_weight * per_atom / (batch_size * len(atoms)),
                )
            )
            residual = np.asarray(result["forces"]) - reference_forces
            force_loss += (0.5 * self.forces_weight * float(np.sum(residual**2))) / (
                3 * total_atoms
            )
            force_squares += float(np.sum(residual**2))
            residuals.append(residual)
        if want_gradient:
            if self.energy_weight:
                gradient += self.evaluator._local_electron_mlp_energy_gradients(
                    np.concatenate(seeds)
                )
            scale = max(float(np.abs(r).max()) for r in residuals)
            if self.forces_weight and scale > 0.0:
                h = self.displacement
                displaced = []
                for sign in (1.0, -1.0):
                    moved = []
                    for atoms, residual in zip(structures, residuals):
                        copy_ = atoms.copy()
                        copy_.positions = atoms.positions + sign * h * residual / scale
                        moved.append(copy_)
                    self._evaluate(moved, ["energy"])
                    displaced.append(
                        np.asarray(
                            self.evaluator._local_electron_mlp_energy_gradients()
                        )
                    )
                gradient -= (
                    self.forces_weight
                    / (3 * total_atoms)
                    * scale
                    * (displaced[0] - displaced[1])
                    / (2.0 * h)
                )
        losses = {
            "loss": energy_loss + force_loss,
            "energy_loss": energy_loss,
            "force_loss": force_loss,
            "energy_rmse_per_atom": float(np.sqrt(energy_squares / batch_size)),
            "force_rmse": float(np.sqrt(force_squares / (3 * total_atoms))),
        }
        return losses, (gradient if want_gradient else None)

    def loss(self, structures: Sequence) -> dict:
        """Return the loss terms of ``structures`` without a gradient."""

        return self.loss_and_gradient(structures, gradient=False)[0]

    def step(self, structures: Sequence) -> dict:
        """Take one Adam step on ``structures`` and return the loss before it."""

        losses, gradient = self.loss_and_gradient(structures)
        self.step_count += 1
        beta1, beta2 = self.betas
        self._first_moment = beta1 * self._first_moment + (1 - beta1) * gradient
        self._second_moment = beta2 * self._second_moment + (1 - beta2) * gradient**2
        first = self._first_moment / (1 - beta1**self.step_count)
        second = self._second_moment / (1 - beta2**self.step_count)
        self.set_parameters(
            self._parameters
            - self.learning_rate * first / (np.sqrt(second) + self.epsilon)
        )
        record = {"step": self.step_count, **losses}
        self.history.append(record)
        return record

    def save_model(self, path: str | Path) -> None:
        """Write the model JSON with the trained MLP parameters."""

        # A PyTorch checkpoint was converted to a JSON file by the calculator.
        source = getattr(self.calculator, "_extracted_model_file", None)
        source = source or self.model_file
        model = json.loads(Path(source).read_text())
        trained = copy.deepcopy(model)
        layers = trained["polar"]["local_electron_energy"]["mlp"]["layers"]
        offset = 0
        for layer in layers:
            if layer["type"] not in ("linear", "layer_norm"):
                continue
            for field in ("weight", "bias"):
                count = len(layer[field]["values"])
                layer[field]["values"] = self._parameters[
                    offset : offset + count
                ].tolist()
                offset += count
        if offset != len(self._parameters):
            raise RuntimeError("Model layout does not match the trained MLP.")
        Path(path).write_text(json.dumps(trained))


__all__ = ["MacePolarTrainer"]

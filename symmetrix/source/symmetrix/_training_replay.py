"""Parameter contractions over a retained staged MH0 reverse walk."""

import copy

import numpy as np

from .batch import _JoinedBatch, _admit_route, _admit_structures
from .foundation_pipeline_contract import _expanded_stage_polynomials, _fingerprint


class TrainingBatch(_JoinedBatch):
    def evaluate(self, structures, properties=("energy", "forces")):
        # The public joined API requires multiple structures. A single segment
        # uses the same native offsets and geometry updates for sequential VJPs.
        arm = _admit_route(self.calculator)
        if arm != "staged":
            raise ValueError("Training requires staged ordinary MH-0.")
        _admit_structures(
            self.calculator,
            arm,
            structures,
            properties,
            type_lookup=self._type_lookup,
            allow_single=True,
        )
        return self._evaluate_staged(structures, properties, arm=arm)

    def _topology(self, atoms):
        # All directional walks start from this exact geometry and candidate list.
        return self._digest_topology(atoms, skin=self.calculator.neighbor_skin)

    def perturb(self, positions, cells=None, *, stop_checkpoint=None):
        graph = self._joined_graph
        evaluator = self.calculator.evaluator
        if cells is not None:
            evaluator._update_factorized_segment_cells(graph.generation, cells.ravel())
        evaluator._prepare_prepared_factorized_positions(positions.ravel())
        graph.cursor.reset()
        if stop_checkpoint is not None:
            graph.cursor.run_until(stop_checkpoint)
        else:
            graph.cursor.run_all()

    def restore_cells(self):
        graph = self._joined_graph
        self.calculator.evaluator._update_factorized_segment_cells(
            graph.generation, graph.cells
        )


def _expand(model, name, values):
    payload = model["foundation_pipeline"]
    stage = payload["stages"][name]
    stage["weights"] = values.reshape(np.shape(stage["weights"])).tolist()
    del stage["fingerprint"]
    stage["fingerprint"] = _fingerprint(stage)
    # The expanded and coupled forms must encode the same polynomial. Preserve
    # term ordering so the whole-module execution contract stays unchanged.
    for species, rows in model[name + "_weights"].items():
        for channel in range(model["num_channels"]):
            polys = _expanded_stage_polynomials(stage, int(species), channel)
            for lm, poly in enumerate(polys):
                terms = model[name + "_monomials"]
                dest = rows
                if name == "M0":
                    terms = terms[str(lm)]
                    dest = rows[str(lm)]
                dest[str(channel)] = [poly.get(tuple(term), 0.0) for term in terms]
    payload["fingerprint"] = _fingerprint(
        {k: v for k, v in payload.items() if k not in ("readout_hidden", "fingerprint")}
    )


class TrainingReplay:
    def __init__(self, model, readout_only):
        self.model = model
        self.c = c = model["num_channels"]
        self.stages = model["foundation_pipeline"]["stages"]
        self.composite = model.get("h1_affine_mode") == "m0_composite"
        self.skip = "H2_weights_for_M0" if self.composite else "H2_weights_for_H1"
        self.linear = (
            "readout_1_weights_for_M0" if self.composite else "readout_1_weights"
        )
        self.readout = {
            self.linear: self.linear,
            "readout_2.weights.0": "readout_2_weights_1",
            "readout_2.weights.1": "readout_2_weights_2",
        }
        self.readout_only = readout_only
        self.stop_checkpoint = "m1_forward" if readout_only else "gemm_h1_reverse"

        # Canonical flat ordering matching mace_kokkos_staged_training.cpp.
        entries = {name: model[key] for name, key in self.readout.items()}
        entries[self.skip] = model[self.skip]
        entries["H2_weights_for_M1"] = model["H2_weights_for_M1"]
        for name in ("M0", "M1"):
            entries[name + "_weights"] = self.stages[name]["weights"]
        for l, weights in enumerate(np.reshape(model["H1_weights"], (-1, c, c))):
            entries[f"H1_weights.l{l}"] = weights
        for l, weights in enumerate(model["A1_weights"]):
            entries[f"A1_weights.l{l}"] = weights

        arrays = {k: np.array(v, dtype=np.float64).ravel() for k, v in entries.items()}
        self.full_names = tuple(arrays)
        self.trainable_names = tuple(self.readout) if readout_only else self.full_names
        self.slices: dict[str, slice] = {}
        offset = 0
        for name, arr in arrays.items():
            end = offset + arr.size
            self.slices[name] = slice(offset, end)
            offset = end
        self.full_buffer = np.empty(offset, dtype=np.float64)
        for name, arr in arrays.items():
            self.full_buffer[self.slices[name]] = arr
        self.trainable_size = sum(arrays[name].size for name in self.trainable_names)
        self.weights = {name: self.full_buffer[sl] for name, sl in self.slices.items()}

    def bind(self, evaluator):
        evaluator._staged_training_init(self.full_buffer)

    def export(self, parameters, head):
        model = copy.deepcopy(self.model)
        for name, key in self.readout.items():
            model[key] = parameters[name].tolist()
            if "prediction_heads" in model:
                model["prediction_heads"]["parameters"][head][key] = model[key]
        if not self.readout_only:
            for name in self.stages:
                _expand(model, name, parameters[name + "_weights"])
            for name in (self.skip, "H2_weights_for_M1"):
                model[name] = parameters[name].reshape(np.shape(model[name])).tolist()
            model["H1_weights"] = np.concatenate(
                [parameters[f"H1_weights.l{l}"] for l in range(self.model["L_max"] + 1)]
            ).tolist()
            model["A1_weights"] = [
                parameters[f"A1_weights.l{l}"].tolist()
                for l in range(self.model["l_max"] + 1)
            ]
        return model

    def sync_flat(self, evaluator, flat_params):
        evaluator._staged_training_sync_weights(flat_params, self.readout_only)
        self.full_buffer[: self.trainable_size] = flat_params

    def sync(self, evaluator, params):
        for name in self.trainable_names:
            if name in params:
                self.full_buffer[self.slices[name]] = params[name]
        evaluator._staged_training_sync_weights(
            self.full_buffer[: self.trainable_size], self.readout_only
        )

    def zero_gradients(self, evaluator):
        evaluator._staged_training_zero_gradients(self.readout_only)

    def accumulate_gradients(self, batch, seeds, scale=1.0):
        graph = batch._joined_graph
        seeds_arr = np.asarray(seeds, dtype=np.float64)
        batch.calculator.evaluator._staged_training_accumulate_gradients(
            self.readout_only, seeds_arr, graph.atom_offsets, float(scale)
        )

    def read_gradients_flat(self, evaluator):
        return evaluator._staged_training_read_gradients(
            self.readout_only, self.trainable_size
        )

    def unpack_gradients(self, flat_grad):
        return {name: flat_grad[self.slices[name]] for name in self.trainable_names}

    def gradients(self, batch, seeds):
        """Weight disconnected structures after reverse, before reducing rows."""
        evaluator = batch.calculator.evaluator
        self.zero_gradients(evaluator)
        self.accumulate_gradients(batch, seeds, 1.0)
        return self.unpack_gradients(self.read_gradients_flat(evaluator))

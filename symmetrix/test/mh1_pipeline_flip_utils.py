"""Test-only explicit MH1 bundle execution through target-native controls."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def configure_mh1_bundle(calculator, model_path):
    """Resolve the stage set through the native path and build its walk carrier."""

    from mh1_stage_set_utils import prepare_mh1_stage_set
    from symmetrix.mh1_pipeline_native import Mh1NativePipeline
    from symmetrix.mh1_pipeline_walk import prepare_walk
    from symmetrix.prediction_heads import select_prediction_head

    model_path = Path(model_path)
    model_data = json.loads(model_path.read_text())
    model_data = select_prediction_head(model_data, calculator.head)
    cache_root = model_path.parent / "mh1-flip-cache"
    cache_root.mkdir(exist_ok=True)
    cache_root.chmod(0o700)
    resolved = prepare_mh1_stage_set(
        model_data,
        target="host",
        cache_root=str(cache_root),
        evaluator=calculator.evaluator,
    )
    native = Mh1NativePipeline(
        calculator.evaluator,
        prepare_walk(model_data),
        model_data,
        resolved["packet_extents"],
        calculator.evaluator.r_cut,
    )
    return {
        "native": native,
        "generation": int(calculator.evaluator.mh1_pipeline_table_generation),
    }


def calculate_mh1_bundle(calculator, atoms, state):
    """Evaluate the explicit native bundle on the calculator's ASE graph."""

    inputs = calculator._mace_inputs(atoms)
    num_nodes, node_types, num_neigh, sources, neigh_types, xyz, radius, receivers = (
        inputs
    )
    evaluator = calculator.evaluator
    evaluator._require_mh1_pipeline_table_generation(state["generation"])

    # Bundle execution consumes model edges only; the direct calculator graph
    # may retain inactive candidates inside its neighbor skin.
    radius = np.ascontiguousarray(radius, dtype=np.float64)
    active = radius < calculator.cutoff
    if not bool(np.all(active)):
        xyz = np.ascontiguousarray(xyz, dtype=np.float64).reshape(-1, 3)[active]
        sources = np.asarray(sources)[active]
        receivers = np.asarray(receivers)[active]
        neigh_types = np.asarray(neigh_types)[active]
        radius = np.ascontiguousarray(radius[active])
        num_neigh = np.bincount(receivers, minlength=int(num_nodes))
    xyz = np.ascontiguousarray(xyz, dtype=np.float64).reshape(-1)
    harmonics = np.asarray(
        evaluator._compute_mh1_pipeline_harmonics(xyz), dtype=np.float32
    )
    graph_state = {
        "nodes": int(num_nodes),
        "edges": int(np.asarray(sources).size),
        "node_types": np.asarray(node_types, dtype=np.int32),
        "neigh_types": np.asarray(neigh_types, dtype=np.int32),
        "num_neigh": np.asarray(num_neigh, dtype=np.int64),
        "sources": np.asarray(sources, dtype=np.int64),
        "radius": radius,
        "xyz": xyz,
        "harmonics": harmonics,
        "harmonics_extent": (int(np.asarray(sources).size), harmonics.shape[1]),
    }
    state["native"].prepare(
        graph_state,
        num_nodes=int(num_nodes),
        num_edges=int(np.asarray(sources).size),
    )
    energies, forces, _stress = state["native"].run(
        graph_state,
        num_nodes=int(num_nodes),
        num_edges=int(np.asarray(sources).size),
        volume=float(atoms.get_volume()),
    )
    return {
        "energy": float(np.sum(energies, dtype=np.float64)),
        "free_energy": float(np.sum(energies, dtype=np.float64)),
        "energies": energies,
        "forces": forces,
    }

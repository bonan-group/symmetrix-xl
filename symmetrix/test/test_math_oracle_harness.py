"""Tests for the subclass math-oracle harness pinned to the stock models.

Every test calls ``require_mace_field()`` first and skips unless mace-field
1.1.0 and the pinned checkpoint files are present. With both present, a
preparation or execution failure fails the test.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from math_oracle_harness import (
    FAULT_VARIANTS,
    PIN_TOLERANCE,
    adopt,
    block_pin,
    capture,
    pin,
    require_mace_field,
    stock_outputs,
)
from symmetrix.oracle import MATH_PROPERTY_NAMES, math_required_tap_names

#: Checkpoint environment overrides and their default cache names.
_MODELS = {
    "omat0": ("SYMMETRIX_MATH_ORACLE_OMAT0", "maceomat0mediummodel"),
    "off24": ("SYMMETRIX_MATH_ORACLE_OFF24", "MACE-OFF24_medium.model"),
    "mh1": ("SYMMETRIX_MATH_ORACLE_MH1", "mace-mh-1.model"),
}

#: The declared head per model; ``None`` is the single-head case.
_HEADS = {"omat0": None, "off24": None, "mh1": "omat_pbe"}

#: Structure builders per model. NaCl is paired with OMAT-0 and MH-1 only:
#: Na lies outside MACE-OFF's element set.
_STRUCTURES = {
    "omat0": ("water", "nacl"),
    "off24": ("water",),
    "mh1": ("water", "nacl"),
}

#: Measured on the stock models in float64: edges, energy (eV), max |F| (eV/Å).
_MEASURED = {
    ("omat0", "water"): (30, -27.92484163, 0.718090),
    ("omat0", "nacl"): (28, -3.20514499, 0.013289),
    ("off24", "water"): (30, -4162.30799478, 0.321705),
    ("mh1", "water"): (30, -28.51973003, 0.777418),
    ("mh1", "nacl"): (28, -3.99186834, 0.012859),
}

#: The model and structure each wrong spelling is demonstrated on.
_FAULT_CASES = {
    "no-density-division": ("omat0", "nacl"),
    "avg-neighbors-on-density": ("omat0", "nacl"),
    "density-on-plain": ("off24", "water"),
    "no-agnesi": ("omat0", "nacl"),
    "residual-inside-division": ("mh1", "water"),
}

_WATER_POSITIONS = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.96, 0.0, 0.0],
        [-0.24, 0.93, 0.0],
        [2.9, 0.2, 0.1],
        [3.86, 0.2, 0.1],
        [2.66, 1.13, 0.1],
    ]
)


def _checkpoint_path(name):
    env, default = _MODELS[name]
    return Path(
        os.environ.get(env, Path.home() / ".cache" / "mace" / default)
    ).expanduser()


def _stock_model(name):
    require_mace_field()
    path = _checkpoint_path(name)
    if not path.exists():
        pytest.skip(f"math-oracle checkpoint is missing: {path}")
    import torch

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield torch.load(path, map_location="cpu", weights_only=False)
    finally:
        torch.set_default_dtype(previous)


@pytest.fixture(scope="module")
def omat0_stock():
    yield from _stock_model("omat0")


@pytest.fixture(scope="module")
def off24_stock():
    yield from _stock_model("off24")


@pytest.fixture(scope="module")
def mh1_stock():
    yield from _stock_model("mh1")


def _water_dimer(head):
    """The 6-atom water dimer: monomer A at the origin, B shifted by (2.9, 0.2, 0.1)."""
    from mace.data.utils import Configuration

    return Configuration(
        atomic_numbers=np.array([8, 1, 1, 8, 1, 1]),
        positions=_WATER_POSITIONS.copy(),
        properties={},
        property_weights={},
        head=head,
    )


def _nacl_cell(head):
    """The displaced 2-atom NaCl cell: Na 0.05 Å off (1, 1, 1)/√3 in a 5.64 Å box."""
    from mace.data.utils import Configuration

    distance = 0.05 / np.sqrt(3.0)
    return Configuration(
        atomic_numbers=np.array([11, 17]),
        positions=np.array([[distance, distance, distance], [2.82, 2.82, 2.82]]),
        properties={},
        property_weights={},
        cell=5.64 * np.eye(3),
        pbc=[True, True, True],
        head=head,
    )


def _configuration(name, structure):
    head = _HEADS[name]
    if structure == "water":
        return _water_dimer(head)
    return _nacl_cell(head)


def _batch(model, configuration):
    from mace.data import AtomicData
    from mace.tools import AtomicNumberTable
    from mace.tools.torch_geometric.batch import Batch

    heads = list(getattr(model, "heads", []) or []) or None
    data = AtomicData.from_config(
        configuration,
        z_table=AtomicNumberTable(model.atomic_numbers.tolist()),
        cutoff=float(model.r_max),
        heads=heads,
    )
    if configuration.head in (heads or []):
        assert int(data.head.item()) == heads.index(configuration.head)
    return Batch.from_data_list([data]).to_dict()


def _raw_outputs(out, keys):
    """The unsqueezed forward outputs as float64 arrays, for ``pin``."""
    return {
        key: np.asarray(value.detach().cpu().numpy(), dtype=np.float64)
        for key, value in out.items()
        if key in keys and value is not None
    }


def test_adopted_model_shares_parameters(request):
    require_mace_field()
    for name in _MODELS:
        model = request.getfixturevalue(f"{name}_stock")
        oracle = adopt(model)
        stock = dict(model.named_parameters())
        adopted = dict(oracle.named_parameters())
        assert adopted.keys() == stock.keys()
        for parameter_name, parameter in stock.items():
            assert adopted[parameter_name] is parameter, parameter_name


def test_capture_returns_every_required_tap(request):
    require_mace_field()
    for name in _MODELS:
        model = request.getfixturevalue(f"{name}_stock")
        oracle = adopt(model)
        required = set(math_required_tap_names(oracle.architecture))
        for structure in _STRUCTURES[name]:
            batch = _batch(model, _configuration(name, structure))
            arrays = capture(oracle, batch)
            assert set(arrays) >= required | set(MATH_PROPERTY_NAMES)
            for array in arrays.values():
                assert array.dtype == np.float64


def test_oracle_matches_the_stock_model_within_the_pin(request):
    require_mace_field()
    for name in _MODELS:
        model = request.getfixturevalue(f"{name}_stock")
        oracle = adopt(model)
        for structure in _STRUCTURES[name]:
            batch = _batch(model, _configuration(name, structure))
            edges, energy, fmax = _MEASURED[(name, structure)]
            assert batch["edge_index"].shape[1] == edges
            stock = stock_outputs(model, batch)
            out = oracle(batch, compute_force=True, compute_stress=True)
            values = pin(_raw_outputs(out, set(stock)), stock)
            assert set(values) == set(stock)
            for key, value in values.items():
                assert value <= PIN_TOLERANCE, (name, structure, key, value)
            assert abs(float(stock["energy"].reshape(())) - energy) <= 1e-6
            assert abs(float(np.abs(stock["forces"]).max()) - fmax) <= 1e-5


def test_mh1_head_selects_the_declared_atomic_energies(request):
    require_mace_field()
    model = request.getfixturevalue("mh1_stock")
    oracle = adopt(model)
    heads = list(model.heads)
    assert heads.index("omat_pbe") == 5
    batch = _batch(model, _water_dimer("omat_pbe"))
    assert int(batch["head"].reshape(-1)[0]) == 5
    arrays = capture(oracle, batch)
    row = oracle.atomic_energies_fn.atomic_energies[5].cpu().numpy()
    species = arrays["node_attrs"].argmax(axis=1)
    np.testing.assert_allclose(arrays["node_e0"], row[species], rtol=0.0, atol=0.0)
    # A head name outside the declared list silently resolves to the last
    # head, which for this model is omat_pbe itself.
    wrong = _batch(model, _water_dimer("not-a-declared-head"))
    assert int(wrong["head"].reshape(-1)[0]) == 5


def test_block_pin_matches_the_stock_blocks_within_the_pin(request):
    require_mace_field()
    for name in _MODELS:
        model = request.getfixturevalue(f"{name}_stock")
        oracle = adopt(model)
        for structure in _STRUCTURES[name]:
            batch = _batch(model, _configuration(name, structure))
            values = block_pin(oracle, model, batch)
            assert values
            for key, value in values.items():
                assert value <= PIN_TOLERANCE, (name, structure, key, value)


def test_absent_upstream_tensors_are_recorded_as_explicit_zeros(request):
    require_mace_field()
    # OMAT-0's layer-0 block returns no self connection and its radial
    # embedding folds the cutoff away, yet both taps must exist.
    model = request.getfixturevalue("omat0_stock")
    oracle = adopt(model)
    arrays = capture(oracle, _batch(model, _water_dimer(None)))
    for name in ("skip_tp_0", "radial_cutoff"):
        assert name in arrays
        assert arrays[name].dtype == np.float64
        assert np.all(np.isfinite(arrays[name]))
    assert np.all(arrays["radial_cutoff"] == 0.0)
    assert np.abs(arrays["skip_tp_0"]).max() > 0.0


@pytest.mark.parametrize("fault", FAULT_VARIANTS)
def test_a_wrong_spelling_breaks_the_pin(fault, request):
    require_mace_field()
    name, structure = _FAULT_CASES[fault]
    model = request.getfixturevalue(f"{name}_stock")
    oracle = adopt(model)
    batch = _batch(model, _configuration(name, structure))
    correct = capture(oracle, batch)
    wrong = capture(oracle, batch, fault=fault)
    energy_move = abs(float(wrong["energy"]) - float(correct["energy"]))
    forces_move = float(np.abs(wrong["forces"] - correct["forces"]).max())
    assert max(energy_move, forces_move) > 1.0e-6, (fault, energy_move, forces_move)

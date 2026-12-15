"""The MH-1 construction memoization: one contract and one model reduction
per parsed model object.

One MH-1 construction resolves the same frozen ``model_data`` mapping through
every contract consumer (calculator admission, walk plan, and each stage
render payload — about fourteen sites) and through several reduction packing
sites, rebuilding multi-second pure derivations each time. The memos key on
the parsed model's identity: the same mapping reuses the shared frozen
result, a different mapping rebuilds, and the ``retain_last_product_irreps``
flag keeps distinct contract entries. Consumers read only; the shared results
must never be mutated.
"""

from __future__ import annotations

import pytest

from symmetrix.mace_nonlinear_execution_contract import (
    _V4_CONTRACT_MEMO,
    _build_execution_mh1_v4_contract,
    make_execution_mh1_v4_contract,
)
from symmetrix.mh1_pipeline_walk import (
    _REDUCED_MODEL_MEMO,
    _reduced_model_arrays,
)


def _generalized_model():
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1((8, 4, 8, 2, [7, 9]))
    return data


@pytest.fixture(autouse=True)
def _clean_memos():
    _V4_CONTRACT_MEMO.clear()
    _REDUCED_MODEL_MEMO.clear()
    yield
    _V4_CONTRACT_MEMO.clear()
    _REDUCED_MODEL_MEMO.clear()


def test_contract_builds_once_per_model_object(monkeypatch):
    model = _generalized_model()
    builds = []
    original = _build_execution_mh1_v4_contract

    def counting(data, *, retain_last_product_irreps=False):
        builds.append((data, retain_last_product_irreps))
        return original(data, retain_last_product_irreps=retain_last_product_irreps)

    monkeypatch.setattr(
        "symmetrix.mace_nonlinear_execution_contract"
        "._build_execution_mh1_v4_contract",
        counting,
    )
    first = make_execution_mh1_v4_contract(model)
    second = make_execution_mh1_v4_contract(model)
    third = make_execution_mh1_v4_contract(model)
    assert builds == [(model, False)]
    assert first is second is third


def test_contract_rebuilds_for_a_different_model_object(monkeypatch):
    first_model = _generalized_model()
    second_model = _generalized_model()
    builds = []
    original = _build_execution_mh1_v4_contract

    def counting(data, *, retain_last_product_irreps=False):
        builds.append(data)
        return original(data, retain_last_product_irreps=retain_last_product_irreps)

    monkeypatch.setattr(
        "symmetrix.mace_nonlinear_execution_contract"
        "._build_execution_mh1_v4_contract",
        counting,
    )
    first = make_execution_mh1_v4_contract(first_model)
    second = make_execution_mh1_v4_contract(second_model)
    assert builds == [first_model, second_model]
    assert first is not second
    # The memo holds only the latest model; the first is not resurrected.
    third = make_execution_mh1_v4_contract(second_model)
    assert builds == [first_model, second_model]
    assert third is second


def test_contract_retain_flag_keeps_distinct_entries():
    model = _generalized_model()
    plain = make_execution_mh1_v4_contract(model)
    retained = make_execution_mh1_v4_contract(model, retain_last_product_irreps=True)
    assert plain is not retained
    assert make_execution_mh1_v4_contract(model) is plain
    assert (
        make_execution_mh1_v4_contract(model, retain_last_product_irreps=True)
        is retained
    )


def test_contract_result_is_unchanged_by_memoization():
    model = _generalized_model()
    memoized = make_execution_mh1_v4_contract(model)
    direct = _build_execution_mh1_v4_contract(model)
    assert memoized == direct


def test_reduced_arrays_build_once_per_model_object(monkeypatch):
    model = _generalized_model()
    builds = []

    from symmetrix import symmetrix as native

    def counting(payload):
        builds.append(payload)
        return {"reduced": [1.0]}

    # Patch the native call the memo wraps.
    monkeypatch.setattr(native, "_mh1_reduce_model", counting)
    first = _reduced_model_arrays(model)
    second = _reduced_model_arrays(model)
    assert builds and first is second
    # A different mapping rebuilds.
    other = _generalized_model()
    third = _reduced_model_arrays(other)
    assert len(builds) == 2
    assert third is not first

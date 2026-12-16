"""Per-family single-route invariants: one prepared ``direct`` route.

Symmetrix serves one prepared ``direct`` route. Every family that declares a
routing case to ``conformance.registry`` is driven through its public frontend
here, and the suite asserts the invariants that survive the consolidation:

* a ``direct`` request resolves to ``direct`` and evaluates finite energy,
  forces, and (where the family advertises it) stress;
* a ``direct`` request in an artifact-free, RTC-disabled environment fails
  rather than falling back to another route; and
* the compact frontend refuses its retired ``use_kokkos`` keyword in both the
  positional and the keyword form.

The graph convention is the shared one: directed edges indexed by receiver,
``sources`` holding the neighbor node, and ``xyz = positions[sources] -
positions[receivers] + shifts @ cell``.

Each family's model, structure, frontend construction, and artifact-preparation
observer live in that family's own ``test_family_<family>_conformance_cases``
module, so this suite names no family.
"""

from __future__ import annotations

import numpy as np
import pytest
from symmetrix import Symmetrix

from conformance.registry import ROUTING_CASES, crystal

CASE_IDS = [case.key for case in ROUTING_CASES]


@pytest.fixture(scope="session")
def routing_models(tmp_path_factory, request):
    """The session model each declared routing case evaluates.

    Every family builds its own model through its own declaration, so this
    fixture names no family and no model.
    """
    root = tmp_path_factory.mktemp("routing-parity")
    return {case.key: case.build_model(request, root) for case in ROUTING_CASES}


@pytest.fixture(scope="session", autouse=True)
def routing_kokkos_runtime():
    """One Kokkos initialization per session, before any evaluator is built."""

    from symmetrix import symmetrix as native

    if not native._kokkos_is_initialized():
        native._init_kokkos()
    return native


def _calculator(case, model_path, *, routing, dtype):
    """Build the calculator for one case, routing, and precision."""

    atoms = crystal(case.structure)
    calculator = case.calculator(model_path, dtype=dtype, routing=routing)
    atoms.calc = calculator
    return atoms, calculator


@pytest.mark.parametrize("case", ROUTING_CASES, ids=CASE_IDS)
@pytest.mark.parametrize("dtype", ("float64", "float32"))
def test_each_family_evaluates_on_the_direct_route(case, dtype, routing_models):
    """Every family resolves to ``direct`` and evaluates finite properties."""

    model_path = routing_models[case.key]
    atoms, calculator = _calculator(case, model_path, routing="direct", dtype=dtype)
    assert calculator.streamed_edges == "direct"

    energy = float(atoms.get_potential_energy())
    forces = np.asarray(atoms.get_forces(), dtype=np.float64)
    assert np.isfinite(energy)
    assert np.all(np.isfinite(forces))
    if "stress" in calculator.implemented_properties:
        stress = np.asarray(atoms.get_stress(), dtype=np.float64)
        assert np.all(np.isfinite(stress))


@pytest.mark.parametrize("case", ROUTING_CASES, ids=CASE_IDS)
def test_direct_routing_requires_a_prepared_artifact(
    case, routing_models, tmp_path, monkeypatch
):
    """A ``direct`` request must not fall back to another route.

    The cache is empty and RTC is disabled, so no artifact can be prepared or
    loaded; the request fails instead.
    """

    model_path = routing_models[case.key]
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "empty-cache"))
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "none")
    prepared = []
    if case.preparer_guard is not None:
        case.preparer_guard(monkeypatch, prepared)

    with pytest.raises(RuntimeError):
        _calculator(case, model_path, routing="direct", dtype="float64")
    if case.preparer_guard is not None:
        assert prepared == list(case.direct_preparer_calls)


def test_symmetrix_rejects_use_kokkos_in_both_forms(routing_models):
    """The retired third positional slot and the keyword are both refused."""

    compact = [case for case in ROUTING_CASES if case.compact_frontend]
    assert compact, "no case declares the compact frontend"
    for case in compact:
        model_path = routing_models[case.key]
        for call in (
            lambda: Symmetrix(model_path, "float64", True),
            lambda: Symmetrix(model_path, "float64", False),
            lambda: Symmetrix(model_path, "float64", True, "direct"),
            lambda: Symmetrix(model_path, use_kokkos=True),
            lambda: Symmetrix(model_path, dtype="float64", use_kokkos=False),
        ):
            with pytest.raises(TypeError, match="use_kokkos has been retired"):
                call()

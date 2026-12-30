import numpy as np
import pytest

from symmetrix.mace_alchemical import (
    AlchemicalConfig,
    AlchemicalPair,
    ElementMixture,
    expand_alchemical_topology,
    normalize_alchemical,
    validate_alchemical_model,
)


def _e3nn_o3():
    """Import e3nn under PyTorch's weights-only safe-global policy."""

    import torch

    with torch.serialization.safe_globals([slice]):
        from e3nn import o3
    return o3


def test_expand_dual_topology_preserves_upstream_slot_edges():
    config = AlchemicalConfig(
        groups=(
            (AlchemicalPair(0, 8), AlchemicalPair(2, 6)),
            (AlchemicalPair(0, 6), AlchemicalPair(2, 8)),
        ),
        weights=np.array([0.3, 0.7]),
    )
    topology = expand_alchemical_topology(
        atomic_numbers=np.array([8, 1, 6]),
        receivers=np.array([0, 0, 1, 1, 2, 2, 0]),
        sources=np.array([1, 2, 0, 2, 0, 1, 2]),
        shifts=np.zeros((7, 3), dtype=np.int32),
        config=config,
    )

    np.testing.assert_array_equal(topology.node_to_original_atom, [0, 0, 1, 2, 2])
    np.testing.assert_array_equal(topology.node_slots, [0, 1, -1, 0, 1])
    np.testing.assert_array_equal(topology.node_atomic_numbers, [8, 6, 1, 6, 8])
    node_weights, edge_weights = topology.resolve_weights(config.weights)
    np.testing.assert_allclose(node_weights, [0.3, 0.7, 1.0, 0.3, 0.7])

    np.testing.assert_array_equal(topology.num_neigh, [3, 3, 4, 2, 2])
    np.testing.assert_array_equal(
        topology.edge_sources, [2, 3, 3, 2, 4, 4, 0, 1, 3, 4, 0, 2, 1, 2]
    )
    np.testing.assert_array_equal(
        topology.edge_to_original_edge, [0, 1, 6, 0, 1, 6, 2, 2, 3, 3, 4, 5, 4, 5]
    )
    np.testing.assert_allclose(
        edge_weights, [1, 1, 1, 1, 1, 1, 0.3, 0.7, 0.3, 0.7, 1, 1, 1, 1]
    )
    config.set_weights([0.8, 0.2])
    updated_node_weights, updated_edge_weights = topology.resolve_weights(
        config.weights
    )
    np.testing.assert_allclose(updated_node_weights, [0.8, 0.2, 1.0, 0.8, 0.2])
    np.testing.assert_allclose(
        updated_edge_weights,
        [1, 1, 1, 1, 1, 1, 0.8, 0.2, 0.8, 0.2, 1, 1, 1, 1],
    )


def test_alchemical_config_rejects_invalid_updates():
    config = AlchemicalConfig(
        groups=((AlchemicalPair(0, 8),),),
        weights=np.array([1.0]),
    )
    with pytest.raises(ValueError, match="finite and non-negative"):
        config.set_weights([np.nan])
    with pytest.raises(ValueError, match="length"):
        config.set_weights([])


def test_alchemical_config_version_changes_only_after_valid_change():
    config = AlchemicalConfig(
        groups=((AlchemicalPair(0, 8),),),
        weights=np.array([1.0]),
    )
    assert config.version == 0
    config.set_weights([1.0])
    assert config.version == 0
    config.set_weights([0.5])
    assert config.version == 1


def test_virtual_edges_match_global_slots_not_species_or_local_order():
    config = AlchemicalConfig(
        groups=[[(0, 8)], [(0, 6), (1, 8)], [(1, 6)]], weights=[0.2, 0.5, 0.3]
    )
    topology = expand_alchemical_topology(
        atomic_numbers=[8, 6],
        receivers=[0, 1],
        sources=[1, 0],
        shifts=np.array([[1, 0, 0], [-1, 0, 0]]),
        config=config,
    )
    np.testing.assert_array_equal(topology.edge_receivers, [1, 2])
    np.testing.assert_array_equal(topology.edge_sources, [2, 1])
    np.testing.assert_array_equal(topology.edge_shifts, [[1, 0, 0], [-1, 0, 0]])
    _, edge_weights = topology.resolve_weights(config.weights)
    np.testing.assert_array_equal(edge_weights, [1, 1])


def test_weight_updates_are_atomic_and_owned():
    values = np.array([0.3, 0.7])
    config = AlchemicalConfig(groups=[[(0, 8)], [(0, 6)]], weights=values)
    values[0] = 100.0
    np.testing.assert_array_equal(config.weights, [0.3, 0.7])
    with pytest.raises(ValueError):
        config.set_weights([0.4, -1.0])
    np.testing.assert_array_equal(config.weights, [0.3, 0.7])
    assert config.version == 0
    with pytest.raises(ValueError):
        config.weights[0] = 10.0


def test_element_mapping_normalizes_symbols_and_owns_fractions():
    request = {"Sr": {"Sr": 0.25, "Ba": 0.75}}

    mixture = normalize_alchemical(request)
    request["Sr"]["Sr"] = 1.0

    assert isinstance(mixture, ElementMixture)
    assert mixture.reference == "Sr"
    assert dict(mixture.fractions) == {"Sr": 0.25, "Ba": 0.75}
    assert mixture.version == 0
    mixture.set_fractions({"Ba": 0.6, "Sr": 0.4})
    assert dict(mixture.fractions) == {"Sr": 0.4, "Ba": 0.6}
    assert mixture.version == 1
    numbers = np.array([38, 8, 22, 38], dtype=np.int32)
    resolved = mixture.resolve(numbers, model_species=[8, 22, 38, 56])
    assert resolved.groups == (
        (AlchemicalPair(0, 38), AlchemicalPair(3, 38)),
        (AlchemicalPair(0, 56), AlchemicalPair(3, 56)),
    )
    np.testing.assert_array_equal(numbers, [38, 8, 22, 38])


@pytest.mark.parametrize(
    "specification,match",
    [
        ({}, "exactly one reference element"),
        ({"Sr": {"Sr": 1.0}, "Ti": {"Ti": 1.0}}, "exactly one reference element"),
        ({"Sr": {"Sr": 0.2, "Ba": 0.7}}, "sum to one"),
        ({"Sr": {"Sr": 1.1, "Ba": -0.1}}, "non-negative"),
    ],
)
def test_element_mapping_rejects_ambiguous_or_invalid_mixtures(specification, match):
    with pytest.raises(ValueError, match=match):
        normalize_alchemical(specification)


@pytest.mark.parametrize(
    "specification",
    [
        ({"X": {"Sr": 0.5, "Ba": 0.5}}),
        ({"Sr": {"X": 0.5, "Ba": 0.5}}),
    ],
)
def test_element_mapping_rejects_non_element_sentinel(specification):
    with pytest.raises(ValueError, match="chemical symbol or atomic number"):
        normalize_alchemical(specification)


def test_element_mixture_rejects_non_scalar_fractions_atomically():
    with pytest.raises(ValueError, match="scalar values"):
        ElementMixture("Sr", {"Sr": [[0.2, 0.3]], "Ba": [[0.3, 0.2]]})

    mixture = ElementMixture("Sr", {"Sr": 0.5, "Ba": 0.5})
    original_fractions = dict(mixture.fractions)
    original_version = mixture.version
    with pytest.raises(ValueError, match="scalar values"):
        mixture.set_fractions({"Sr": [[0.2, 0.3]], "Ba": [[0.3, 0.2]]})
    assert dict(mixture.fractions) == original_fractions
    assert mixture.version == original_version


def test_element_mixture_normalizes_numeric_keys_and_validates_resolution():
    mixture = normalize_alchemical({38: {38: 0.5, 56: 0.5}})
    assert isinstance(mixture, ElementMixture)
    assert mixture.reference == "Sr"
    assert dict(mixture.fractions) == {"Sr": 0.5, "Ba": 0.5}

    mixture.set_fractions({"Sr": 0.5, 56: 0.5})
    assert mixture.version == 0
    with pytest.raises(ValueError, match="contains no reference element"):
        mixture.resolve([8, 22], model_species=[8, 22, 38, 56])
    with pytest.raises(
        ValueError, match="does not support alchemical atomic number 56"
    ):
        mixture.resolve([38, 8, 22], model_species=[8, 22, 38])


def test_element_mixture_rejects_duplicate_symbol_and_number_aliases():
    with pytest.raises(ValueError, match="specified more than once"):
        ElementMixture("Sr", {"Sr": 0.25, 38: 0.25, "Ba": 0.5})


@pytest.fixture(scope="module")
def alchemical_model_path(tmp_path_factory):
    import json
    from pathlib import Path
    from compact_r1_model import foundation_r1_test_model
    from symmetrix.mace_execution_contract import make_standard_m0_contract

    contracts = Path(__file__).parent / "data" / "execution_contracts"
    r1 = json.loads((contracts / "jit_r1_mace_omat0_small_contract.json").read_text())
    model = foundation_r1_test_model(r1, atomic_numbers=(6, 8))
    model["execution_contracts"]["M0"] = make_standard_m0_contract(
        channels=model["num_channels"],
        type_count=2,
        input_l_max=model["l_max"],
        output_l_max=model["L_max"],
        correlation=1,
        monomials=model["M0_monomials"],
    )
    model["execution_contracts"]["R0"] = json.loads(
        (contracts / "standard_r0_contract.json").read_text()
    )
    model["atomic_energies"] = [-0.6, 1.2]
    model["readout_1_weights"] = [0.02] * model["num_channels"]
    path = tmp_path_factory.mktemp("alchemical-model") / "model.json"
    path.write_text(json.dumps(model))
    return path


@pytest.fixture(scope="module")
def upstream_alchemical_model_path(tmp_path_factory):
    """Rebuild the deterministic foundation used for the frozen upstream oracle."""

    import json

    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    pytest.importorskip("mace")
    o3 = _e3nn_o3()
    from mace import modules
    from mace.modules import ScaleShiftMACE
    from symmetrix.extract_mace_data import _extract_single_head_data

    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        torch.manual_seed(123)
        model = ScaleShiftMACE(
            r_max=5.0,
            num_bessel=3,
            num_polynomial_cutoff=5,
            max_ell=3,
            interaction_cls=modules.interaction_classes[
                "RealAgnosticResidualInteractionBlock"
            ],
            interaction_cls_first=modules.interaction_classes[
                "RealAgnosticInteractionBlock"
            ],
            num_interactions=2,
            num_elements=3,
            hidden_irreps=o3.Irreps("2x0e + 2x1o"),
            MLP_irreps=o3.Irreps("2x0e"),
            gate=F.silu,
            atomic_energies=np.array([-13.6, -1000.0, -2040.0]),
            avg_num_neighbors=8.0,
            atomic_numbers=[1, 6, 8],
            correlation=3,
            radial_type="bessel",
            atomic_inter_shift=0.0,
            atomic_inter_scale=1.0,
            # The frozen oracle was generated with the full e3nn
            # Clebsch-Gordan product basis on this model. mace defaults to
            # ``use_reduced_cg=True``, which silently switches to the
            # CUEquivariance reduced basis whenever that optional package is
            # importable: the contraction path count changes (8 instead of 23
            # three-body paths), every later parameter draw shifts, and the
            # rebuilt foundation is no longer the frozen one. Pin the
            # published basis so the reconstruction does not depend on an
            # optional acceleration package.
            use_reduced_cg=False,
        )
        model.eval()
        data = _extract_single_head_data(model, num_spline_points=64)
    finally:
        torch.set_default_dtype(previous_dtype)

    path = tmp_path_factory.mktemp("upstream-alchemical-model") / "model.json"
    path.write_text(json.dumps(data))
    return path


def _omat0_oracle_model_json(data, expected_sha256):
    import hashlib
    import json
    from symmetrix.mace_execution_contract import make_generated_m1_contract

    contracts = data["execution_contracts"]
    expected_m1 = make_generated_m1_contract(
        channels=data["num_channels"],
        type_count=len(data["atomic_numbers"]),
        input_l_max=data["l_max"],
        correlation=contracts["M0"]["correlation"],
        monomials=data["M1_monomials"],
    )
    assert json.dumps(
        contracts.get("M1"), sort_keys=True, separators=(",", ":")
    ) == json.dumps(
        expected_m1, sort_keys=True, separators=(",", ":")
    ), "OMAT-0 M1 contract is not canonical"
    # The frozen identity predates derived M1 metadata. Runtime tool versions
    # describe the exporter environment, not the model, so they are excluded
    # while the numerical payload and exporter contract remain hash-checked.
    identity = {
        **data,
        "execution_contracts": {
            name: contract for name, contract in contracts.items() if name != "M1"
        },
    }
    provenance = identity.get("h1_affine_provenance")
    if isinstance(provenance, dict):
        identity["h1_affine_provenance"] = {
            name: value
            for name, value in provenance.items()
            if name not in {"numpy_version", "torch_version"}
        }
    canonical_identity = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    assert (
        hashlib.sha256(canonical_identity.encode()).hexdigest() == expected_sha256
    ), "OMAT-0 frozen model identity mismatch"
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


@pytest.fixture
def omat0_oracle_identity_case():
    import hashlib
    import json
    from symmetrix.mace_execution_contract import make_generated_m1_contract

    data = {
        "num_channels": 4,
        "atomic_numbers": [8, 22, 38, 56],
        "l_max": 3,
        "M1_monomials": [[0], [0, 0], [0, 0, 0]],
        "M0_weights": [0.25],
        "M1_weights": [0.5],
        "atomic_energies": [-2040.0, -1580.0, -800.0, -750.0],
        "execution_contracts": {"M0": {"correlation": 3}},
    }
    expected_sha256 = hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    data["execution_contracts"]["M1"] = make_generated_m1_contract(
        channels=4,
        type_count=4,
        input_l_max=3,
        correlation=3,
        monomials=data["M1_monomials"],
    )
    return data, expected_sha256


def test_omat0_oracle_identity_retains_the_validated_runtime_m1(
    omat0_oracle_identity_case,
):
    import copy
    import json

    data, expected_sha256 = omat0_oracle_identity_case
    original = copy.deepcopy(data)
    runtime = json.loads(_omat0_oracle_model_json(data, expected_sha256))
    assert runtime == original
    assert data == original


@pytest.mark.parametrize("field", ["M0_weights", "M1_weights", "atomic_energies"])
def test_omat0_oracle_identity_rejects_changed_weights(
    omat0_oracle_identity_case, field
):
    data, expected_sha256 = omat0_oracle_identity_case
    data[field][0] += 0.125
    with pytest.raises(AssertionError, match="frozen model identity mismatch"):
        _omat0_oracle_model_json(data, expected_sha256)


def test_omat0_oracle_identity_rejects_added_payload(omat0_oracle_identity_case):
    data, expected_sha256 = omat0_oracle_identity_case
    data["unexpected_payload"] = {"value": 1.0}
    with pytest.raises(AssertionError, match="frozen model identity mismatch"):
        _omat0_oracle_model_json(data, expected_sha256)


def test_omat0_oracle_identity_ignores_exporter_runtime_versions(
    omat0_oracle_identity_case,
):
    import hashlib
    import json

    data, _ = omat0_oracle_identity_case
    data["h1_affine_provenance"] = {
        "exporter": "symmetrix.extract_mace_data",
        "numpy_version": "2.5.4",
        "torch_version": "2.15.0+cu132",
    }
    identity = {
        **data,
        "execution_contracts": {
            "M0": data["execution_contracts"]["M0"],
        },
        "h1_affine_provenance": {
            "exporter": "symmetrix.extract_mace_data",
        },
    }
    expected_sha256 = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

    first = _omat0_oracle_model_json(data, expected_sha256)
    data["h1_affine_provenance"]["numpy_version"] = "3.0.0"
    data["h1_affine_provenance"]["torch_version"] = "3.0.0+cpu"
    assert _omat0_oracle_model_json(data, expected_sha256) != first


@pytest.mark.parametrize(
    "mutation",
    ["fingerprint", "other-model", "extra-field", "missing", "noncanonical-type"],
)
def test_omat0_oracle_identity_rejects_noncanonical_m1(
    omat0_oracle_identity_case, mutation
):
    from symmetrix.mace_execution_contract import make_generated_m1_contract

    data, expected_sha256 = omat0_oracle_identity_case
    contract = data["execution_contracts"]["M1"]
    if mutation == "fingerprint":
        contract["semantic_fingerprint"] = "sha256:" + "0" * 64
    elif mutation == "other-model":
        data["execution_contracts"]["M1"] = make_generated_m1_contract(
            channels=8,
            type_count=4,
            input_l_max=3,
            correlation=3,
            monomials=data["M1_monomials"],
        )
    elif mutation == "extra-field":
        contract["unexpected_payload"] = 1.0
    elif mutation == "missing":
        del data["execution_contracts"]["M1"]
    else:
        contract["channels"] = 4.0
    with pytest.raises(AssertionError, match="M1 contract"):
        _omat0_oracle_model_json(data, expected_sha256)


@pytest.fixture(scope="module")
def omat0_alchemical_model_path(tmp_path_factory):
    """Load the frozen OMAT-style model used by the frozen oracle."""

    import gzip
    import json
    from pathlib import Path

    data_root = Path(__file__).parent / "data"
    oracle_path = data_root / "alchemical_omat0_oracle.json.fixture"
    oracle = json.loads(oracle_path.read_text())
    model_path = data_root / "alchemical_omat0_model.json.gz.fixture"
    with gzip.open(model_path, "rt", encoding="utf-8") as handle:
        data = json.load(handle)

    canonical = _omat0_oracle_model_json(data, oracle["model_sha256"])
    path = tmp_path_factory.mktemp("alchemical-omat0-model") / "model.json"
    path.write_text(canonical)
    return path


@pytest.mark.parametrize(
    "dtype,atol",
    [
        (
            "float64",
            {"energy": 6e-8, "energies": 3e-8, "forces": 5e-6, "stress": 3e-8},
        ),
        (
            "float32",
            {"energy": 5e-3, "energies": 3e-3, "forces": 5e-4, "stress": 5e-6},
        ),
    ],
)
def test_omat0_features_match_frozen_dual_topology_oracle(
    omat0_alchemical_model_path, dtype, atol, monkeypatch, tmp_path
):
    """Match the extended ce2b077 upstream reference for density, Agnesi, and ZBL."""

    import json
    from pathlib import Path
    from ase import Atoms
    from symmetrix import Symmetrix

    oracle = json.loads(
        (
            Path(__file__).parent / "data" / "alchemical_omat0_oracle.json.fixture"
        ).read_text()
    )
    atoms = Atoms(
        numbers=oracle["structure"]["numbers"],
        positions=oracle["structure"]["positions_A"],
        cell=oracle["structure"]["cell_A"],
        pbc=oracle["structure"]["pbc"],
    )
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit"))
    calculator = Symmetrix(
        omat0_alchemical_model_path,
        dtype=dtype,
        alchemical=AlchemicalConfig(
            groups=[[(0, 38)], [(0, 56)]], weights=oracle["weights"]
        ),
        kernel_launch_policy="static",
    )
    atoms.calc = calculator

    assert atoms.get_potential_energy() == pytest.approx(
        oracle["energy_eV"][0], abs=atol["energy"]
    )
    np.testing.assert_allclose(
        atoms.get_potential_energies(),
        oracle["energies_eV"],
        rtol=0,
        atol=atol["energies"],
    )
    np.testing.assert_allclose(
        atoms.get_forces(), oracle["forces_eV_per_A"], rtol=0, atol=atol["forces"]
    )
    np.testing.assert_allclose(
        atoms.get_stress(voigt=False),
        oracle["stress_eV_per_A3"][0],
        rtol=0,
        atol=atol["stress"],
    )
    assert oracle["has_nonzero_periodic_shift"]
    assert np.any(calculator._neighbor_cache.shifts != 0)
    assert calculator.evaluator.factorized_jit_ready
    assert calculator.evaluator.factorized_fallback_evaluation_count == 0


def test_alchemical_model_admits_omat0_features(omat0_alchemical_model_path):
    import json

    model = json.loads(omat0_alchemical_model_path.read_text())
    assert model["has_zbl"]
    assert model["A0_scaled"]
    assert model["A1_scaled"]
    assert model["compact_radial"]["distance_transform"]["type"] == "agnesi"
    validate_alchemical_model(model)


@pytest.mark.parametrize("unsupported", ["field", "soft_transform"])
def test_alchemical_model_retains_unsupported_feature_guards(
    omat0_alchemical_model_path, unsupported
):
    import json

    model = json.loads(omat0_alchemical_model_path.read_text())
    if unsupported == "field":
        model["has_field_coupling"] = True
    else:
        model["compact_radial"]["distance_transform"]["type"] = "soft"
    with pytest.raises(ValueError, match="does not support"):
        validate_alchemical_model(model)


def _omat0_variant(model_path, target, *, a0, a1, zbl):
    import json

    model = json.loads(model_path.read_text())
    model["A0_scaled"] = a0
    model["A1_scaled"] = a1
    model["has_zbl"] = zbl
    if not a0:
        model["compact_radial"]["networks"].pop("A0", None)
    if not a1:
        model["compact_radial"]["networks"].pop("A1", None)
    target.write_text(json.dumps(model))
    return target


def _omat0_atoms():
    import json
    from pathlib import Path
    from ase import Atoms

    oracle = json.loads(
        (
            Path(__file__).parent / "data" / "alchemical_omat0_oracle.json.fixture"
        ).read_text()
    )
    return Atoms(
        numbers=oracle["structure"]["numbers"],
        positions=oracle["structure"]["positions_A"],
        cell=oracle["structure"]["cell_A"],
        pbc=oracle["structure"]["pbc"],
    )


def _assert_observables_match(left, right, *, atol):
    assert left.get_potential_energy() == pytest.approx(
        right.get_potential_energy(), abs=atol
    )
    np.testing.assert_allclose(
        left.get_potential_energies(),
        right.get_potential_energies(),
        rtol=0,
        atol=atol,
    )
    np.testing.assert_allclose(left.get_forces(), right.get_forces(), rtol=0, atol=atol)
    np.testing.assert_allclose(left.get_stress(), right.get_stress(), rtol=0, atol=atol)


def test_a0_density_counts_weighted_physical_sources(
    omat0_alchemical_model_path, monkeypatch, tmp_path
):
    from symmetrix import Symmetrix

    model_path = _omat0_variant(
        omat0_alchemical_model_path,
        tmp_path / "a0-only.json",
        a0=True,
        a1=False,
        zbl=False,
    )
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit"))
    config = AlchemicalConfig(groups=[[(0, 38)], [(0, 56)]], weights=[1.0, 0.0])
    mixed = _omat0_atoms()
    mixed.calc = Symmetrix(
        model_path,
        dtype="float64",
        alchemical=config,
        kernel_launch_policy="static",
    )
    for weights, atomic_number in [([1.0, 0.0], 38), ([0.0, 1.0], 56)]:
        config.set_weights(weights)
        pure = _omat0_atoms()
        pure.numbers[0] = atomic_number
        pure.calc = Symmetrix(
            model_path, dtype="float64", kernel_launch_policy="static"
        )
        _assert_observables_match(mixed, pure, atol=2e-8)


def _assert_mixed_coordinate_and_strain_derivatives(atoms, *, force_atol, stress_atol):
    forces = atoms.get_forces().copy()
    stress = atoms.get_stress().copy()
    step = 2e-5
    for atom, axis in [(0, 0), (1, 1), (2, 2)]:
        original = atoms.positions[atom, axis]
        atoms.positions[atom, axis] = original + step
        plus = atoms.get_potential_energy()
        atoms.positions[atom, axis] = original - step
        minus = atoms.get_potential_energy()
        atoms.positions[atom, axis] = original
        assert forces[atom, axis] == pytest.approx(
            -(plus - minus) / (2 * step), abs=force_atol
        )
    cell = atoms.cell.copy()
    volume = atoms.get_volume()
    for axis in range(3):
        plus_cell, minus_cell = cell.copy(), cell.copy()
        plus_cell[:, axis] *= 1 + step
        minus_cell[:, axis] *= 1 - step
        atoms.set_cell(plus_cell, scale_atoms=True)
        plus = atoms.get_potential_energy()
        atoms.set_cell(minus_cell, scale_atoms=True)
        minus = atoms.get_potential_energy()
        atoms.set_cell(cell, scale_atoms=True)
        assert stress[axis] == pytest.approx(
            (plus - minus) / (2 * step * volume), abs=stress_atol
        )


def test_a0_density_mixed_force_and_stress_match_finite_difference(
    omat0_alchemical_model_path, monkeypatch, tmp_path
):
    from symmetrix import Symmetrix

    model_path = _omat0_variant(
        omat0_alchemical_model_path,
        tmp_path / "a0-only.json",
        a0=True,
        a1=False,
        zbl=False,
    )
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit"))
    atoms = _omat0_atoms()
    atoms.calc = Symmetrix(
        model_path,
        dtype="float64",
        alchemical=AlchemicalConfig(
            groups=[[(0, 38)], [(0, 56)]], weights=[0.35, 0.65]
        ),
        kernel_launch_policy="static",
    )
    _assert_mixed_coordinate_and_strain_derivatives(
        atoms, force_atol=2e-7, stress_atol=2e-9
    )


def test_a1_density_counts_weighted_physical_sources(
    omat0_alchemical_model_path, monkeypatch, tmp_path
):
    from symmetrix import Symmetrix

    model_path = _omat0_variant(
        omat0_alchemical_model_path,
        tmp_path / "a1-only.json",
        a0=False,
        a1=True,
        zbl=False,
    )
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit"))
    config = AlchemicalConfig(groups=[[(0, 38)], [(0, 56)]], weights=[1.0, 0.0])
    mixed = _omat0_atoms()
    mixed.calc = Symmetrix(
        model_path,
        dtype="float64",
        alchemical=config,
        kernel_launch_policy="static",
    )
    for weights, atomic_number in [([1.0, 0.0], 38), ([0.0, 1.0], 56)]:
        config.set_weights(weights)
        pure = _omat0_atoms()
        pure.numbers[0] = atomic_number
        pure.calc = Symmetrix(
            model_path, dtype="float64", kernel_launch_policy="static"
        )
        _assert_observables_match(mixed, pure, atol=2e-8)


def test_a1_density_mixed_force_and_stress_match_finite_difference(
    omat0_alchemical_model_path, monkeypatch, tmp_path
):
    from symmetrix import Symmetrix

    model_path = _omat0_variant(
        omat0_alchemical_model_path,
        tmp_path / "a1-only.json",
        a0=False,
        a1=True,
        zbl=False,
    )
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit"))
    atoms = _omat0_atoms()
    atoms.calc = Symmetrix(
        model_path,
        dtype="float64",
        alchemical=AlchemicalConfig(
            groups=[[(0, 38)], [(0, 56)]], weights=[0.35, 0.65]
        ),
        kernel_launch_policy="static",
    )
    _assert_mixed_coordinate_and_strain_derivatives(
        atoms, force_atol=2e-7, stress_atol=2e-9
    )


def test_zbl_counts_weighted_concrete_edges(
    omat0_alchemical_model_path, monkeypatch, tmp_path
):
    from symmetrix import Symmetrix

    model_path = _omat0_variant(
        omat0_alchemical_model_path,
        tmp_path / "zbl-only.json",
        a0=False,
        a1=False,
        zbl=True,
    )
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit"))
    config = AlchemicalConfig(groups=[[(0, 38)], [(0, 56)]], weights=[1.0, 0.0])
    mixed = _omat0_atoms()
    mixed.calc = Symmetrix(
        model_path,
        dtype="float64",
        alchemical=config,
        kernel_launch_policy="static",
    )
    prepared_before = mixed.calc.evaluator.factorized_prepared_evaluation_count
    for weights, atomic_number in [([1.0, 0.0], 38), ([0.0, 1.0], 56)]:
        config.set_weights(weights)
        pure = _omat0_atoms()
        pure.numbers[0] = atomic_number
        pure.calc = Symmetrix(
            model_path, dtype="float64", kernel_launch_policy="static"
        )
        _assert_observables_match(mixed, pure, atol=2e-8)
    assert (
        mixed.calc.evaluator.factorized_prepared_evaluation_count - prepared_before == 4
    )
    assert mixed.calc.evaluator.factorized_fallback_evaluation_count == 0


def test_zbl_mixed_force_and_stress_match_finite_difference(
    omat0_alchemical_model_path, monkeypatch, tmp_path
):
    from symmetrix import Symmetrix

    model_path = _omat0_variant(
        omat0_alchemical_model_path,
        tmp_path / "zbl-only.json",
        a0=False,
        a1=False,
        zbl=True,
    )
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit"))
    atoms = _omat0_atoms()
    atoms.calc = Symmetrix(
        model_path,
        dtype="float64",
        alchemical=AlchemicalConfig(
            groups=[[(0, 38)], [(0, 56)]], weights=[0.35, 0.65]
        ),
        kernel_launch_policy="static",
    )
    _assert_mixed_coordinate_and_strain_derivatives(
        atoms, force_atol=2e-7, stress_atol=2e-9
    )
    assert atoms.calc.evaluator.factorized_fallback_evaluation_count == 0


def _atoms():
    from ase import Atoms

    return Atoms(
        numbers=[8, 6, 8],
        positions=[[0, 0, 0], [1.3, 0.2, 0.1], [0.3, 1.6, 0.4]],
        cell=[9, 9, 9],
        pbc=False,
    )


def _config(weights):
    return AlchemicalConfig(
        groups=[[(0, 8), (2, 8)], [(0, 6), (2, 6)]], weights=weights
    )


def test_plain_element_mapping_selects_every_reference_atom_without_mutation(
    alchemical_model_path, monkeypatch, tmp_path
):
    from symmetrix import ElementMixture, Symmetrix

    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit"))
    requested = {"O": {"O": 0.35, "C": 0.65}}
    mixed = _atoms()
    original_numbers = mixed.numbers.copy()
    calculator = Symmetrix(
        alchemical_model_path,
        dtype="float64",
        alchemical=requested,
        kernel_launch_policy="static",
    )
    mixed.calc = calculator
    reference = _atoms()
    reference.calc = Symmetrix(
        alchemical_model_path,
        dtype="float64",
        alchemical=_config([0.35, 0.65]),
        kernel_launch_policy="static",
    )

    _assert_observables_match(mixed, reference, atol=2e-10)
    np.testing.assert_array_equal(mixed.numbers, original_numbers)
    assert isinstance(calculator.alchemical, ElementMixture)
    assert tuple(
        len(nodes) for nodes in calculator._alchemical_topology.atom_node_indices
    ) == (
        2,
        1,
        2,
    )

    graph_count = calculator.evaluator.factorized_prepared_graph_count
    previous = mixed.get_potential_energy()
    calculator.alchemical.set_fractions({"O": 0.8, "C": 0.2})
    assert abs(mixed.get_potential_energy() - previous) > 0.01
    assert calculator.evaluator.factorized_prepared_graph_count == graph_count
    np.testing.assert_array_equal(mixed.numbers, original_numbers)


@pytest.mark.parametrize(
    "dtype,atol",
    [
        (
            "float64",
            {"energy": 3e-9, "energies": 2e-9, "forces": 2e-7, "stress": 4e-11},
        ),
        ("float32", {"energy": 3e-4, "energies": 3e-4, "forces": 3e-6, "stress": 3e-9}),
    ],
)
def test_interior_mixture_matches_frozen_upstream_periodic_oracle(
    upstream_alchemical_model_path, dtype, atol, monkeypatch, tmp_path
):
    """Match bonan-group/mace alchemical-mace at ce2b07786d5e."""

    from ase import Atoms
    from symmetrix import Symmetrix

    atoms = Atoms(
        numbers=[8, 1, 1],
        positions=[[0.1, 0.1, 0.1], [11.7, 0.2, 0.1], [0.2, 11.6, 0.3]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )
    expected_energy = -1391.2006296357592
    expected_energies = [-1364.0004885388748, -13.600205288441305, -13.599935808443341]
    expected_forces = [
        [-0.0011598192645768872, -0.0014684206694073366, 0.0007403686254953927],
        [0.002054285653345295, -0.001011639385555999, 0.00020971283040828456],
        [-0.0008944663887684079, 0.002480060054963335, -0.0009500814559036774],
    ]
    expected_stress = [
        5.272921876243977e-07,
        7.761539155308266e-07,
        1.0996313147033305e-07,
        -2.8704398784297817e-07,
        1.0352620240375099e-07,
        -3.77697777615008e-07,
    ]

    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit"))
    calculator = Symmetrix(
        upstream_alchemical_model_path,
        dtype=dtype,
        alchemical=AlchemicalConfig(groups=[[(0, 8)], [(0, 6)]], weights=[0.35, 0.65]),
        kernel_launch_policy="static",
    )
    atoms.calc = calculator

    assert atoms.get_potential_energy() == pytest.approx(
        expected_energy, abs=atol["energy"]
    )
    np.testing.assert_allclose(
        atoms.get_potential_energies(), expected_energies, rtol=0, atol=atol["energies"]
    )
    np.testing.assert_allclose(
        atoms.get_forces(), expected_forces, rtol=0, atol=atol["forces"]
    )
    np.testing.assert_allclose(
        atoms.get_stress(), expected_stress, rtol=0, atol=atol["stress"]
    )
    assert np.any(calculator._neighbor_cache.shifts != 0)
    assert calculator.evaluator.factorized_fallback_evaluation_count == 0


@pytest.mark.parametrize("dtype,atol", [("float64", 2e-10), ("float32", 3e-5)])
@pytest.mark.parametrize("profile", ["speed", "capacity"])
def test_endpoints_and_weight_updates_preserve_direct_graph(
    alchemical_model_path, dtype, atol, profile, monkeypatch, tmp_path
):
    from symmetrix import Symmetrix

    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit"))
    config = _config([1, 0])
    mixed = _atoms()
    calculator = Symmetrix(
        alchemical_model_path,
        dtype=dtype,
        execution_profile=profile,
        alchemical=config,
        kernel_launch_policy="static",
    )
    mixed.calc = calculator
    for weights, number in [([1, 0], 8), ([0, 1], 6)]:
        config.set_weights(weights)
        pure = _atoms()
        pure.numbers[[0, 2]] = number
        pure.calc = Symmetrix(
            alchemical_model_path,
            dtype=dtype,
            execution_profile=profile,
            kernel_launch_policy="static",
        )
        assert mixed.get_potential_energy() == pytest.approx(
            pure.get_potential_energy(), abs=atol
        )
        np.testing.assert_allclose(
            mixed.get_forces(), pure.get_forces(), rtol=0, atol=atol
        )
        np.testing.assert_allclose(
            mixed.get_stress(), pure.get_stress(), rtol=0, atol=atol
        )
        np.testing.assert_allclose(
            mixed.get_potential_energies(),
            pure.get_potential_energies(),
            rtol=0,
            atol=atol,
        )
    previous = mixed.get_potential_energy()
    graph_count = calculator.evaluator.factorized_prepared_graph_count
    config.set_weights([0.35, 0.65])
    assert abs(mixed.get_potential_energy() - previous) > 0.01
    assert calculator.evaluator.factorized_prepared_graph_count == graph_count
    assert calculator.evaluator.factorized_fallback_evaluation_count == 0
    assert calculator.evaluator.factorized_jit_ready
    assert calculator.evaluator.alchemical_weights_active


def test_mixed_coordinate_and_strain_derivatives(
    alchemical_model_path, monkeypatch, tmp_path
):
    from symmetrix import Symmetrix

    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit"))
    atoms = _atoms()
    atoms.calc = Symmetrix(
        alchemical_model_path,
        dtype="float64",
        alchemical=_config([0.35, 0.65]),
        kernel_launch_policy="static",
    )
    force = atoms.get_forces().copy()
    stress = atoms.get_stress().copy()
    h = 2e-5
    for atom, axis in [(0, 0), (1, 1), (2, 2)]:
        original = atoms.positions[atom, axis]
        atoms.positions[atom, axis] = original + h
        plus = atoms.get_potential_energy()
        atoms.positions[atom, axis] = original - h
        minus = atoms.get_potential_energy()
        atoms.positions[atom, axis] = original
        assert force[atom, axis] == pytest.approx(-(plus - minus) / (2 * h), abs=2e-8)
    cell = atoms.cell.copy()
    for axis in range(3):
        plus_cell, minus_cell = cell.copy(), cell.copy()
        plus_cell[:, axis] *= 1 + h
        minus_cell[:, axis] *= 1 - h
        atoms.set_cell(plus_cell, scale_atoms=True)
        plus = atoms.get_potential_energy()
        atoms.set_cell(minus_cell, scale_atoms=True)
        minus = atoms.get_potential_energy()
        atoms.set_cell(cell, scale_atoms=True)
        assert stress[axis] == pytest.approx(
            (plus - minus) / (2 * h * atoms.get_volume()), abs=2e-10
        )


@pytest.mark.parametrize(
    "options,match",
    [
        # The retired spellings are refused by the mode vocabulary before the
        # alchemical admission runs.
        (
            {"streamed_edges": "reference"},
            "streamed_edges='reference' is not supported",
        ),
        (
            {"streamed_edges": "non-compiled"},
            "streamed_edges='non-compiled' is not supported",
        ),
        ({"use_tiled_execution": True}, "Alchemical execution"),
        ({"metal": True}, "Alchemical execution"),
        ({"dispersion": True}, "dispersion"),
        ({"first_interaction_residual": True}, "first_interaction_residual"),
        ({"_debug_execution_plan": "mh0-dual-layer-tiled-v1"}, "tiled"),
    ],
)
def test_alchemical_execution_rejects_unsupported_paths(
    alchemical_model_path, options, match
):
    from symmetrix import Symmetrix

    with pytest.raises(ValueError, match=match):
        Symmetrix(alchemical_model_path, alchemical=_config([0.3, 0.7]), **options)


@pytest.mark.parametrize("mode", ["whole-module", "staged"])
@pytest.mark.parametrize("correction", ["D2Correction", "D3Correction"])
def test_alchemical_execution_rejects_native_corrections(
    alchemical_model_path, mode, correction
):
    import symmetrix
    from symmetrix import Symmetrix

    with pytest.raises(ValueError, match="additive corrections"):
        Symmetrix(
            alchemical_model_path,
            alchemical=_config([0.3, 0.7]),
            execution_pipeline=mode,
            corrections=[getattr(symmetrix, correction)()],
        )


@pytest.mark.parametrize("field,value", [("has_field_coupling", True)])
def test_alchemical_execution_rejects_nonlinear_features(
    alchemical_model_path, tmp_path, field, value
):
    import json
    from symmetrix import Symmetrix

    model = json.loads(alchemical_model_path.read_text())
    model[field] = value
    path = tmp_path / "unsupported.json"
    path.write_text(json.dumps(model))
    with pytest.raises(ValueError, match="Alchemical execution does not support"):
        Symmetrix(path, alchemical=_config([0.3, 0.7]))


def test_isolated_mixed_atoms_have_weighted_atomic_energies(
    alchemical_model_path, tmp_path, monkeypatch
):
    from symmetrix import Symmetrix

    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit"))
    atoms = _atoms()
    atoms.positions[:] = [[0, 0, 0], [20, 0, 0], [0, 20, 0]]
    atoms.calc = Symmetrix(
        alchemical_model_path,
        dtype="float64",
        alchemical=_config([0.35, 0.65]),
        kernel_launch_policy="static",
    )
    np.testing.assert_allclose(
        atoms.get_potential_energies(), [0.03, -0.6, 0.03], atol=2e-14
    )
    np.testing.assert_array_equal(atoms.get_forces(), np.zeros((3, 3)))
    np.testing.assert_array_equal(atoms.get_stress(), np.zeros(6))


def test_invalid_native_coefficients_preserve_weighted_evaluation(
    alchemical_model_path, tmp_path, monkeypatch
):
    from symmetrix import Symmetrix

    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "jit"))
    atoms = _atoms()
    calculator = Symmetrix(
        alchemical_model_path,
        dtype="float64",
        alchemical=_config([0.35, 0.65]),
        kernel_launch_policy="static",
    )
    atoms.calc = calculator
    atoms.get_potential_energy()
    evaluator = calculator.evaluator
    token = evaluator.factorized_graph_generation
    expected = np.array(evaluator.node_energies, copy=True)
    inputs = calculator._mace_inputs(atoms)
    node_count, _, _, sources, _, xyz, distances, _ = inputs
    nodes = np.ones(node_count)
    edges = np.ones(len(sources))
    invalid_nodes = nodes.copy()
    invalid_nodes[0] = np.nan
    invalid_edges = edges.copy()
    invalid_edges[0] = np.inf
    for graph, node_weights, edge_weights, message in [
        (token + 1, nodes, edges, "stale"),
        (token, nodes[:-1], edges, "extents"),
        (token, invalid_nodes, edges, "finite"),
        (token, nodes, invalid_edges, "finite"),
    ]:
        with pytest.raises(ValueError, match=message):
            evaluator._set_alchemical_weights(graph, node_weights, edge_weights)
        evaluator._compute_prepared_factorized(token, xyz.reshape(-1), distances)
        np.testing.assert_allclose(
            evaluator.node_energies, expected, rtol=0, atol=2e-14
        )


# --- Staged route (execution_pipeline="staged") --------------------------------


def _staged_water():
    from foundation_stage_test_utils import _water_atoms

    return _water_atoms()


def _staged_config(weights=(0.35, 0.65)):
    """Atom 0 is an O/H mixture with one slot per species."""

    return AlchemicalConfig(groups=[[(0, 8)], [(0, 1)]], weights=weights)


@pytest.fixture(scope="module")
def staged_capture_path(tmp_path_factory):
    """The pipeline capture model every staged-admissible variant is cut from."""

    import json

    from foundation_stage_test_utils import _pipeline_capture_model

    path = tmp_path_factory.mktemp("staged-alchemical-source") / "capture.json"
    path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    return path


@pytest.fixture(scope="module")
def alchemical_staged_model_path(staged_capture_path, tmp_path_factory):
    """The staged-admissible two-interaction model the native weight suite uses."""

    from test_staged_alchemical_native import _strong_model

    return _strong_model(
        staged_capture_path,
        tmp_path_factory.mktemp("staged-alchemical-model") / "strong.json",
    )


def _whole_module_alchemical_graph(model_path, atoms, config):
    """The expanded graph and topology whole-module's ``_alchemical_inputs`` builds."""

    from symmetrix import Symmetrix
    from symmetrix.pipeline_artifacts import AlchemicalGraph

    donor = Symmetrix(
        str(model_path),
        dtype="float32",
        streamed_edges="direct",
        alchemical=config,
        _defer_direct_jit=True,
    )
    try:
        return AlchemicalGraph(
            inputs=donor._alchemical_inputs(atoms),
            topology=donor._alchemical_topology,
            slot_weights=tuple(config.weights),
            version=config.version,
        )
    finally:
        donor.evaluator = None


def test_staged_prepare_graph_expands_alchemical_nodes(alchemical_staged_model_path):
    from symmetrix import pipeline_artifacts as artifacts
    from test_mh0_staged_route import _admitted_handle, _backend_key

    atoms = _staged_water()
    config = _staged_config()
    expanded = _whole_module_alchemical_graph(
        alchemical_staged_model_path, atoms, config
    )
    topology = expanded.topology
    # Atom 0 keeps one node per slot: one node more than the physical atoms.
    assert len(topology.node_atomic_numbers) == len(atoms) + 1
    with _admitted_handle(alchemical_staged_model_path, backend_key=_backend_key()) as (
        handle,
        info,
        model_data,
    ):
        graph = artifacts.prepare_graph(
            handle, model_data, info, atoms, alchemical=expanded
        )
        assert graph.payload["node_types"].shape[0] == len(topology.node_atomic_numbers)
        assert graph.payload["sources"].shape[0] == len(topology.edge_sources)
        np.testing.assert_array_equal(graph.payload["node_types"], expanded.inputs[1])
        np.testing.assert_array_equal(graph.payload["radius"], expanded.inputs[6])
        assert graph.candidate_edges == len(topology.edge_sources)
        assert graph.generation == handle.evaluator.factorized_graph_generation
        assert graph.generation != 0
        assert graph.alchemical_version == config.version


def test_staged_route_uploads_weights_once_per_generation(
    alchemical_staged_model_path, monkeypatch
):
    from test_mh0_staged_route import _admitted_session, _backend_key

    atoms = _staged_water()
    config = _staged_config()
    with _admitted_session(
        alchemical_staged_model_path, atoms, backend_key=_backend_key()
    ) as (
        route,
        _info,
        _model_data,
    ):
        evaluator = route._handle.evaluator
        uploads = []
        native_setter = type(evaluator).__dict__["_set_alchemical_weights"]

        def recording(self, graph_generation, node_weights, edge_weights):
            uploads.append(
                (int(graph_generation), node_weights.tolist(), edge_weights.tolist())
            )
            return native_setter(self, graph_generation, node_weights, edge_weights)

        monkeypatch.setattr(type(evaluator), "_set_alchemical_weights", recording)
        expanded = _whole_module_alchemical_graph(
            alchemical_staged_model_path, atoms, config
        )
        prepared_before = evaluator.factorized_prepared_graph_count
        first = route.evaluate(atoms, alchemical=expanded)
        second = route.evaluate(atoms, alchemical=expanded)
        config.set_weights((0.4, 0.6))
        updated = _whole_module_alchemical_graph(
            alchemical_staged_model_path, atoms, config
        )
        third = route.evaluate(atoms, alchemical=updated)
        generation = evaluator.factorized_graph_generation
        prepared = evaluator.factorized_prepared_graph_count
    # One upload per (prepared-graph generation, weight version): the repeated
    # evaluation uploads nothing and the weight update uploads once, on the
    # same prepared graph.
    assert [entry[0] for entry in uploads] == [generation, generation]
    # Node order is the O slot, the H slot, then the two physical H atoms.
    assert [entry[1] for entry in uploads] == [
        [0.35, 0.65, 1.0, 1.0],
        [0.4, 0.6, 1.0, 1.0],
    ]
    assert len(uploads[0][2]) == len(expanded.topology.edge_sources)
    assert prepared - prepared_before == 1
    np.testing.assert_array_equal(second["node_energies"], first["node_energies"])
    assert not np.array_equal(third["node_energies"], first["node_energies"])


# --- Calculator parity of both routes on the staged-admissible model ----------


def _mode_calculator(model_path, mode, **kwargs):
    """One calculator of the requested route on a staged-admissible model."""

    from symmetrix import Symmetrix

    return Symmetrix(
        str(model_path), dtype="float32", execution_pipeline=mode, **kwargs
    )


def _release(*calculators):
    for calculator in calculators:
        if calculator is not None:
            calculator.evaluator = None


@pytest.mark.parametrize("mode", ["whole-module", "staged"])
def test_staged_alchemical_endpoints_equal_pure_calculators(
    alchemical_staged_model_path, mode
):
    """At an endpoint the mixture keeps exactly the pure species' observables."""

    config = _staged_config([1.0, 0.0])
    mixed = _staged_water()
    mixed.calc = _mode_calculator(alchemical_staged_model_path, mode, alchemical=config)
    pure = _staged_water()
    pure.calc = None
    try:
        for weights, atomic_number in [([1.0, 0.0], 8), ([0.0, 1.0], 1)]:
            config.set_weights(weights)
            _release(pure.calc)
            pure = _staged_water()
            pure.numbers[0] = atomic_number
            pure.calc = _mode_calculator(alchemical_staged_model_path, mode)
            _assert_observables_match(mixed, pure, atol=1e-4)
    finally:
        _release(mixed.calc, pure.calc)


@pytest.mark.parametrize("mode", ["whole-module", "staged"])
def test_staged_alchemical_weight_update_preserves_the_graph(
    alchemical_staged_model_path, mode
):
    """A weight update reuses the prepared graph and equals a fresh calculator."""

    config = _staged_config([1.0, 0.0])
    mixed = _staged_water()
    mixed.calc = _mode_calculator(alchemical_staged_model_path, mode, alchemical=config)
    fresh = _staged_water()
    fresh.calc = _mode_calculator(
        alchemical_staged_model_path,
        mode,
        alchemical=_staged_config([0.35, 0.65]),
    )
    try:
        previous = mixed.get_potential_energy()
        evaluator = mixed.calc.evaluator
        graph_count = evaluator.factorized_prepared_graph_count
        config.set_weights([0.35, 0.65])
        updated = mixed.get_potential_energy()
        assert updated == pytest.approx(fresh.get_potential_energy(), abs=1e-4)
        assert abs(updated - previous) > 1e-3
        assert evaluator.factorized_prepared_graph_count == graph_count
        assert evaluator.factorized_fallback_evaluation_count == 0
        assert evaluator.alchemical_weights_active
    finally:
        _release(mixed.calc, fresh.calc)


@pytest.mark.usefixtures("unpacked_r1")
def test_staged_alchemical_weights_follow_active_edges_under_a_skin(
    alchemical_staged_model_path,
):
    """A neighbor skin adds inactive candidates behind the active edges.

    The weights follow the expanded candidate order the native route gathers
    compact active edges from, so the skinned graph gives the zero-skin result.
    """

    from foundation_stage_test_utils import _wide_dimer_atoms

    calculators = []
    results = {}
    expanded_edges = {}
    try:
        for mode, skin in (("whole-module", 0.0), ("staged", 0.0), ("staged", 0.4)):
            dimer = _wide_dimer_atoms()
            dimer.calc = _mode_calculator(
                alchemical_staged_model_path,
                mode,
                alchemical=_staged_config(),
                neighbor_skin=skin,
            )
            calculators.append(dimer.calc)
            results[mode, skin] = (
                dimer.get_potential_energy(),
                dimer.get_forces().copy(),
                dimer.get_stress().copy(),
            )
            expanded_edges[mode, skin] = len(
                dimer.calc._alchemical_topology.edge_sources
            )
        assert expanded_edges["staged", 0.4] > expanded_edges["staged", 0.0]
        reference = results["whole-module", 0.0]
        for key in (("staged", 0.0), ("staged", 0.4)):
            energy, forces, stress = results[key]
            assert energy == pytest.approx(reference[0], abs=1e-6)
            np.testing.assert_allclose(forces, reference[1], rtol=0, atol=1e-6)
            np.testing.assert_allclose(stress, reference[2], rtol=0, atol=1e-8)
    finally:
        _release(*calculators)


@pytest.mark.parametrize("mode", ["whole-module", "staged"])
def test_staged_alchemical_mixed_coordinate_and_strain_derivatives(
    alchemical_staged_model_path, mode
):
    """Forces and stress stay the exact derivatives under the weights."""

    from test_staged_alchemical_native import (
        _assert_mixed_coordinate_and_strain_derivatives as assert_fp32_derivatives,
    )

    atoms = _staged_water()
    atoms.calc = _mode_calculator(
        alchemical_staged_model_path, mode, alchemical=_staged_config()
    )
    try:
        assert np.abs(atoms.get_forces()).max() > 0.1
        assert_fp32_derivatives(atoms, force_atol=4e-5, stress_atol=3e-8)
    finally:
        _release(atoms.calc)


@pytest.mark.parametrize("mode", ["whole-module", "staged"])
def test_staged_alchemical_isolated_mixed_atoms_have_weighted_atomic_energies(
    alchemical_staged_model_path, tmp_path, mode
):
    """Far apart, the mixture atom weighs its two atomic energies."""

    import json

    model = json.loads(alchemical_staged_model_path.read_text())
    # atomic_numbers are (1, 8): H then O.
    model["atomic_energies"] = [0.03, -0.6]
    model_path = tmp_path / "staged-atomic.json"
    model_path.write_text(json.dumps(model, separators=(",", ":")))
    atoms = _staged_water()
    atoms.set_cell([40.0, 40.0, 40.0])
    atoms.positions[:] = [[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 20.0, 0.0]]
    atoms.calc = _mode_calculator(model_path, mode, alchemical=_staged_config())
    try:
        np.testing.assert_allclose(
            atoms.get_potential_energies(),
            [0.35 * -0.6 + 0.65 * 0.03, 0.03, 0.03],
            atol=1e-6,
        )
        np.testing.assert_allclose(atoms.get_forces(), np.zeros((3, 3)), atol=1e-12)
        np.testing.assert_allclose(atoms.get_stress(), np.zeros(6), atol=1e-12)
    finally:
        _release(atoms.calc)


@pytest.mark.parametrize("mode", ["whole-module", "staged"])
def test_staged_alchemical_zbl_counts_weighted_concrete_edges(
    staged_capture_path, tmp_path, mode
):
    """ZBL scales the energy by the edge weight: the endpoints equal pure species."""

    from test_staged_alchemical_native import _zbl_only_model

    model_path = _zbl_only_model(staged_capture_path, tmp_path / "staged-zbl-only.json")
    apart = _staged_water()
    apart.positions[:] = [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]]
    apart.calc = _mode_calculator(model_path, mode)
    config = _staged_config([1.0, 0.0])
    mixed = _staged_water()
    mixed.calc = _mode_calculator(model_path, mode, alchemical=config)
    pure = _staged_water()
    pure.calc = None
    try:
        # Beyond the 2.0 A ZBL range and inside the 4.5 A MACE cutoff: the
        # readoutless model has no energy without ZBL edges.
        assert apart.get_potential_energy() == pytest.approx(0.0, abs=1e-6)
        for weights, atomic_number in [([1.0, 0.0], 8), ([0.0, 1.0], 1)]:
            config.set_weights(weights)
            _release(pure.calc)
            pure = _staged_water()
            pure.numbers[0] = atomic_number
            pure.calc = _mode_calculator(model_path, mode)
            _assert_observables_match(mixed, pure, atol=1e-4)
    finally:
        _release(apart.calc, mixed.calc, pure.calc)


def test_staged_alchemical_with_device_neighbor_backend_matches_host(
    alchemical_staged_model_path, monkeypatch
):
    """A kokkos neighbor-backend request cannot change the alchemical result.

    On the alchemical path the request is inert: the expanded alchemical
    topology forces host geometry, so both arms build the identical host
    graph.  The structural arm below asserts that inertness on every
    backend; the result arm is bitwise on the host backend and, on a device
    backend, bounded by the staged route's reproducibility gap.
    """

    from test_mh0_staged_route import _backend_key
    from test_staged_device_reproducibility import (
        STAGED_DEVICE_FORCE_REPRODUCIBILITY_BOUND,
        STAGED_DEVICE_STRESS_REPRODUCIBILITY_BOUND,
    )

    monkeypatch.delenv("SYMMETRIX_NEIGHBOR_BACKEND", raising=False)
    calculators = {
        mode: _mode_calculator(
            alchemical_staged_model_path, mode, alchemical=_staged_config()
        )
        for mode in ("whole-module", "staged")
    }

    def edge_state(calculator):
        """The edge arrays the alchemical route consumes, with labels."""

        cache = calculator._neighbor_cache
        topology = calculator._alchemical_topology
        state = [
            ("host receivers", np.asarray(cache.receivers)),
            ("host sources", np.asarray(cache.sources)),
            ("host shifts", np.asarray(cache.shifts)),
            ("expanded receivers", np.asarray(topology.edge_receivers)),
            ("expanded sources", np.asarray(topology.edge_sources)),
            ("expanded edge map", np.asarray(topology.edge_to_original_edge)),
        ]
        session = getattr(calculator, "_mh0_staged_session", None)
        if session is not None:
            state.append(("route graph backend", session.graph_backend))
            state.append(("route graph edges", session.graph_edges))
        return state

    def assert_same_edges(expected, observed):
        assert [label for label, _ in observed] == [label for label, _ in expected]
        for (label, default), (_, requested_value) in zip(expected, observed):
            if isinstance(default, np.ndarray):
                np.testing.assert_array_equal(requested_value, default, err_msg=label)
            else:
                assert requested_value == default, label

    try:

        def observe():
            # calculate() always recomputes; the ASE cache would serve the
            # first pass again.
            observed = {}
            for mode, calculator in calculators.items():
                calculator.calculate(
                    _staged_water(), properties=["energy", "forces", "stress"]
                )
                observed[mode] = (
                    calculator.results["energy"],
                    np.array(calculator.results["forces"], copy=True),
                    np.array(calculator.results["stress"], copy=True),
                )
            return observed

        host = observe()
        host_edges = {mode: edge_state(c) for mode, c in calculators.items()}
        monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
        requested = observe()
        requested_edges = {mode: edge_state(c) for mode, c in calculators.items()}

        # The request is inert on the alchemical path: every backend keeps
        # the host graph, and the edge arrays the route consumes are the
        # default arm's, unchanged.
        for mode, calculator in calculators.items():
            assert calculator.neighbor_graph_backend == "host"
            assert_same_edges(host_edges[mode], requested_edges[mode])

        if _backend_key() == "host":
            for mode, (energy, forces, stress) in requested.items():
                assert energy == pytest.approx(host[mode][0], abs=1e-9)
                np.testing.assert_allclose(forces, host[mode][1], rtol=0, atol=1e-9)
                np.testing.assert_allclose(stress, host[mode][2], rtol=0, atol=1e-9)
        else:
            for mode, (energy, forces, stress) in requested.items():
                assert energy == host[mode][0]
                # The staged device reproducibility gap — the unordered fp32
                # atomics of jit_stage_render_r0.cpp:471-475 and
                # jit_stage_render_r1.cpp:2007-2016, plus the fp64 finalize
                # scatter of mace_kokkos_foundation_pipeline.cpp:994-996 —
                # makes two samples of one drifting evaluation agree only
                # within the recorded bound; the documenting test is
                # test_staged_device_reproducibility.py.
                np.testing.assert_allclose(
                    forces,
                    host[mode][1],
                    rtol=0,
                    atol=STAGED_DEVICE_FORCE_REPRODUCIBILITY_BOUND,
                )
                np.testing.assert_allclose(
                    stress,
                    host[mode][2],
                    rtol=0,
                    atol=STAGED_DEVICE_STRESS_REPRODUCIBILITY_BOUND,
                )
    finally:
        _release(*calculators.values())


# --- Full MH-0 staged alchemical parity matrix (FP32 & FP64, CPU & CUDA) -----


def _staged_precision_supported(dtype: str) -> bool:
    from symmetrix import symmetrix as native

    if dtype == "float32":
        return True
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    return native._kokkos_default_execution_space() not in ("Hip", "HIP")


def _staged_target_for_backend() -> str:
    from symmetrix.pipeline_artifacts import _loaded_pipeline_target

    return _loaded_pipeline_target()


@pytest.fixture(scope="module")
def alchemical_staged_full_model_path(staged_capture_path, tmp_path_factory):
    """Two-layer staged-admissible model with A0, A1, and ZBL all active."""

    from test_staged_alchemical_native import _scaled_model

    return _scaled_model(
        staged_capture_path,
        tmp_path_factory.mktemp("staged-alchemical-full") / "full.json",
        a0=True,
        a1=True,
        zbl=True,
        radial_scale=15.0,
        hidden_scale=30.0,
        linear_readout=0.05,
    )


@pytest.fixture(scope="module")
def alchemical_off_small_model_path(tmp_path_factory):
    """Two-layer L_max=0 (OFF-small shape, C=96, l_max=3, L_max=0) model."""

    import json

    from foundation_shape_matrix import make_shape_model

    model = make_shape_model(96, 3, 0, num_interactions=2)
    for name in ("R0", "R1"):
        model["compact_radial"]["networks"][name]["weights"] = [
            [15.0 * value for value in row]
            for row in model["compact_radial"]["networks"][name]["weights"]
        ]
    model["readout_1_weights"] = [0.05 * (1 + i % 5) for i in range(96)]
    model["readout_2_weights_1"] = [
        30.0 * value for value in model["readout_2_weights_1"]
    ]
    path = tmp_path_factory.mktemp("staged-alchemical-off-small") / "off_small.json"
    path.write_text(json.dumps(model, separators=(",", ":")))
    return path


def _assert_fd_derivatives(atoms, *, step, force_atol, stress_atol):
    forces = atoms.get_forces().copy()
    stress = atoms.get_stress().copy()
    volume = atoms.get_volume()
    for atom, axis in [(0, 0), (1, 1), (2, 2)]:
        original = atoms.positions[atom, axis]
        atoms.positions[atom, axis] = original + step
        plus = atoms.get_potential_energy()
        atoms.positions[atom, axis] = original - step
        minus = atoms.get_potential_energy()
        atoms.positions[atom, axis] = original
        assert forces[atom, axis] == pytest.approx(
            -(plus - minus) / (2.0 * step), abs=force_atol
        )
    cell = atoms.cell.copy()
    for axis in range(3):
        plus_cell, minus_cell = cell.copy(), cell.copy()
        plus_cell[:, axis] *= 1.0 + step
        minus_cell[:, axis] *= 1.0 - step
        atoms.set_cell(plus_cell, scale_atoms=True)
        plus = atoms.get_potential_energy()
        atoms.set_cell(minus_cell, scale_atoms=True)
        minus = atoms.get_potential_energy()
        atoms.set_cell(cell, scale_atoms=True)
        assert stress[axis] == pytest.approx(
            (plus - minus) / (2.0 * step * volume), abs=stress_atol
        )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_staged_alchemical_full_model_parity_endpoints_and_fd(
    alchemical_staged_full_model_path, dtype
):
    """A0 + A1 + ZBL staged alchemical matches whole-module & FD in FP32/FP64."""

    from symmetrix import Symmetrix

    if not _staged_precision_supported(dtype):
        pytest.skip("FP64 staged is not served on HIP")

    atol = 1e-4 if dtype == "float32" else 1e-8
    fd_step = 1e-3 if dtype == "float32" else 2e-5
    # Central-difference O(h^2) truncation of the 1/r ZBL pair at r=0.96 A is
    # ~1.3e-4 eV/A at h=1e-3 A.
    fd_f_atol = 5e-4 if dtype == "float32" else 5e-7
    fd_s_atol = 5e-6 if dtype == "float32" else 5e-9

    wm_mix = Symmetrix(
        str(alchemical_staged_full_model_path),
        dtype=dtype,
        execution_pipeline="whole-module",
        alchemical={"O": {"O": 1.0, "H": 0.0}},
    )
    st_mix = Symmetrix(
        str(alchemical_staged_full_model_path),
        dtype=dtype,
        execution_pipeline="staged",
        alchemical={"O": {"O": 1.0, "H": 0.0}},
    )
    pure_calcs = []
    try:
        a_wm = _staged_water()
        a_wm.calc = wm_mix
        a_st = _staged_water()
        a_st.calc = st_mix

        # Pure endpoints via set_fractions without rebuilding the graph.
        _assert_observables_match(a_st, a_wm, atol=atol)
        g_wm = wm_mix.evaluator.factorized_prepared_graph_count
        g_st = st_mix.evaluator.factorized_prepared_graph_count

        for fractions, atomic_number in (
            ({"O": 1.0, "H": 0.0}, 8),
            ({"O": 0.0, "H": 1.0}, 1),
        ):
            wm_mix.alchemical.set_fractions(fractions)
            st_mix.alchemical.set_fractions(fractions)
            pure = _staged_water()
            pure.numbers[0] = atomic_number
            pure.calc = Symmetrix(
                str(alchemical_staged_full_model_path),
                dtype=dtype,
                execution_pipeline="whole-module",
            )
            pure_calcs.append(pure.calc)
            _assert_observables_match(a_wm, pure, atol=atol)
            _assert_observables_match(a_st, pure, atol=atol)

        # Interior fractions: staged vs whole-module + finite-difference F/S.
        wm_mix.alchemical.set_fractions({"O": 0.35, "H": 0.65})
        st_mix.alchemical.set_fractions({"O": 0.35, "H": 0.65})
        _assert_observables_match(a_st, a_wm, atol=atol)
        assert wm_mix.evaluator.factorized_prepared_graph_count == g_wm
        assert st_mix.evaluator.factorized_prepared_graph_count == g_st
        assert st_mix.evaluator.alchemical_weights_active
        assert st_mix.evaluator.factorized_fallback_evaluation_count == 0
        _assert_fd_derivatives(
            a_st, step=fd_step, force_atol=fd_f_atol, stress_atol=fd_s_atol
        )
    finally:
        _release(wm_mix, st_mix, *pure_calcs)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_staged_alchemical_coupled_slots_match_whole_module(
    alchemical_staged_full_model_path, dtype
):
    """Coupled multi-atom and site-specific AlchemicalConfig slots match whole-module."""

    from ase import Atoms
    from symmetrix import Symmetrix

    if not _staged_precision_supported(dtype):
        pytest.skip("FP64 staged is not served on HIP")

    atoms = Atoms(
        numbers=[8, 1, 1, 8, 1],
        positions=[
            [0.1, 0.2, 0.1],
            [1.05, 0.25, 0.15],
            [0.18, 1.15, 0.22],
            [2.4, 1.9, 0.6],
            [3.25, 2.1, 0.8],
        ],
        cell=[8.0, 8.0, 8.0],
        pbc=True,
    )
    groups = [
        [AlchemicalPair(0, 8), AlchemicalPair(3, 8)],
        [AlchemicalPair(0, 1), AlchemicalPair(3, 1)],
        [AlchemicalPair(1, 1)],
        [AlchemicalPair(1, 8)],
    ]
    weights = [0.3, 0.7, 0.8, 0.2]
    wm = Symmetrix(
        str(alchemical_staged_full_model_path),
        dtype=dtype,
        execution_pipeline="whole-module",
        alchemical=AlchemicalConfig(groups=groups, weights=weights),
    )
    st = Symmetrix(
        str(alchemical_staged_full_model_path),
        dtype=dtype,
        execution_pipeline="staged",
        alchemical=AlchemicalConfig(groups=groups, weights=weights),
    )
    try:
        a_wm = atoms.copy()
        a_wm.calc = wm
        a_st = atoms.copy()
        a_st.calc = st
        atol = 1e-4 if dtype == "float32" else 1e-8
        _assert_observables_match(a_st, a_wm, atol=atol)
    finally:
        _release(wm, st)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_staged_alchemical_zbl_only_parity_and_fd_across_precisions(
    staged_capture_path, tmp_path, dtype
):
    """Weighted ZBL-only staged matches whole-module & FD in FP32 and FP64."""

    from symmetrix import Symmetrix
    from test_staged_alchemical_native import _zbl_only_model

    if not _staged_precision_supported(dtype):
        pytest.skip("FP64 staged is not served on HIP")

    model_path = _zbl_only_model(
        staged_capture_path, tmp_path / f"staged-zbl-only-{dtype}.json"
    )
    wm = Symmetrix(
        str(model_path),
        dtype=dtype,
        execution_pipeline="whole-module",
        alchemical=_staged_config([0.35, 0.65]),
    )
    st = Symmetrix(
        str(model_path),
        dtype=dtype,
        execution_pipeline="staged",
        alchemical=_staged_config([0.35, 0.65]),
    )
    try:
        a_wm = _staged_water()
        a_wm.calc = wm
        a_st = _staged_water()
        a_st.calc = st
        assert abs(a_wm.get_potential_energy()) > 1e-2
        atol = 1e-4 if dtype == "float32" else 1e-12
        _assert_observables_match(a_st, a_wm, atol=atol)
        fd_step = 1e-3 if dtype == "float32" else 2e-5
        _assert_fd_derivatives(
            a_st,
            step=fd_step,
            force_atol=5e-4 if dtype == "float32" else 5e-8,
            stress_atol=5e-6 if dtype == "float32" else 5e-9,
        )
    finally:
        _release(wm, st)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_staged_alchemical_off_small_scalar_hidden_parity_and_fd(
    alchemical_off_small_model_path, dtype
):
    """Scalar hidden L_max=0 (OFF-small shape) alchemical matches whole-module & FD."""

    from symmetrix import Symmetrix

    if not _staged_precision_supported(dtype):
        pytest.skip("FP64 staged is not served on HIP")

    wm = Symmetrix(
        str(alchemical_off_small_model_path),
        dtype=dtype,
        execution_pipeline="whole-module",
        alchemical=_staged_config([0.35, 0.65]),
    )
    st = Symmetrix(
        str(alchemical_off_small_model_path),
        dtype=dtype,
        execution_pipeline="staged",
        alchemical=_staged_config([0.35, 0.65]),
    )
    try:
        a_wm = _staged_water()
        a_wm.calc = wm
        a_st = _staged_water()
        a_st.calc = st
        atol = 1e-5 if dtype == "float32" else 1e-10
        _assert_observables_match(a_st, a_wm, atol=atol)
        fd_step = 1e-3 if dtype == "float32" else 2e-5
        _assert_fd_derivatives(
            a_st,
            step=fd_step,
            force_atol=5e-5 if dtype == "float32" else 5e-8,
            stress_atol=1e-7 if dtype == "float32" else 5e-10,
        )
    finally:
        _release(wm, st)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_staged_alchemical_deterministic_is_bitwise_across_precisions(
    alchemical_staged_full_model_path, dtype
):
    """execution_staged={'deterministic': True} is 10x bitwise in FP32 and FP64."""

    from ase import Atoms
    from symmetrix import Symmetrix

    if not _staged_precision_supported(dtype):
        pytest.skip("FP64 staged is not served on HIP")

    # Dense periodic multi-atom cell so multiple OpenMP threads scatter into
    # shared source atoms and exercise ordered force/stress reduction.
    atoms = Atoms(
        numbers=[8, 1, 1, 8, 1],
        positions=[
            [0.1, 0.2, 0.1],
            [1.05, 0.25, 0.15],
            [0.18, 1.15, 0.22],
            [2.0, 1.4, 0.5],
            [2.8, 1.6, 0.7],
        ],
        cell=[4.5, 4.5, 4.5],
        pbc=True,
    )
    wm = Symmetrix(
        str(alchemical_staged_full_model_path),
        dtype=dtype,
        execution_pipeline="whole-module",
        alchemical={"O": {"O": 0.35, "H": 0.65}},
    )
    st = Symmetrix(
        str(alchemical_staged_full_model_path),
        dtype=dtype,
        execution_pipeline="staged",
        execution_staged={"deterministic": True},
        alchemical={"O": {"O": 0.35, "H": 0.65}},
    )
    try:
        assert st.staged_stage_variants["r0_reverse"] == "deterministic"
        assert st.staged_stage_variants["r1_reverse"] == "deterministic"
        a_wm = atoms.copy()
        a_wm.calc = wm
        ref_e = a_wm.get_potential_energy()
        ref_f = a_wm.get_forces().copy()
        ref_s = a_wm.get_stress().copy()

        samples = []
        for _ in range(10):
            st.calculate(atoms, properties=["energy", "forces", "stress"])
            samples.append(
                (
                    float(st.results["energy"]),
                    np.array(st.results["forces"], copy=True),
                    np.array(st.results["stress"], copy=True),
                )
            )
        first = samples[0]
        for idx, (energy, forces, stress) in enumerate(samples[1:], start=2):
            assert energy == first[0], f"energy drift at round {idx}"
            np.testing.assert_array_equal(
                forces, first[1], err_msg=f"force round {idx}"
            )
            np.testing.assert_array_equal(
                stress, first[2], err_msg=f"stress round {idx}"
            )

        atol = 1e-4 if dtype == "float32" else 1e-8
        assert first[0] == pytest.approx(ref_e, abs=atol)
        np.testing.assert_allclose(first[1], ref_f, rtol=0, atol=atol)
        np.testing.assert_allclose(first[2], ref_s, rtol=0, atol=atol)
    finally:
        _release(wm, st)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_staged_alchemical_dynamic_md_trajectory_matches_whole_module(
    alchemical_staged_full_model_path, dtype
):
    """Moving atoms, cell strain, re-neighboring, fraction updates, and resize."""

    from symmetrix import Symmetrix

    if not _staged_precision_supported(dtype):
        pytest.skip("FP64 staged is not served on HIP")

    atol = 1e-4 if dtype == "float32" else 1e-8
    mix_wm = ElementMixture("O", {"O": 0.4, "H": 0.6})
    mix_st = ElementMixture("O", {"O": 0.4, "H": 0.6})
    wm = Symmetrix(
        str(alchemical_staged_full_model_path),
        dtype=dtype,
        execution_pipeline="whole-module",
        alchemical=mix_wm,
        neighbor_skin=0.5,
    )
    st = Symmetrix(
        str(alchemical_staged_full_model_path),
        dtype=dtype,
        execution_pipeline="staged",
        alchemical=mix_st,
        neighbor_skin=0.5,
    )
    try:
        a_wm = _staged_water()
        a_wm.calc = wm
        a_st = _staged_water()
        a_st.calc = st

        # Step 0: initial
        _assert_observables_match(a_st, a_wm, atol=atol)
        # Step 1: small displacement inside skin
        delta = np.array([[0.04, -0.02, 0.01], [-0.02, 0.03, 0.0], [0.01, -0.01, 0.02]])
        a_wm.positions += delta
        a_st.positions += delta
        _assert_observables_match(a_st, a_wm, atol=atol)
        # Step 2: mid-trajectory fraction update
        mix_wm.set_fractions({"O": 0.75, "H": 0.25})
        mix_st.set_fractions({"O": 0.75, "H": 0.25})
        _assert_observables_match(a_st, a_wm, atol=atol)
        # Step 3: cell deformation
        cell = a_wm.cell.array.copy()
        cell[0, 0] *= 0.95
        cell[1, 2] += 0.15
        a_wm.set_cell(cell, scale_atoms=True)
        a_st.set_cell(cell, scale_atoms=True)
        _assert_observables_match(a_st, a_wm, atol=atol)
        # Step 4: large displacement along z forcing re-neighboring without
        # colliding O into H1 along x.
        a_wm.positions[0, 2] += 0.9
        a_st.positions[0, 2] += 0.9
        _assert_observables_match(a_st, a_wm, atol=atol)
        # Step 5: post-reneighbor fraction update
        mix_wm.set_fractions({"O": 0.2, "H": 0.8})
        mix_st.set_fractions({"O": 0.2, "H": 0.8})
        _assert_observables_match(a_st, a_wm, atol=atol)
        # Step 6: supercell resize (new atom count)
        big_wm = _staged_water().repeat((2, 1, 1))
        big_wm.calc = wm
        big_st = _staged_water().repeat((2, 1, 1))
        big_st.calc = st
        _assert_observables_match(big_st, big_wm, atol=atol)
    finally:
        _release(wm, st)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_pipeline_api_alchemical_parity_and_unweighted_transition(
    alchemical_staged_full_model_path, dtype
):
    """Pipeline.prepare/evaluate supports alchemical and clears 1-slot weights on None."""

    from ase.stress import full_3x3_to_voigt_6_stress
    from symmetrix import Symmetrix
    from symmetrix.pipeline import Pipeline
    from symmetrix.pipeline_artifacts import AlchemicalGraph

    if not _staged_precision_supported(dtype):
        pytest.skip("FP64 staged is not served on HIP")

    atol = 1e-4 if dtype == "float32" else 1e-8
    atoms = _staged_water()
    # 1-slot config preserves the exact physical node/edge topology, exercising
    # the same-topology alchemical -> unweighted transition in PipelineSession.
    cfg = AlchemicalConfig(groups=[[(0, 8)]], weights=[0.5])
    wm_alch = Symmetrix(
        str(alchemical_staged_full_model_path),
        dtype=dtype,
        execution_pipeline="whole-module",
        alchemical=cfg,
        neighbor_skin=0.0,
    )
    wm_pure = Symmetrix(
        str(alchemical_staged_full_model_path),
        dtype=dtype,
        execution_pipeline="whole-module",
        neighbor_skin=0.0,
    )
    pipe = Pipeline(
        alchemical_staged_full_model_path,
        target=_staged_target_for_backend(),
        precision=dtype,
        neighbor_skin=0.0,
    )
    try:
        inputs = wm_alch._alchemical_inputs(atoms)
        topology = wm_alch._alchemical_topology
        graph = AlchemicalGraph(
            inputs=inputs,
            topology=topology,
            slot_weights=tuple(cfg.weights),
            version=cfg.version,
        )
        a_alch = atoms.copy()
        a_alch.calc = wm_alch
        ref_alch_e = a_alch.get_potential_energy()
        ref_alch_f = a_alch.get_forces().copy()
        ref_alch_s = a_alch.get_stress().copy()

        a_pure = atoms.copy()
        a_pure.calc = wm_pure
        ref_pure_e = a_pure.get_potential_energy()
        ref_pure_f = a_pure.get_forces().copy()
        ref_pure_s = a_pure.get_stress().copy()
        assert abs(ref_alch_e - ref_pure_e) > 1e-3

        with pipe.prepare(atoms, alchemical=graph) as session:
            out_alch = session.evaluate(atoms, alchemical=graph)
            assert session._handle.evaluator.alchemical_weights_active
            assert float(np.sum(out_alch["node_energies"])) == pytest.approx(
                ref_alch_e, abs=atol
            )
            np.testing.assert_allclose(
                np.asarray(out_alch["atom_forces"]).reshape(-1, 3),
                ref_alch_f,
                rtol=0,
                atol=atol,
            )
            np.testing.assert_allclose(
                full_3x3_to_voigt_6_stress(
                    np.asarray(out_alch["stress"]).reshape(3, 3)
                ),
                ref_alch_s,
                rtol=0,
                atol=atol,
            )

            # Transition back to unweighted on the exact same node/edge topology.
            out_pure = session.evaluate(atoms, alchemical=None)
            assert not session._handle.evaluator.alchemical_weights_active
            assert float(np.sum(out_pure["node_energies"])) == pytest.approx(
                ref_pure_e, abs=atol
            )
            np.testing.assert_allclose(
                np.asarray(out_pure["atom_forces"]).reshape(-1, 3),
                ref_pure_f,
                rtol=0,
                atol=atol,
            )
            np.testing.assert_allclose(
                full_3x3_to_voigt_6_stress(
                    np.asarray(out_pure["stress"]).reshape(3, 3)
                ),
                ref_pure_s,
                rtol=0,
                atol=atol,
            )
    finally:
        pipe.close()
        _release(wm_alch, wm_pure)


def test_alchemical_fail_closed_unsupported_routes(
    alchemical_staged_model_path, tmp_path
):
    """Unsupported models and routes fail closed by name before compiling."""

    import json

    from ase import Atoms
    from symmetrix import Symmetrix
    from symmetrix.pipeline import Pipeline
    from symmetrix.pipeline_artifacts import AlchemicalGraph
    from test_single_layer_foundation_pipeline import _executable_single_layer_model

    single_layer_path = tmp_path / "single-layer.json"
    single_layer_path.write_text(
        json.dumps(_executable_single_layer_model(), separators=(",", ":"))
    )
    target = _staged_target_for_backend()
    dummy_graph = AlchemicalGraph(
        inputs=(), topology=None, slot_weights=(0.5, 0.5), version=0
    )

    # Single-layer MACE refuses on whole-module, staged, and Pipeline.prepare.
    for mode in ("whole-module", "staged"):
        with pytest.raises(ValueError, match="two-interaction"):
            Symmetrix(
                str(single_layer_path),
                dtype="float32",
                execution_pipeline=mode,
                alchemical={"O": {"O": 0.5, "H": 0.5}},
            )
    pipe_sl = Pipeline(single_layer_path, target=target, precision="float32")
    try:
        with pytest.raises(ValueError, match="single_layer"):
            pipe_sl.prepare(_staged_water(), alchemical=dummy_graph)
    finally:
        pipe_sl.close()

    # Pipeline.prepare refuses non-AlchemicalGraph values by TypeError.
    pipe_two = Pipeline(
        alchemical_staged_model_path, target=target, precision="float32"
    )
    try:
        with pytest.raises(TypeError, match="AlchemicalGraph"):
            pipe_two.prepare(_staged_water(), alchemical=_staged_config())
    finally:
        pipe_two.close()

    # A tiled single evaluation is supported, but joined tiles are not.
    tiled = Symmetrix(
        str(alchemical_staged_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_profile="capacity",
        use_tiled_execution=True,
        alchemical=_staged_config(),
    )
    try:
        with pytest.raises(ValueError, match="tiled"):
            tiled.evaluate_batch([_staged_water(), _staged_water()])
    finally:
        _release(tiled)

    calc = Symmetrix(
        str(alchemical_staged_model_path),
        dtype="float32",
        execution_pipeline="staged",
        alchemical=_staged_config(),
    )
    try:
        calc.evaluator._set_factorized_observer(True)
        with pytest.raises(ValueError, match="observers"):
            calc.evaluate_batch([_staged_water(), _staged_water()])
        with pytest.raises(ValueError, match="Alchemical"):
            atoms = _staged_water()
            atoms.calc = calc
            atoms.get_potential_energy()
    finally:
        _release(calc)

    # Pipeline.prepare on MH1 refuses alchemical before compiling.
    pytest.importorskip("torch")
    from test_mh1 import _make_generalized_mh1

    _, mh1_model = _make_generalized_mh1((8, 4, 8, 2, [7, 9]))
    mh1_path = tmp_path / "mh1.json"
    mh1_path.write_text(json.dumps(mh1_model, separators=(",", ":")))
    mh1_atoms = Atoms(
        numbers=[1, 14, 1],
        positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    pipe_mh1 = Pipeline(mh1_path, target=target, precision="float32")
    try:
        with pytest.raises(ValueError, match="mh1"):
            pipe_mh1.prepare(mh1_atoms, alchemical=dummy_graph)
    finally:
        pipe_mh1.close()

    # MACELES refuses alchemical on both whole-module and staged.
    from test_staged_les_d3 import _mace_les_model

    les_path = tmp_path / "les.json"
    les_path.write_text(json.dumps(_mace_les_model(), separators=(",", ":")))
    for mode in ("whole-module", "staged"):
        with pytest.raises(ValueError, match="MACELES"):
            Symmetrix(
                str(les_path),
                dtype="float32",
                execution_pipeline=mode,
                alchemical={"O": {"O": 0.5, "H": 0.5}},
            )


@pytest.mark.parametrize("mode", ["whole-module", "staged"])
@pytest.mark.parametrize(
    "family", ["MACE_Nonlinear", "MACE_Polar", "MACELES", "MACEField"]
)
def test_alchemical_family_refusal_precedes_native_loading(tmp_path, mode, family):
    import json
    from symmetrix import Symmetrix

    path = tmp_path / "family.json"
    path.write_text(
        json.dumps({"model_type": family, "has_field_coupling": family == "MACEField"})
    )
    # Staged field models still require a two-layer export with R1.
    match = "two-interaction" if family == "MACEField" and mode == "staged" else family
    with pytest.raises(ValueError, match=f"Alchemical.*{match}"):
        Symmetrix(path, execution_pipeline=mode, alchemical=_config([0.3, 0.7]))


@pytest.mark.parametrize(
    "model,match",
    [
        ({"model_type": "MACE_Nonlinear", "interactions": [{}, {}]}, "MACE_Nonlinear"),
        ({"num_interactions": 1, "single_layer_readout": True}, "single_layer"),
        ({"num_interactions": 2, "has_field_coupling": True}, "AlchemicalGraph"),
        ({"num_interactions": 2}, "AlchemicalGraph"),
    ],
)
def test_pipeline_refuses_unsupported_alchemical_request_before_compile(
    tmp_path, model, match
):
    from symmetrix.pipeline import Pipeline

    pipeline = Pipeline(
        tmp_path / "unused.json", model_data=model, target="host", precision="float32"
    )
    error = TypeError if match == "AlchemicalGraph" else ValueError
    with pytest.raises(error, match=match):
        pipeline.prepare(_atoms(), alchemical=_config([0.3, 0.7]))


def test_session_rebinds_independent_alchemical_configurations(
    alchemical_staged_model_path,
):
    from test_mh0_staged_route import _admitted_session, _backend_key

    path = alchemical_staged_model_path
    atoms = _staged_water()
    first, second = [
        _whole_module_alchemical_graph(path, atoms, _staged_config(weights))
        for weights in [(1.0, 0.0), (0.0, 1.0)]
    ]
    assert first.version == second.version
    with _admitted_session(path, atoms, backend_key=_backend_key()) as (session, _, _):
        original = session.evaluate(atoms, alchemical=first)
        updated = session.evaluate(atoms, alchemical=second)
    with _admitted_session(path, atoms, backend_key=_backend_key()) as (session, _, _):
        fresh = session.evaluate(atoms, alchemical=second)
    assert not np.array_equal(original["node_energies"], updated["node_energies"])
    for key in ("node_energies", "atom_forces", "stress"):
        np.testing.assert_allclose(updated[key], fresh[key], rtol=2e-5, atol=2e-5)


def test_session_refuses_failed_weight_clear(alchemical_staged_model_path, monkeypatch):
    from test_mh0_staged_route import _admitted_session, _backend_key

    atoms = _staged_water()
    config = AlchemicalConfig(groups=[[(0, 8)]], weights=[0.3])
    expanded = _whole_module_alchemical_graph(
        alchemical_staged_model_path, atoms, config
    )
    with _admitted_session(
        alchemical_staged_model_path,
        atoms,
        backend_key=_backend_key(),
        neighbor_skin=0.5,
    ) as (session, _, _):
        session.evaluate(atoms, alchemical=expanded)
        evaluator = session._handle.evaluator
        assert evaluator.alchemical_weights_active
        monkeypatch.setattr(
            type(evaluator), "_clear_alchemical_weights", lambda self: None
        )
        with pytest.raises(ValueError, match="still carries alchemical weights"):
            session.evaluate(atoms)


@pytest.mark.parametrize("mode", ["whole-module", "staged"])
def test_ensemble_tracks_alchemical_updates_after_member_evaluation(
    alchemical_staged_model_path, mode
):
    from symmetrix import SymmetrixEnsemble

    atoms = _staged_water()
    ensemble = SymmetrixEnsemble(
        [alchemical_staged_model_path] * 2,
        execution_pipeline=mode,
        alchemical={"O": {"O": 1.0, "H": 0.0}},
    )
    a, b = ensemble.calculators
    try:
        assert a.alchemical is b.alchemical
        atoms.calc = ensemble
        before = atoms.get_potential_energy()
        a.alchemical.set_fractions({"O": 0.0, "H": 1.0})
        for member in ensemble.calculators:
            member.calculate(atoms, ["energy", "forces", "stress"])
        assert atoms.get_potential_energy() != before
        for prop in ("energy", "forces", "stress"):
            np.testing.assert_allclose(
                ensemble.get_property(prop, atoms),
                a.results[prop],
                rtol=2e-5,
                atol=2e-5,
            )
    finally:
        _release(a, b)


def test_ensemble_refuses_divergent_alchemical_members(alchemical_staged_model_path):
    from symmetrix import SymmetrixEnsemble

    a, b = [
        _mode_calculator(
            alchemical_staged_model_path, "whole-module", alchemical=_staged_config()
        )
        for _ in range(2)
    ]
    try:
        ensemble = SymmetrixEnsemble(calculators=[a, b])
        b.alchemical.set_weights([0.5, 0.5])
        with pytest.raises(ValueError, match="incompatible alchemical"):
            ensemble.get_potential_energy(_staged_water())
        with pytest.raises(ValueError, match="incompatible alchemical"):
            SymmetrixEnsemble(calculators=[a, b])
    finally:
        _release(a, b)


@pytest.mark.parametrize("mode", ["whole-module", "staged"])
@pytest.mark.parametrize("observer", [False, True])
def test_alchemical_refuses_stateful_requests(
    alchemical_staged_model_path, mode, observer
):
    calc = _mode_calculator(
        alchemical_staged_model_path,
        mode,
        alchemical=_staged_config(),
        execution_profile="speed",
    )
    try:
        if observer:
            calc.evaluator._set_factorized_observer(True)
        else:
            calc.evaluator.set_execution_parameter_gradients(True, 1 << 30)
        with pytest.raises(
            ValueError, match="Alchemical.*parameter gradients or execution observers"
        ):
            calc.calculate(_staged_water(), ["energy", "forces", "stress"])
    finally:
        _release(calc)


@pytest.mark.parametrize("mode", ["whole-module", "staged"])
@pytest.mark.parametrize(
    "field,value",
    [("first_interaction_residual", True), ("h1_affine_mode", "pre_linear_up")],
)
def test_alchemical_refuses_residual_first_model(
    alchemical_model_path, tmp_path, mode, field, value
):
    import json
    from symmetrix import Symmetrix

    model = json.loads(alchemical_model_path.read_text())
    model[field] = value
    path = tmp_path / "residual.json"
    path.write_text(json.dumps(model))
    with pytest.raises(
        ValueError, match="Alchemical.*(first_interaction_residual|pre_linear_up)"
    ):
        Symmetrix(path, execution_pipeline=mode, alchemical=_config([0.0, 1.0]))


@pytest.fixture(scope="module")
def alchemical_heads(alchemical_staged_model_path, tmp_path_factory):
    import json

    directory = tmp_path_factory.mktemp("weighted-heads")
    model = json.loads(alchemical_staged_model_path.read_text())
    model.update(has_zbl=True, atomic_energies=[0.03, -0.6])
    fields = (
        "atomic_energies",
        "readout_1_weights",
        "readout_2_weights_1",
        "readout_2_weights_2",
        "zbl_c",
    )
    first = {key: model[key] for key in fields}
    # Keep the ZBL signal resolvable without overwhelming the readout.
    first["zbl_c"] = (np.asarray(first["zbl_c"]) * 0.01).tolist()
    second = {key: (np.asarray(values) * 0.8).tolist() for key, values in first.items()}
    model.update(second)
    single = directory / "second.json"
    single.write_text(json.dumps(model))
    model.update(first)
    model["prediction_heads"] = {
        "schema_version": 1,
        "names": ["first", "second"],
        "default": "first",
        "parameters": {"first": first, "second": second},
    }
    multi = directory / "multi.json"
    multi.write_text(json.dumps(model))
    return multi, single


def test_alchemical_head_admission(alchemical_heads):
    import json

    data = json.loads(alchemical_heads[0].read_text())
    with pytest.raises(ValueError, match="head.*unavailable"):
        validate_alchemical_model(data, head="unknown")
    del data["prediction_heads"]["default"]
    with pytest.raises(ValueError, match="prediction_heads.default"):
        validate_alchemical_model(data)


def _require_alchemical_precision(mode, dtype):
    from test_mh0_staged_route import _backend_key

    if mode == "staged" and dtype == "float64" and _backend_key() == "hip":
        pytest.skip("FP64 staged is not admitted on HIP device targets")


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_alchemical_selected_head_parity(alchemical_heads, dtype):
    from symmetrix import Symmetrix
    from test_staged_alchemical_native import (
        _assert_mixed_coordinate_and_strain_derivatives,
    )

    _require_alchemical_precision("staged", dtype)
    multi, single = alchemical_heads
    pure, default, whole, staged = [_staged_water() for _ in range(4)]
    pure.calc = Symmetrix(single, dtype=dtype)
    default.calc = Symmetrix(multi, dtype=dtype, alchemical=_staged_config())
    atol = 2e-5 if dtype == "float32" else 2e-10
    try:
        for mixed, mode in ((whole, "whole-module"), (staged, "staged")):
            mixed.calc = Symmetrix(
                multi,
                head="second",
                dtype=dtype,
                execution_pipeline=mode,
                alchemical=_staged_config(),
            )
            assert mixed.calc.head == "second"
            for weights, number in [([1, 0], 8), ([0, 1], 1)]:
                pure.numbers[0] = number
                mixed.calc.alchemical.set_weights(weights)
                _assert_observables_match(mixed, pure, atol=atol)
            mixed.calc.alchemical.set_weights([0.35, 0.65])
            _assert_mixed_coordinate_and_strain_derivatives(
                mixed, force_atol=5e-5, stress_atol=4e-8
            )
            assert mixed.calc.evaluator.factorized_fallback_evaluation_count == 0
        _assert_observables_match(whole, staged, atol=atol)
        assert default.calc.head == "first"
        assert abs(default.get_potential_energy() - whole.get_potential_energy()) > 1e-3
        assert np.max(abs(default.get_forces() - whole.get_forces())) > 1e-3
    finally:
        _release(pure.calc, default.calc, whole.calc, staged.calc)


def _assert_alchemical_batch(results, structures, reference, dtype):
    for result, atoms in zip(results, structures, strict=True):
        reference.calculate(atoms, ["energy", "forces", "stress"])
        for key in ("energy", "free_energy", "energies", "forces", "stress"):
            atol = 2e-5 if dtype == "float32" else 2e-10
            if key == "stress":
                atol /= 100
            np.testing.assert_allclose(
                result[key], reference.results[key], rtol=0, atol=atol, err_msg=key
            )


@pytest.mark.parametrize("mode", ["whole-module", "staged"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_alchemical_joined_trajectory(alchemical_heads, mode, dtype):
    from symmetrix import Symmetrix
    from symmetrix.batch import JoinedBatchEvaluator, SOURCE_KEY, Source

    _require_alchemical_precision(mode, dtype)
    multi, single = alchemical_heads
    fractions = {"O": 0.35, "H": 0.65}
    calculator = Symmetrix(
        multi,
        head="second",
        dtype=dtype,
        execution_pipeline=mode,
        alchemical={"O": fractions},
        joined_neighbor_skin=1.0,
    )
    reference = Symmetrix(
        single, dtype=dtype, alchemical={"O": fractions}, neighbor_skin=0.0
    )
    props = ("energy", "forces", "stress")
    periodic = _staged_water()
    periodic.positions[1, 0] -= periodic.cell[0, 0]
    open_cell = _staged_water()
    open_cell.pbc = False
    open_cell.set_cell([10, 11, 14])
    open_cell += open_cell[:1]
    structures = [open_cell, periodic]
    for atoms in structures:
        atoms.info[SOURCE_KEY] = Source()
    open_cell.positions[-1] = [0, 0, calculator.cutoff + 0.1]
    joined = JoinedBatchEvaluator(calculator)
    try:
        for fraction in (0.0, 0.35, 1.0, 0.7):
            for calc in (calculator, reference):
                calc.alchemical.set_fractions({"O": fraction, "H": 1 - fraction})
            open_cell.positions[-1, 2] = calculator.cutoff + (
                0.1 if fraction == 0 else -0.2
            )
            results = joined.evaluate(structures, props)
            _assert_alchemical_batch(results, structures, reference, dtype)
            assert joined.joined_graph_prepare_count == 1
        for fraction in (0.0, 0.35, 1.0):
            for calc in (calculator, reference):
                calc.alchemical.set_fractions({"O": fraction, "H": 1 - fraction})
            _assert_alchemical_batch(
                calculator.evaluate_batch(structures, props),
                structures,
                reference,
                dtype,
            )
        calculator.calculate(periodic, props)
        _assert_alchemical_batch([calculator.results], [periodic], reference, dtype)
        _assert_alchemical_batch(
            joined.evaluate(structures, props), structures, reference, dtype
        )
        assert calculator.evaluator.factorized_fallback_evaluation_count == 0
        # A different copy layout at fixed coordinates must invalidate the
        # digest cache. All-isolated structures also exercise empty edge slots.
        isolated = [periodic[:1], open_cell[:2]]
        for atoms in isolated:
            atoms.info.clear()
        isolated[1].positions[1, 0] = 2 * calculator.cutoff
        for number in (1, 8):
            isolated[1].numbers[1] = number
            _assert_alchemical_batch(
                joined.evaluate(isolated, props), isolated, reference, dtype
            )
        periodic.info["head"] = "first"
        with pytest.raises(ValueError, match="head"):
            joined.evaluate_joined(structures, props, mode)
    finally:
        _release(calculator, reference)


@pytest.mark.parametrize("mode", ["whole-module", "staged"])
def test_alchemical_batch_shared_indices(alchemical_staged_model_path, mode):
    from symmetrix.batch import JoinedBatchEvaluator

    calculator = _mode_calculator(
        alchemical_staged_model_path, mode, alchemical=_staged_config()
    )
    structures = [_staged_water(), _staged_water()]
    structures[1].positions[1, 0] += 0.1
    joined = JoinedBatchEvaluator(calculator)
    try:
        results = joined.evaluate(structures, ("energy", "forces", "stress"))
        _assert_alchemical_batch(results, structures, calculator, "float32")
        with pytest.raises(ValueError, match="AlchemicalConfig.*equal atom counts"):
            joined.evaluate([structures[0], structures[1][:2]])
    finally:
        _release(calculator)


@pytest.mark.parametrize("mode", ["whole-module", "staged"])
def test_alchemical_joined_geometry_owner(alchemical_staged_model_path, mode):
    """Different shifts can share identical expanded CSR connectivity."""
    from symmetrix.batch import JoinedBatchEvaluator

    calculator = _mode_calculator(
        alchemical_staged_model_path, mode, alchemical=_staged_config()
    )
    reference = _mode_calculator(
        alchemical_staged_model_path, mode, alchemical=_staged_config()
    )
    first, second = JoinedBatchEvaluator(calculator), JoinedBatchEvaluator(calculator)
    original = [_staged_water(), _staged_water()]
    wrapped = [atoms.copy() for atoms in original]
    wrapped[0].positions[1, 0] -= wrapped[0].cell[0, 0]
    props = ("energy", "forces", "stress")
    try:
        for batch, structures in [
            (first, original),
            (second, wrapped),
            (first, original),
        ]:
            _assert_alchemical_batch(
                batch.evaluate(structures, props), structures, reference, "float32"
            )
    finally:
        _release(calculator, reference)


@pytest.mark.parametrize("family", ["MACE_Nonlinear", "MACE_Polar", "MACELES"])
def test_alchemical_refuses_other_families_by_name(family):
    with pytest.raises(ValueError, match=family):
        validate_alchemical_model({"model_type": family})


@pytest.mark.parametrize("backend", ["host", "automatic"])
def test_alchemical_to_plain_session_never_retains_coefficients(
    alchemical_staged_model_path, backend
):
    from test_mh0_staged_route import _admitted_session, _backend_key

    path = alchemical_staged_model_path
    atoms = _staged_water()
    expanded = _whole_module_alchemical_graph(
        path, atoms, AlchemicalConfig(groups=[[(0, 8)]], weights=[0.3])
    )
    with _admitted_session(
        path, atoms, backend_key=_backend_key(), neighbor_skin=0.5
    ) as (session, _, _):
        reference = session.evaluate(atoms, neighbor_backend=backend)
        weighted = session.evaluate(atoms, alchemical=expanded)
        assert not np.array_equal(reference["node_energies"], weighted["node_energies"])
        plain = session.evaluate(atoms, neighbor_backend=backend)
        assert not session._handle.evaluator.alchemical_weights_active
        for key in ("node_energies", "atom_forces", "stress"):
            np.testing.assert_allclose(plain[key], reference[key], rtol=0, atol=2e-5)


def test_alchemical_model_admission_and_a2_safety_guards(
    alchemical_staged_model_path,
):
    """Preserve A2 safety invariants and name unsupported families explicitly."""
    import copy
    import json
    from symmetrix.mace_alchemical import AlchemicalConfig, validate_alchemical_model
    from symmetrix.pipeline import Pipeline
    from symmetrix.pipeline_artifacts import AlchemicalGraph

    base = json.loads(alchemical_staged_model_path.read_text())

    # Unsupported model families are explicitly refused by name.
    for family in ("MACE_Nonlinear", "MACE_Polar", "MACELES"):
        bad = copy.deepcopy(base)
        bad["model_type"] = family
        with pytest.raises(ValueError, match=f"does not support {family} models"):
            validate_alchemical_model(bad, allow_field_coupling=True)
        with pytest.raises(ValueError, match=f"does not support {family} models"):
            validate_alchemical_model(bad, allow_field_coupling=False)

    # first_interaction_residual and non-field pre_linear_up remain refused.
    residual = copy.deepcopy(base)
    residual["first_interaction_residual"] = True
    with pytest.raises(ValueError, match="first_interaction_residual=True"):
        validate_alchemical_model(residual, allow_field_coupling=True)

    non_field_pre = copy.deepcopy(base)
    non_field_pre["h1_affine_mode"] = "pre_linear_up"
    with pytest.raises(ValueError, match="pre_linear_up"):
        validate_alchemical_model(non_field_pre, allow_field_coupling=True)

    # MACEField is refused on whole-module and admitted on staged with pre_linear_up.
    field_model = copy.deepcopy(base)
    field_model["model_type"] = "MACEField"
    field_model["has_field_coupling"] = True
    field_model["h1_affine_mode"] = "pre_linear_up"
    with pytest.raises(ValueError, match="does not support field coupling"):
        validate_alchemical_model(field_model, allow_field_coupling=False)
    validate_alchemical_model(field_model, allow_field_coupling=True)

    # A session prepared with weights must clear them even on identical CSR.
    atoms = _staged_water()
    config = AlchemicalConfig(groups=[[(0, 8)]], weights=[0.4])
    helper = _mode_calculator(alchemical_staged_model_path, "staged", alchemical=config)
    try:
        mace_inputs = helper._mace_inputs(atoms)
        alch_graph = AlchemicalGraph(
            inputs=mace_inputs,
            topology=helper._alchemical_topology,
            slot_weights=tuple(config.weights),
            version=config.version,
        )
    finally:
        _release(helper)

    with Pipeline(
        alchemical_staged_model_path,
        target=_staged_target_for_backend(),
        precision="float32",
        neighbor_skin=0.0,
    ).prepare(atoms, alchemical=alch_graph) as session:
        session.evaluate(atoms, alchemical=alch_graph)
        session.evaluate(atoms, alchemical=None)
        assert not session._handle.evaluator.alchemical_weights_active

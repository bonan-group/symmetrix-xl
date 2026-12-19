"""MH1 pipeline packet V1: projections, admission, and MH0 isolation.

Covers the M2 Task-1 proof obligations: the identity literal is
single-sourced Python<->native with a fail-closed cross-check, the
contract projection and the independent raw-model projection agree on the
qualified MH1 fixtures, native admission accepts the qualified model and
rejects every mismatch axis with the parameter named and both values,
storage extent validation names the field, and an MH0 stage artifact
digest is byte-identical before and after an MH1 packet admission in the
same process (pinned to the recorded M1 renderer oracle).
"""

from __future__ import annotations

import copy
import re
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from symmetrix.mace_nonlinear_execution_contract import make_execution_mh1_v4_contract
from symmetrix.mh1_pipeline_topology import (
    LAYER_AXES,
    LAYER_COUNT,
    MH1_PIPELINE_ABI_TAG,
    MH1_PIPELINE_ABI_VERSION,
    MH1_VARIABLE_PIPELINE_ABI_VERSION,
    admit_mh1_pipeline_packet,
    mh1_model_extents,
    mh1_packet_extents,
    mh1_packet_field_elements,
    mh1_pipeline_fields,
    mh1_pipeline_identity,
    mh1_pipeline_sequence_manifest,
)

TEST_DIRECTORY = Path(__file__).resolve().parent

MH1_FIXTURES = [
    pytest.param((4, 2, 4, 2, []), id="c4-e2-b4-l2-linear"),
    pytest.param((8, 4, 8, 2, [7, 9]), id="c8-e4-b8-l2"),
    pytest.param((12, 6, 16, 3, [9, 11, 7]), id="c12-e6-b16-l3"),
]


def _native():
    import symmetrix

    return symmetrix


def _mace():
    if str(TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(TEST_DIRECTORY))
    from test_mh1 import mace_import_error

    if mace_import_error is not None:
        pytest.skip(f"mace-torch is not available: {mace_import_error}")


@pytest.fixture(scope="module", params=MH1_FIXTURES)
def mh1_artifact(request):
    _mace()
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1(request.param)
    contract = make_execution_mh1_v4_contract(data)
    return data, contract


@pytest.fixture(scope="module")
def mh1_extents(mh1_artifact):
    data, contract = mh1_artifact
    return mh1_packet_extents(contract), mh1_model_extents(data)


@pytest.fixture(scope="module")
def mixed_extents(mh1_extents):
    packet, model = mh1_extents
    packet, model = copy.deepcopy(packet), copy.deepcopy(model)
    for extents in (packet, model):
        extents["layer_1"]["edge_channels"] = extents["layer_0"]["edge_channels"] // 2
        extents["edge_channels"] = max(
            extents[f"layer_{layer}"]["edge_channels"] for layer in (0, 1)
        )
    return packet, model


def _axis_value(extents, axis, layer):
    return extents[axis] if layer is None else extents[f"layer_{layer}"][axis]


def _mutated(extents, axis, layer, delta=1):
    mutated = copy.deepcopy(extents)
    if layer is None:
        mutated[axis] += delta
    else:
        mutated[f"layer_{layer}"][axis] += delta
        if axis in ("channels", "edge_channels"):
            # The top-level width is a declared maximum; keep the mutated copy
            # internally consistent so the cross-party comparison, not the
            # file-local maximum invariant, is what rejects it.
            mutated[axis] = max(
                mutated[f"layer_{other}"][axis] for other in range(LAYER_COUNT)
            )
    return mutated


def test_reduced_model_tree_extent_agrees_with_the_weights_species_axis(mh1_extents):
    """The tree arena is sized by the projected weights' species rows.

    The C++ projector and the Python model projection must both key the
    extent on the native stage's broadcast species axis, not on the
    embedding's element count (which differs on reduced models).
    """

    packet, model = mh1_extents
    assert packet["product_tree_species"] == model["product_tree_species"]
    for layer in (0, 1):
        assert (
            packet[f"layer_{layer}"]["product_tree_weights"]
            == model[f"layer_{layer}"]["product_tree_weights"]
        )


def test_identity_is_single_sourced_python_native():
    information = _native()._mh1_pipeline_information()
    assert information["identity"] == MH1_PIPELINE_ABI_TAG
    assert mh1_pipeline_identity() == MH1_PIPELINE_ABI_TAG
    assert information["abi_version"] == MH1_PIPELINE_ABI_VERSION
    assert information["layer_count"] == LAYER_COUNT


@pytest.mark.parametrize("depth", [1, 3])
def test_variable_depth_packet_and_sequence(depth):
    """Depth controls the ABI, the active arena rows and the mirrored order."""
    _mace()
    from test_mh1 import _make_generalized_mh1

    _, model = _make_generalized_mh1((8, 4, 8, 2, [7, 9]), num_interactions=depth)
    extents = mh1_model_extents(model)
    assert mh1_packet_extents(make_execution_mh1_v4_contract(model)) == extents
    assert extents["identity"] == mh1_pipeline_identity(depth)
    assert extents["identity"] != MH1_PIPELINE_ABI_TAG
    admitted = admit_mh1_pipeline_packet(extents, extents, extents)
    assert admitted["layers"] == depth
    packet = _native()._mh1_pipeline_build_packet(extents)
    assert packet["abi_version"] == MH1_VARIABLE_PIPELINE_ABI_VERSION
    fields = mh1_pipeline_fields(depth)
    assert len(fields) == 1 + 14 * depth
    assert set(packet["arena_addresses"]) == set(mh1_packet_field_elements(extents))
    for field in fields:
        slot = packet["slots"][field["axis"]]
        if field["axis"] != "node_embedding":
            assert len(slot) == depth
            slot = slot[field["layer"]]
        assert packet["arena_addresses"][field["name"]] == slot

    manifest = mh1_pipeline_sequence_manifest(depth)
    assert manifest["artifact_stage_count"] == 8 * depth + 1
    codes = [slot["stage_code"] for slot in manifest["slots"]]
    assert len(set(codes)) == len(codes)
    forward = [f"{kind}{i}_forward" for i in range(depth) for kind in "rcmh"]
    reverse = [name.replace("_forward", "_reverse") for name in reversed(forward)]
    assert manifest["artifact_stages"] == [*forward, "readout", *reverse]
    wrong = dict(extents, identity=MH1_PIPELINE_ABI_TAG)
    with pytest.raises(ValueError, match="identity"):
        admit_mh1_pipeline_packet(extents, wrong, extents)


def test_native_field_table_covers_every_layer_axis():
    fields = mh1_pipeline_fields()
    assert len(fields) == _native()._mh1_pipeline_information()["field_count"]
    names = [field["name"] for field in fields]
    assert len(set(names)) == len(names)
    # product_correlation and the two widths are declared topology axes
    # without an arena: they size or bound arenas, they are not one.
    axes = {field["axis"] for field in fields}
    assert axes == set(LAYER_AXES) - {
        "product_correlation",
        "channels",
        "edge_channels",
    }
    for field in fields:
        if field["axis"] == "node_embedding":
            assert field["name"] == "layer_0.node_embedding"
        else:
            assert field["name"] == (f"layer_{field['layer']}.{field['axis']}")
        assert field["type"] == "float32"


@pytest.mark.parametrize(
    ("axis", "layer"),
    [
        pytest.param(axis, None, id=axis)
        for axis in ("layers", "types", "channels", "l_max", "radial", "edge_channels")
    ]
    + [
        pytest.param(axis, layer, id=f"layer_{layer}.{axis}")
        for axis in LAYER_AXES
        for layer in range(LAYER_COUNT)
        if not (axis == "node_embedding" and layer == 1)
    ],
)
def test_contract_and_model_projections_agree(mh1_extents, axis, layer):
    packet, model = mh1_extents
    assert packet["identity"] == model["identity"] == MH1_PIPELINE_ABI_TAG
    assert _axis_value(packet, axis, layer) == _axis_value(model, axis, layer)


def test_packet_axes_are_per_layer(mixed_extents):
    packet, _ = mixed_extents
    for layer in (0, 1):
        assert _axis_value(packet, "channels", layer) > 0
        assert _axis_value(packet, "edge_channels", layer) > 0
    for axis in ("channels", "edge_channels"):
        assert _axis_value(packet, axis, None) == max(
            _axis_value(packet, axis, layer) for layer in (0, 1)
        )
    assert _axis_value(packet, "edge_channels", 0) != _axis_value(
        packet, "edge_channels", 1
    )


def test_variable_width_projection_keeps_both_layer_values():
    pytest.importorskip("mace")
    if str(TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(TEST_DIRECTORY))
    from symmetrix.mh1_pipeline_stages import model_execution_contract
    from test_polar_staged_pipeline import _polar_model_data

    contract = model_execution_contract(_polar_model_data())
    assert [
        int(interaction["dimensions"]["channels"])
        for interaction in contract["interactions"]
    ] == [2, 2]
    # A genuinely variable-width contract: the layer's own paths and the
    # derived field both carry the new width, so the projection must follow it.
    for path in contract["interactions"][1]["paths"]:
        path["input_1"]["multiplicity"] = 1
    contract["interactions"][1]["dimensions"]["channels"] = 1
    extents = mh1_packet_extents(contract)
    assert extents["layer_0"]["edge_channels"] == 2
    assert extents["layer_1"]["edge_channels"] == 1
    assert extents["edge_channels"] == 2


def test_packet_rejects_a_layer_whose_declared_width_disagrees_with_its_paths():
    """The derived width is cross-checked against the tie it claims to follow."""

    pytest.importorskip("mace")
    if str(TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(TEST_DIRECTORY))
    from symmetrix.mh1_pipeline_stages import model_execution_contract
    from test_polar_staged_pipeline import _polar_model_data

    contract = model_execution_contract(_polar_model_data())
    # The paths still tie at 2; only the derived field claims 1.
    contract["interactions"][1]["dimensions"]["channels"] = 1
    with pytest.raises(
        ValueError, match="tied channel width within each interaction layer"
    ):
        mh1_packet_extents(contract)


def test_packet_rejects_a_declared_maximum_below_a_layer_value(mixed_extents):
    packet, model = mixed_extents
    broken = dict(packet, edge_channels=_axis_value(packet, "edge_channels", 0) - 1)
    with pytest.raises(ValueError, match="declared maximum"):
        admit_mh1_pipeline_packet(broken, copy.deepcopy(broken), copy.deepcopy(model))


def test_packet_rejects_a_layer_missing_its_width(mixed_extents):
    packet, model = mixed_extents
    broken = {key: copy.deepcopy(value) for key, value in packet.items()}
    del broken["layer_1"]["edge_channels"]
    with pytest.raises(ValueError, match=r"layer_1\.edge_channels"):
        admit_mh1_pipeline_packet(broken, copy.deepcopy(broken), copy.deepcopy(model))


def test_admission_accepts_qualified_model(mh1_extents):
    packet, model = mh1_extents
    admitted = admit_mh1_pipeline_packet(
        packet, copy.deepcopy(packet), copy.deepcopy(model)
    )
    assert admitted["layers"] == LAYER_COUNT
    assert admitted["channels"] == packet["channels"]
    assert admitted["layer_1"]["node_embedding"] == 0
    elements = mh1_packet_field_elements(packet)
    assert set(elements) == {field["name"] for field in mh1_pipeline_fields()}
    for axis in LAYER_AXES:
        if axis in ("product_correlation", "channels", "edge_channels"):
            continue
        for layer in range(LAYER_COUNT):
            if axis == "node_embedding" and layer == 1:
                continue
            assert elements[f"layer_{layer}.{axis}"] == _axis_value(packet, axis, layer)
    _native()._mh1_pipeline_validate_storage(packet, elements)


@pytest.mark.parametrize(
    ("axis", "layer"),
    [
        pytest.param(axis, None, id=axis)
        for axis in ("layers", "types", "channels", "l_max", "radial", "edge_channels")
    ]
    + [
        pytest.param(axis, layer, id=f"layer_{layer}.{axis}")
        for axis in LAYER_AXES
        for layer in range(LAYER_COUNT)
        if not (axis == "node_embedding" and layer == 1)
    ],
)
def test_admission_rejects_every_mismatch_axis(mh1_extents, axis, layer):
    packet, model = mh1_extents
    name = axis if layer is None else f"layer_{layer}.{axis}"
    original = _axis_value(packet, axis, layer)
    wrong = original + 1
    if layer is None and axis in ("channels", "edge_channels"):
        # The top-level widths are declared maxima, so a mismatch there is
        # refused against the per-layer array, not against another party.
        with pytest.raises(ValueError, match="declared maximum") as bundle_error:
            admit_mh1_pipeline_packet(
                packet, _mutated(packet, axis, layer), copy.deepcopy(model)
            )
        assert f"{axis}: {wrong} != {original}" in str(bundle_error.value)
        with pytest.raises(ValueError, match="declared maximum") as model_error:
            admit_mh1_pipeline_packet(
                packet, copy.deepcopy(packet), _mutated(model, axis, layer)
            )
        assert f"{axis}: {wrong} != {original}" in str(model_error.value)
        return
    with pytest.raises(ValueError, match="admission failed") as bundle_error:
        admit_mh1_pipeline_packet(
            packet, _mutated(packet, axis, layer), copy.deepcopy(model)
        )
    assert f"{name}: {original} != {wrong}" in str(bundle_error.value)
    assert "(packet != bundle)" in str(bundle_error.value)
    with pytest.raises(ValueError, match="admission failed") as model_error:
        admit_mh1_pipeline_packet(
            packet, copy.deepcopy(packet), _mutated(model, axis, layer)
        )
    assert f"{name}: {original} != {wrong}" in str(model_error.value)
    assert "(packet != model)" in str(model_error.value)


def test_admission_rejects_foreign_identity_fail_closed(mh1_extents):
    packet, model = mh1_extents
    foreign = copy.deepcopy(packet)
    foreign["identity"] = "symmetrix.mh1-pipeline/1"
    with pytest.raises(ValueError, match="identity") as error:
        admit_mh1_pipeline_packet(foreign, copy.deepcopy(packet), model)
    message = str(error.value)
    assert "'symmetrix.mh1-pipeline/1' != 'symmetrix.mh1-pipeline/3'" in message
    # The intermediate tag is foreign too: both parents shipped a `/2` layout
    # and the merged packet is a third schema, so it cannot be reinterpreted.
    intermediate = copy.deepcopy(packet)
    intermediate["identity"] = "symmetrix.mh1-pipeline/2"
    with pytest.raises(ValueError, match="identity") as intermediate_error:
        admit_mh1_pipeline_packet(intermediate, copy.deepcopy(packet), model)
    assert "'symmetrix.mh1-pipeline/2' != 'symmetrix.mh1-pipeline/3'" in str(
        intermediate_error.value
    )


def test_v1_packet_is_refused_by_name():
    """A packet that still carries the v1 identity is refused by name.

    The identity check runs before any per-layer axis is read, so the legacy
    tag itself is the rejection reason: a v1 packet can never be
    reinterpreted under the v3 schema.
    """
    legacy_identity = "symmetrix.mh1-pipeline/1"
    legacy = {
        "identity": legacy_identity,
        "layers": 2,
        "types": 1,
        "channels": 128,
        "l_max": 2,
        "radial": 8,
        "edge_channels": 128,
        "layer_0": {},
        "layer_1": {},
    }
    with pytest.raises(ValueError, match=re.escape(legacy_identity)) as error:
        admit_mh1_pipeline_packet(
            copy.deepcopy(legacy), copy.deepcopy(legacy), copy.deepcopy(legacy)
        )
    assert MH1_PIPELINE_ABI_TAG in str(error.value)


def test_admission_rejects_variable_depth_with_legacy_identity(mh1_extents):
    packet, model = mh1_extents
    triple = (
        _mutated(packet, "layers", None, delta=1),
        _mutated(copy.deepcopy(packet), "layers", None, delta=1),
        _mutated(model, "layers", None, delta=1),
    )
    with pytest.raises(ValueError, match="identity") as error:
        admit_mh1_pipeline_packet(*triple)
    assert "for layers: 3" in str(error.value)
    assert mh1_pipeline_identity(3) in str(error.value)


def test_admission_rejects_empty_layer_one_embedding(mh1_extents):
    packet, model = mh1_extents
    triple = (
        _mutated(packet, "node_embedding", 1, delta=1),
        _mutated(copy.deepcopy(packet), "node_embedding", 1, delta=1),
        _mutated(model, "node_embedding", 1, delta=1),
    )
    with pytest.raises(ValueError, match="contract invariant") as error:
        admit_mh1_pipeline_packet(*triple)
    assert "layer_1.node_embedding: 1 != 0" in str(error.value)


def test_topology_rejections_name_the_parameter(mh1_extents):
    packet, model = mh1_extents
    missing_scalar = copy.deepcopy(packet)
    del missing_scalar["channels"]
    with pytest.raises(ValueError, match="channels") as scalar_error:
        admit_mh1_pipeline_packet(missing_scalar, packet, model)
    assert "parameter 'channels' is missing" in str(scalar_error.value)
    missing_layer = copy.deepcopy(packet)
    del missing_layer["layer_1"]["linear_up"]
    with pytest.raises(ValueError, match="linear_up") as layer_error:
        admit_mh1_pipeline_packet(missing_layer, packet, model)
    assert "parameter 'layer_1.linear_up' is missing" in str(layer_error.value)
    negative = copy.deepcopy(packet)
    negative["channels"] = -1
    with pytest.raises(ValueError, match="non-negative") as sign_error:
        admit_mh1_pipeline_packet(negative, packet, model)
    assert "parameter 'channels' must be a non-negative integer" in str(
        sign_error.value
    )


def test_storage_validation_rejects_extent_mismatch(mh1_extents):
    packet, _ = mh1_extents
    elements = mh1_packet_field_elements(packet)
    wrong = dict(elements)
    wrong["layer_1.linear_up"] += 1
    with pytest.raises(ValueError, match="extent mismatch") as error:
        _native()._mh1_pipeline_validate_storage(packet, wrong)
    assert (
        f"field 'layer_1.linear_up' extent mismatch: "
        f"{wrong['layer_1.linear_up']} != {elements['layer_1.linear_up']} "
        "(allocation vs topology)"
    ) in str(error.value)
    absent = {
        name: count
        for name, count in elements.items()
        if name != "layer_0.gate_channels"
    }
    with pytest.raises(ValueError, match="extent mismatch") as absent_error:
        _native()._mh1_pipeline_validate_storage(packet, absent)
    assert (
        f"field 'layer_0.gate_channels' extent mismatch: 0 != "
        f"{elements['layer_0.gate_channels']} (allocation vs topology)"
    ) in str(absent_error.value)


def test_mh0_stage_artifact_digest_unchanged_across_mh1_admission(mh1_extents):
    """MH0 isolation: one MH0 artifact digest is byte-identical before and
    after an MH1 packet admission in the same process, and equal to the
    recorded M1 renderer oracle digest for that (stage, variant, target,
    shape) cell."""
    if str(TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(TEST_DIRECTORY))
    from test_cpp_stage_render_r0_readout import ORACLE_SHA256
    from test_foundation_pipeline_stages import _compact_model

    packet, model = mh1_extents
    compact = _compact_model()

    def mh0_digest():
        source = _native()._render_stage_source(
            "r0_forward", "baseline", compact, "sm_120"
        )
        return sha256(source.encode()).hexdigest()

    before = mh0_digest()
    admit_mh1_pipeline_packet(packet, copy.deepcopy(packet), copy.deepcopy(model))
    after = mh0_digest()
    assert before == after
    assert before == ORACLE_SHA256[("r0_forward", "baseline", "sm_120", "c128")]


def test_packet_build_maps_every_field_to_its_own_arena(mh1_extents):
    """Qualification surface: field name -> packet member, sentinel-physical.

    Each dynamic field is backed by a distinct sentinel address, so the
    production/replay packet mapping is asserted slot by slot: no two fields
    alias, every per-layer pointer names its own layer's field, and the
    read-only tables, scalars, ABI fields, and extents land where they belong.
    """
    packet, _ = mh1_extents
    built = _native()._mh1_pipeline_build_packet(packet)
    elements = mh1_packet_field_elements(packet)
    fields = {field["name"]: field for field in mh1_pipeline_fields()}
    assert set(built["arena_addresses"]) == set(elements) == set(fields)
    assert len(set(built["arena_addresses"].values())) == len(elements)
    assert (
        built["slots"]["node_embedding"]
        == (built["arena_addresses"]["layer_0.node_embedding"])
    )
    for axis in LAYER_AXES:
        if axis in (
            "product_correlation",
            "node_embedding",
            "channels",
            "edge_channels",
        ):
            continue
        slots = built["slots"][axis]
        assert len(slots) == LAYER_COUNT
        for layer in range(LAYER_COUNT):
            assert (
                slots[layer] == built["arena_addresses"][f"layer_{layer}.{axis}"]
            ), axis
    assert built["struct_size"] > 0
    assert built["abi_version"] == MH1_PIPELINE_ABI_VERSION
    extents = built["extents"]
    for axis in ("layers", "types", "channels", "l_max", "radial", "edge_channels"):
        assert extents[axis] == packet[axis], axis
    # product_correlation is the one declared axis without an arena; the
    # packet carries it per layer, the struct carries it as a two-entry array.
    assert extents["product_correlation"] == [
        packet[f"layer_{layer}"]["product_correlation"] for layer in range(LAYER_COUNT)
    ]
    assert built["cutoff"] == pytest.approx(4.5)
    assert built["scale"] == pytest.approx(1.25)
    assert built["shift"] == pytest.approx(-0.5)
    assert built["radial_basis"] and built["atomic_energies"]
    assert built["radial_basis"] != built["atomic_energies"]


@pytest.mark.parametrize("table", ["radial_basis", "atomic_energies"])
def test_packet_build_refuses_a_null_read_only_table(mh1_extents, table):
    """Read-only tables the stages dereference are refused when unbacked."""
    packet, _ = mh1_extents
    kwargs = {
        "back_radial_basis": table != "radial_basis",
        "back_atomic_energies": table != "atomic_energies",
    }
    with pytest.raises(ValueError, match=table) as error:
        _native()._mh1_pipeline_build_packet(packet, **kwargs)
    assert f"read-only table '{table}' is null" in str(error.value)


@pytest.mark.parametrize("field", ["layer_1.linear_up", "layer_0.readout"])
def test_storage_rejects_a_negative_allocation_count(mh1_extents, field):
    """Negative counts are a caller error, named with the field and the value."""
    packet, _ = mh1_extents
    elements = mh1_packet_field_elements(packet)
    negative = dict(elements)
    negative[field] = -3
    with pytest.raises(ValueError) as error:
        _native()._mh1_pipeline_validate_storage(packet, negative)
    message = str(error.value)
    assert f"field '{field}'" in message
    assert "-3" in message
    assert "non-negative" in message


@pytest.mark.parametrize(
    ("precision", "field_type", "scalar_size"),
    [("float32", "float32", 4), ("float64", "float64", 8)],
)
def test_packet_fields_declare_their_storage_width(
    mh1_artifact, precision, field_type, scalar_size
):
    """One packet, one precision: the arena width is declared, never guessed.

    The declared field table keeps its FP32 default (the packet identity);
    the storage record says which scalar the arenas hold, so an FP64 arena
    can never be read as FP32 through a `void*`. Every field still maps to
    its own arena, at the declared element count.
    """

    from symmetrix.mh1_pipeline_native import walk_workspace_widths
    from symmetrix.mh1_pipeline_walk import Mh1WalkPreparation

    data, contract = mh1_artifact
    packet = mh1_packet_extents(contract)
    widths = walk_workspace_widths(Mh1WalkPreparation(data))
    workspace = _native()._mh1_pipeline_workspace(packet, widths, 8, 12, precision)
    workspace.set_read_only_tables(
        np.linspace(1.0, 2.0, 8), np.zeros(4), 4.5, 1.25, -0.5
    )
    assert workspace.precision == precision
    built = workspace.packet()
    assert built["field_type"] == field_type
    assert built["field_type_size"] == scalar_size
    elements = mh1_packet_field_elements(packet)
    assert set(built["arenas"]) == set(elements)
    pointers = {name: entry["pointer"] for name, entry in built["arenas"].items()}
    assert len(set(pointers.values())) == len(elements)
    host_space = _native()._kokkos_default_execution_space() in ("OpenMP", "Serial")
    for name, count in elements.items():
        assert built["arenas"][name]["elements"] == count
        assert pointers[name] != 0
        if host_space:
            assert pointers[name] == workspace.parameter(name).ctypes.data
        assert workspace.parameter(name).dtype == np.dtype(f"float{scalar_size * 8}")
    # The declared table itself is unchanged: the storage carries the width.
    for field in mh1_pipeline_fields():
        assert field["type"] == "float32"


def test_bias_readout_extents_count_the_hidden_linear():
    """The released bias readout packs a square mid linear; both sides count it.

    The packet projection reads the contract, which already carries the mid
    linear, while the model projection recounts the model's raw tensors. The
    bundle's cross-check compares the two, so a count that skipped the mid
    would reject every ``NonLinearBiasReadoutBlock`` model -- and it would do
    so without naming the linear it dropped.
    """

    pytest.importorskip("mace")
    from mace.modules.blocks import NonLinearBiasReadoutBlock
    from symmetrix.extract_mace_polar import extract_mace_polar_data
    from symmetrix.mh1_pipeline_stages import model_execution_contract
    from test_mace_polar_backbone import _build_polar_shaped_model

    model = _build_polar_shaped_model(
        num_interactions=2,
        readout_cls=NonLinearBiasReadoutBlock,
        hidden_irreps="4x0e+4x1o",
    )
    data = extract_mace_polar_data(model)
    assert data["readouts"][1]["class"] == "NonLinearBiasReadoutBlock"

    packet = mh1_packet_extents(model_execution_contract(data))
    extents = mh1_model_extents(data)

    for layer in range(LAYER_COUNT):
        assert (
            packet[f"layer_{layer}"]["readout"] == extents[f"layer_{layer}"]["readout"]
        )

    # The class, not the extra tensors, is what selects the mid linear: the same
    # model data labelled as the two-linear readout projects a smaller count, so
    # this fails if the bias arm silently drops `linear_mid` from either side.
    two_linear = copy.deepcopy(data)
    two_linear["readouts"][1]["class"] = "NonLinearReadoutBlock"
    assert (
        mh1_model_extents(two_linear)["layer_1"]["readout"]
        < extents["layer_1"]["readout"]
    )

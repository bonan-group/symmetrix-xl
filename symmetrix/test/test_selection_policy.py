"""Selection policy v3: table-driven cells, named artifact recipes, and the
named rejections that replace silent downgrades.

The policy is data (``symmetrix-policy-v3.json``) interpreted by
``symmetrix.policy``; every assertion here pins a cell's contents, a
validation rejection, or a derivation's identity -- never a numeric result.
Calculator-runtime consumption of the policy is Task 5's cutover; this module
covers the ported policy object and its target-branch stage registries.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

import symmetrix.policy as policy_module
from symmetrix.policy import (
    POLICY_SCHEMA,
    POLICY_VERSION,
    ArtifactRecipe,
    SelectionPolicyError,
    UnknownExecutionProfileError,
    UnknownPolicyCellError,
    explicit_stage_recipe,
    load_policy_tables,
    load_selection_policy,
    resolve_policy,
)

# (model_type, backend, precision, pipeline, walk, compile_policy)
REPRESENTATIVE_CELLS = (
    (
        "MACE_Nonlinear",
        "host",
        "float32",
        "whole-module",
        "whole-module",
        "prepare-on-miss",
    ),
    (
        "MACE_Nonlinear",
        "host",
        "float64",
        "whole-module",
        "whole-module",
        "prepare-on-miss",
    ),
    (
        "MACE_Nonlinear",
        "cuda",
        "float32",
        "whole-module",
        "whole-module",
        "prepare-on-miss",
    ),
    (
        "MACE_Nonlinear",
        "cuda",
        "float64",
        "whole-module",
        "whole-module",
        "prepare-on-miss",
    ),
    (
        "MACE_Nonlinear",
        "hip",
        "float32",
        "whole-module",
        "whole-module",
        "prepare-on-miss",
    ),
    ("MACE", "host", "float32", "whole-module", "direct", "prepare-on-miss"),
    ("MACE", "host", "float64", "whole-module", "direct", "prepare-on-miss"),
    ("MACE", "cuda", "float32", "whole-module", "direct", "prepare-on-miss"),
    ("MACE", "hip", "float32", "whole-module", "direct", "prepare-on-miss"),
    ("MACEField", "host", "float64", "whole-module", "direct", "prepare-on-miss"),
    ("MACEField", "cuda", "float32", "whole-module", "direct", "prepare-on-miss"),
)


def _packaged_policy_document():
    path = Path(policy_module.__file__).with_name(policy_module.POLICY_FILENAME)
    return json.loads(path.read_text())


def _write_policy_copy(tmp_path, name, mutate):
    document = _packaged_policy_document()
    mutate(document)
    path = tmp_path / name
    path.write_text(json.dumps(document))
    return path


def _first_cell(document, predicate):
    return next(cell for cell in document["cells"] if predicate(cell))


def test_policy_v3_declares_artifact_recipes_and_profile_mappings():
    path = Path(policy_module.__file__).with_name(policy_module.POLICY_FILENAME)
    assert path.name == "symmetrix-policy-v3.json"
    raw = json.loads(path.read_text())
    assert raw["schema"] == POLICY_SCHEMA
    assert raw["version"] == POLICY_VERSION == 3
    assert raw["key_fields"] == [
        "model_type",
        "backend",
        "precision",
        "property_set",
        "size_regime",
    ]
    # 18 wildcard cells plus the one documented device band cell.
    assert len(load_selection_policy(path)) == 19
    recipes = raw["artifact_recipes"]
    assert recipes
    for recipe in recipes.values():
        assert set(recipe) == {"model_type", "pipeline", "stage_variants"}
        assert isinstance(recipe["stage_variants"], dict)
    for promotion in raw["promotions"].values():
        assert "stage_variant" not in promotion
    for cell in raw["cells"]:
        assert "stage_variants" not in cell
        assert set(cell["artifact_recipes"]) == {"capacity", "speed"}
        assert all(
            reference in recipes for reference in cell["artifact_recipes"].values()
        )


def test_policy_has_no_generic_walk_cells():
    tables = load_policy_tables()
    assert POLICY_VERSION == 3
    assert isinstance(tables.cells, Mapping)
    assert all(
        isinstance(cell, dict) and "walk" in cell for cell in tables.cells.values()
    )
    assert isinstance(tables.artifact_recipes, Mapping)
    assert all(cell["walk"] != "generic" for cell in tables.cells.values())
    assert not any(name.endswith("-non-compiled") for name in tables.artifact_recipes)
    assert all(
        cell["promotion"].id != "serial-non-compiled" for cell in tables.cells.values()
    )


def test_policy_contains_no_speculative_retained_family_default_cells():
    """Retained families stay outside default cells.

    ``MACELES`` carries only its explicit MH-0 bundle recipe. ``MACE_Polar``
    likewise carries no cell and no promotion -- an unqualified request keeps
    its retained non-staged whole-model route -- and its only policy statement
    is the explicit stage-bundle recipe for the MH-1 backbone stage set.
    """

    cells = load_selection_policy()
    model_types = {key[0] for key in cells}
    assert model_types == {"MACE", "MACE_Nonlinear", "MACEField"}
    document = _packaged_policy_document()
    assert set(document["artifact_recipes"]) == {
        "mh1-host-bundle",
        "mh0-foundation-bundle",
        "mh0-les-foundation-bundle",
        "polar-mh1-backbone-bundle",
        "mh1-whole-module",
        "mh0-whole-module",
        "macefield-foundation-bundle",
        "macefield-whole-module",
    }


@pytest.mark.parametrize(
    "model_type, backend, precision, pipeline, walk, compile_policy",
    REPRESENTATIVE_CELLS,
)
def test_known_cells_resolve_the_seeded_outcomes(
    model_type, backend, precision, pipeline, walk, compile_policy
):
    resolution = resolve_policy(model_type, backend, precision)
    assert resolution.pipeline == pipeline
    assert resolution.walk == walk
    assert resolution.compile_policy == compile_policy
    assert resolution.reason
    assert resolution.cell_id == "/".join(
        (model_type, backend, precision, "energy_forces_stress", "any")
    )


def test_unknown_cell_is_a_named_error_without_fallback():
    with pytest.raises(UnknownPolicyCellError, match="MACE/tpu/float64") as caught:
        resolve_policy("MACE", "tpu", "float64")
    assert "no selection policy cell" in str(caught.value)
    assert SelectionPolicyError in UnknownPolicyCellError.__mro__


def test_serial_nonlinear_float32_names_the_gap():
    with pytest.raises(
        UnknownPolicyCellError,
        match="MACE_Nonlinear/serial/float32/energy_forces_stress/any",
    ):
        resolve_policy("MACE_Nonlinear", "serial", "float32")


def test_resolution_is_immutable():
    resolution = resolve_policy("MACE_Nonlinear", "host", "float32")
    with pytest.raises(FrozenInstanceError):
        resolution.pipeline = "whole-module"
    with pytest.raises(TypeError):
        resolution.stage_variants["mh1"] = "whole-module"


def test_device_cell_default_pipeline_is_whole_module_data():
    resolution = resolve_policy("MACE_Nonlinear", "cuda", "float32")
    assert resolution.pipeline == "whole-module"
    assert resolution.reason == (
        "the pipeline bundle walk is host-qualified; the device backend "
        "keeps the whole-module plugin"
    )


# --- promotions are data ----------------------------------------------------


def test_every_cell_names_a_promotion_entry_with_its_provenance():
    cells = load_selection_policy()
    assert len(cells) == 19
    for key, cell in cells.items():
        promotion = cell["promotion"]
        assert promotion.state in policy_module.PROMOTION_STATES
        assert promotion.provenance
        assert promotion.reason
        for name in policy_module.PROMOTION_FIELDS:
            assert getattr(promotion, name)
    host = cells[("MACE_Nonlinear", "host", "float32", "energy_forces_stress", "any")][
        "promotion"
    ]
    assert host.id == "mh1-host-whole-module"
    assert host.state == "promoted"
    assert host.pipeline == "whole-module"
    assert host.bundle_walk == "whole-module"
    assert "2.53" in host.provenance
    assert "explicit opt-in" in host.provenance


def test_loader_rejects_a_cell_without_a_promotion_entry(tmp_path):
    def drop_references(document):
        for cell in document["cells"]:
            cell.pop("promotion")

    path = _write_policy_copy(tmp_path, "no-promotion.json", drop_references)
    with pytest.raises(SelectionPolicyError, match="must name its promotion entry"):
        policy_module.load_policy_tables(str(path))


def test_loader_rejects_an_unknown_promotion_reference(tmp_path):
    def break_reference(document):
        document["cells"][0]["promotion"] = "missing-entry"

    path = _write_policy_copy(tmp_path, "bad-reference.json", break_reference)
    with pytest.raises(SelectionPolicyError, match="references unknown promotion"):
        policy_module.load_policy_tables(str(path))


def test_loader_rejects_a_promotion_that_cannot_apply_to_its_cell(tmp_path):
    def mh1_r1(document):
        document["promotions"]["mh1-host-whole-module"]["pipeline"] = "not-a-pipeline"

    path = _write_policy_copy(tmp_path, "mh1-r1.json", mh1_r1)
    with pytest.raises(SelectionPolicyError, match="cannot apply to cell"):
        policy_module.load_policy_tables(str(path))


# --- named artifact recipes and execution-profile resolution ----------------


def test_artifact_recipes_are_immutable_and_expand_the_mh1_registry():
    from symmetrix.mh1_pipeline_stages import (
        DEFAULT_STAGE_VARIANTS as MH1_DEFAULT_STAGE_VARIANTS,
    )
    from symmetrix.policy import concrete_stage_variants, explicit_stage_recipe

    tables = load_policy_tables()
    recipe = tables.artifact_recipes["mh1-host-bundle"]
    assert isinstance(recipe, ArtifactRecipe)
    assert recipe.model_type == "MACE_Nonlinear"
    assert recipe.pipeline == "bundle"
    assert dict(recipe.stage_variants) == {}
    assert explicit_stage_recipe("MACE_Nonlinear", "host") is recipe
    assert dict(concrete_stage_variants(recipe)) == dict(MH1_DEFAULT_STAGE_VARIANTS)
    assert "e" not in concrete_stage_variants(recipe)
    # The cell's runtime default is the whole-module plugin with no map.
    resolution = resolve_policy("MACE_Nonlinear", "host", "float32")
    assert resolution.artifact_recipe == "mh1-whole-module"
    assert dict(resolution.stage_variants) == {}
    with pytest.raises(TypeError):
        tables.artifact_recipes["another"] = recipe
    with pytest.raises(FrozenInstanceError):
        recipe.pipeline = "bundle"


@pytest.mark.parametrize(
    ("model_type", "backend", "precision", "recipe_id"),
    (
        ("MACE_Nonlinear", "cuda", "float32", "mh1-whole-module"),
        ("MACE_Nonlinear", "host", "float32", "mh1-whole-module"),
        ("MACE", "host", "float32", "mh0-whole-module"),
        ("MACEField", "host", "float32", "macefield-whole-module"),
    ),
)
def test_non_bundle_recipes_resolve_empty_concrete_maps(
    model_type, backend, precision, recipe_id
):
    resolution = resolve_policy(model_type, backend, precision)
    assert resolution.artifact_recipe == recipe_id
    assert dict(resolution.stage_variants) == {}


def test_every_cell_maps_both_profiles_to_a_compatible_recipe():
    tables = load_policy_tables()
    assert set(policy_module.EXECUTION_PROFILES) == {"capacity", "speed"}
    for key, cell in tables.cells.items():
        assert set(cell["artifact_recipes"]) == {"capacity", "speed"}
        for recipe in cell["artifact_recipes"].values():
            assert recipe.model_type == key[0]
            assert recipe.pipeline == cell["pipeline"]
        default = resolve_policy(
            key[0],
            key[1],
            key[2],
            property_set=key[3],
            size_regime=key[4],
        )
        promoted = cell["promotion"].execution_profile
        assert default.artifact_recipe == cell["artifact_recipes"][promoted].id


def test_explicit_and_default_profiles_select_the_cell_recipe(tmp_path):
    default = resolve_policy("MACE_Nonlinear", "host", "float32")
    capacity = resolve_policy(
        "MACE_Nonlinear", "host", "float32", execution_profile="capacity"
    )
    speed = resolve_policy(
        "MACE_Nonlinear", "host", "float32", execution_profile="speed"
    )
    assert (
        default.artifact_recipe
        == capacity.artifact_recipe
        == speed.artifact_recipe
        == "mh1-whole-module"
    )
    assert dict(default.stage_variants) == dict(speed.stage_variants) == {}

    def distinct_speed_recipe(document):
        document["artifact_recipes"]["mh1-whole-module-speed"] = {
            "model_type": "MACE_Nonlinear",
            "pipeline": "whole-module",
            "stage_variants": {},
        }
        for cell in document["cells"]:
            if (
                cell["model_type"] == "MACE_Nonlinear"
                and cell["backend"] == "host"
                and cell["precision"] == "float32"
            ):
                cell["artifact_recipes"]["speed"] = "mh1-whole-module-speed"

    path = _write_policy_copy(tmp_path, "distinct-profiles.json", distinct_speed_recipe)
    explicit = resolve_policy(
        "MACE_Nonlinear", "host", "float32", execution_profile="speed", path=path
    )
    assert explicit.artifact_recipe == "mh1-whole-module-speed"
    assert dict(explicit.stage_variants) == dict(default.stage_variants) == {}
    with pytest.raises(
        UnknownExecutionProfileError,
        match="execution profile 'turbo'.*mapped profiles are \\['capacity', 'speed'\\]",
    ):
        resolve_policy(
            "MACE_Nonlinear", "host", "float32", execution_profile="turbo", path=path
        )


def test_sparse_overrides_expand_over_the_selected_pipeline_registry(tmp_path):
    from symmetrix.foundation_pipeline_stages import (
        DEFAULT_STAGE_VARIANTS as MH0_DEFAULT_STAGE_VARIANTS,
    )
    from symmetrix.mh1_pipeline_stages import (
        DEFAULT_STAGE_VARIANTS as MH1_DEFAULT_STAGE_VARIANTS,
    )

    def sparse(document):
        document["artifact_recipes"]["mh1-host-bundle"]["stage_variants"] = {
            "readout": "baseline"
        }
        document["artifact_recipes"]["mace-staged"] = {
            "model_type": "MACE",
            "pipeline": "bundle",
            "stage_variants": {"r1_reverse": "upstream_full"},
        }

    path = _write_policy_copy(tmp_path, "sparse-recipes.json", sparse)
    tables = load_policy_tables(path)
    mh1 = tables.artifact_recipes["mh1-host-bundle"]
    assert dict(policy_module._concrete_stage_variants(mh1)) == dict(
        MH1_DEFAULT_STAGE_VARIANTS
    )
    staged = tables.artifact_recipes["mace-staged"]
    assert dict(staged.stage_variants) == {"r1_reverse": "upstream_full"}
    concrete = policy_module._concrete_stage_variants(staged)
    expected = dict(MH0_DEFAULT_STAGE_VARIANTS)
    expected["r1_reverse"] = "upstream_full"
    assert dict(concrete) == expected


@pytest.mark.parametrize(
    ("name", "mutate", "message"),
    (
        (
            "recipe-unknown-field",
            lambda document: document["artifact_recipes"]["mh1-host-bundle"].update(
                renderer="cuda"
            ),
            r"unknown field\(s\) \['renderer'\]",
        ),
        (
            "recipe-missing-model",
            lambda document: document["artifact_recipes"]["mh1-host-bundle"].pop(
                "model_type"
            ),
            "must define a non-empty 'model_type'",
        ),
        (
            "recipe-incompatible-pipeline",
            lambda document: document["artifact_recipes"]["mh1-host-bundle"].update(
                pipeline="not-a-pipeline"
            ),
            "cannot apply to artifact recipe",
        ),
        (
            "recipe-unknown-stage",
            lambda document: document["artifact_recipes"]["mh1-host-bundle"][
                "stage_variants"
            ].update(not_a_stage="baseline"),
            "unknown stage\\(s\\) \\['not_a_stage'\\]",
        ),
        (
            "recipe-unknown-variant",
            lambda document: document["artifact_recipes"]["mh1-host-bundle"][
                "stage_variants"
            ].update(readout="does_not_exist"),
            "does not declare variant 'does_not_exist'",
        ),
        (
            "recipe-overrides-non-bundle",
            lambda document: document["artifact_recipes"]["mh1-whole-module"][
                "stage_variants"
            ].update(readout="baseline"),
            "has no stage registry",
        ),
        (
            "no-recipes",
            lambda document: document.pop("artifact_recipes"),
            "defines no artifact recipes table",
        ),
        (
            "cell-missing-profile",
            lambda document: _first_cell(
                document, lambda cell: cell["model_type"] == "MACE_Nonlinear"
            )["artifact_recipes"].pop("speed"),
            "must map every execution profile",
        ),
        (
            "cell-unknown-profile",
            lambda document: _first_cell(
                document, lambda cell: cell["model_type"] == "MACE_Nonlinear"
            )["artifact_recipes"].update(turbo="mh1-host-bundle"),
            "unknown execution profile",
        ),
        (
            "cell-unknown-recipe",
            lambda document: _first_cell(
                document, lambda cell: cell["model_type"] == "MACE_Nonlinear"
            )["artifact_recipes"].update(speed="missing-recipe"),
            "references unknown artifact recipe",
        ),
        (
            "cell-incompatible-recipe",
            lambda document: _first_cell(
                document, lambda cell: cell["model_type"] == "MACE_Nonlinear"
            )["artifact_recipes"].update(speed="mh0-whole-module"),
            "cannot apply to cell",
        ),
        (
            "cell-v2-stage-variants",
            lambda document: _first_cell(
                document, lambda cell: cell["model_type"] == "MACE_Nonlinear"
            ).update(stage_variants={"mh1": "stage-bundle-v4"}),
            r"unknown field\(s\) \['stage_variants'\]",
        ),
        (
            "promotion-v2-stage-variant",
            lambda document: document["promotions"]["mh1-host-whole-module"].update(
                stage_variant="stage-bundle-v4"
            ),
            r"unknown field\(s\) \['stage_variant'\]",
        ),
        (
            "promotion-unknown-profile",
            lambda document: document["promotions"]["mh1-host-whole-module"].update(
                execution_profile="turbo"
            ),
            "must declare execution_profile one of",
        ),
    ),
)
def test_recipe_and_cell_validation_rejects_unknown_shapes(
    tmp_path, name, mutate, message
):
    path = _write_policy_copy(tmp_path, f"{name}.json", mutate)
    with pytest.raises(SelectionPolicyError, match=message):
        load_policy_tables(path)


def test_every_cell_resolves_each_profile_to_its_own_recipe_and_map():
    tables = load_policy_tables()
    for key, cell in tables.cells.items():
        for profile in policy_module.EXECUTION_PROFILES:
            resolution = resolve_policy(
                key[0],
                key[1],
                key[2],
                property_set=key[3],
                size_regime=key[4],
                execution_profile=profile,
            )
            recipe = cell["artifact_recipes"][profile]
            assert resolution.artifact_recipe == recipe.id
            assert dict(resolution.stage_variants) == dict(
                policy_module._concrete_stage_variants(recipe)
            )


def test_explicit_stage_recipes_are_named_bundles_not_profile_defaults():
    """The staged artifact set is a separate explicit recipe path.

    Host MH1 cells promote the whole-module plugin; the bundle recipe is
    reachable only through an explicit stage request. Host, CUDA ``sm_120``,
    and HIP admit the staged baseline recipes explicitly, MACELES and
    MACEField included on their qualified targets. ``MACE_Polar`` declares
    the MH-1 backbone's bundle on the host and on both device backends, exactly
    as the MH-1 family does: the family has no cell whose profile could select
    a runtime route, and the staged target follows the loaded device.
    """

    from symmetrix.policy import concrete_stage_variants, explicit_stage_recipe

    assert explicit_stage_recipe("MACE", "host").id == "mh0-foundation-bundle"
    assert explicit_stage_recipe("MACE", "cuda").id == "mh0-foundation-bundle"
    assert explicit_stage_recipe("MACE", "hip").id == "mh0-foundation-bundle"
    for backend in ("host", "cuda", "hip"):
        les = explicit_stage_recipe("MACELES", backend)
        assert les.id == "mh0-les-foundation-bundle"
        assert les.model_type == "MACELES"
        assert les.pipeline == "bundle"
    for backend in ("host", "cuda", "hip"):
        field = explicit_stage_recipe("MACEField", backend)
        assert field.id == "macefield-foundation-bundle"
        assert field.model_type == "MACEField"
        assert field.pipeline == "bundle"
        macefield_variants = concrete_stage_variants(field)
        assert len(macefield_variants) == 9
        assert not set(macefield_variants) - set(
            concrete_stage_variants(explicit_stage_recipe("MACE", backend))
        )
    mh1 = explicit_stage_recipe("MACE_Nonlinear", "host")
    assert mh1.id == "mh1-host-bundle"
    assert mh1.pipeline == "bundle"
    assert explicit_stage_recipe("MACE_Nonlinear", "cuda").id == "mh1-host-bundle"
    assert explicit_stage_recipe("MACE_Nonlinear", "hip").id == "mh1-host-bundle"
    polar = explicit_stage_recipe("MACE_Polar", "host")
    assert polar.id == "polar-mh1-backbone-bundle"
    assert polar.pipeline == "bundle"
    assert explicit_stage_recipe("MACE_Polar", "cuda").id == (
        "polar-mh1-backbone-bundle"
    )
    assert explicit_stage_recipe("MACE_Polar", "hip").id == (
        "polar-mh1-backbone-bundle"
    )
    tables = load_policy_tables()
    assert dict(tables.explicit_stage_recipes) == {
        ("MACE", "host"): "mh0-foundation-bundle",
        ("MACE", "cuda"): "mh0-foundation-bundle",
        ("MACE", "hip"): "mh0-foundation-bundle",
        ("MACEField", "host"): "macefield-foundation-bundle",
        ("MACEField", "cuda"): "macefield-foundation-bundle",
        ("MACEField", "hip"): "macefield-foundation-bundle",
        ("MACELES", "host"): "mh0-les-foundation-bundle",
        ("MACELES", "cuda"): "mh0-les-foundation-bundle",
        ("MACELES", "hip"): "mh0-les-foundation-bundle",
        ("MACE_Nonlinear", "host"): "mh1-host-bundle",
        ("MACE_Nonlinear", "cuda"): "mh1-host-bundle",
        ("MACE_Nonlinear", "hip"): "mh1-host-bundle",
        ("MACE_Polar", "host"): "polar-mh1-backbone-bundle",
        ("MACE_Polar", "cuda"): "polar-mh1-backbone-bundle",
        ("MACE_Polar", "hip"): "polar-mh1-backbone-bundle",
    }
    # No cell's execution profile selects the bundle recipe.
    for cell in tables.cells.values():
        assert cell["pipeline"] != "bundle"
        assert all(
            recipe.pipeline != "bundle" for recipe in cell["artifact_recipes"].values()
        )


@pytest.mark.parametrize(
    ("model_type", "backend", "expected"),
    [
        ("MACE_Polar", "host", "polar-mh1-backbone-bundle"),
        ("MACE_Polar", "cuda", "polar-mh1-backbone-bundle"),
        ("MACE_Polar", "hip", "polar-mh1-backbone-bundle"),
        ("MACEField", "host", "macefield-foundation-bundle"),
        ("MACEField", "cuda", "macefield-foundation-bundle"),
        ("MACEField", "hip", "macefield-foundation-bundle"),
        ("MACELES", "host", "mh0-les-foundation-bundle"),
        ("MACELES", "cuda", "mh0-les-foundation-bundle"),
        ("MACELES", "hip", "mh0-les-foundation-bundle"),
    ],
)
def test_staged_recipe_union(model_type, backend, expected):
    """The table admits every staged family on host, CUDA, and HIP."""

    recipe = explicit_stage_recipe(model_type, backend)
    assert recipe is not None
    assert recipe.id == expected


def test_macefield_bundle_recipe_is_a_foundation_bundle():
    """MACEField's staged request is answered by its own foundation recipe."""

    from symmetrix.foundation_pipeline_stages import STAGE_ORDER
    from symmetrix.mh1_pipeline_stages import STAGES as MH1_STAGES
    from symmetrix.policy import (
        _RECIPE_PIPELINES,
        concrete_stage_variants,
        explicit_stage_recipe,
    )

    # The recipe-pipeline vocabulary names the artifact transport ("bundle");
    # the public execution switch value is "staged".
    assert "bundle" in _RECIPE_PIPELINES["MACEField"]
    recipe = explicit_stage_recipe("MACEField", "host")
    assert recipe.pipeline == "bundle"
    concrete = concrete_stage_variants(recipe)
    assert tuple(concrete) == tuple(STAGE_ORDER)
    # Foundation stages and MH1 slots share the r*/m* names; a genuinely
    # MH1-only slot proves the field recipe is a foundation bundle.
    assert "c0_forward" in MH1_STAGES
    assert "c0_forward" not in concrete


def test_loader_rejects_an_explicit_stage_recipe_that_is_not_a_bundle(tmp_path):
    def break_recipe(document):
        document["artifact_recipes"]["mh1-host-bundle"] = {
            "model_type": "MACE_Nonlinear",
            "pipeline": "whole-module",
            "stage_variants": {},
        }

    path = _write_policy_copy(tmp_path, "stage-not-bundle.json", break_recipe)
    with pytest.raises(SelectionPolicyError, match="explicit stage preparation"):
        load_policy_tables(path)


def test_loader_rejects_an_unknown_explicit_stage_recipe(tmp_path):
    def break_reference(document):
        document["artifact_recipes"].pop("mh1-host-bundle")

    path = _write_policy_copy(tmp_path, "stage-missing.json", break_reference)
    with pytest.raises(SelectionPolicyError, match="references unknown artifact"):
        load_policy_tables(path)


def test_loader_refuses_a_declared_backbone_with_no_admitting_cell(
    tmp_path, monkeypatch
):
    """A declared backbone grades its mounts: a cell-less family rests on it.

    ``MACE_Polar`` carries no policy cell of its own, so its staged
    admission is decided against the MH-1 backbone's whole-module cells.
    Naming a backbone that no cell admits must fail at load rather than admit
    a pinned backend by its explicit recipe alone.
    """

    monkeypatch.setattr(
        policy_module,
        "_STAGED_BACKBONE_CELL_MODEL_TYPES",
        {"MACELES": "MACE", "MACE_Polar": "MACE_HasNoCells"},
    )
    path = _write_policy_copy(tmp_path, "stage-backbone.json", lambda document: None)
    with pytest.raises(
        SelectionPolicyError, match="no admitting MACE_HasNoCells backbone cell"
    ):
        load_policy_tables(path)


def test_loader_admits_a_cell_less_family_that_declares_no_backbone(
    tmp_path, monkeypatch
):
    """The third branch: no cells and no declared backbone means recipe alone."""

    monkeypatch.setattr(
        policy_module, "_STAGED_BACKBONE_CELL_MODEL_TYPES", {"MACELES": "MACE"}
    )
    path = _write_policy_copy(tmp_path, "stage-no-backbone.json", lambda d: None)
    tables = load_policy_tables(path)
    assert dict(tables.explicit_stage_recipes)[("MACE_Polar", "host")] == (
        "polar-mh1-backbone-bundle"
    )


def test_loader_refuses_a_backbone_that_does_not_admit_the_backend(
    tmp_path, monkeypatch
):
    """A declared backbone decides the backend, not the explicit recipe.

    ``MACELES`` carries no policy cell, so an explicit ``MACELES``/``serial``
    entry is graded against the MACE backbone it mounts. That backbone's serial
    cells are ``not-applicable`` pipelines, so no wildcard cell admits the
    backend and the entry must be refused rather than admitted by its recipe.
    """

    monkeypatch.setattr(
        policy_module,
        "EXPLICIT_STAGE_RECIPES",
        {
            **policy_module.EXPLICIT_STAGE_RECIPES,
            ("MACELES", "serial"): "mh0-les-foundation-bundle",
        },
    )
    path = _write_policy_copy(tmp_path, "stage-serial.json", lambda document: None)
    with pytest.raises(
        SelectionPolicyError, match="no admitting MACE backbone cell for its backend"
    ):
        load_policy_tables(path)


def test_a_declared_backbone_admits_the_backend_and_keeps_the_recipe_identity(
    tmp_path,
):
    """``MACE_Polar``/``host`` passes through the MH-1 whole-module cell.

    The cell that admits it belongs to ``MACE_Nonlinear``; the selected entry
    still names the polar recipe, and the table keeps the declared order.
    """

    path = _write_policy_copy(tmp_path, "stage-polar.json", lambda document: None)
    tables = load_policy_tables(path)
    assert list(tables.explicit_stage_recipes.items()) == list(
        policy_module.EXPLICIT_STAGE_RECIPES.items()
    )
    assert tables.explicit_stage_recipes[("MACE_Polar", "host")] == (
        "polar-mh1-backbone-bundle"
    )
    assert tables.artifact_recipes["polar-mh1-backbone-bundle"].model_type == (
        "MACE_Polar"
    )
    assert tables.artifact_recipes["polar-mh1-backbone-bundle"].pipeline == "bundle"


def test_a_family_with_its_own_cells_is_graded_against_them(tmp_path, monkeypatch):
    """A family the cell table describes never falls back to a backbone.

    ``MACE`` has cells of its own, so an explicit ``MACE``/``serial`` entry is
    a typo in that table: its serial cells are ``not-applicable``, so no
    wildcard cell admits the backend and the load fails by name.
    """

    monkeypatch.setattr(
        policy_module,
        "EXPLICIT_STAGE_RECIPES",
        {
            **policy_module.EXPLICIT_STAGE_RECIPES,
            ("MACE", "serial"): "mh0-foundation-bundle",
        },
    )
    path = _write_policy_copy(tmp_path, "stage-own-cells.json", lambda d: None)
    with pytest.raises(
        SelectionPolicyError,
        match="no admitting wildcard cell for its backend",
    ):
        load_policy_tables(path)

"""Focused coverage for the staged surface a family entry declares.

A staged pipeline is resolved through the family registry like every other
family surface, so a consumer asks the entry for the staged declaration and
then resolves the options it accepts through the declared option table.  These
checks pin the two resolution points: an entry that declares no staged surface
names itself when a consumer asks for one, and an unknown option request names
both the request and the accepted option set.
"""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import pytest

import symmetrix
from symmetrix import family_registry
from symmetrix.staged_options import resolve_staged_options

STAGE_SEQUENCE = ("stage",)


def _declaration(**overrides) -> family_registry.StagedDeclaration:
    """Build a staged declaration whose symbols all name this module."""

    symbol = family_registry.Symbol(module=__name__, name="STAGE_SEQUENCE")
    fields = {
        "cursor_family": "synthetic",
        "stage_sequence": symbol,
        "stage_specs": symbol,
        "resolve_stage_set": symbol,
        "prepare_stage_artifact": symbol,
        "prepare_artifacts": symbol,
        "target_records": symbol,
        "options": (),
    }
    fields.update(overrides)
    return family_registry.StagedDeclaration(**fields)


def test_staged_of_names_the_family_when_the_entry_declares_none():
    entry = replace(next(iter(family_registry.declared_entries())), staged=None)
    with pytest.raises(family_registry.MissingCapabilityError) as excinfo:
        family_registry.staged_of(entry)
    assert entry.key in str(excinfo.value)


def test_staged_option_rejects_an_unknown_name_with_the_accepted_set():
    option = family_registry.StagedOption(
        name="tile_rows", default=0, validate=lambda value: int(value)
    )
    declaration = _declaration(options=(option,))
    with pytest.raises(ValueError) as excinfo:
        family_registry.staged_option(declaration, "tile_mode")
    assert "tile_rows" in str(excinfo.value)
    assert "tile_mode" in str(excinfo.value)


STAGED_FAMILY_KEYS = ("MACE", "MACE_Nonlinear", "MACE_Polar")


def _declared_entry(key: str) -> family_registry.FamilyEntry:
    """Return the shipped entry declared under ``key``."""

    return next(
        entry for entry in family_registry.declared_entries() if entry.key == key
    )


@pytest.mark.parametrize("key", STAGED_FAMILY_KEYS)
def test_every_staged_family_declares_its_cursor_family_and_options(key):
    staged = family_registry.staged_of(_declared_entry(key))
    assert staged.cursor_family in ("foundation", "mh1")
    assert staged.options
    for option in staged.options:
        assert option.alias is None or option.alias.startswith(("execution_", "mh1_"))


@pytest.mark.parametrize("key", STAGED_FAMILY_KEYS)
def test_every_staged_symbol_resolves_to_its_declared_attribute(key):
    staged = family_registry.staged_of(_declared_entry(key))
    symbols = (
        staged.stage_sequence,
        staged.stage_specs,
        staged.resolve_stage_set,
        staged.prepare_stage_artifact,
        staged.prepare_artifacts,
        staged.target_records,
    )
    for symbol in symbols:
        assert family_registry.resolve_symbol(symbol) is not None


@pytest.mark.parametrize("key", STAGED_FAMILY_KEYS)
def test_every_staged_stage_sequence_takes_the_model_data(key):
    staged = family_registry.staged_of(_declared_entry(key))
    stage_sequence = family_registry.resolve_symbol(staged.stage_sequence)
    assert stage_sequence({"num_interactions": 2})


@pytest.mark.parametrize("key", ["MACE_Nonlinear", "MACE_Polar"])
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_mh1_stage_sequence_agrees_with_header(key, depth):
    staged = family_registry.staged_of(_declared_entry(key))
    sequence = family_registry.resolve_symbol(staged.stage_sequence)
    header = {"num_interactions": depth}
    layers = {"interactions": [{} for _ in range(depth)]}
    assert len(sequence(header)) == 8 * depth + 1
    assert sequence(header) == sequence(layers) == sequence(header | layers)
    with pytest.raises(ValueError, match="num_interactions disagrees"):
        sequence(layers | {"num_interactions": depth % 3 + 1})


@pytest.mark.parametrize("key", STAGED_FAMILY_KEYS)
def test_every_staged_option_validates_its_declared_default(key):
    staged = family_registry.staged_of(_declared_entry(key))
    for option in staged.options:
        assert option.validate(option.default) == option.default


_MH0_ALIASES = (
    ("execution_mh0_state_policy", "state_policy"),
    ("execution_deterministic", "deterministic"),
)

_MH1_ALIASES = (
    ("mh1_pipeline_walk", "pipeline_walk"),
    ("execution_mh1_node_state_policy", "node_state_policy"),
    ("execution_mh1_node_arena_policy", "node_arena_policy"),
    ("execution_mh1_tile_mode", "tile_mode"),
    ("execution_mh1_tile_rows", "tile_rows"),
    ("execution_mh1_l0_route", "l0_route"),
    ("execution_mh1_scratch_budget_bytes", "scratch_budget_bytes"),
)


@pytest.mark.parametrize(("alias", "canonical"), _MH0_ALIASES)
def test_the_mh0_prefixed_keyword_names_its_table_entry(alias, canonical):
    staged = family_registry.staged_of(_declared_entry("MACE"))
    assert family_registry.staged_option(staged, canonical).alias == alias


@pytest.mark.parametrize("key", ("MACE_Nonlinear", "MACE_Polar"))
@pytest.mark.parametrize(("alias", "canonical"), _MH1_ALIASES)
def test_the_mh1_prefixed_keyword_names_its_table_entry(key, alias, canonical):
    staged = family_registry.staged_of(_declared_entry(key))
    assert family_registry.staged_option(staged, canonical).alias == alias


def test_mh0_admission_knobs_without_a_keyword_declare_no_alias():
    staged = family_registry.staged_of(_declared_entry("MACE"))
    for name in ("stage_variants", "compile_policy", "policy_cell"):
        assert family_registry.staged_option(staged, name).alias is None


@pytest.mark.parametrize("key", STAGED_FAMILY_KEYS)
def test_every_stage_specs_symbol_loads_a_registry_with_stage_specs(key):
    staged = family_registry.staged_of(_declared_entry(key))
    registry = family_registry.resolve_symbol(staged.stage_specs)()
    assert callable(registry.get_stage_spec)


def test_polar_shares_the_mh1_staged_declaration():
    mh1 = family_registry.staged_of(_declared_entry("MACE_Nonlinear"))
    polar = family_registry.staged_of(_declared_entry("MACE_Polar"))
    assert polar.cursor_family == mh1.cursor_family == "mh1"
    assert polar.options == mh1.options
    assert polar.stage_sequence == mh1.stage_sequence
    assert polar.stage_specs == mh1.stage_specs
    assert polar.resolve_stage_set == mh1.resolve_stage_set
    assert polar.prepare_stage_artifact == mh1.prepare_stage_artifact
    assert polar.prepare_artifacts == mh1.prepare_artifacts
    assert polar.target_records == mh1.target_records


def _mh0_entry() -> family_registry.FamilyEntry:
    """The shipped entry ordinary MH-0 models resolve to."""

    return _declared_entry("MACE")


def _mh1_entry() -> family_registry.FamilyEntry:
    """The shipped entry the nonlinear MH-1 models resolve to."""

    return _declared_entry("MACE_Nonlinear")


@pytest.mark.parametrize(
    ("entry_key", "alias", "canonical", "value"),
    [
        ("MACE", "execution_mh0_state_policy", "state_policy", "reuse-adjoints-v1"),
        ("MACE", "execution_deterministic", "deterministic", True),
        ("MACE_Nonlinear", "execution_mh1_tile_rows", "tile_rows", 64),
        ("MACE_Nonlinear", "execution_mh1_tile_mode", "tile_mode", "tiled"),
        ("MACE_Nonlinear", "execution_mh1_l0_route", "l0_route", "legacy"),
        (
            "MACE_Nonlinear",
            "execution_mh1_node_state_policy",
            "node_state_policy",
            "reuse-adjoints-v1",
        ),
        (
            "MACE_Nonlinear",
            "execution_mh1_node_arena_policy",
            "node_arena_policy",
            "capacity-v1",
        ),
        (
            "MACE_Nonlinear",
            "execution_mh1_scratch_budget_bytes",
            "scratch_budget_bytes",
            1024,
        ),
        ("MACE_Nonlinear", "mh1_pipeline_walk", "pipeline_walk", "python"),
    ],
)
def test_the_prefixed_keyword_resolves_to_its_table_entry(
    entry_key, alias, canonical, value
):
    entry = _declared_entry(entry_key)
    resolved = resolve_staged_options(entry, {canonical: value}, aliases={})
    with pytest.warns(DeprecationWarning) as record:
        legacy = resolve_staged_options(entry, None, aliases={alias: value})
    assert legacy[canonical] == resolved[canonical] == value
    assert len(record) == 1
    assert canonical in str(record[0].message)


def test_nothing_staged_resolves_every_declared_default():
    staged = family_registry.staged_of(_mh1_entry())
    resolved = resolve_staged_options(_mh1_entry(), None, aliases={})
    assert resolved == {option.name: option.default for option in staged.options}


def test_an_mh1_only_key_on_an_mh0_model_is_a_named_error():
    with pytest.raises(ValueError) as excinfo:
        resolve_staged_options(_mh0_entry(), {"tile_rows": 64}, aliases={})
    assert "family 'mace' declares" in str(excinfo.value)
    assert "tile_rows" in str(excinfo.value)


def test_a_non_mapping_request_is_a_named_error():
    with pytest.raises(ValueError, match="execution_staged must be a mapping"):
        resolve_staged_options(_mh0_entry(), ["state_policy"], aliases={})


def test_an_alias_from_another_family_is_a_named_error():
    with pytest.raises(ValueError) as excinfo:
        resolve_staged_options(
            _mh0_entry(), None, aliases={"execution_mh1_tile_rows": 64}
        )
    assert "family 'mace' declares" in str(excinfo.value)
    assert "execution_mh1_tile_rows" in str(excinfo.value)


def test_a_canonical_key_and_its_deprecated_alias_conflict():
    with pytest.raises(ValueError, match="both"):
        resolve_staged_options(
            _mh1_entry(),
            {"tile_rows": 64},
            aliases={"execution_mh1_tile_rows": 64},
        )


# The complete set of staged configuration spellings that predate the family
# option table: nine ``Symmetrix`` keywords and five ``Pipeline`` keywords.  A
# tenth spelling belongs in the option table, not in a signature.
LEGACY_STAGED_KEYWORDS = frozenset(
    {
        "execution_mh0_state_policy",
        "execution_mh1_node_state_policy",
        "execution_mh1_node_arena_policy",
        "execution_mh1_tile_mode",
        "execution_mh1_tile_rows",
        "execution_mh1_l0_route",
        "execution_mh1_scratch_budget_bytes",
        "execution_deterministic",
        "mh1_pipeline_walk",
        "mh0_state_policy",
        "mh1_node_state_policy",
        "mh1_tile_mode",
        "mh1_tile_rows",
        "mh1_l0_route",
    }
)

_CALCULATOR_STAGED_KEYWORDS = frozenset(
    {
        "execution_mh0_state_policy",
        "execution_mh1_node_state_policy",
        "execution_mh1_node_arena_policy",
        "execution_mh1_tile_mode",
        "execution_mh1_tile_rows",
        "execution_mh1_l0_route",
        "execution_mh1_scratch_budget_bytes",
        "execution_deterministic",
        "mh1_pipeline_walk",
    }
)

_PIPELINE_STAGED_KEYWORDS = frozenset(
    {
        "mh0_state_policy",
        "mh1_node_state_policy",
        "mh1_tile_mode",
        "mh1_tile_rows",
        "mh1_l0_route",
    }
)

# A staged spelling is recognized by its prefix, not by the option table, so a
# new keyword cannot hide by declaring no option.  ``execution_profile``,
# ``execution_pipeline``, and ``execution_staged`` are calculator surfaces that
# are not staged options; ``execution_pipeline`` is unchanged by this surface.
_CALCULATOR_PREFIXES = ("execution_", "mh1_pipeline_")
_NON_STAGED_CALCULATOR_KEYWORDS = frozenset(
    {"execution_profile", "execution_pipeline", "execution_staged"}
)
_PIPELINE_PREFIXES = ("mh0_", "mh1_")


def _init_arguments(module: Path, class_name: str) -> set[str]:
    """Return every parameter name on ``class_name.__init__``."""

    tree = ast.parse(module.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    arguments = item.args
                    return {
                        argument.arg
                        for argument in (
                            *arguments.posonlyargs,
                            *arguments.args,
                            *arguments.kwonlyargs,
                        )
                    }
            raise AssertionError(f"{class_name} declares no __init__")
    raise AssertionError(f"{module} declares no class {class_name}")


def _staged_spellings(names: set[str], prefixes: tuple[str, ...]) -> set[str]:
    return {name for name in names if name.startswith(prefixes)}


def _difference(found: set[str], frozen: frozenset[str]) -> dict[str, list[str]]:
    return {"unfrozen": sorted(found - frozen), "missing": sorted(frozen - found)}


def _kwargs_staged_spellings(module: Path) -> set[str]:
    """Return the prefixed spellings consumed through literal ``kwargs`` keys.

    Scans ``kwargs.pop("...")``, ``kwargs.get("...")``, and ``kwargs["..."]``
    call and subscript nodes, so a tenth prefixed keyword consumed through
    ``**kwargs`` cannot hide from the signature gate the way a computed key
    or another mapping name still can.
    """

    tree = ast.parse(module.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("pop", "get")
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "kwargs"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            found.add(node.args[0].value)
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "kwargs"
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            found.add(node.slice.value)
    return _staged_spellings(found, _CALCULATOR_PREFIXES)


def test_no_new_family_prefixed_staged_keyword_is_added():
    """Freeze the staged configuration spellings at the aliases that exist.

    The staged surface is one mapping per object: ``execution_staged`` on the
    calculator and ``staged`` on the development ``Pipeline``, resolved
    through the option table its family entry declares.  The prefixed keywords
    that predate that table survive only as deprecated aliases, so a new knob
    is a table key and never a tenth spelling; this gate reads both signatures
    with ``ast`` and fails on any prefixed parameter the frozen set does not
    name.  It also scans the calculator for prefixed spellings consumed
    through literal ``kwargs`` keys, closing the hole where a tenth keyword
    bypasses the signature through ``**kwargs``; the known limit is that only
    the ``kwargs`` name and literal string keys are matched, so a computed
    key or a differently named mapping still escapes the scan.  The
    comparison is exact in both directions: a frozen name that left
    a signature fails too, so deleting an alias, renaming a class, or scanning
    the wrong signature cannot satisfy the gate.  The set is frozen so the
    option table, the deprecation table, and the two signatures have to move
    together.
    """

    source_root = Path(symmetrix.__file__).parent
    calculator = _init_arguments(source_root / "calculator.py", "Symmetrix")
    pipeline = _init_arguments(source_root / "pipeline.py", "Pipeline")

    assert "execution_staged" in calculator
    assert "staged" in pipeline
    assert LEGACY_STAGED_KEYWORDS == (
        _CALCULATOR_STAGED_KEYWORDS | _PIPELINE_STAGED_KEYWORDS
    )

    found_calculator = _staged_spellings(
        calculator - _NON_STAGED_CALCULATOR_KEYWORDS, _CALCULATOR_PREFIXES
    )
    assert found_calculator == _CALCULATOR_STAGED_KEYWORDS, _difference(
        found_calculator, _CALCULATOR_STAGED_KEYWORDS
    )

    assert not _kwargs_staged_spellings(source_root / "calculator.py")

    found_pipeline = _staged_spellings(pipeline, _PIPELINE_PREFIXES)
    assert found_pipeline == _PIPELINE_STAGED_KEYWORDS, _difference(
        found_pipeline, _PIPELINE_STAGED_KEYWORDS
    )

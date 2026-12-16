"""Semantic stage-source identity and the one excluded metadata block.

The native source identity is the only stage-artifact identity: the key is the
SHA-256 of the exact generated source bytes with at most one delimited
metadata block removed. These tests pin the removal byte-for-byte, prove that
metadata-only changes preserve the key, prove that every semantic field
changes it, and reject malformed, nested, multiple, and misplaced blocks.

The metadata block is query-only. Its ``symmetrix_stage_metadata_v1`` host and
CUDA constants are emitted inside the marked block; a compiled host module is
queried through ``ctypes`` to prove the constants exist and carry the values,
while CUDA emission is pinned textually because querying it needs a device.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import shutil
import subprocess

import pytest
import symmetrix

BEGIN = "// SYMMETRIX_STAGE_METADATA_BEGIN"
END = "// SYMMETRIX_STAGE_METADATA_END"
METADATA_SYMBOL = "symmetrix_stage_metadata_v1"
MANIFEST_FORMAT = "symmetrix-stage-source-manifest/1"

SEMANTIC = (
    "// generated stage probe\n"
    'extern "C" int symmetrix_stage_probe_v1() { return 7; }\n'
)

METADATA = {
    "package_version": "0.2.0",
    "compilation_date": "2026-11-22",
    "compiler": "clang 22.1.3",
    "source_revision": "bff94d28ab5ff892e5c388be279ea92b32c53fd9",
}


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _identity(source: str) -> dict[str, object]:
    return symmetrix._stage_source_identity(source)


def test_information_names_one_source_identity_format():
    information = symmetrix._stage_source_information()
    assert information["manifest_format"] == MANIFEST_FORMAT
    assert information["metadata_symbol"] == METADATA_SYMBOL
    assert information["metadata_begin"] == BEGIN
    assert information["metadata_end"] == END


def test_metadata_block_removal_is_byte_exact():
    full = symmetrix._stage_append_metadata(SEMANTIC, METADATA, "host")
    assert full.startswith(SEMANTIC)
    assert full.count(BEGIN) == 1
    assert full.count(END) == 1
    assert f"\n{BEGIN}\n" in full
    assert f"\n{END}\n" in full
    assert full.rstrip().endswith(END)

    semantic = symmetrix._stage_source_semantic_source(full)
    assert semantic == SEMANTIC
    del semantic

    identity = _identity(full)
    assert identity["stage_key"] == _sha256(SEMANTIC)
    assert identity["semantic_size"] == len(SEMANTIC.encode("utf-8"))
    assert identity["full_sha256"] == _sha256(full)


def test_source_without_a_metadata_block_hashes_its_exact_bytes():
    identity = _identity(SEMANTIC)
    assert identity["stage_key"] == _sha256(SEMANTIC)
    assert identity["semantic_size"] == len(SEMANTIC.encode("utf-8"))
    assert identity["full_sha256"] == _sha256(SEMANTIC)


def test_metadata_only_changes_preserve_the_stage_key():
    first = symmetrix._stage_append_metadata(SEMANTIC, METADATA, "host")
    second = symmetrix._stage_append_metadata(
        SEMANTIC,
        {
            **METADATA,
            "package_version": "9.9.9",
            "compilation_date": "2030-01-01",
            "compiler": "another compiler",
        },
        "host",
    )
    first_identity = _identity(first)
    second_identity = _identity(second)
    assert first_identity["stage_key"] == second_identity["stage_key"]
    assert first_identity["semantic_size"] == second_identity["semantic_size"]
    assert first_identity["full_sha256"] != second_identity["full_sha256"]


@pytest.mark.parametrize(
    "malformed",
    [
        pytest.param(
            SEMANTIC + f"{BEGIN}\nint nested_a;\n{BEGIN}\nint nested_b;\n{END}\n",
            id="nested",
        ),
        pytest.param(
            SEMANTIC + f"{BEGIN}\nint unterminated;\n",
            id="unterminated",
        ),
        pytest.param(
            SEMANTIC + f"{BEGIN}\nint one;\n{END}\n{BEGIN}\nint two;\n{END}\n",
            id="multiple",
        ),
        pytest.param(
            SEMANTIC + f"{BEGIN}\nint middle;\n{END}\nint trailing;\n",
            id="misplaced",
        ),
        pytest.param(
            SEMANTIC + f"{END}\n",
            id="stray-end",
        ),
        pytest.param(
            SEMANTIC + f"{BEGIN} not-a-own-line\nint value;\n{END}\n",
            id="begin-with-trailer",
        ),
        pytest.param(
            SEMANTIC + f"  {BEGIN}\nint value;\n{END}\n",
            id="indented-begin",
        ),
        pytest.param(
            SEMANTIC + f'{BEGIN}\nconst char* text = "{END}";\n{END}\n',
            id="marker-in-string",
        ),
    ],
)
def test_malformed_metadata_blocks_are_rejected(malformed):
    with pytest.raises(ValueError):
        symmetrix._stage_source_semantic_source(malformed)
    with pytest.raises(ValueError):
        _identity(malformed)
    # A generation attempt never accepts a source that already carries a
    # marker, so a second block can never be appended.
    with pytest.raises(ValueError):
        symmetrix._stage_append_metadata(malformed, METADATA, "host")


def test_metadata_requires_an_object_of_scalar_values():
    with pytest.raises(ValueError):
        symmetrix._stage_append_metadata(SEMANTIC, {"nested": {"value": 1}}, "host")
    with pytest.raises(ValueError):
        symmetrix._stage_append_metadata(SEMANTIC, {"nested": [1, 2]}, "host")
    with pytest.raises(ValueError):
        symmetrix._stage_append_metadata(SEMANTIC, {"bad-key": "value"}, "host")
    with pytest.raises(ValueError):
        symmetrix._stage_append_metadata(SEMANTIC, {"1bad": "value"}, "host")
    with pytest.raises(ValueError):
        symmetrix._stage_append_metadata(SEMANTIC, METADATA, "sm_bad")
    with pytest.raises(ValueError):
        symmetrix._stage_append_metadata(SEMANTIC, {"note": BEGIN}, "host")


def test_block_round_trips_a_source_without_a_trailing_newline():
    source = "int probe() { return 7; }"
    full = symmetrix._stage_append_metadata(source, METADATA, "host")
    assert symmetrix._stage_source_semantic_source(full) == source
    assert _identity(full)["semantic_size"] == len(source.encode("utf-8"))
    assert _identity(full)["stage_key"] == _sha256(source)


def test_metadata_symbols_are_inside_the_marked_block_for_both_targets():
    host = symmetrix._stage_append_metadata(SEMANTIC, METADATA, "host")
    device = symmetrix._stage_append_metadata(SEMANTIC, METADATA, "sm_120")
    assert f'extern "C" char {METADATA_SYMBOL}[] = ' in host
    assert f'extern "C" __device__ __constant__ char {METADATA_SYMBOL}[] = ' in device
    for source in (host, device):
        body = source.split(f"{BEGIN}\n", 1)[1].split(f"\n{END}\n", 1)[0]
        assert METADATA_SYMBOL in body
        assert "symmetrix_stage_metadata_v1_package_version" in body
        assert "symmetrix_stage_metadata_v1_compiler" in body
        # Identity-bearing symbols are never in the excluded block.
        assert "symmetrix_stage_compile" not in body
        assert "symmetrix_foundation_stage" not in body
        assert "symmetrix_mh1_stage" not in body


@pytest.mark.skipif(
    shutil.which("c++") is None and shutil.which("g++") is None,
    reason="querying host metadata constants needs a host C++ compiler",
)
def test_host_metadata_constants_are_queryable(tmp_path):
    metadata = {
        "package_version": "0.2.0",
        "build_count": 3,
        "ratio": 0.25,
        "enabled": True,
    }
    source = symmetrix._stage_append_metadata(SEMANTIC, metadata, "host")
    path = tmp_path / "metadata_probe.cpp"
    path.write_text(source, encoding="utf-8")
    library = tmp_path / "metadata_probe.so"
    compiler = shutil.which("c++") or shutil.which("g++")
    assert compiler is not None
    subprocess.run(
        [compiler, "-std=c++20", "-shared", "-fPIC", str(path), "-o", str(library)],
        check=True,
        capture_output=True,
    )
    module = ctypes.CDLL(str(library))

    def text(symbol: str) -> bytes:
        raw = (ctypes.c_char * 4096).in_dll(module, symbol)
        return raw.value

    aggregate = json.loads(text(METADATA_SYMBOL))
    assert aggregate == metadata
    assert text(f"{METADATA_SYMBOL}_package_version") == b"0.2.0"
    assert ctypes.c_longlong.in_dll(module, f"{METADATA_SYMBOL}_build_count").value == 3
    assert ctypes.c_double.in_dll(module, f"{METADATA_SYMBOL}_ratio").value == 0.25
    assert ctypes.c_int.in_dll(module, f"{METADATA_SYMBOL}_enabled").value == 1


def test_metadata_is_not_an_identity_input():
    # Two full sources with equal semantic bytes and different metadata share
    # the stage key even through the metadata-block removal path.
    first = symmetrix._stage_append_metadata(SEMANTIC, METADATA, "host")
    second = symmetrix._stage_append_metadata(
        SEMANTIC, {"package_version": "other"}, "host"
    )
    assert _identity(first)["stage_key"] == _identity(second)["stage_key"]
    assert _identity(first)["semantic_size"] == _identity(second)["semantic_size"]


def test_marked_block_content_is_strictly_query_only():
    """Every declaration must be the generated constant for the aggregate."""

    full = symmetrix._stage_append_metadata(SEMANTIC, METADATA, "host")
    tampered = [
        full.replace(
            '\\"package_version\\":\\"0.2.0\\"',
            '\\"package_version\\":\\"9.9.9\\"',
            1,
        ),
        full.replace('= "0.2.0";', '= "9.9.9";', 1),
        full.replace(f"{BEGIN}\n", f"{BEGIN}\nint evil() {{ return 0; }}\n", 1),
        full.replace(f"\n{END}\n", f"\nint trailing_evil = 1;\n{END}\n", 1),
        full.replace(f"\n{END}\n", f"\n// excluded comment\n{END}\n", 1),
    ]
    for body in tampered:
        with pytest.raises(ValueError):
            symmetrix._stage_source_semantic_source(body)
        with pytest.raises(ValueError):
            _identity(body)

    # Identical semantic bytes with different executable text in the block:
    # neither may produce a stage key.
    first = full.replace(f"{BEGIN}\n", f"{BEGIN}\nint evil_a() {{ return 0; }}\n", 1)
    second = full.replace(f"{BEGIN}\n", f"{BEGIN}\nint evil_b() {{ return 1; }}\n", 1)
    assert first.split(f"{BEGIN}\n")[0] == second.split(f"{BEGIN}\n")[0]
    for body in (first, second):
        with pytest.raises(ValueError):
            _identity(body)


@pytest.mark.parametrize("key", ["class", "_Bad", "a__b"])
def test_metadata_keys_must_not_be_keywords_or_reserved(key):
    with pytest.raises(ValueError):
        symmetrix._stage_append_metadata(SEMANTIC, {key: "value"}, "host")


@pytest.mark.skipif(
    shutil.which("c++") is None and shutil.which("g++") is None,
    reason="querying host metadata constants needs a host C++ compiler",
)
def test_unsigned_metadata_max_round_trips(tmp_path):
    maximum = 2**64 - 1
    source = symmetrix._stage_append_metadata(
        SEMANTIC, {"max_unsigned": maximum}, "host"
    )
    path = tmp_path / "unsigned_probe.cpp"
    path.write_text(source, encoding="utf-8")
    library = tmp_path / "unsigned_probe.so"
    compiler = shutil.which("c++") or shutil.which("g++")
    assert compiler is not None
    subprocess.run(
        [compiler, "-std=c++20", "-shared", "-fPIC", str(path), "-o", str(library)],
        check=True,
        capture_output=True,
    )
    module = ctypes.CDLL(str(library))
    raw = (ctypes.c_char * 4096).in_dll(module, METADATA_SYMBOL).value
    assert json.loads(raw)["max_unsigned"] == maximum
    assert (
        ctypes.c_ulonglong.in_dll(module, f"{METADATA_SYMBOL}_max_unsigned").value
        == maximum
    )

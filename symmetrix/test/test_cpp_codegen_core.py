"""Canonical-JSON float digits against CPython's ``repr``.

Canonical JSON feeds every JIT cache key, stage fingerprint and model digest,
so its float text has to match ``repr`` byte for byte. The digit search moved
from a ``snprintf``+``strtod`` probe to ``std::to_chars``, which is what this
module pins: the contract is the CPython text, and
``_codegen_canonical_json_reference`` (the retired probe) is kept as a second
digit source for the ordinary values where the two searches agree.
"""

import json
import random
import struct

import pytest
import symmetrix

# The notation boundaries (`decpt <= -4`, `decpt > 16`) and the extremes of the
# double range, where a wrong digit search shows up as a lost round trip.
CORPUS = [
    0.0,
    -0.0,
    1e-4,
    9.999999999999999e-5,
    1e16,
    9.999999999999999e15,
    5e-324,
    2**-1074,
    2.2250738585072014e-308,
    0.1,
    0.3,
    1 / 3,
    1.7976931348623157e308,
]

# The value the pre-`to_chars` build spelled with a seventeenth digit:
# `7.1746481373430634e-43`, where CPython prints `7.174648137343064e-43`. Its
# exact decimal is 7.1746481373430634031...e-43, so `%.16g` rounds down to
# `...063e-43` and that decimal no longer round-trips - the prefix search falls
# through to `%.17g`. Row `h0_forward` of the 5,000-atom export digests this
# value, which is why that row's model digest moved when the digit source did.
ROUNDED_PREFIX_TRAP = 2.0**-140


def _random_floats(count, seed=20261202):
    """`count` finite doubles from uniformly random bit patterns."""

    rng = random.Random(seed)
    values = []
    while len(values) < count:
        value = struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0]
        if value == value and abs(value) != float("inf"):
            values.append(value)
    return values


def test_canonical_float_text_is_cpython_repr():
    for value in CORPUS + [ROUNDED_PREFIX_TRAP, -ROUNDED_PREFIX_TRAP]:
        assert (
            symmetrix._codegen_canonical_json([value]) == "[" + repr(value) + "]"
        ), value


def test_canonical_float_digits_round_trip_bitwise():
    floats = CORPUS + [ROUNDED_PREFIX_TRAP] + _random_floats(20000)
    values = [[value] for value in floats]
    text = symmetrix._codegen_canonical_json(values)
    assert json.loads(text) == values


def test_canonical_float_digits_match_the_retired_probe_on_ordinary_values():
    """Outside the prefix-search blind spot, the digit search did not change."""

    floats = [
        value
        for value in CORPUS + _random_floats(20000)
        if value not in {ROUNDED_PREFIX_TRAP, -ROUNDED_PREFIX_TRAP}
    ]
    values = [[value] for value in floats]
    assert symmetrix._codegen_canonical_json(
        values
    ) == symmetrix._codegen_canonical_json_reference(values)


@pytest.mark.parametrize("value", [ROUNDED_PREFIX_TRAP, -ROUNDED_PREFIX_TRAP])
def test_the_trap_value_keeps_cpython_text(value):
    """The value whose text moved, pinned on its own.

    A cache written by the pre-`to_chars` build carries a different digest for
    any row containing it; the text itself is now CPython's.
    """

    assert symmetrix._codegen_canonical_json([value]) == "[" + repr(value) + "]"


def test_random_corpus_text_is_cpython_repr():
    """Shortest text for values the hand-written corpus never reaches.

    A round trip alone accepts a longer or differently rounded spelling; only
    the text comparison pins CPython's digit choice across the float space.
    """

    for value in _random_floats(500):
        assert (
            symmetrix._codegen_canonical_json([value]) == "[" + repr(value) + "]"
        ), value


def test_the_reference_digit_source_survives_array_recursion():
    """The retained probe stays reachable through a nested array.

    The parity test wraps every value in one array; an array recursion that
    dropped the selected digit source would run production against itself and
    never exercise the probe at all.
    """

    assert (
        symmetrix._codegen_canonical_json_reference([[ROUNDED_PREFIX_TRAP]])
        == "[[7.1746481373430634e-43]]"
    )
    assert symmetrix._codegen_canonical_json([[ROUNDED_PREFIX_TRAP]]) == (
        "[[" + repr(ROUNDED_PREFIX_TRAP) + "]]"
    )

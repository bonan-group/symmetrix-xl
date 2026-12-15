"""External proof that density_adjoint from the h-stage reverse is correct.

The h-stage reverse emits one ``density_adjoint[node]`` per node, which the
r-stage reverse multiplies by the spline density derivative to produce a force
contribution.  The staged node-program and monolithic bodies share the same
helper functions, so a parity test between them cannot catch a wrong formula
(both sides produce the same generated text).  This test provides an *external*
comparison for the per-node density adjoint.

Oracles
-------
The Python reference walk tests below compare ``density_adjoint`` with a
central-difference Richardson extrapolation of the total energy.  The Python
reference walk is *float32* -- its artifacts and its payloads are float32,
and each per-node energy contribution is a float32 scalar widened into the
float64 total -- so the perturbation-induced energy difference is pinned at
~2e-6 and does *not* shrink with the step.  The total energy itself resolves
far finer (~3e-8: its differences are exact multiples of 2.980232e-08, and a
5.364418e-07 difference was expressed at step 4e-4); the pinned offset is a
property of the walk, not of the energy's resolution.  The central difference
therefore divides a step-independent offset by 2*step, so the steps have to
put the response (2 * step * |dE/ddensity|) well above that offset; the
steps and the band are derived from the measurements recorded at
``_FD_STEPS``.

The direct-stage tests (device and host) cannot use that oracle: the emitted
node program pins its product tree to the sequential fp32 tree
(``tree_product_core.hpp``) and spells the pin ``__fmul_rn``/``__fadd_rn``,
which CUDA declares for ``float`` only. A device stage compiled with
``using Scalar = double`` therefore evaluates the tree in float32, so a finite
difference of ``sum(layer_output)`` is quantised at float32 resolution and
cannot resolve the analytic adjoint at any step. Those tests use the
upstream-MACE harness (``mh1_density_oracle_harness.py``) as the oracle:
upstream's own gate and autograd over the arena's linear layers and product
tree, with the density normalization in upstream's shape but algebraically
the staged program's folded spelling.  The harness certifies the density
path's formula and gradient as the emitter spells them; the reduction's
``1/alpha`` fold is not visible to it and is certified by
``test_mh1_density_oracle_independence.py``.  The FD stays a printed
diagnostic there.

Gate: ``density_adjoint`` is produced by M2.3 code that is new.  A wrong
formula would corrupt forces silently; a correct adjoint is a hard requirement
before the M2.3 fusion (S2) may proceed.

Fault-injection check
---------------------
Before trusting a green result, we confirm the test *can* red: scaling
``density_adjoint`` by 2.0 or sign-flipping it must fail the tolerance check.
The direct-stage cases run that gate on the oracle path they actually assert
(scaled and sign-flipped analytic adjoints must be rejected by the harness
comparison); the Python reference walk keeps its own finite-difference
gates.

Host-only: the walk tests use the Python walk (CPU backend required).
Beta requirement: the standard fixture model has ``beta == 0`` (gated), which
makes ``density_adjoint`` trivially zero.  The test patches both layer betas to
the official checkpoint values (0.0788 / 0.0624), matching
``mh1_stage_set_utils.DENSITY_BETAS``.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from mh1_stage_set_utils import prepare_mh1_stage_set

from symmetrix.mh1_pipeline_walk import (
    Mh1WalkPreparation,
    walk_forward,
    walk_reverse,
)

from test_mh1_pipeline_forward import (
    _graph,
    walk_case,  # noqa: F401
)
from test_mh1_pipeline_reverse import _reverse_graph_state
import test_mh1_node_program_stage_parity as node_parity
from mh1_density_oracle_harness import build_harness
from mh1_density_oracle_harness import linear_forward as harness_linear_forward

TEST_DIRECTORY = Path(__file__).resolve().parent

# Official checkpoint betas (omat_pbe): same values as mh1_stage_set_utils.
DENSITY_BETAS = (0.0788, 0.0624)

# Central-difference step sizes and Richardson tolerance.
#
# The Python reference walk is float32: each per-node energy contribution is
# a float32 scalar widened into the float64 total, and two perturbed runs
# whose densities differ by a small step produce total energies that differ
# by a *pinned* ~2e-6 regardless of the step.  The total energy itself is
# not the limit -- it resolves ~3e-8 (its differences are exact multiples of
# 2.980232e-08, and a 5.364418e-07 difference was expressed at step 4e-4) --
# but the pinned offset is: the central difference divides it by 2*step, so
# the finite-difference error at small steps is ~2e-6/(2h).  The true
# response is 2 * step * |dE/ddensity|; |dE/ddensity| is 1.12e-04 ... 3.34e-04
# across the covered and fault nodes (9.2762372e-07 at layer 1 / node 255),
# so ~1.4e-4 is a representative magnitude and not a floor: a step below
# ~0.01 puts the response below the pinned offset and the estimate is noise,
# not a derivative.
#
# Measured on this fixture (Python reference walk, layer 0, node 157 -- the
# node with the largest adjoint, |analytic| = -3.335105e-04):
#
#   step     d(sum E)/d(density)   ratio to the analytic adjoint
#   1.0e-3   -9.834766e-04         2.95    <- below the pinned offset: noise
#   2.0e-3   -5.736947e-04         1.72    <- below the pinned offset: noise
#   4.0e-3   -2.607703e-04         0.78    <- below the pinned offset: noise
#   1.6e-2   -2.626330e-04         0.79
#   3.2e-2   -3.371388e-04         1.01
#   6.4e-2   -3.324822e-04         1.00
#   2.5e-1   -3.330112e-04         1.00
#   5.0e-1   -3.321767e-04         1.00
#   1.0e+0   -3.326535e-04         1.00
#
# The old step pair (2e-3, 4e-3) sat entirely below the pinned offset: its
# two estimates were the *same* noise level at different steps, and the
# Richardson extrapolation of that noise produced the spurious "factor of
# two" (-6.780028e-04 against the analytic -3.335105e-04).  The steps below
# put the response ~35x above the offset.
#
# These steps drive the perturbed density negative (layer 0's densities are
# 0.1613 ... 0.2189, so a -0.5 step lands at -0.3387 ... -0.2811).  That is
# harmless here, and the measurement is the step sweep above: it holds at
# -3.32e-04 (ratio 1.00 to the analytic adjoint) from step 0.25 to 1.0 on
# the Python reference walk.  The divisor is not what keeps it there: with
# alpha = 20 and beta = DENSITY_BETAS[0] = 0.0788, alpha + beta * density
# moves by 0.197% / 0.394% across one central-difference pair at step
# 0.25 / 0.5 (0.417% over the whole perturbed range), so the Richardson
# extrapolation rests on the response being linear in the density, not on
# a divisor that stands still.
_FD_STEPS = (2.5e-1, 5.0e-1)

# Richardson band on the Python reference walk.  Measured |analytic -
# Richardson| with the steps above, over the eight (layer, node) cases the
# correctness test covers: 1.227212e-09 ... 1.281170e-06 (the worst at layer
# 1 / node 170).  The band is 1e-5, 7.8x the worst measurement and 100x
# tighter than the 1e-3 band it replaces.
#
# A factor-of-two fault is 1.1e-04 ... 2.4e-04 at seven of the eight
# covered nodes (layer 0: 1.4546e-04 / 1.2098e-04 / 1.1255e-04 / 1.5894e-04;
# layer 1: 2.3568e-04 / 1.9537e-04 / 1.8825e-04), i.e. 11x ... 24x above the
# band, so the band itself rejects it there.  At layer 1 / node 255 the 2x
# error is 1.2592e-06, below the band: that node's response (9.2762372e-07)
# never rises above the pinned offset, so its finite difference cannot
# resolve a 2x fault (the file docstring discloses it).  The fault gates
# therefore use the per-layer argmax node -- layer 0 / node 157 (error
# 2.212376e-07) and layer 1 / node 12 (error 2.462281e-07) -- and the
# layer-1 argmax node is the coverage for layer 1's last node.
_FD_BAND = 1.0e-5

# Nodes under test: a small spread covering first, last, and two interior nodes.
_NODE_FRACTIONS = (0.0, 0.33, 0.67, 1.0)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def density_fd_case(walk_case, tmp_path_factory):
    """Model with nonzero betas, records, preparation — CPU-only."""

    if str(TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(TEST_DIRECTORY))
    from test_mh1_pipeline_forward import _backend

    if _backend() != "cpu":
        pytest.skip("density adjoint FD requires the host (CPU) backend")

    data = copy.deepcopy(walk_case["data"])
    for layer, beta in enumerate(DENSITY_BETAS):
        data["interactions"][layer]["beta"] = beta

    cache_root = tmp_path_factory.mktemp("mh1-density-fd-cache")
    cache_root.chmod(0o700)
    prepared = prepare_mh1_stage_set(data, target="host", cache_root=str(cache_root))
    records = {stage: dict(rec) for stage, rec in prepared["stages"].items()}
    return {
        "data": data,
        "records": records,
        "layouts": walk_case["layouts"],
        "preparation": Mh1WalkPreparation(data),
        "evaluator": walk_case["evaluator"],
    }


@pytest.fixture(scope="module")
def density_fd_pair(density_fd_case, walk_case):
    """One forward+reverse pair on the density-beta model, multiblock graph."""

    graph = _graph("multiblock", 1024, 256)
    graph_state = _reverse_graph_state(walk_case, graph)
    case = density_fd_case
    forward = walk_forward(
        graph_state,
        case["data"],
        case["records"],
        case["layouts"],
        preparation=case["preparation"],
    )
    reverse = walk_reverse(
        graph_state,
        case["data"],
        case["records"],
        forward,
        preparation=case["preparation"],
    )
    return {
        "graph_state": graph_state,
        "forward": forward,
        "reverse": reverse,
        "case": density_fd_case,
        "num_nodes": graph["num_nodes"],
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _energy_with_density_delta(density_fd_pair, layer, delta):
    """Total energy after adding ``delta`` to layer ``layer``'s density."""

    pair = density_fd_pair
    case = pair["case"]
    graph_state = pair["graph_state"]
    fwd = walk_forward(
        graph_state,
        case["data"],
        case["records"],
        case["layouts"],
        preparation=case["preparation"],
        density_deltas={layer: delta},
    )
    return float(np.sum(np.asarray(fwd["energies"], dtype=np.float64)))


def _central_fd(density_fd_pair, layer, node_index, step):
    """Central-difference estimate d(sum E)/d(density[layer][node])."""

    num_nodes = density_fd_pair["num_nodes"]
    delta_plus = np.zeros(num_nodes, dtype=np.float32)
    delta_plus[node_index] = step
    delta_minus = np.zeros(num_nodes, dtype=np.float32)
    delta_minus[node_index] = -step
    e_plus = _energy_with_density_delta(density_fd_pair, layer, delta_plus)
    e_minus = _energy_with_density_delta(density_fd_pair, layer, delta_minus)
    return (e_plus - e_minus) / (2.0 * step)


def _richardson(density_fd_pair, layer, node_index):
    """Richardson extrapolation; return (d1, d2, richardson)."""

    d1 = _central_fd(density_fd_pair, layer, node_index, _FD_STEPS[0])
    d2 = _central_fd(density_fd_pair, layer, node_index, _FD_STEPS[1])
    richardson = (4.0 * d1 - d2) / 3.0
    return d1, d2, richardson


def _density_adjoint(density_fd_pair, layer):
    """The density_adjoint array for one layer from the reverse states."""

    for state in density_fd_pair["reverse"]["states"]:
        if state["layer"] == layer:
            return np.asarray(state["density_adjoint"], dtype=np.float64)
    raise KeyError(f"no reverse state for layer {layer}")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layer", (0, 1))
@pytest.mark.parametrize("node_fraction", _NODE_FRACTIONS)
def test_density_adjoint_matches_fd(density_fd_pair, layer, node_fraction):
    """Analytic density_adjoint matches the Richardson FD of the total energy.

    Ruling scope: density_adjoint[layer][node] == d(sum E)/d(density[node]).

    The band is the Python reference walk's own float32 resolution, measured
    at ``_FD_BAND``: the perturbation-induced energy difference is pinned at
    ~2e-6 and does not shrink with the step, so a node whose adjoint is of
    that order (layer 1's last node, |adj| ~ 9.28e-07) is only checked to
    the band's resolution.  The fault-injection gates below cover those
    layers through their largest-magnitude node.
    """

    num_nodes = density_fd_pair["num_nodes"]
    node = int(node_fraction * (num_nodes - 1))
    adjoint = _density_adjoint(density_fd_pair, layer)
    analytic = float(adjoint[node])

    d1, d2, richardson = _richardson(density_fd_pair, layer, node)
    error = abs(analytic - richardson)

    print(
        f"MH1_DENSITY_ADJOINT_FD layer={layer} node={node} "
        f"analytic={analytic:.8g} d1={d1:.8g} d2={d2:.8g} "
        f"richardson={richardson:.8g} error={error:.4e} band={_FD_BAND}",
        flush=True,
    )
    assert error <= _FD_BAND, (
        f"density_adjoint layer={layer} node={node} is NOT the gradient: "
        f"analytic={analytic:.17g}, richardson={richardson:.17g}, "
        f"d1={d1:.17g}, d2={d2:.17g}, error={error:.6e}, band={_FD_BAND}"
    )


@pytest.mark.parametrize("layer", (0, 1))
def test_density_adjoint_fd_detects_scaled_fault(density_fd_pair, layer):
    """A density_adjoint scaled by 2 fails the FD check (fault-injection gate).

    Proves the test is capable of catching a wrong adjoint; a green
    test_density_adjoint_matches_fd is only meaningful once this reddens.
    """

    adjoint = _density_adjoint(density_fd_pair, layer)
    # Use the node with the largest adjoint magnitude so the fault is detectable
    # even when most nodes have small density_adjoint values.
    node = int(np.argmax(np.abs(adjoint)))
    analytic_wrong = float(adjoint[node]) * 2.0  # deliberately wrong

    _, _, richardson = _richardson(density_fd_pair, layer, node)
    error = abs(analytic_wrong - richardson)

    # For a 2x fault, error ~ |adjoint[node]|.  The guard is relative to the
    # adjoint itself (0.4x its magnitude at the max node) and never below the
    # correctness band, so the fault has to be rejected by the same
    # tolerance the correctness test uses.
    threshold = max(0.4 * abs(float(adjoint[node])), _FD_BAND)
    assert threshold > 0.0 and error > threshold, (
        f"fault injection did NOT fail for layer={layer} node={node}: "
        f"wrong_analytic={analytic_wrong:.8g}, richardson={richardson:.8g}, "
        f"error={error:.6e} <= threshold={threshold:.6e} "
        f"(max(0.4 * |adj|, band={_FD_BAND:.1e})). "
        "The density path may be inactive (check that beta != 0 for this layer)."
    )


@pytest.mark.parametrize("layer", (0, 1))
def test_density_adjoint_fd_detects_sign_flip_fault(density_fd_pair, layer):
    """A sign-flipped density_adjoint also fails (second fault-injection gate)."""

    adjoint = _density_adjoint(density_fd_pair, layer)
    # Use the node with the largest adjoint magnitude (most detectable fault).
    node = int(np.argmax(np.abs(adjoint)))
    analytic_wrong = -float(adjoint[node])  # sign-flipped

    _, _, richardson = _richardson(density_fd_pair, layer, node)
    error = abs(analytic_wrong - richardson)

    # For a sign-flip fault, error ~ 2x|adjoint[node]|.  Relative guard as
    # above, floored by the correctness band.
    threshold = max(0.4 * abs(float(adjoint[node])), _FD_BAND)
    assert threshold > 0.0 and error > threshold, (
        f"sign-flip fault injection did NOT fail for layer={layer} node={node}: "
        f"wrong_analytic={analytic_wrong:.8g}, richardson={richardson:.8g}, "
        f"error={error:.6e} <= threshold={threshold:.6e} "
        f"(max(0.4 * |adj|, band={_FD_BAND:.1e})). "
        "The density path may be inactive (check that beta != 0 for this layer)."
    )


def test_density_adjoint_is_nonzero_for_nonzero_beta(density_fd_pair):
    """Both layers' density_adjoint must be nonzero when beta != 0.

    Verifies that the beta patch took effect and the density path is live.
    """

    for layer in (0, 1):
        adjoint = _density_adjoint(density_fd_pair, layer)
        assert np.any(adjoint != 0.0), (
            f"density_adjoint for layer {layer} is all-zero despite "
            f"beta={DENSITY_BETAS[layer]} != 0; the density path is inactive."
        )


def test_m43_factored_h0_density_adjoint_matches_central_difference(
    walk_case, tmp_path
):
    """The factored retained-seam density adjoint is an external FD gradient."""

    from symmetrix.mh1_pipeline_walk import (
        launch_l0_node_forward,
        launch_l0_node_reverse,
        launch_l0_radial_forward,
    )
    from symmetrix.mh1_pipeline_artifact import prepare_mh1_pipeline_stage_artifact
    from test_mh1_radial_stage_parity import _factored_case

    data = copy.deepcopy(walk_case["data"])
    data["interactions"][0]["beta"] = DENSITY_BETAS[0]
    prepared, graph, harmonics = _factored_case(data, [0, 1])
    r0 = prepare_mh1_pipeline_stage_artifact(
        data, "r0_forward", target="host", cache_root=str(tmp_path / "r0")
    )
    h0 = prepare_mh1_pipeline_stage_artifact(
        data, "h0_forward", target="host", cache_root=str(tmp_path / "h0f")
    )
    h0_reverse = prepare_mh1_pipeline_stage_artifact(
        data, "h0_reverse", target="host", cache_root=str(tmp_path / "h0r")
    )
    launch_l0_radial_forward(r0, graph, harmonics, prepared)
    pack, tensors, tables = node_parity._m4_h0_stage_inputs(
        data, prepared, graph, "float32"
    )
    kwargs = {
        "up": tables["up"],
        "node_species": tables["species"],
        "h0_residual": tables["residual"],
        "h0_residual_width": tables["residual_width"],
        "h0_skip_rows": tables["skip"][tables["species"]],
    }
    _up, base_output, retained_pre_gate, retained_interaction = launch_l0_node_forward(
        h0, pack, tensors, prepared, **kwargs
    )
    rng = np.random.default_rng(4320)
    tensors["layer_output_adjoint"] = np.ascontiguousarray(
        rng.standard_normal(base_output.size), dtype=np.float32
    )
    _previous, _message, _up_adjoint, analytic, _dphi0 = launch_l0_node_reverse(
        h0_reverse,
        pack,
        tensors,
        prepared,
        tables["up"],
        retained_pre_gate,
        retained_interaction,
        node_species=tables["species"],
        h0_residual=tables["residual"],
        h0_residual_width=tables["residual_width"],
    )
    # The analytic route remains FP32. Evaluate the external difference in
    # FP64 so output-roundoff / step does not dominate near-zero adjoints.
    fd_prepared, fd_graph, fd_harmonics = _factored_case(
        data, [0, 1], precision="float64"
    )
    r0_fd = prepare_mh1_pipeline_stage_artifact(
        data,
        "r0_forward",
        target="host",
        cache_root=str(tmp_path / "r0-fd"),
        precision="float64",
    )
    h0_fd = prepare_mh1_pipeline_stage_artifact(
        data,
        "h0_forward",
        target="host",
        cache_root=str(tmp_path / "h0f-fd"),
        precision="float64",
    )
    launch_l0_radial_forward(r0_fd, fd_graph, fd_harmonics, fd_prepared)
    fd_pack, fd_tensors, fd_tables = node_parity._m4_h0_stage_inputs(
        data, fd_prepared, fd_graph, "float64"
    )
    fd_kwargs = {
        "up": fd_tables["up"],
        "node_species": fd_tables["species"],
        "h0_residual": fd_tables["residual"],
        "h0_residual_width": fd_tables["residual_width"],
        "h0_skip_rows": fd_tables["skip"][fd_tables["species"]],
    }
    fd_tensors["layer_output_adjoint"] = np.asarray(
        tensors["layer_output_adjoint"], dtype=np.float64
    )
    fd_base_density = fd_prepared["density"].copy()
    step = 1.0e-4
    numerical = np.zeros(fd_base_density.size, dtype=np.float64)
    for node in range(fd_base_density.size):
        energies = []
        for sign in (-1.0, 1.0):
            fd_tensors["node_density"] = fd_base_density.copy()
            fd_tensors["node_density"][node] += sign * step
            _up, output, _pre_gate, _interaction = launch_l0_node_forward(
                h0_fd, fd_pack, fd_tensors, fd_prepared, **fd_kwargs
            )
            energies.append(float(np.dot(output, fd_tensors["layer_output_adjoint"])))
        numerical[node] = (energies[1] - energies[0]) / (2 * step)
    np.testing.assert_allclose(analytic, numerical, rtol=3e-3, atol=3e-4)


_DEVICE_FD_STEPS = (1.0e-4, 5.0e-5)

# Relative tolerance of the analytic density adjoint against the upstream
# harness, scaled per node by max(|harness|, 1e-6 * max|harness|). Measured
# over the four device and two host cases, six nodes each:
#
#   host   h0_reverse / linear_1    7.16582e-15  (double product tree)
#   host   h1_reverse / linear_1    1.90718e-15
#   device h0_reverse / linear_1    3.59e-07   (pinned fp32 product tree)
#   device h1_reverse / linear_1    1.84e-07
#   device h0_reverse / linear_res  1.74e-07
#
# The host route is exact to double round-off, so the analytic adjoint is the
# gradient of the compiled forward; the device residual is the product tree's
# fp32 pinning and nothing else. 5e-6 leaves ~14x margin over the worst
# measurement.
#
# The discriminating power of this tolerance does not rest on the host
# finite-difference gates: this file's own fault-injection gates scale the
# analytic adjoint by 2 and sign-flip it and require *this* comparison to
# reject both -- the inline asserts in `_density_adjoint_case` and
# `test_harness_comparison_rejects_a_wrong_density_adjoint`. A wrong formula
# moves the adjoint by O(1) relative -- the scaled fault is a 100% relative
# error and the sign-flipped one 200% -- while the measured residual is
# 3.6e-07 at worst, so the gates fire ~10^5 times above the tolerance.
#
_TORCH_RELATIVE_TOLERANCE = 5.0e-6

# Forward-agreement bounds between the upstream harness and the compiled
# stage's arenas. The interaction output is the last density-dependent
# arena before the product tree, so it is comparable at double resolution on
# both routes. The layer output passes through the tree: the host tree runs
# in double, the device tree is pinned to the sequential fp32 tree
# (``tree_product_core.hpp``), so the device's layer output carries float32
# resolution and is compared at the same bound as the adjoint.
_FORWARD_INTERACTION_TOLERANCE = 1.0e-9
_FORWARD_LAYER_TOLERANCE = {"host": 1.0e-9, "device": 5.0e-6}


# ---------------------------------------------------------------------------
# Torch autograd oracle
# ---------------------------------------------------------------------------
#
# The device product tree is pinned to the sequential fp32 tree
# (``tree_product_core.hpp`` ``tree_pinning``), and on device that pin is
# spelled ``__fmul_rn``/``__fadd_rn``, which CUDA declares for ``float`` only.
# A stage compiled with ``using Scalar = double`` therefore narrows every tree
# operand to float and widens the result back, so ``layer_output`` carries
# float32 resolution however the payload, the artifacts and the walk are
# projected.  A finite difference of ``sum(layer_output)`` is quantised at
# that resolution and cannot resolve the analytic adjoint below ~1e-4
# relative at any step; it is kept below as a bracketing diagnostic only.
#
# The oracle is the upstream-MACE harness
# (``mh1_density_oracle_harness.py``): torch autograd over upstream's own
# gated nonlinearity applied to the arena's linear layers and product tree,
# with the density normalization in upstream's shape -- the residual added
# after the divide -- but algebraically the staged program's folded
# spelling, because the ``alpha`` in front of the row cancels against the
# arena's own scalars.  The gradient is derived by autograd, so it is
# independent of the rendered reverse bodies and of the FD noise floor.
# The harness therefore certifies the density path's formula and gradient
# *as the emitter spells them*.  A wrongly folded ``linear_1`` or a wrong
# ``beta/alpha`` moves the harness and the compiled stage together, so the
# reduction's ``1/alpha`` fold is certified separately by
# ``test_mh1_density_oracle_independence.py``, not here.


def _device_biased_linear_case(data, stage, biased_linear="linear_1"):
    """Add one linear's bias segment and construct deterministic FP64 inputs.

    The arena is synthetic (``node_parity._synthetic_tensors``: random
    weights, arena ``alpha`` 0.903 and ``density_scale`` 1.26 at layer 0,
    against 20.0 and 0.00394 in production), not the production pair that
    ``test_mh1_density_oracle_independence.py`` certifies against upstream's
    own parameters.  The inserted bias carries no ``1/alpha`` fold on either
    side; production never exercises it, because the reduction refuses an
    interaction-linear bias.
    """
    layer = int(node_parity.get_stage_spec(stage).layer)
    payload = node_parity._node_program_render_payload(
        data, layer, with_product_tree=True, precision="float64"
    )
    payload_linear = payload["node_program"]["linears"][biased_linear]
    segments = {
        segment["name"]: segment
        for segment in payload_linear["runtime_parameters"]["segments"]
    }
    pack = node_parity._node_layers_of(data, layer)
    # The compiled stage is rendered from this FP64 payload, so its baked
    # product-tree coefficients are the FP64 ones. `_node_layers_of` builds the
    # host pack from the default FP32 projection, which differs from them by
    # 1.93e-8 relative; the harness below has to differentiate the tree
    # the stage actually evaluates.
    pack["product_tree"]["coefficients"] = [
        float(value) for value in payload["product_tree"]["coefficients"]
    ]
    linear = pack["linears"][biased_linear]
    bias_count = sum(
        int(block["multiplicity"])
        for block in linear["output_blocks"]
        if int(block["l"]) == 0
    )
    assert bias_count > 0
    bias_offset = int(linear["mask_offset"])
    tensors = node_parity._synthetic_tensors(
        np.random.default_rng(181), pack, num_nodes=6
    )
    assert int(linear["bias_count"]) == 0
    assert segments["bias"]["count"] == 0

    # Insert bias immediately before the output mask and shift every later
    # packed segment exactly as the renderer's runtime layout requires.
    segments["bias"]["count"] = bias_count
    segments["output_mask"]["offset"] += bias_count
    payload_linear["runtime_parameters"]["parameter_count"] += bias_count
    linear["bias_count"] = bias_count
    linear["bias_offset"] = bias_offset
    linear["mask_offset"] += bias_count
    linear["parameter_count"] += bias_count
    for other in [*pack["linears"].values(), pack["product_linear"]]:
        if other is linear:
            continue
        for field in ("weight_offset", "bias_offset", "mask_offset"):
            if other[field] >= bias_offset:
                other[field] += bias_count
    pack["normalization_offset"] += bias_count
    pack["parameter_count"] += bias_count

    bias = np.linspace(-0.75, 1.25, bias_count, dtype=np.float64)
    tensors["parameters"] = np.insert(tensors["parameters"], bias_offset, bias).astype(
        np.float64
    )
    for packed_linear in [*pack["linears"].values(), pack["product_linear"]]:
        tensors["parameters"][
            int(packed_linear["mask_offset"]) : int(packed_linear["mask_offset"])
            + int(packed_linear["mask_count"])
        ] = 1.0
    pack["parameters"] = tensors["parameters"]
    pack["product_parameters"] = tensors["product_parameters"]
    return payload, pack, node_parity._float64_tensors(tensors)


def _density_adjoint_case(
    tmp_path,
    monkeypatch,
    stage,
    biased_linear="linear_1",
    *,
    route="device",
    residual_inside_division=False,
):
    """``d(sum(layer_output))/d(node_density)`` against the upstream harness.

    The production device walk creates density inside its r stage and has no
    perturbation hook. Rather than change the production ABI, this helper
    uses the existing test-only direct-stage harness to inject
    ``node_density`` between the r-produced inputs and h forward. All other
    inputs are fixed. The energy functional is ``sum(layer_output)``, so its
    output adjoint is one.

    The oracle is the upstream-MACE harness (see the section above); the
    analytic phased and monolithic h reverse entries are compared with it. The Richardson finite difference is computed and printed as a
    diagnostic only: it differentiates a forward whose product tree is pinned
    to fp32 arithmetic, so its resolution floor is far above the analytic
    adjoint's own error.

    Only launch and packing helpers come from the node-program parity module;
    its analytic reverse reference is deliberately not used as an oracle.
    """
    node_parity._mace()
    symmetrix = node_parity._native()
    build = symmetrix._backend_build_info()
    if route == "device":
        if str(build["backend"]) != "cuda" or str(build["architecture"]) != "sm120":
            pytest.skip("device density adjoint requires the SM120 CUDA backend")
    elif str(build["backend"]) != "cpu":
        pytest.skip("host density adjoint requires the CPU backend")
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()

    from test_mh1 import _make_generalized_mh1

    model, data = _make_generalized_mh1(node_parity.QUALIFIED_SHAPE)
    model_path = tmp_path / "model.json"
    model_path.write_text(json.dumps(data, separators=(",", ":")))
    payload, pack, tensors = _device_biased_linear_case(data, stage, biased_linear)
    layer = int(node_parity.get_stage_spec(stage).layer)
    forward_stage = stage.replace("reverse", "forward")

    def synthetic_payload(_data, actual_layer, **_kwargs):
        assert actual_layer == layer
        return payload

    monkeypatch.setattr(
        "symmetrix.mh1_pipeline_stages._node_program_render_payload",
        synthetic_payload,
    )
    monkeypatch.setattr(node_parity, "_node_program_render_payload", synthetic_payload)
    if route == "device":
        evaluator = symmetrix.MACENonlinearKokkosFloat(str(model_path))
        try:
            records = {
                name: node_parity.prepare_mh1_pipeline_stage_artifact(
                    data,
                    name,
                    target="sm_120",
                    cache_root=str(tmp_path / name),
                    evaluator=evaluator,
                    precision="float64",
                )
                for name in (forward_stage, stage)
            }
        finally:
            del evaluator
    else:
        records = {
            name: node_parity.prepare_mh1_pipeline_stage_artifact(
                data,
                name,
                target="host",
                cache_root=str(tmp_path / name),
                precision="float64",
            )
            for name in (forward_stage, stage)
        }

    def forward(current_tensors):
        if route == "device":
            up, phased, _ = node_parity._run_device_forward_pair(
                records[forward_stage],
                forward_stage,
                pack,
                current_tensors,
                precision="float64",
            )
            return up, phased
        up, layer_output, pre_gate, interaction_output, _keeps = (
            node_parity._run_float64_forward_stage(
                records[forward_stage], pack, current_tensors
            )
        )
        return up, {
            "layer_output": layer_output,
            "pre_gate": pre_gate,
            "interaction_output": interaction_output,
        }

    up, forward_result = forward(tensors)
    output = np.asarray(forward_result["layer_output"], dtype=np.float64)
    tensors["layer_output_adjoint"] = np.ones_like(output)
    if route == "device":
        phased, monolithic = node_parity._run_device_reverse_pair(
            records[stage],
            stage,
            pack,
            tensors,
            up,
            forward_result["pre_gate"],
            forward_result["interaction_output"],
            precision="float64",
        )
        phased_adjoint = np.asarray(phased["density_adjoint"], dtype=np.float64)
        monolithic_adjoint = np.asarray(monolithic["density_adjoint"], dtype=np.float64)
    else:
        _message, _up, density_adjoint, _previous, _keeps = (
            node_parity._run_float64_reverse_stage(
                records[stage],
                pack,
                tensors,
                up,
                forward_result["pre_gate"],
                forward_result["interaction_output"],
            )
        )
        phased_adjoint = np.asarray(density_adjoint, dtype=np.float64)
        monolithic_adjoint = phased_adjoint

    num_nodes = int(tensors["num_nodes"])
    up_width = int(pack["linears"]["linear_up"]["output_dimension"])
    species = np.asarray(tensors["node_species"], dtype=np.int64)
    if layer == 0:
        h0 = node_parity._h0_tables(pack, tensors, dtype=np.float64)
        up_rows = np.asarray(h0["up"], dtype=np.float64).reshape(num_nodes, up_width)
        extent = node_parity._h0_l0_extent(pack, "linear_res")
        residual_rows = np.asarray(h0["residual"], dtype=np.float64)[species][
            :, :extent
        ]
    else:
        up_rows = node_parity._gather_lmajor(
            np.asarray(up, dtype=np.float64),
            pack["linears"]["linear_up"]["output_blocks"],
            num_nodes,
            up_width,
        )
        residual_rows = (
            harness_linear_forward(
                pack["linears"]["linear_res"], tensors["parameters"], up_rows
            )
            .detach()
            .numpy()
        )

    # The oracle is the upstream-MACE harness (see the section above):
    # upstream's own gate and autograd over the arena's own linear layers
    # and product tree, with the density normalization in upstream's shape
    # but algebraically the emitter's folded spelling.  The ``1/alpha`` fold
    # itself is certified by ``test_mh1_density_oracle_independence.py``.
    harness = build_harness(model, layer, pack, parameters=tensors["parameters"])
    messages = node_parity._gather_lmajor(
        np.asarray(tensors["messages"], dtype=np.float64),
        pack["linears"]["linear_1"]["input_blocks"],
        num_nodes,
        int(pack["linears"]["linear_1"]["input_dimension"]),
    )
    density = np.asarray(tensors["node_density"], dtype=np.float64)
    oracle = harness.density_adjoint(
        messages,
        density,
        residual_rows,
        species,
        residual_inside_division=residual_inside_division,
    )
    harness_adjoint = oracle["density_adjoint"].numpy()

    # The harness has to be the same function as the compiled stage, or its
    # gradient is not an oracle for the stage's adjoint. The interaction row
    # is the last density-dependent arena before the pinned product tree, so
    # it is comparable at double resolution on both routes; the layer output
    # passes through the tree, which the device pins to fp32.
    interaction_dimension = int(pack["linears"]["linear_2"]["output_dimension"])
    output_dimension = int(pack["product"]["output_dimension"])
    harness_interaction_arena = node_parity._scatter_lmajor(
        oracle["interaction_output"].numpy(),
        pack["linears"]["linear_2"]["output_blocks"],
        interaction_dimension,
    )
    harness_layer_arena = node_parity._scatter_lmajor(
        oracle["layer_output"].numpy(),
        pack["product_linear"]["output_blocks"],
        output_dimension,
    )
    stage_interaction_arena = np.asarray(
        forward_result["interaction_output"], dtype=np.float64
    ).reshape(-1)
    stage_layer_arena = np.asarray(
        forward_result["layer_output"], dtype=np.float64
    ).reshape(-1)
    interaction_scale = max(1.0, float(np.max(np.abs(harness_interaction_arena))))
    np.testing.assert_allclose(
        stage_interaction_arena,
        harness_interaction_arena,
        rtol=1.0e-9,
        atol=1.0e-9 * interaction_scale,
        err_msg=(
            f"{stage} upstream harness is not the compiled forward; "
            "its gradient cannot serve as the density-adjoint oracle"
        ),
    )
    layer_scale = max(1.0, float(np.max(np.abs(harness_layer_arena))))
    layer_tolerance = _FORWARD_LAYER_TOLERANCE[route]
    np.testing.assert_allclose(
        stage_layer_arena,
        harness_layer_arena,
        rtol=layer_tolerance,
        atol=layer_tolerance * layer_scale,
        err_msg=(
            f"{stage} upstream harness layer output is not the compiled "
            "forward; its gradient cannot serve as the density-adjoint oracle"
        ),
    )
    forward_agreement = float(
        np.max(np.abs(stage_interaction_arena - harness_interaction_arena))
        / interaction_scale
    )
    layer_agreement = float(
        np.max(np.abs(stage_layer_arena - harness_layer_arena)) / layer_scale
    )
    print(
        f"MH1_DENSITY_ADJOINT route={route} stage={stage} arm={biased_linear} "
        f"forward_agreement={forward_agreement:.3e} "
        f"layer_agreement={layer_agreement:.3e}",
        flush=True,
    )

    def energy(density):
        perturbed = dict(tensors)
        perturbed["node_density"] = density
        _, result = forward(perturbed)
        return float(np.asarray(result["layer_output"], dtype=np.float64).sum())

    base_density = np.asarray(tensors["node_density"], dtype=np.float64)
    richardson = np.empty(num_nodes, dtype=np.float64)
    coarse = np.empty(num_nodes, dtype=np.float64)
    fine = np.empty(num_nodes, dtype=np.float64)
    for node in range(num_nodes):
        for index, step in enumerate(_DEVICE_FD_STEPS):
            plus = base_density.copy()
            minus = base_density.copy()
            plus[node] += step
            minus[node] -= step
            estimate = (energy(plus) - energy(minus)) / (2.0 * step)
            if index == 0:
                coarse[node] = estimate
            else:
                fine[node] = estimate
        richardson[node] = (4.0 * fine[node] - coarse[node]) / 3.0

    scale = float(np.max(np.abs(harness_adjoint)))
    denominator = np.maximum(np.abs(harness_adjoint), 1.0e-6 * max(scale, 1.0e-300))
    phased_error = np.abs(phased_adjoint - harness_adjoint) / denominator
    monolithic_error = np.abs(monolithic_adjoint - harness_adjoint) / denominator
    fd_error = np.abs(phased_adjoint - richardson) / denominator
    for node in range(num_nodes):
        print(
            f"MH1_DENSITY_ADJOINT route={route} stage={stage} node={node} "
            f"harness={harness_adjoint[node]:.17g} "
            f"phased={phased_adjoint[node]:.17g} "
            f"monolithic={monolithic_adjoint[node]:.17g} "
            f"harness_relative_error="
            f"{max(phased_error[node], monolithic_error[node]):.6g} "
            f"fd_coarse={coarse[node]:.17g} fd_fine={fine[node]:.17g} "
            f"richardson={richardson[node]:.17g} "
            f"fd_relative_error={fd_error[node]:.6g}",
            flush=True,
        )
    # Can-red gate on the oracle path itself: the same comparison this case
    # asserts has to reject a wrong adjoint. The host finite-difference gates
    # exercise a different route and are not relied on here.
    fault_scale = float(np.max(np.abs(harness_adjoint)))
    fault_denominator = np.maximum(
        np.abs(harness_adjoint), 1.0e-6 * max(fault_scale, 1.0e-300)
    )
    scaled_fault_error = float(
        np.max(np.abs(phased_adjoint - 2.0 * harness_adjoint) / fault_denominator)
    )
    flipped_fault_error = float(
        np.max(np.abs(phased_adjoint + harness_adjoint) / fault_denominator)
    )
    assert scaled_fault_error > _TORCH_RELATIVE_TOLERANCE, (
        f"{stage} the scaled-adjoint fault was not rejected by the harness "
        f"comparison: relative error {scaled_fault_error:.6g} is not above "
        f"{_TORCH_RELATIVE_TOLERANCE:.1e}"
    )
    assert flipped_fault_error > _TORCH_RELATIVE_TOLERANCE, (
        f"{stage} the sign-flipped-adjoint fault was not rejected by the "
        f"harness comparison: relative error {flipped_fault_error:.6g} is not "
        f"above {_TORCH_RELATIVE_TOLERANCE:.1e}"
    )

    max_error = max(float(np.max(phased_error)), float(np.max(monolithic_error)))
    print(
        f"MH1_DENSITY_ADJOINT route={route} stage={stage} arm={biased_linear} "
        f"max_harness_relative_error={max_error:.6g} "
        f"max_fd_relative_error={float(np.max(fd_error)):.6g} "
        f"tolerance={_TORCH_RELATIVE_TOLERANCE:.1e}",
        flush=True,
    )
    return {
        "stage": stage,
        "biased_linear": biased_linear,
        "route": route,
        "pack": pack,
        "records": records,
        "phased": phased_adjoint,
        "monolithic": monolithic_adjoint,
        "harness": harness_adjoint,
        "richardson": richardson,
        "max_error": max_error,
        "max_fd_error": float(np.max(fd_error)),
        "scaled_fault_error": scaled_fault_error,
        "flipped_fault_error": flipped_fault_error,
    }


def _assert_matches_torch(result):
    assert result["max_error"] < _TORCH_RELATIVE_TOLERANCE, (
        f"{result['stage']} density_adjoint is not "
        f"d(sum(layer_output))/d(density): "
        f"max relative error {result['max_error']:.6g} against the upstream "
        f"MACE harness; phased={result['phased']}; "
        f"monolithic={result['monolithic']}; harness={result['harness']}"
    )
    # Second, independent oracle: the Richardson FD of sum(layer_output) must
    # follow the analytic adjoint.  With the FP64 product tree intact the
    # measured worst max_fd_error over the four cases is 1.17e-9 at the
    # current steps; the float32 product tree (the defect this guards)
    # measured 1.49e-2 .. 5.24e-2.  The 1e-6 bound leaves three orders of
    # margin over the measurement and sits four orders below that failure.
    assert result["max_fd_error"] < 1.0e-6, (
        f"{result['stage']} density_adjoint does not follow its Richardson "
        f"finite difference: max_fd_relative_error "
        f"{result['max_fd_error']:.6g} >= 1e-6 (measured 1.17e-9 with the "
        "FP64 product tree; the float32 tree gave 1.49e-2 .. 5.24e-2)"
    )


@pytest.mark.parametrize("route", ("host", "device"))
def test_harness_comparison_rejects_a_wrong_density_adjoint(
    tmp_path, monkeypatch, route
):
    """The oracle path can red: a scaled or sign-flipped adjoint is rejected.

    The primary oracle is the upstream-MACE harness comparison, so the
    fault-injection gate has to run on that path: scaling the compiled
    analytic adjoint by two and sign-flipping it must both be rejected by
    the comparison the passing tests assert. The host finite-difference
    gates exercise a different route and are not relied on here.
    """
    result = _density_adjoint_case(tmp_path, monkeypatch, "h0_reverse", route=route)
    assert result["scaled_fault_error"] > _TORCH_RELATIVE_TOLERANCE
    assert result["flipped_fault_error"] > _TORCH_RELATIVE_TOLERANCE
    print(
        f"MH1_DENSITY_ADJOINT route={route} scaled_fault_error="
        f"{result['scaled_fault_error']:.6g} "
        f"flipped_fault_error={result['flipped_fault_error']:.6g}",
        flush=True,
    )


@pytest.mark.parametrize("route", ("host", "device"))
def test_harness_comparison_rejects_a_residual_inside_the_division(
    tmp_path, monkeypatch, route
):
    """The forward cross-check can red: the residual inside the divide is rejected.

    Upstream's own order is the divide first and the residual after it (the
    order is pinned to upstream's source by ``test_mh1_density_oracle_independence.py``), and
    the harness states it that way.  A stage that put the residual inside the
    divide would therefore not reproduce the harness's forward, and the
    cross-check the passing tests rely on rejects that spelling -- so the
    density path's *placement* of the residual is covered, not just its
    derivative.
    """
    with pytest.raises(AssertionError, match="not the compiled forward"):
        _density_adjoint_case(
            tmp_path,
            monkeypatch,
            "h0_reverse",
            route=route,
            residual_inside_division=True,
        )


def _upstream_harness_inputs(stage="h0_reverse"):
    """The upstream harness and its inputs, without the compiled stage."""

    node_parity._mace()
    from test_mh1 import _make_generalized_mh1

    model, data = _make_generalized_mh1(node_parity.QUALIFIED_SHAPE)
    layer = int(node_parity.get_stage_spec(stage).layer)
    _payload, pack, tensors = _device_biased_linear_case(data, stage, "linear_1")
    num_nodes = int(tensors["num_nodes"])
    species = np.asarray(tensors["node_species"], dtype=np.int64)
    if layer == 0:
        h0 = node_parity._h0_tables(pack, tensors, dtype=np.float64)
        extent = node_parity._h0_l0_extent(pack, "linear_res")
        residual_rows = np.asarray(h0["residual"], dtype=np.float64)[species][
            :, :extent
        ]
    else:
        residual_rows = np.zeros((num_nodes, 0), dtype=np.float64)
    harness = build_harness(model, layer, pack, parameters=tensors["parameters"])
    messages = node_parity._gather_lmajor(
        np.asarray(tensors["messages"], dtype=np.float64),
        pack["linears"]["linear_1"]["input_blocks"],
        num_nodes,
        int(pack["linears"]["linear_1"]["input_dimension"]),
    )
    density = np.asarray(tensors["node_density"], dtype=np.float64)
    return harness, messages, density, residual_rows, species


def test_the_density_is_live_in_the_harness():
    """Scaling the density moves the taps and the adjoint.

    The density enters the harness as a differentiable tensor, so a
    disconnected density would raise rather than pass vacuously; this states
    the property by name: the taps and the adjoint both respond to the
    density, and the adjoint is not identically zero.
    """

    harness, messages, density, residual_rows, species = _upstream_harness_inputs()
    base = harness.density_adjoint(messages, density, residual_rows, species)
    scaled = harness.density_adjoint(messages, 2.0 * density, residual_rows, species)
    for tap in ("gate_input", "interaction_output", "layer_output"):
        assert not np.allclose(
            base[tap].numpy(), scaled[tap].numpy()
        ), f"the {tap} does not respond to the density"
    assert float(np.max(np.abs(base["density_adjoint"].numpy()))) > 0.0
    assert not np.allclose(
        base["density_adjoint"].numpy(), scaled["density_adjoint"].numpy()
    ), "the density adjoint does not respond to the density"


@pytest.mark.parametrize("stage", ("h0_reverse", "h1_reverse"))
def test_sm120_density_adjoint_with_linear_1_bias_matches_upstream_harness(
    tmp_path, monkeypatch, stage
):
    """Both h reverse entries match the upstream harness with a linear_1 bias."""
    _assert_matches_torch(_density_adjoint_case(tmp_path, monkeypatch, stage))


@pytest.mark.parametrize("stage", ("h0_reverse", "h1_reverse"))
def test_host_density_adjoint_with_linear_1_bias_matches_upstream_harness(
    tmp_path, monkeypatch, stage
):
    """The same case on the direct-stage host route, which runs in FP64.

    Not the Python reference walk (which is float32 by construction and is
    the route the finite-difference oracle above exercises): this is the
    direct-stage route, whose artifacts and payloads are float64.
    """
    _assert_matches_torch(
        _density_adjoint_case(tmp_path, monkeypatch, stage, route="host")
    )


def test_m24_h0_density_adjoint_matches_upstream_harness(tmp_path, monkeypatch):
    """h0's retained seam is dE/density with a bias-free residual (M2.4).

    ``up_adjoint = W_res^T G`` is the residual transpose the seam subtracts;
    the residual carries no bias, so the seam identity is complete. The
    linear_1 bias is nonzero and the residual weights are synthetic, so both
    the pre_gate row and the transpose are exercised.
    """
    result = _density_adjoint_case(tmp_path, monkeypatch, "h0_reverse", "linear_1")
    linear_res = result["pack"]["linears"]["linear_res"]
    assert int(linear_res["bias_count"]) == 0
    assert int(linear_res["weight_count"]) > 0
    assert np.any(np.asarray(result["richardson"]) != 0.0)
    _assert_matches_torch(result)


def test_m22_h0_biased_residual_density_adjoint_matches_upstream_harness(
    tmp_path, monkeypatch
):
    """The reduced h0 seam includes residual bias and matches the harness.

    M2.2's per-species residual table carries the bias, so the fused gate's
    retained-seam identity remains complete without a direct density phase.
    """
    result = _density_adjoint_case(tmp_path, monkeypatch, "h0_reverse", "linear_res")
    linear_res = result["pack"]["linears"]["linear_res"]
    assert int(linear_res["bias_count"]) > 0
    names = node_parity._module_phase_names(result["records"]["h0_reverse"])
    assert names == ["product_contract", "linear_2_gemm", "gate", "linear_1_gemm"]
    assert np.any(np.asarray(result["richardson"]) != 0.0)
    _assert_matches_torch(result)

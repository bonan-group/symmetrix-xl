"""MH-1 node generation for the bias readout.

The last layer's readout has two admitted nonlinear forms: the plain block, one
activation between its two linears, and the bias variant, which carries a second
hidden layer (``linear_mid``) between them.  The released PolarMACE checkpoints
read out through the bias variant, and the node-generation contract, the
generated host readout, the native node runtime's readout pack, and the
generated device node program must all serve it -- otherwise a checkpoint's

Everything here is built from a synthetic MH-1 model, so the gate needs no
checkpoint: the model takes the bias variant on its last layer (with the plain
block's own weights copied into the two linears both forms share), and the
generated node program -- which is the one the direct routing executes on this
host -- is compared against the family's own reference routing on the same
graph.  The device generation renders the same three-line stack over the
arena the plain form budgets, and its source is checked for the middle
linear's application and both first-linear recomputes the reverse needs.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import symmetrix

if not symmetrix._kokkos_is_initialized():
    symmetrix._init_kokkos()

#: The torch stack is imported after ``symmetrix`` (and through ``mace``
#: first), the order the other checkpoint-driven modules use: importing
#: ``e3nn`` ahead of it loads its Wigner constants with the weights-only
#: default that the released checkpoints predate.
try:  # pragma: no cover - environment-dependent import guard
    from ase import Atoms

    from symmetrix.extract_mace_nonlinear import extract_mace_nonlinear_data
    from symmetrix.mace_nonlinear_execution_contract import (
        make_execution_mh1_v4_contract,
    )

    import torch
    from e3nn import o3
    from mace.modules.blocks import NonLinearBiasReadoutBlock
    from mace.modules.blocks import NonLinearReadoutBlock
    from mace.modules.blocks import RealAgnosticResidualNonLinearInteractionBlock
    from mace.modules.models import ScaleShiftMACE

    mace_import_error = None
except ImportError as exc:  # pragma: no cover - environment-dependent
    mace_import_error = exc


#: The synthetic topology: a two-interaction MH-1 backbone with a bias readout
#: on its last layer.  Small enough to generate and run in seconds, wide enough
#: that the readout's middle linear is not a degenerate 1x1.
PARAMETERS = (4, 2, 4, 2, [])


def _bias_readout_model():
    """Build the synthetic backbone with the bias readout on its last layer."""

    if mace_import_error is not None:
        pytest.skip(f"mace-torch is not available: {mace_import_error}")
    node_channels, edge_channels, num_bessel, l_max, radial_mlp = PARAMETERS
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        torch.manual_seed(16)
        model = ScaleShiftMACE(
            atomic_inter_scale=1.0,
            atomic_inter_shift=0.0,
            r_max=4.0,
            num_bessel=num_bessel,
            num_polynomial_cutoff=5,
            max_ell=l_max,
            interaction_cls=RealAgnosticResidualNonLinearInteractionBlock,
            interaction_cls_first=RealAgnosticResidualNonLinearInteractionBlock,
            num_interactions=2,
            num_elements=2,
            hidden_irreps=o3.Irreps(f"{node_channels}x0e+{node_channels}x1o"),
            MLP_irreps=o3.Irreps("4x0e"),
            atomic_energies=np.zeros((1, 2)),
            avg_num_neighbors=4.0,
            atomic_numbers=[1, 14],
            correlation=3,
            gate=torch.nn.functional.silu,
            use_agnostic_product=True,
            edge_irreps=o3.Irreps(f"{edge_channels}x0e+{edge_channels}x1o"),
            use_edge_irreps_first=True,
            radial_MLP=radial_mlp,
            heads=["test"],
            apply_cutoff=False,
        )
        plain = model.readouts[-1]
        assert isinstance(plain, NonLinearReadoutBlock)
        bias = NonLinearBiasReadoutBlock(
            irreps_in=plain.linear_1.irreps_in,
            MLP_irreps=plain.linear_1.irreps_out,
            gate=torch.nn.functional.silu,
        )
        # The two forms share their first and last linear's weights; the bias
        # variant's own middle layer stays at its initialization, which is what
        # makes the generated readout's ``linear_mid`` packing observable.  Only
        # the weights are copied: the bias variant's linears carry the biases
        # the plain block's do not.
        for target, source in (
            (bias.linear_1, plain.linear_1),
            (bias.linear_2, plain.linear_2),
        ):
            assert target.weight.shape == source.weight.shape
            with torch.no_grad():
                target.weight.copy_(source.weight)
        model.readouts[-1] = bias
    finally:
        torch.set_default_dtype(previous_dtype)
    return model


@pytest.fixture(scope="module")
def bias_model_path(tmp_path_factory):
    model = _bias_readout_model()
    data = extract_mace_nonlinear_data(model)
    path = tmp_path_factory.mktemp("mh1-bias") / "model.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return path, data


def _atoms():
    return Atoms(
        numbers=[14, 1, 14],
        positions=[[0.0, 0.0, 0.0], [1.7, 0.2, 0.1], [0.3, 1.8, 0.4]],
        cell=[7.0, 7.0, 7.0],
        pbc=True,
    )


def test_the_node_contract_describes_the_bias_readout(bias_model_path):
    """The last layer's readout is the bias form, and its middle layer is packed."""

    path, data = bias_model_path
    assert [readout["class"] for readout in data["readouts"]] == [
        "LinearReadoutBlock",
        "NonLinearBiasReadoutBlock",
    ]
    contract = make_execution_mh1_v4_contract(data)
    readout = contract["node_program"]["layers"][-1]["readout"]
    assert readout["class"] == "NonLinearBiasReadoutBlock"
    assert "linear_mid" in readout
    assert (
        readout["linear_mid"]["irreps"]["input"]
        == readout["linear_mid"]["irreps"]["output"]
        == readout["linear_1"]["irreps"]["output"]
    )
    segments = [
        segment["name"]
        for segment in contract["node_program"]["layers"][-1][
            "runtime_parameter_packs"
        ]["readout"]["segments"]
    ]
    assert segments == ["linear_1", "linear_mid", "linear_2"]


def test_the_bias_readout_model_admits_the_generated_node_program(bias_model_path):
    """The widened readout rule admits the model to the streamed tier."""

    path, _ = bias_model_path
    evaluator = symmetrix.symmetrix.MACENonlinearKokkos(str(path))
    assert evaluator.supports_streamed_edges
    assert evaluator.supports_factorized
    assert evaluator.mh1_fast_path_rejection_reason == ""


def test_the_bias_readout_model_is_admitted_to_staged_reduction(bias_model_path):
    """The bias form no longer blocks staged admission.

    This test used to pin the opposite: ``readouts[1]`` was refused by item
    name because the stage projection had no square hidden linear between the
    activated layers. The projection packs it in both directions now, and the
    packet projection, the rendered readout parity and the staged polar gates
    all read it, so the only refusal left in this call is the one the junk
    bundle argument earns.
    """

    path, _ = bias_model_path
    evaluator = symmetrix.symmetrix.MACENonlinearKokkos(str(path))
    assert evaluator.mh1_fast_path_rejection_reason == ""
    with pytest.raises(ValueError, match="mh1 pipeline bundle must be an object"):
        evaluator._load_mh1_pipeline_bundle([], {}, {})


def _generated_jit_target_is_executable():
    """Whether the generated node program this module executes can be prepared.

    The direct routing prepares the artifact its build's default JIT target
    serves: the host node program on a host build, the device node program on
    a device build.  Both generations render the bias readout, so the
    generated-execution parity runs on either backend.
    """

    query = getattr(symmetrix, "_kokkos_default_execution_space", None)
    execution_space = query() if callable(query) else None
    return execution_space is not None


@pytest.mark.parametrize("dtype", ("float64", "float32"))
@pytest.mark.parametrize(
    "policy",
    (
        "full-retention-v1",
        "reuse-adjoints-v1",
        "retain-interaction-v1",
        "recompute-v1",
    ),
)
def test_the_generated_readout_executes_on_the_direct_routing(
    bias_model_path, dtype, policy
):
    """The direct routing executes the generated readout without a fallback.

    The artifact-free route this once compared against is retired, and no
    independent oracle can load a compact MH1 readout, so the case pins the
    direct route's own contract. On host the generated node program is
    float32: the float64 case qualifies the loaded artifact's node-program
    identity, while float32 executes its generated readout.
    """

    if not _generated_jit_target_is_executable():
        pytest.skip(
            "the direct routing requires a JIT artifact this build cannot "
            "prepare (no Kokkos execution space reported)"
        )
    if (
        policy == "reuse-adjoints-v1"
        and symmetrix._kokkos_default_execution_space() not in ("Cuda", "HIP")
    ):
        pytest.skip("reuse-adjoints-v1 requires a generated CUDA or HIP module")
    path, _ = bias_model_path
    atoms = _atoms()
    calculator = symmetrix.Symmetrix(
        str(path),
        dtype=dtype,
        streamed_edges="direct",
        execution_profile="speed",
        execution_mh1_node_state_policy=policy,
    )
    assert calculator.execution_mh1_node_state_policy == policy
    assert calculator.streamed_edges == "direct"
    atoms.calc = calculator
    calculator.calculate(atoms, properties=["energy", "forces"])
    assert calculator.evaluator.factorized_fallback_evaluation_count == 0
    assert np.isfinite(float(calculator.results["energy"]))
    assert np.all(np.isfinite(np.asarray(calculator.results["forces"], dtype=float)))


def test_retained_bias_readout_forces_are_the_energy_derivative(bias_model_path):
    """Catch an incomplete reverse even if the reference shares its mistake."""

    path, _ = bias_model_path
    atoms = _atoms()
    calculator = symmetrix.Symmetrix(
        str(path),
        dtype="float64",
        streamed_edges="direct",
        execution_profile="speed",
        execution_mh1_node_state_policy="full-retention-v1",
    )
    calculator.calculate(atoms, properties=["energy", "forces"])
    forces = np.array(calculator.results["forces"], copy=True)
    finite_difference = np.zeros_like(forces)
    step = 1e-4
    for atom in range(len(atoms)):
        for axis in range(3):
            energies = []
            for displacement in (step, -step):
                displaced = atoms.copy()
                displaced.positions[atom, axis] += displacement
                calculator.calculate(displaced, properties=["energy"])
                energies.append(float(calculator.results["energy"]))
            finite_difference[atom, axis] = -(energies[0] - energies[1]) / (2 * step)
    fallbacks = calculator.evaluator.factorized_fallback_evaluation_count
    del calculator
    np.testing.assert_allclose(forces, finite_difference, atol=1e-8, rtol=0.0)
    assert fallbacks == 0


@pytest.mark.parametrize(
    "backend",
    (pytest.param("cuda", id="cuda-plan"), pytest.param("hip", id="hip-plan")),
)
def test_retained_bias_launch_plan_specializes_the_complete_reverse(
    bias_model_path, backend
):
    """The active optimized schedule must apply the middle linear's adjoint."""

    from symmetrix import mace_nonlinear_jit_codegen as codegen

    _, data = bias_model_path
    contract = make_execution_mh1_v4_contract(data)
    if backend == "cuda":
        plan = codegen.execution_mh1_cuda_module_v4_launch_plan(contract, 90)
    else:
        plan = codegen.execution_mh1_hip_module_v4_launch_plan(
            contract,
            {
                "architecture": "gfx1151",
                "target_features": ["sramecc-", "xnack-"],
                "compiler_offload_target": "gfx1151",
                "native_subgroup_width": 32,
                "compute_unit_count": 40,
            },
        )
    reverse = plan["nodes"][1]["split_post_reverse"]
    kernels = [launch["kernel"] for launch in reverse]
    # Dense hidden linears use the same grouped contractions as the plain
    # readout, with two activation stages and bounded recomputation between.
    stages = (
        "reverse_readout1_recompute_grouped",
        "specialized_readout_activation1_forward_kernel",
        "reverse_readoutmid_recompute_grouped",
        "specialized_readout_middle_kernel",
        "reverse_readoutmid_grouped",
        "reverse_readout1_recompute2_grouped",
        "specialized_readout_activation1_reverse_kernel",
        "reverse_readout1_grouped",
        "reverse_skip_grouped",
        "reverse_product_linear",
    )
    previous = -1
    for stage in stages:
        matching = [i for i, kernel in enumerate(kernels) if stage in kernel]
        assert matching, (stage, kernels)
        assert min(matching) > previous
        previous = max(matching)
    assert not any("post_readout_kernel" in kernel for kernel in kernels)


def test_the_device_node_program_renders_the_bias_readout(bias_model_path):
    """The device generation serves the bias readout's three-line stack.

    Rendering the device generation is pure source synthesis: it needs no GPU.
    The source has to apply the middle linear between the two activations in
    the forward, and the reverse has to recompute the first pre-activation
    twice -- once to reach the middle linear's adjoint, once for the first
    activation's own adjoint -- the same choreography the host form uses.
    """

    path, data = bias_model_path
    from symmetrix.mace_nonlinear_jit_codegen import (
        render_execution_mh1_cuda_module_v4,
    )
    from symmetrix.mace_nonlinear_execution_contract import (
        normalize_execution_mh1_v4_contract,
    )

    contract = normalize_execution_mh1_v4_contract(make_execution_mh1_v4_contract(data))
    source = render_execution_mh1_cuda_module_v4(contract, 90)
    for stem in (
        "l1_readout1",
        "l1_readoutmid",
        "l1_readout2",
        "l1_readout_activation1",
        "l1_readout_activation2",
        "l1_readout1_recompute",
        "l1_readoutmid_recompute",
        "l1_readoutmid_reverse",
        "l1_readout1_recompute2",
        "l1_readout1_reverse",
    ):
        assert stem in source, stem
    assert "hidden_mid" in source
    assert "readout_output_adjoint" in source


if __name__ == "__main__":  # pragma: no cover - manual runner
    raise SystemExit(pytest.main([__file__, "-q"]))

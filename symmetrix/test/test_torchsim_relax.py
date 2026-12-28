"""Optional TorchSim FIRE scheduler and real staged MH0 parity."""

import json
from contextlib import nullcontext

import numpy as np
import pytest
from ase import Atoms


@pytest.fixture
def torchsim():
    pytest.importorskip("torch_sim")
    import torch
    from symmetrix import load_backend

    space = load_backend()._kokkos_default_execution_space()
    if space in ("Serial", "OpenMP", "Threads"):
        device = torch.device("cpu")
    elif space == "Cuda":
        if not torch.cuda.is_available():
            pytest.skip("TorchSim requires CUDA-enabled PyTorch on the CUDA backend")
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        pytest.skip(f"TorchSim has no qualified tensor route for {space}")
    return torch, device


def _serial_fire(model, atoms, index, fmax, steps):
    """One independent TorchSim trajectory with no scheduler or refills."""
    import torch
    from torch_sim.io import atoms_to_state
    from torch_sim.optimizers.fire import fire_init, fire_step

    state = atoms_to_state(atoms, device=model.device, dtype=model.dtype)
    state.system_extras["trajectory"] = torch.tensor([index], device=model.device)
    state = fire_init(state, model)
    for step in range(steps + 1):
        peak = float(state.forces.norm(dim=1).max().item())
        if peak < fmax or step == steps:
            return {
                "positions": state.positions.detach().cpu().numpy().copy(),
                "energy": float(state.energy[0].item()),
                "forces": state.forces.detach().cpu().numpy().copy(),
                "max_force": peak,
                "converged": peak < fmax,
                "steps": step,
            }
        state = fire_step(state, model, fire_flavor="ase_fire")
    raise AssertionError("FIRE step limit not respected")


def _assert_matches(output, cells, reference, atol, *, result_scale=0.0):
    def tolerance(value):
        return max(atol, result_scale * np.max(np.abs(value)))

    assert len(output) == len(cells) == len(reference)
    for index, (frame, original, expected) in enumerate(
        zip(output, cells, reference, strict=True)
    ):
        assert frame.info["input_index"] == index
        assert frame.info["steps"] == expected["steps"]
        assert frame.info["converged"] == expected["converged"]
        assert frame.info["max_force"] == pytest.approx(
            expected["max_force"], abs=tolerance(expected["max_force"])
        )
        assert frame.info["label"] == original.info["label"]
        np.testing.assert_array_equal(frame.numbers, original.numbers)
        np.testing.assert_array_equal(frame.cell.array, original.cell.array)
        np.testing.assert_array_equal(frame.pbc, original.pbc)
        np.testing.assert_array_equal(frame.get_tags(), original.get_tags())
        np.testing.assert_allclose(
            frame.positions, expected["positions"], atol=atol, rtol=0
        )
        np.testing.assert_allclose(
            frame.get_forces(),
            expected["forces"],
            atol=tolerance(expected["forces"]),
            rtol=0,
        )
        assert frame.get_potential_energy() == pytest.approx(
            expected["energy"], abs=tolerance(expected["energy"])
        )


def _harmonic_cells():
    counts = (2, 5, 3, 1, 4)
    displacements = (0.0, 0.3, 0.01005, 0.005, 0.4)
    cells, targets = [], []
    for i, (count, displacement) in enumerate(zip(counts, displacements, strict=True)):
        target = np.arange(count * 3).reshape(count, 3) * 0.1 + 0.2
        positions = target + [displacement, 0, 0]
        cells.append(
            Atoms(
                "H" * count,
                positions=positions,
                cell=[5 + i, 6 + i, 7 + i],
                pbc=True,
                tags=np.arange(count),
                info={"label": f"system-{i}"},
            )
        )
        targets.append(target)
    return cells, targets


def _harmonic_model(torchsim, targets):
    torch, device = torchsim
    from torch_sim.models.interface import ModelInterface

    class Harmonic(ModelInterface):
        _device = device
        _dtype = torch.float64
        _compute_forces = True
        _compute_stress = False

        def __init__(self):
            super().__init__()
            self.calls = []
            self.targets = [torch.as_tensor(x, device=device) for x in targets]

        @torch.no_grad()
        def forward(self, state, **kwargs):
            assert state.positions.device == self.device
            ids = state.system_extras["trajectory"].tolist()
            self.calls.append(tuple(ids))
            delta = state.positions - torch.cat([self.targets[i] for i in ids])
            energy = torch.zeros(len(ids), device=device, dtype=self.dtype)
            energy.scatter_add_(0, state.system_idx, delta.square().sum(dim=1) / 2)
            return {"energy": energy, "forces": -delta}

    return Harmonic()


@pytest.mark.parametrize("steps", [4, 0])
def test_in_flight_matches_serial_and_respects_limits(torchsim, steps):
    from symmetrix.torchsim import relax

    cells, targets = _harmonic_cells()
    originals = [a.copy() for a in cells]
    model = _harmonic_model(torchsim, targets)
    output = relax(model, cells, fmax=0.01, steps=steps, max_active=2, max_atoms=8)
    serial = _harmonic_model(torchsim, targets)
    reference = [_serial_fire(serial, a, i, 0.01, steps) for i, a in enumerate(cells)]
    _assert_matches(output, originals, reference, atol=1e-12)
    for a, original in zip(cells, originals, strict=True):
        np.testing.assert_array_equal(a.positions, original.positions)
        assert a.info == original.info
    assert model.calls[0] == (0, 1)
    assert {i for call in model.calls for i in call} == set(range(len(cells)))
    for call in model.calls:
        assert len(call) == len(set(call)) <= 2
        assert sum(len(cells[i]) for i in call) <= 8
    if steps:
        assert [a.info["steps"] for a in output] == [0, steps, 1, 0, steps]
        assert [a.info["converged"] for a in output] == [True, False, True, True, False]
        assert any(set(call) == {1, 2} for call in model.calls)
        # The five-atom survivor cannot share the eight-atom budget with
        # the four-atom final candidate. Finish the queue with a singleton.
        assert model.calls[-1] == (4,)
    else:
        assert all(a.info["steps"] == 0 for a in output)
        assert sum(len(call) for call in model.calls) == len(cells)


@pytest.fixture(scope="module")
def staged_mh0(tmp_path_factory):
    from foundation_stage_test_utils import _pipeline_capture_model

    path = tmp_path_factory.mktemp("torchsim-mh0") / "model.json"
    path.write_text(json.dumps(_pipeline_capture_model(atomic_numbers=(13, 7))))
    return path


def _real_cells():
    cells = [
        Atoms("Al", positions=[[0.2, 0.3, 0.4]], cell=[3.3] * 3, pbc=True),
        Atoms(
            "AlN", positions=[[0.2, 0.3, 0.4], [1.7, 0.6, 1.0]], cell=[4] * 3, pbc=True
        ),
        Atoms(
            "AlNAl",
            positions=[[0.1, 0.2, 0.3], [1.5, 0.5, 0.7], [2.0, 2.1, 1.8]],
            cell=[[5, 0, 0], [0.3, 5, 0], [0.4, 0, 5]],
            pbc=True,
        ),
    ]
    for i, cell in enumerate(cells):
        cell.info["label"] = f"real-{i}"
        cell.set_tags(np.arange(len(cell)))
    return cells


def _ase_model(calculator, torchsim, cells, *, dtype, variable_cell=False):
    """Serial ASE calculator reference that does not use a native batch session."""
    torch, device = torchsim
    from torch_sim.models.interface import ModelInterface

    class Serial(ModelInterface):
        _device = device
        _dtype = dtype
        _compute_forces = True
        _compute_stress = variable_cell

        def __init__(self):
            super().__init__()
            self.calc = calculator

        @torch.no_grad()
        def forward(self, state, **kwargs):
            (index,) = state.system_extras["trajectory"].tolist()
            atoms = cells[index].copy()
            atoms.positions[:] = state.positions.detach().cpu().numpy()
            properties = ["energy", "forces"]
            if variable_cell:
                atoms.set_cell(state.cell[0].T.cpu().numpy())
                properties.append("stress")
            self.calc.calculate(atoms, properties)
            result = {
                "energy": torch.tensor(
                    [self.calc.results["energy"]], device=device, dtype=dtype
                ),
                "forces": torch.as_tensor(
                    self.calc.results["forces"], device=device, dtype=dtype
                ),
            }
            if variable_cell:
                from ase.stress import voigt_6_to_full_3x3_stress

                result["stress"] = torch.as_tensor(
                    voigt_6_to_full_3x3_stress(self.calc.results["stress"])[None],
                    device=device,
                    dtype=dtype,
                )
            return result

    return Serial()


@pytest.mark.parametrize("dtype_name", ["float32", "float64"])
def test_variable_cell_fire_matches_serial_with_refill(
    torchsim, staged_mh0, dtype_name
):
    from ase.stress import full_3x3_to_voigt_6_stress
    from symmetrix import Symmetrix
    from symmetrix.torchsim import TorchSimModel, relax
    from torch_sim.io import atoms_to_state
    from torch_sim.optimizers.cell_filters import CellFilter
    from torch_sim.optimizers.fire import fire_init, fire_step

    torch, device = torchsim
    dtype = getattr(torch, dtype_name)
    cells = _real_cells()
    originals = [a.copy() for a in cells]
    with TorchSimModel(
        staged_mh0, cells, device=device, dtype=dtype, variable_cell=True
    ) as model:
        assert model.bridge == "host" and model.compute_stress
        output = relax(model, cells, steps=3, fmax=1e-6, max_active=2, max_atoms=4)
    calculator = Symmetrix(
        str(staged_mh0), dtype="float32", execution_pipeline="staged"
    )
    serial = _ase_model(calculator, torchsim, cells, dtype=dtype, variable_cell=True)
    for i, (atoms, original, result) in enumerate(
        zip(cells, originals, output, strict=True)
    ):
        assert atoms == original
        assert result.info["input_index"] == i
        state = atoms_to_state([atoms], device=device, dtype=dtype)
        state.system_extras["trajectory"] = torch.tensor([i], device=device)
        state = fire_init(state, serial, cell_filter=CellFilter.frechet)
        # The isolated first atom has zero stress and converges immediately.
        expected_steps = 0 if i == 0 else 3
        for _ in range(expected_steps):
            state = fire_step(state, serial, fire_flavor="ase_fire")
        assert result.info["steps"] == expected_steps
        assert result.info["converged"] == (i == 0)
        assert result.get_potential_energy() == pytest.approx(
            float(state.energy[0]), abs=3e-5
        )
        np.testing.assert_allclose(result.positions, state.positions.cpu(), atol=3e-5)
        np.testing.assert_allclose(result.cell.array, state.cell[0].T.cpu(), atol=3e-5)
        np.testing.assert_allclose(result.get_forces(), state.forces.cpu(), atol=3e-5)
        np.testing.assert_allclose(
            result.get_stress(),
            full_3x3_to_voigt_6_stress(state.stress[0].cpu().numpy()),
            atol=3e-5,
        )
        assert result.info["max_force"] == pytest.approx(
            float(state.forces.norm(dim=1).max()), abs=3e-5
        )
        assert result.info["max_gradient"] == pytest.approx(
            max(
                float(state.deform_grad_forces().norm(dim=1).max()),
                float(state.cell_forces.norm(dim=2).max()),
            ),
            abs=3e-5,
        )
    assert not np.allclose(output[1].cell.array, cells[1].cell.array)


def test_variable_cell_stress_controls_convergence_and_refills(torchsim):
    from symmetrix.torchsim import relax

    torch, device = torchsim
    cells, targets = _harmonic_cells()
    model = _harmonic_model(torchsim, targets)
    model._compute_stress = True

    def forward(state):
        ids = state.system_extras["trajectory"]
        stress = torch.eye(3, device=device, dtype=model.dtype)
        return dict(
            energy=torch.zeros(len(ids), device=device, dtype=model.dtype),
            forces=torch.zeros_like(state.positions),
            stress=stress * (ids != 1)[:, None, None] * 0.01,
        )

    model.forward = forward
    output = relax(model, cells, variable_cell=True, steps=2, max_active=2)
    assert [a.info["steps"] for a in output] == [2, 0, 2, 2, 2]
    assert [a.info["converged"] for a in output] == [False, True, False, False, False]
    assert all(a.info["max_force"] == 0 for a in output)
    assert output[0].info["max_gradient"] > 0.05
    assert output[0].get_volume() < cells[0].get_volume()
    np.testing.assert_allclose(output[1].get_stress(), 0)
    np.testing.assert_allclose(output[0].get_stress(), [0.01] * 3 + [0] * 3)


def test_variable_cell_refuses_unsupported_bridge_and_geometry(torchsim, staged_mh0):
    from symmetrix.torchsim import TorchSimModel, relax

    cells = _real_cells()
    with pytest.raises(ValueError, match="host bridge"):
        TorchSimModel(staged_mh0, cells, variable_cell=True, bridge="native")
    with TorchSimModel(staged_mh0, cells, bridge="host") as model:
        with pytest.raises(ValueError, match="stress-capable"):
            relax(model, cells, variable_cell=True)
    cells[0].pbc = False
    with pytest.raises(ValueError, match="fully periodic"):
        TorchSimModel(staged_mh0, cells, variable_cell=True)


@pytest.mark.parametrize("bridge", ["native", "host"])
@pytest.mark.parametrize("dtype_name", ["float64", "float32"])
def test_staged_mh0_relaxation_matches_serial(torchsim, staged_mh0, bridge, dtype_name):
    from symmetrix.torchsim import TorchSimModel, relax

    torch, device = torchsim
    cells = _real_cells()
    originals = [a.copy() for a in cells]
    context = (
        torch.cuda.stream(torch.cuda.Stream(device=device))
        if device.type == "cuda"
        else nullcontext()
    )
    with (
        context,
        TorchSimModel(staged_mh0, cells, device=device, bridge=bridge) as model,
    ):
        output = relax(model, cells, fmax=1e-3, steps=4, max_active=2, max_atoms=5)
        dtype = model.dtype
    from symmetrix import Symmetrix

    calculator = Symmetrix(
        str(staged_mh0),
        dtype="float32",
        streamed_edges="direct",
        execution_pipeline="staged",
        neighbor_skin=0.0,
    )
    serial = _ase_model(calculator, torchsim, originals, dtype=dtype)
    reference = [
        _serial_fire(serial, atoms, i, 1e-3, 4) for i, atoms in enumerate(originals)
    ]
    _assert_matches(output, originals, reference, atol=3e-5)
    assert [row.info["steps"] for row in output] == [0, 4, 4]
    for a, original in zip(cells, originals, strict=True):
        np.testing.assert_array_equal(a.positions, original.positions)
        assert a.info == original.info


def test_model_reorders_identical_atom_shapes_by_trajectory(torchsim, staged_mh0):
    from symmetrix.torchsim import TorchSimModel
    from torch_sim.io import atoms_to_state

    torch, device = torchsim
    first = _real_cells()[1]
    second = first.copy()
    second.set_cell([3.8, 4.6, 4.2])
    second.positions[1, 0] += 0.25
    cells = [first, second]

    def packed(ids):
        state = atoms_to_state(
            [cells[i] for i in ids], device=device, dtype=torch.float64
        )
        state.system_extras["trajectory"] = torch.tensor(ids, device=device)
        return state

    with TorchSimModel(staged_mh0, cells, device=device) as model:
        assert model.bridge == "native"
        initial = model(packed([0, 1]))
        saved = {key: value.clone() for key, value in initial.items()}
        assert all(
            t.device == device and t.dtype == torch.float64 for t in initial.values()
        )
        assert abs(float(initial["energy"][0] - initial["energy"][1])) > 1e-4
        malformed = packed([1, 0])
        malformed.system_extras["trajectory"] = torch.tensor([0, 1], device=device)
        with pytest.raises(
            ValueError, match="original atom ordering, fixed cells and periodicity"
        ):
            model(malformed)
        valid = packed([1, 0])
        reordered = model(valid)
        torch.testing.assert_close(
            reordered["energy"], saved["energy"].flip(0), atol=3e-5, rtol=0
        )
        torch.testing.assert_close(
            reordered["forces"],
            saved["forces"].reshape(2, 2, 3).flip(0).reshape(-1, 3),
            atol=3e-5,
            rtol=0,
        )
    for key, value in initial.items():
        torch.testing.assert_close(value, saved[key], atol=0, rtol=0)

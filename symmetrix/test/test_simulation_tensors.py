"""Qualify the synchronous tensor transport independently of any optimizer."""

import numpy as np
import pytest
from test_simulation import model, reference, systems  # noqa: F401

from symmetrix.simulation import SimulationBatch


def torch_for(batch):
    torch = pytest.importorskip("torch")
    device = torch.device(batch.tensor_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        pytest.skip("PyTorch CUDA/ROCm device required for tensor bridge")
    return torch, device


def assert_evaluation(torch, batch, positions, atoms, calculator):
    energy, forces = batch.evaluate_tensors(positions)
    assert energy.device == forces.device == positions.device
    assert energy.dtype == forces.dtype == positions.dtype
    expected = []
    for a in atoms:
        a.calc = calculator
        expected.append((a.get_potential_energy(), a.get_forces()))
    np.testing.assert_allclose(
        energy.cpu().numpy(), [e for e, _ in expected], atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        forces.cpu().numpy(),
        np.concatenate([f for _, f in expected]),
        atol=1e-5,
        rtol=1e-5,
    )
    return energy, forces


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_tensor_geometry_and_repack(model, dtype):
    atoms = systems()
    calc = reference(model)
    with SimulationBatch(model, atoms, ids=[10, 20], skin=0.6) as batch:
        torch, device = torch_for(batch)
        positions = torch.tensor(
            np.concatenate([a.positions for a in atoms]),
            dtype=getattr(torch, dtype),
            device=device,
        )
        old_energy, old_forces = assert_evaluation(torch, batch, positions, atoms, calc)
        old_expected = old_energy.clone(), old_forces.clone()
        assert [r["builds"] for r in batch.results()] == [1, 1]

        # Update on a nondefault stream; the bridge must wait for this write
        # even if its own launches run on a different stream.
        if device.type == "cuda":
            with torch.cuda.stream(torch.cuda.Stream(device=device)):
                positions[1, 0] += 0.01
                atoms[0].positions[1, 0] += 0.01
                assert_evaluation(torch, batch, positions, atoms, calc)
        else:
            positions[1, 0] += 0.01
            atoms[0].positions[1, 0] += 0.01
            assert_evaluation(torch, batch, positions, atoms, calc)
        assert [r["builds"] for r in batch.results()] == [1, 1]

        positions[1, 0] += 0.4
        atoms[0].positions[1, 0] += 0.4
        assert_evaluation(torch, batch, positions, atoms, calc)
        assert [r["builds"] for r in batch.results()] == [2, 1]

        # Reorder, add an unrelated trajectory with the same atom count, then
        # finish with a singleton. Each new packing must rebuild by identity.
        other = systems()[0]
        other.positions[0, 1] += 0.2
        batch.repack([atoms[1], other], ids=[20, 30])
        with pytest.raises(RuntimeError, match="No successful"):
            batch.results()
        packed = torch.cat(
            (
                positions[2:],
                torch.tensor(other.positions, dtype=positions.dtype, device=device),
            )
        )
        assert_evaluation(torch, batch, packed, [atoms[1], other], calc)
        assert [r["id"] for r in batch.results()] == [20, 30]
        assert [r["builds"] for r in batch.results()] == [1, 1]

        batch.repack([other], ids=[30])
        assert_evaluation(torch, batch, packed[-2:].contiguous(), [other], calc)
        assert [r["id"] for r in batch.results()] == [30]
    # Output buffers belong to the tensor producer, not to a native view which
    # may have been reused by the next evaluation or destroyed by close().
    torch.testing.assert_close(old_energy, old_expected[0], rtol=0, atol=0)
    torch.testing.assert_close(old_forces, old_expected[1], rtol=0, atol=0)


def test_tensor_validation(model):
    atoms = systems()
    with SimulationBatch(model, atoms, _defer_evaluation=True) as batch:
        torch, device = torch_for(batch)
        positions = torch.tensor(
            np.concatenate([a.positions for a in atoms]), device=device
        )
        with pytest.raises(ValueError, match="contiguous"):
            batch.evaluate_tensors(positions.T.contiguous().T)
        with pytest.raises(ValueError, match="packed"):
            batch.evaluate_tensors(positions[:-1])
        with pytest.raises(ValueError, match="float32 or float64"):
            batch.evaluate_tensors(positions.to(torch.int64))
        with pytest.raises(ValueError, match="autograd"):
            batch.evaluate_tensors(positions.clone().requires_grad_())
        if device.type == "cuda":
            with pytest.raises(ValueError, match="exact device"):
                batch.evaluate_tensors(positions.cpu())

        dlpack = torch.utils.dlpack.to_dlpack
        with pytest.raises(ValueError, match="extent"):
            batch._session.evaluate_tensors(
                dlpack(positions),
                dlpack(torch.empty(1, dtype=positions.dtype, device=device)),
                dlpack(torch.empty_like(positions)),
            )
        invalid = positions.clone()
        invalid[0, 0] = float("nan")
        with pytest.raises(ValueError, match="finite"):
            batch.evaluate_tensors(invalid)
        assert_evaluation(torch, batch, positions, atoms, reference(model))

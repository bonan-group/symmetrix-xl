import ase
from ase.neighborlist import neighbor_list
import json
import numpy as np
import pytest

import symmetrix
from execution_test_utils import load_direct_artifact


def test_zbl(generated_standard_mace_zbl_model):
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    evaluator = symmetrix.MACEKokkos(str(generated_standard_mace_zbl_model))
    load_direct_artifact(
        evaluator, str(generated_standard_mace_zbl_model), dtype="float64"
    )
    atoms = ase.Atoms(
        "OHH", positions=[[0.0, -0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0]]
    )
    ase_atomic_numbers = atoms.get_atomic_numbers().tolist()
    mace_atomic_numbers = evaluator.atomic_numbers
    i_list, j_list, r, xyz = neighbor_list("ijdD", atoms, 5.0)
    xyz = -xyz  # TODO: why exactly is this necessary!?
    num_nodes = np.max(i_list) + 1
    node_types = [
        mace_atomic_numbers.index(ase_atomic_numbers[i]) for i in range(num_nodes)
    ]
    num_neigh = [sum(j_list == i) for i in range(num_nodes)]
    neigh_types = [mace_atomic_numbers.index(ase_atomic_numbers[j]) for j in j_list]

    ### FORWARD
    evaluator.compute_node_energies_forces(
        num_nodes, node_types, num_neigh, j_list, neigh_types, xyz.flatten(), r
    )
    e = sum(evaluator.node_energies)
    f = evaluator.node_forces
    zbl = symmetrix.ZBL(
        0.3,
        0.4543,
        [0.1818, 0.5099, 0.2802, 0.02817],
        [1.0] * 119,
        6,
    )
    exact_e = sum(
        zbl.compute(ase_atomic_numbers[i], ase_atomic_numbers[j], distance)
        for i, j, distance in zip(i_list, j_list, r, strict=True)
    )
    assert e == pytest.approx(exact_e)

    ### REVERSE
    # test partial forces
    h = 1e-4
    f_num = np.zeros(len(f))
    ij = 0
    for i in range(num_nodes):
        for j in range(num_neigh[i]):
            for w in range(3):
                xyz[ij, w] += h
                r[ij] = np.sqrt(xyz[ij, :].dot(xyz[ij, :]))
                evaluator.compute_node_energies_forces(
                    num_nodes,
                    node_types,
                    num_neigh,
                    j_list,
                    neigh_types,
                    xyz.flatten(),
                    r,
                )
                ep = sum(evaluator.node_energies)
                xyz[ij, w] -= 2 * h
                r[ij] = np.sqrt(xyz[ij, :].dot(xyz[ij, :]))
                evaluator.compute_node_energies_forces(
                    num_nodes,
                    node_types,
                    num_neigh,
                    j_list,
                    neigh_types,
                    xyz.flatten(),
                    r,
                )
                em = sum(evaluator.node_energies)
                xyz[ij, w] += h
                r[ij] = np.sqrt(xyz[ij, :].dot(xyz[ij, :]))
                f_num[3 * ij + w] = -(ep - em) / (2 * h)
            ij += 1
    assert np.allclose(f, f_num, rtol=1e-4, atol=1e-6)


def test_kokkos_loader_admits_only_the_declared_interaction_count(
    tmp_path, generated_standard_mace_zbl_model
):
    """The interaction count is contract data: the model declares it and the
    single-layer readout metadata admits one or two interactions."""

    data = json.loads(generated_standard_mace_zbl_model.read_text())
    # The generated model declares no interaction count, so the loader admits the
    # two-interaction default its readout flag configures.
    assert "num_interactions" not in data
    data["num_interactions"] = 1
    data["single_layer_readout"] = False
    mismatched = tmp_path / "mismatched-interactions.json"
    mismatched.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    with pytest.raises(
        ValueError,
        match="interaction count 1 does not match the 2 interactions admitted "
        "by the single-layer readout contract",
    ):
        symmetrix.MACEKokkos(str(mismatched))

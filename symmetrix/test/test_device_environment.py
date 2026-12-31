import pytest


def _edge_records(receivers, sources, shifts):
    return sorted(
        (int(receiver), int(source), *(int(value) for value in shift))
        for receiver, source, shift in zip(receivers, sources, shifts)
    )


def test_jit_device_plugin_api_retains_backend_aliases():
    from symmetrix import symmetrix as native_symmetrix

    for evaluator_name in ("MACEKokkos", "MACEKokkosFloat"):
        evaluator = getattr(native_symmetrix, evaluator_name)
        for name in (
            "_load_jit_device_plugin",
            "jit_device_plugin_ready",
            "jit_device_plugin_path",
            "jit_device_plugin_artifact_id",
            "_load_jit_cuda_plugin",
            "jit_cuda_plugin_ready",
            "jit_cuda_plugin_path",
            "jit_cuda_plugin_artifact_id",
            "_load_jit_hip_plugin",
            "jit_hip_plugin_ready",
            "jit_hip_plugin_path",
            "jit_hip_plugin_artifact_id",
        ):
            assert hasattr(evaluator, name)


@pytest.mark.parametrize(
    ("raw", "architecture", "features"),
    [
        ("gfx942", "gfx942", ""),
        ("GFX942:sramecc+:xnack-", "gfx942", "sramecc+:xnack-"),
        ("gfx90a:xnack+:sramecc-", "gfx90a", "sramecc-:xnack+"),
    ],
)
def test_normalize_hip_agent_target(raw, architecture, features):
    import symmetrix

    normalized = symmetrix._normalize_hip_agent_target(raw)
    assert normalized["raw_agent_target"] == raw
    assert normalized["architecture"] == architecture
    assert normalized["target_features"] == features


def test_reject_non_hip_agent_target():
    import symmetrix

    with pytest.raises(ValueError, match="must begin with 'gfx'"):
        symmetrix._normalize_hip_agent_target("sm_90")


@pytest.mark.parametrize("l_max", range(7))
def test_portable_spherical_harmonics_match_sphericart(accelerator_capabilities, l_max):
    import symmetrix

    coordinates = [0.37, -0.41, 0.83]
    values, gradients = symmetrix._kokkos_spherical_harmonics_reference(
        coordinates, l_max
    )
    size = (l_max + 1) ** 2
    for l in range(l_max + 1):
        for m in range(-l, l + 1):
            index = l * l + l + m
            expected = symmetrix.sphericart_real_sph_harm(l, m, *coordinates)
            assert values[index] == pytest.approx(expected, abs=2e-13)

    epsilon = 1e-6
    for axis in range(3):
        lower = coordinates.copy()
        upper = coordinates.copy()
        lower[axis] -= epsilon
        upper[axis] += epsilon
        lower_values, _ = symmetrix._kokkos_spherical_harmonics_reference(lower, l_max)
        upper_values, _ = symmetrix._kokkos_spherical_harmonics_reference(upper, l_max)
        for index in range(size):
            finite_difference = (upper_values[index] - lower_values[index]) / (
                2 * epsilon
            )
            assert gradients[axis * size + index] == pytest.approx(
                finite_difference, abs=2e-9
            )


def test_portable_spherical_harmonics_zero_vector_is_finite(
    accelerator_capabilities,
):
    import math

    import symmetrix

    values, gradients = symmetrix._kokkos_spherical_harmonics_reference(
        [0.0, 0.0, 0.0], 6
    )
    assert values[0] == pytest.approx(0.282094791773878)
    assert values[1:] == pytest.approx([0.0] * 48)
    assert gradients == pytest.approx([0.0] * 147)
    assert all(math.isfinite(value) for value in values + gradients)


@pytest.mark.parametrize(
    "cell",
    [
        [[3.2, 0.0, 0.0], [0.0, 4.1, 0.0], [0.0, 0.0, 5.3]],
        [[3.2, 0.0, 0.0], [0.7, 4.1, 0.0], [-0.4, 0.6, 5.3]],
    ],
)
def test_kokkos_periodic_neighbor_graph_matches_matscipy(
    accelerator_capabilities, cell
):
    import numpy as np
    import symmetrix
    from ase import Atoms
    from matscipy.neighbours import neighbour_list

    atoms = Atoms(
        "H4",
        scaled_positions=[
            [0.02, 0.15, 0.35],
            [0.43, 0.21, 0.87],
            [0.78, 0.72, 0.04],
            [0.91, 0.47, 0.61],
        ],
        cell=cell,
        pbc=True,
    )
    atoms.positions[0] += np.asarray(cell)[0]
    cutoff = 4.7
    graph = symmetrix._kokkos_periodic_neighbor_graph(
        atoms.positions, atoms.cell.array, np.linalg.inv(atoms.cell.array), cutoff
    )
    repeated = symmetrix._kokkos_periodic_neighbor_graph(
        atoms.positions, atoms.cell.array, np.linalg.inv(atoms.cell.array), cutoff
    )
    receivers = np.repeat(np.arange(len(atoms)), graph["num_neigh"])
    expected_receivers, expected_sources, expected_shifts = neighbour_list(
        "ijS", atoms, cutoff
    )

    assert graph["receiver_offsets"][0] == 0
    assert graph["receiver_offsets"][-1] == len(graph["sources"])
    np.testing.assert_array_equal(
        np.diff(graph["receiver_offsets"]), graph["num_neigh"]
    )
    assert _edge_records(receivers, graph["sources"], graph["shifts"]) == (
        _edge_records(expected_receivers, expected_sources, expected_shifts)
    )
    np.testing.assert_array_equal(
        repeated["receiver_offsets"], graph["receiver_offsets"]
    )
    np.testing.assert_array_equal(repeated["sources"], graph["sources"])
    np.testing.assert_array_equal(repeated["shifts"], graph["shifts"])
    np.testing.assert_array_equal(repeated["fractional_xyz"], graph["fractional_xyz"])
    fractional_positions = atoms.positions @ np.linalg.inv(atoms.cell.array)
    np.testing.assert_allclose(
        graph["fractional_xyz"],
        fractional_positions[graph["sources"]]
        - fractional_positions[receivers]
        + graph["shifts"],
        atol=1e-15,
    )


def test_kokkos_periodic_neighbor_graph_preserves_small_graph_ordering(
    accelerator_capabilities,
):
    import numpy as np
    import symmetrix

    cell = np.eye(3) * 4.0
    positions = np.array([[0.1, 0.0, 0.0], [0.3, 0.0, 0.0], [3.9, 0.0, 0.0]])
    graph = symmetrix._kokkos_periodic_neighbor_graph(
        positions, cell, np.linalg.inv(cell), 0.5
    )

    np.testing.assert_array_equal(graph["receiver_offsets"], [0, 2, 4, 6])
    np.testing.assert_array_equal(graph["sources"], [2, 1, 2, 0, 0, 1])
    np.testing.assert_array_equal(
        graph["shifts"],
        [[-1, 0, 0], [0, 0, 0], [-1, 0, 0], [0, 0, 0], [1, 0, 0], [1, 0, 0]],
    )
    np.testing.assert_allclose(
        graph["fractional_xyz"],
        [
            [-0.05, 0.0, 0.0],
            [0.05, 0.0, 0.0],
            [-0.1, 0.0, 0.0],
            [-0.05, 0.0, 0.0],
            [0.05, 0.0, 0.0],
            [0.1, 0.0, 0.0],
        ],
        atol=1e-15,
    )


def test_periodic_graph_preserves_image_order_across_stencil_stripes(
    accelerator_capabilities,
):
    import numpy as np
    import symmetrix

    # One bin per axis makes the scalar traversal z, y, x, then source index.
    # The stencil spans more than 32 rows and includes periodic self-images.
    cell = np.eye(3) * 2.5
    fractional = np.array(
        [[0.125, 0.25, 0.375], [1.5, -0.25, 0.125], [0.75, 0.5, 0.625]]
    )
    cutoff = 5.6
    graph = symmetrix._kokkos_periodic_neighbor_graph(
        fractional @ cell, cell, np.linalg.inv(cell), cutoff
    )
    wraps = np.floor(fractional).astype(int)
    wrapped = fractional - wraps
    expected = []
    offsets = [0]
    for receiver, origin in enumerate(wrapped):
        for z, y, x in np.ndindex(7, 7, 7):
            image = np.array([x, y, z]) - 3
            for source, position in enumerate(wrapped):
                if source == receiver and not image.any():
                    continue
                delta = position - origin + image
                if np.linalg.norm(delta @ cell) <= cutoff:
                    shift = image + wraps[receiver] - wraps[source]
                    expected.append((source, shift, delta))
        offsets.append(len(expected))

    sources, shifts, vectors = zip(*expected)
    np.testing.assert_array_equal(graph["receiver_offsets"], offsets)
    np.testing.assert_array_equal(graph["num_neigh"], np.diff(offsets))
    np.testing.assert_array_equal(graph["sources"], sources)
    np.testing.assert_array_equal(graph["shifts"], shifts)
    np.testing.assert_allclose(graph["fractional_xyz"], vectors, atol=1e-15, rtol=0)


@pytest.mark.parametrize(
    ("count", "lanes"),
    [(1023, 32), (1024, 16), (8191, 16), (8192, 16), (32767, 16), (32768, 1)],
)
def test_periodic_graph_lane_selection(accelerator_capabilities, count, lanes):
    import numpy as np
    import symmetrix

    # A sparse lattice isolates the launch policy from edge allocation.
    side = int(np.ceil(count ** (1 / 3)))
    positions = np.indices((side,) * 3).reshape(3, -1).T[:count].astype(float)
    cell = np.eye(3) * side
    graph = symmetrix._kokkos_periodic_neighbor_graph(
        positions, cell, np.linalg.inv(cell), 0.75
    )
    backend = accelerator_capabilities["backend"]
    assert graph["stencil_lanes"] == (lanes if backend in {"cuda", "hip"} else 1)
    np.testing.assert_array_equal(graph["receiver_offsets"], np.zeros(count + 1))
    assert graph["sources"].size == 0


@pytest.mark.parametrize("gap", [-(2.0**-35), 0.0, 2.0**-35])
def test_periodic_graph_retains_skewed_self_images_at_cutoff(
    accelerator_capabilities, gap
):
    import numpy as np
    import symmetrix

    # The short lattice vector spans two images along the first axis.
    cell = np.array([[2.0, 0.0, 0.0], [4.0, 1.0, 0.0], [0.0, 0.0, 5.0]])
    graph = symmetrix._kokkos_periodic_neighbor_graph(
        np.zeros((1, 3)), cell, np.linalg.inv(cell), 1.0 + gap
    )
    if gap < 0.0:
        assert graph["sources"].size == 0
    else:
        np.testing.assert_array_equal(graph["receiver_offsets"], [0, 2])
        np.testing.assert_array_equal(graph["sources"], [0, 0])
        np.testing.assert_array_equal(graph["shifts"], [[2, -1, 0], [-2, 1, 0]])


@pytest.mark.parametrize("across_boundary", [False, True])
@pytest.mark.parametrize("gap", [-(2.0**-35), 0.0, 2.0**-35])
def test_periodic_graph_resolves_sub_float_cutoff_gaps(
    accelerator_capabilities, across_boundary, gap
):
    """A pair can cross the inclusive cutoff without moving in FP32."""
    import numpy as np
    import symmetrix

    cell = np.eye(3) * 16.0
    positions = np.zeros((2, 3))
    positions[1, 0] = 14.0 - gap if across_boundary else 2.0 + gap
    graph = symmetrix._kokkos_periodic_neighbor_graph(
        positions, cell, np.linalg.inv(cell), 2.0
    )
    if gap > 0.0:
        np.testing.assert_array_equal(graph["receiver_offsets"], [0, 0, 0])
        assert graph["sources"].size == 0
    else:
        shift = -int(across_boundary)
        np.testing.assert_array_equal(graph["receiver_offsets"], [0, 1, 2])
        np.testing.assert_array_equal(graph["sources"], [1, 0])
        np.testing.assert_array_equal(graph["shifts"], [[shift, 0, 0], [-shift, 0, 0]])


def test_kokkos_periodic_neighbor_graph_handles_zero_edges(
    accelerator_capabilities,
):
    import numpy as np
    import symmetrix

    positions = np.array([[0.0, 0.0, 0.0], [4.0, 4.0, 4.0]])
    cell = np.eye(3) * 10.0
    graph = symmetrix._kokkos_periodic_neighbor_graph(
        positions, cell, np.linalg.inv(cell), 0.5
    )

    assert graph["sources"].size == 0
    assert graph["shifts"].shape == (0, 3)
    assert graph["fractional_xyz"].shape == (0, 3)
    np.testing.assert_array_equal(graph["num_neigh"], [0, 0])
    np.testing.assert_array_equal(graph["receiver_offsets"], [0, 0, 0])

    empty_graph = symmetrix._kokkos_periodic_neighbor_graph(
        np.empty((0, 3)), cell, np.linalg.inv(cell), 0.5
    )
    assert empty_graph["sources"].size == 0
    assert empty_graph["shifts"].shape == (0, 3)
    assert empty_graph["fractional_xyz"].shape == (0, 3)
    np.testing.assert_array_equal(empty_graph["num_neigh"], [])
    np.testing.assert_array_equal(empty_graph["receiver_offsets"], [0])


def test_kokkos_periodic_neighbor_graph_rejects_invalid_inputs(
    accelerator_capabilities,
):
    import numpy as np
    import symmetrix

    cell = np.eye(3) * 4.0
    with pytest.raises(ValueError, match="cutoff must be finite and positive"):
        symmetrix._kokkos_periodic_neighbor_graph(
            np.zeros((1, 3)), cell, np.linalg.inv(cell), 0.0
        )
    with pytest.raises(ValueError, match="cell and inverse cell are inconsistent"):
        symmetrix._kokkos_periodic_neighbor_graph(
            np.zeros((1, 3)), cell, np.zeros((3, 3)), 1.0
        )

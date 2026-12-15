import pytest

import symmetrix

Z_u = 5
Z_v = 10
covalent_radii = [0.2, 0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58]
r_max = covalent_radii[Z_u] + covalent_radii[Z_v]

zbl = symmetrix.ZBL(0.3, 0.4543, [0.1818, 0.5099, 0.2802, 0.02817], covalent_radii, 6)


def test_compute_envelope():
    assert zbl.compute_envelope(r_max, r_max, 6) == 0.0

    assert zbl.compute_envelope(1.0, r_max, 6) == pytest.approx(0.4374788794430078)


def test_compute_envelope_grad():
    assert zbl.compute_envelope_gradient(r_max, r_max, 6) == 0.0

    x = 1.0
    dx = 0.0001
    v_p = zbl.compute_envelope(x + dx, r_max, 6)
    v_m = zbl.compute_envelope(x - dx, r_max, 6)

    assert zbl.compute_envelope_gradient(x, r_max, 6) == pytest.approx(
        (v_p - v_m) / (2.0 * dx)
    )


def test_compute_ZBL():
    assert zbl.compute(5, 10, r_max) == 0.0

    assert zbl.compute(5, 10, 1.0) == pytest.approx(0.3166652764835175)


def test_compute_ZBL_grad():
    assert zbl.compute_gradient(Z_u, Z_v, r_max) == 0.0

    x = 1.0
    dx = 0.0001
    v_p = zbl.compute(Z_u, Z_v, x + dx)
    v_m = zbl.compute(Z_u, Z_v, x - dx)

    assert zbl.compute_gradient(Z_u, Z_v, x) == pytest.approx((v_p - v_m) / (2.0 * dx))


# MACE's training-time ZBL (mace-torch 0.3.17 ``mace.modules.radial.ZBLBasis``
# with ``p=6``): a_exp 0.3, a_prefactor 0.4543, the screening coefficients the
# unit tests above already use, and ``ase.data.covalent_radii``. The table is
# that basis evaluated in float64 on one directed edge:
# (z_u, z_v, r / (radius_u + radius_v)) -> (energy [eV], gradient [eV/A]).
# Regenerate (mace-torch installed) by evaluating the basis on one directed edge
# with torch's default dtype set to float64 — the envelope coefficients come
# from an integer buffer — at r = fraction * (radius_u + radius_v); never
# derive the values from Symmetrix.
_MACE_COVALENT_RADII = {
    1: 0.31,
    5: 0.84,
    8: 0.66,
    10: 0.58,
    13: 1.21,
    26: 1.32,
    79: 1.36,
}
_MACE_ZBL_REFERENCE = {
    (5, 10, 0.15): (197.2185445816562, -2388.7123987501814),
    (5, 10, 0.3): (25.187381785661284, -204.03003070025306),
    (5, 10, 0.5): (3.071712093656163, -22.04460011646895),
    (5, 10, 0.7): (0.3343828432023102, -3.0195978713538216),
    (5, 10, 0.85): (0.02857224277895839, -0.4488140415976467),
    (5, 10, 0.97): (0.0001757616502749461, -0.012637385245448541),
    (1, 8, 0.15): (102.60248032694575, -1442.5749149585213),
    (1, 8, 0.3): (20.081685019384828, -187.50812118611861),
    (1, 8, 0.5): (3.8845219538766655, -32.10541983648288),
    (1, 8, 0.7): (0.627029560915441, -7.15867982613786),
    (1, 8, 0.85): (0.06811024806318325, -1.462966718308452),
    (1, 8, 0.97): (0.0004956320241455387, -0.05148125880711856),
    (13, 8, 0.15): (158.15900903326883, -1680.2690619276918),
    (13, 8, 0.3): (14.092092680400432, -103.72756637708125),
    (13, 8, 0.5): (1.171540417494069, -7.350420588415627),
    (13, 8, 0.7): (0.097475786364804, -0.7344997004292932),
    (13, 8, 0.85): (0.006827321121938996, -0.08657787558400305),
    (13, 8, 0.97): (3.512620202846717e-05, -0.0019473116230793153),
    (26, 26, 0.15): (161.96233325950124, -1608.4029603382305),
    (26, 26, 0.3): (6.477652738110433, -44.095210296248446),
    (26, 26, 0.5): (0.2538614071908183, -1.5024954053561408),
    (26, 26, 0.7): (0.008800590336302523, -0.06300577759792207),
    (26, 26, 0.85): (0.0002903911193929505, -0.0031782499574791187),
    (26, 26, 0.97): (7.947769161381575e-07, -3.281203999649383e-05),
    (79, 79, 0.15): (438.4770930041812, -5014.020565379759),
    (79, 79, 0.3): (10.156131065183827, -80.12165418810488),
    (79, 79, 0.5): (0.16838702350984744, -1.2689199394663038),
    (79, 79, 0.7): (0.0021297151272480553, -0.018812171280333627),
    (79, 79, 0.85): (3.2497468003305954e-05, -0.00040675148738593576),
    (79, 79, 0.97): (4.7924904190704e-08, -2.011187264948006e-06),
}


@pytest.mark.parametrize("implementation", ["python", "kokkos"])
@pytest.mark.parametrize(("z_u", "z_v", "fraction"), sorted(_MACE_ZBL_REFERENCE))
def test_zbl_matches_recorded_mace_reference(implementation, z_u, z_v, fraction):
    """The ZBL repulsion must be MACE's training-time one: same screening
    function, polynomial envelope, and half-weight per directed edge, not just
    self-consistent."""
    radii = [1.0] * (max(_MACE_COVALENT_RADII) + 1)
    for atomic_number, radius in _MACE_COVALENT_RADII.items():
        radii[atomic_number] = radius
    arguments = (0.3, 0.4543, [0.1818, 0.5099, 0.2802, 0.02817], radii, 6)
    if implementation == "kokkos":
        if not symmetrix._kokkos_is_initialized():
            symmetrix._init_kokkos()
        zbl = symmetrix.ZBLKokkos(*arguments)
    else:
        zbl = symmetrix.ZBL(*arguments)

    r = fraction * (radii[z_u] + radii[z_v])
    energy, gradient = _MACE_ZBL_REFERENCE[(z_u, z_v, fraction)]
    assert zbl.compute(z_u, z_v, r) == pytest.approx(energy, rel=1e-10, abs=1e-12)
    assert zbl.compute_gradient(z_u, z_v, r) == pytest.approx(
        gradient, rel=1e-8, abs=1e-10
    )

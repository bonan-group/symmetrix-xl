"""Identify the original MACE-MP-0 radial networks across checkpoint exports."""

import hashlib
import warnings

import numpy as np

# SHA-256 of the first R0 affine weight matrix in the compact export's
# output-by-input order, rounded to little-endian FP32. These are the
# original mace_mp_0 release assets, including the two L0 and L2 variants.
_MP0_RADIAL_WEIGHTS = {
    "ca31534d782dfc4f83fda81112646d755c5b400d27cbf295d79848440edbee2e": "Small",
    "ca82d975e464791fdb2c7c9e034d9c6af2c75541513498089d3a1dbb91cf8466": "Small",
    "99c6b15a0d02a7779befdf95c3b53849bca2fc532a822ca2944315bd426f6ef2": "Medium",
    "996ba245b00543b7063939aec400038441456a4ca4bd3eac7fa1afbe90b5e07b": "Large",
    "af8933b7248c2abbf002bb8e53621fec57f526a3b70c374477a394572acce3be": "Large",
}


def warn_if_mp0(radial):
    """Warn once per load or export, including cached and renamed models."""
    if not isinstance(radial, dict):
        return
    try:
        if radial["distance_transform"]["type"] != "none":
            return
        weights = radial["networks"]["R0"]["weights"][0]
        digest = hashlib.sha256(np.asarray(weights, dtype="<f4").tobytes()).hexdigest()
    except (KeyError, TypeError, IndexError, ValueError, OverflowError):
        # Leave malformed model diagnostics to the normal schema validator.
        return
    variant = _MP0_RADIAL_WEIGHTS.get(digest)
    if variant is None:
        return
    warnings.warn(
        f"MACE-MP-0 {variant} uses the original radial network. "
        "Short contacts can cause large spline force errors, especially with "
        "256 points (issue #99). Consider MACE-MP-0b3 Medium and validate the "
        "checkpoint for your application. If retaining MP-0, check your "
        "structures with 'symmetrix check-splines' and compare forces at "
        "higher spline resolution.",
        UserWarning,
        stacklevel=2,
    )

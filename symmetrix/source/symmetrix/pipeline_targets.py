"""Shared staged-pipeline device target syntax validators without backend imports."""

import re

# A CUDA stage target is any "sm_<major><minor>" spelling the native
# capability parser accepts, and a HIP stage target is any "gfx<arch>"
# spelling; the stage target follows the loaded device rather than pinning a
# single architecture or closed allowlist.
_CUDA_STAGE_TARGET = re.compile(r"^sm_[1-9][0-9]+$")
_GFX_STAGE_TARGET = re.compile(r"^gfx[1-9][0-9a-f]{2,}$")


def is_cuda_stage_target(target: object) -> bool:
    """Whether ``target`` is a CUDA ``sm_<arch>`` stage target."""

    return isinstance(target, str) and _CUDA_STAGE_TARGET.match(target) is not None


def is_gfx_stage_target(target: object) -> bool:
    """Whether ``target`` is a HIP ``gfx<arch>`` stage target."""

    return isinstance(target, str) and _GFX_STAGE_TARGET.match(target) is not None


__all__ = ["is_cuda_stage_target", "is_gfx_stage_target"]

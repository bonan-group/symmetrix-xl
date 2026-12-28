"""Host Hygon DTK runtime discovery, major-version guard, and library preloading."""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
from pathlib import Path

_DTK_PRELOAD_ORDER = (
    "libhsa-runtime64.so",
    "libgalaxyhip.so",
    "libamdhip64.so",
    "librocblas.so",
    "libhipfft.so",
    "libhiprtc.so",
)

_DTK_LIB_SUBDIRS = (
    "lib",
    "lib64",
    "hip/lib",
    "rocblas/lib",
    "hipfft/lib",
    "hsa/lib",
    "dcc/lib",
    "llvm/lib",
)


def parse_dtk_major(text: str) -> str:
    """Normalize a Hygon DTK version string to its major version (e.g. '26').

    Accepts dotted releases ('26.04', '26.04.1', 'dtk-26.04'), legacy 4-digit
    YYMM tags ('2604', 'dtk2604'), or a bare major ('26', 'dtk26').
    """

    cleaned = text.strip()
    if not cleaned:
        return ""
    match = re.search(r"(?:^|[^0-9])(\d{2})[.]\d{2}(?:[^0-9]|$)", cleaned)
    if match:
        return match.group(1)
    match = re.search(r"dtk[-_]?(\d{2})(?:\d{2})?(?:[^0-9]|$)", cleaned, re.IGNORECASE)
    if match:
        return match.group(1)
    match = re.fullmatch(r"(\d{2})(?:\d{2})?", cleaned)
    if match:
        return match.group(1)
    return ""


def parse_dtk_release(text: str) -> str:
    """Backward-compatible alias for :func:`parse_dtk_major`."""

    return parse_dtk_major(text)


def _format_major(major: str) -> str:
    return f"{major}.x" if major.isdigit() else major


def _candidate_dtk_roots() -> list[Path]:
    roots: list[Path] = []
    seen: set[str] = set()

    def add(raw: str | Path | None) -> None:
        if not raw:
            return
        path = Path(raw).expanduser()
        key = str(path)
        if key not in seen and path.is_dir():
            seen.add(key)
            roots.append(path)

    for env_var in ("DTK_ROOT", "DTKROOT", "ROCM_PATH", "HIP_PATH"):
        add(os.environ.get(env_var))

    hipcc = shutil.which("hipcc")
    if hipcc:
        resolved = Path(hipcc).resolve()
        # DTK's hipcc is typically a symlink to <dtk_root>/llvm/bin/dcc or dcc/bin/dcc.
        if resolved.name == "dcc" and len(resolved.parents) >= 3:
            add(resolved.parents[2])
        add(Path(hipcc).parent.parent)

    add("/opt/dtk")
    return roots


def _is_dtk_root(root: Path) -> bool:
    if (root / "dcc/bin/dcc").is_file() or (root / "llvm/bin/dcc").is_file():
        return True
    hipcc = root / "bin/hipcc"
    try:
        if hipcc.exists() and hipcc.resolve().name == "dcc":
            return True
    except OSError:
        pass
    for name in (root.name, root.resolve().name):
        if "dtk" in name.lower():
            return True
    return False


def _major_from_root(root: Path) -> tuple[str, str]:
    for relative in (
        ".dtk_version",
        ".info/version",
        ".info/rocm_version",
        "version",
        "dtk_version",
    ):
        candidate = root / relative
        try:
            if candidate.is_file():
                major = parse_dtk_major(candidate.read_text(errors="ignore"))
                if major:
                    return major, str(candidate)
        except OSError:
            continue
    for path_candidate in (root, root.resolve()):
        major = parse_dtk_major(path_candidate.name)
        if major:
            return major, str(path_candidate)
    for dcc in (root / "dcc/bin/dcc", root / "llvm/bin/dcc"):
        if dcc.is_file():
            try:
                result = subprocess.run(
                    [str(dcc), "--version"],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=3,
                )
                major = parse_dtk_major(f"{result.stdout}\n{result.stderr}")
                if major:
                    return major, f"{dcc} --version"
            except (OSError, subprocess.SubprocessError):
                pass
    return "", ""


def detect_host_dtk() -> dict[str, str] | None:
    """Detect the active host Hygon DTK installation and major version."""

    override = os.environ.get("SYMMETRIX_DTK_VERSION", "").strip()
    override_major = parse_dtk_major(override) if override else ""

    for root in _candidate_dtk_roots():
        if not _is_dtk_root(root):
            continue
        if override_major:
            return {
                "root": str(root),
                "major": override_major,
                "release": override_major,
                "toolkit": f"dtk{override_major}",
                "source": "SYMMETRIX_DTK_VERSION",
            }
        major, source = _major_from_root(root)
        if major:
            return {
                "root": str(root),
                "major": major,
                "release": major,
                "toolkit": f"dtk{major}",
                "source": source,
            }
        return {
            "root": str(root),
            "major": "",
            "release": "",
            "toolkit": "",
            "source": str(root),
        }

    if override_major:
        return {
            "root": "",
            "major": override_major,
            "release": override_major,
            "toolkit": f"dtk{override_major}",
            "source": "SYMMETRIX_DTK_VERSION",
        }
    return None


def dtk_runtime_compatibility_error(toolkit: str, selector: str) -> str | None:
    """Return a human-readable incompatibility reason, or None if compatible.

    Only the DTK major version is enforced (for example DTK 26.04 and 26.10
    both match a ``dtk26`` backend, while DTK 25.x is rejected).
    """

    match = re.fullmatch(r"dtk(\d{2})(?:\d{2})?", toolkit)
    if match is None:
        return None
    expected_major = match.group(1)
    host = detect_host_dtk()
    if host is None:
        return (
            f"backend {selector!r} requires a host Hygon DTK "
            f"{_format_major(expected_major)} runtime, but no DTK installation "
            "was detected; source /opt/dtk/env.sh or set DTK_ROOT/ROCM_PATH"
        )
    host_major = host.get("major") or parse_dtk_major(host.get("release", ""))
    if host_major and host_major != expected_major:
        arch = selector.split("-", 1)[1] if "-" in selector else "gfx928"
        return (
            f"backend {selector!r} requires Hygon DTK "
            f"{_format_major(expected_major)}, but host DTK is "
            f"{_format_major(host_major)} ({host.get('root') or host.get('source')}); "
            f"install 'symmetrix-xl-dtk{host_major}-{arch}' or switch DTK"
        )
    return None


def dtk_library_directories(host: dict[str, str] | None = None) -> tuple[Path, ...]:
    """Return existing DTK shared-library directories for the active host DTK."""

    info = detect_host_dtk() if host is None else host
    if not info or not info.get("root"):
        return ()
    root = Path(info["root"])
    found: list[Path] = []
    seen: set[Path] = set()
    for relative in _DTK_LIB_SUBDIRS:
        directory = root / relative
        try:
            resolved = directory.resolve()
        except OSError:
            continue
        if resolved.is_dir() and resolved not in seen:
            seen.add(resolved)
            found.append(resolved)
    hyhal_roots: list[Path] = []
    if os.environ.get("HYHAL_PATH"):
        hyhal_roots.append(Path(os.environ["HYHAL_PATH"]).expanduser())
    hyhal_roots.append(Path("/opt/hyhal"))
    for hyhal_root in hyhal_roots:
        for sub in ("lib", "lib64"):
            directory = hyhal_root / sub
            try:
                resolved = directory.resolve()
            except OSError:
                continue
            if resolved.is_dir() and resolved not in seen:
                seen.add(resolved)
                found.append(resolved)
    return tuple(found)


def preload_dtk_libraries(toolkit: str) -> tuple[str, ...]:
    """Preload host DTK shared libraries with RTLD_LOCAL before native import.

    Release DCU wheels intentionally omit build-host DTK RPATH entries so they
    stay portable across DTK install prefixes. Preloading from the active host
    DTK populates glibc's link map so ``DT_NEEDED`` resolution succeeds even
    when ``LD_LIBRARY_PATH`` has not been exported. ``RTLD_LOCAL`` is required
    because DTK's ``librocprofiler-register.so`` and ``librocfft.so`` export
    weak ``libstdc++`` symbols that otherwise interpose on the extension's
    C++ standard library symbols during static initialization.
    """

    if not toolkit.startswith("dtk"):
        return ()
    directories = dtk_library_directories()
    if not directories:
        return ()
    loaded: list[str] = []
    for soname in _DTK_PRELOAD_ORDER:
        for directory in directories:
            candidate = directory / soname
            if not candidate.is_file():
                continue
            try:
                ctypes.CDLL(str(candidate), mode=ctypes.RTLD_LOCAL)
            except OSError:
                continue
            loaded.append(str(candidate))
            if soname == "libhiprtc.so":
                os.environ.setdefault("SYMMETRIX_JIT_HIPRTC_LIBRARY", str(candidate))
                os.environ.setdefault("SPHERICART_HIPRTC_LIBRARY", str(candidate))
            break
    return tuple(loaded)

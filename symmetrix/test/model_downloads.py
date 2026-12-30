import hashlib
import os
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve


MACEFIELD_MODEL_URL = "https://github.com/mdi-group/mace-field/releases/download/1.0.2/MACEField-MH-0-omat-dielectric.model"
MACEFIELD_MODEL_SHA256 = (
    "f92e043aaf2cd8879919db8452503553fe7b608cb749d8d169dd96d4aa094aa2"
)


class ModelDownloadDisabledError(RuntimeError):
    """Raised when routine CI forbids fetching upstream model inputs."""


def test_model_cache_dir():
    override = os.environ.get("SYMMETRIX_TEST_MODEL_CACHE_DIR")
    if override:
        return Path(override).expanduser()

    cache_home = os.environ.get("XDG_CACHE_HOME")
    if cache_home:
        return Path(cache_home).expanduser() / "symmetrix" / "test-models"

    return Path.home() / ".cache" / "symmetrix" / "test-models"


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cached_model_path(filename, url, env_var=None, sha256=None):
    if env_var:
        override = os.environ.get(env_var)
        if override:
            path = Path(override).expanduser()
            if not path.exists():
                raise FileNotFoundError(
                    f"{env_var} points to a missing model file: {path}"
                )
            return path

    cache_dir = test_model_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / filename
    if destination.exists():
        if sha256 is None or file_sha256(destination) == sha256:
            return destination
        destination.unlink()

    # Stage beside the destination so a concurrent reader (for example a
    # parallel test worker) never sees partial bytes and publishing is an
    # atomic rename within the cache directory.
    staging = destination.with_name(f".{filename}.{os.getpid()}.part")
    try:
        if os.environ.get("SYMMETRIX_TEST_MODEL_DOWNLOADS") == "0":
            raise ModelDownloadDisabledError(
                f"model download disabled for routine CI: {filename}"
            )
        urlretrieve(url, staging)
    except (OSError, URLError) as exc:
        staging.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download test model {filename} from {url}"
        ) from exc
    if sha256 is not None and file_sha256(staging) != sha256:
        staging.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded test model {filename} failed SHA-256 verification"
        )
    os.replace(staging, destination)
    return destination


def macefield_model_path():
    filename = "MACEField-MH-0-omat-dielectric.model"
    return cached_model_path(
        filename,
        MACEFIELD_MODEL_URL,
        env_var="SYMMETRIX_MACEFIELD_MODEL",
        sha256=MACEFIELD_MODEL_SHA256,
    )


def polar_model_export(path, tmp_path_factory):
    import json

    import pytest

    name = path.stem
    if path.suffix != ".json":
        torch = pytest.importorskip("torch")
        pytest.importorskip("mace")
        pytest.importorskip("graph_longrange")
        from symmetrix.extract_mace_polar import extract_mace_polar_data

        # A cached JSON can predate the native product tree export. Derive
        # the current tree from the checkpoint once for both precisions.
        model = torch.load(path, map_location="cpu", weights_only=False)
        data = extract_mace_polar_data(model.to(torch.float64))
        path = tmp_path_factory.mktemp(name) / f"{name}.json"
        path.write_text(json.dumps(data, separators=(",", ":")))
    return path

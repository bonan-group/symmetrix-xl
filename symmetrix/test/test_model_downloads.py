from pathlib import Path
import hashlib


def test_cached_model_path_uses_external_cache_and_reuses_download(
    monkeypatch, tmp_path
):
    from model_downloads import cached_model_path

    cache_dir = tmp_path / "cache"
    repo_cache = Path(__file__).parent / "model-cache"
    calls = []

    def fake_urlretrieve(url, destination):
        calls.append((url, Path(destination)))
        Path(destination).write_text("model")
        return str(destination), None

    monkeypatch.setenv("SYMMETRIX_TEST_MODEL_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("SYMMETRIX_TEST_MODEL_DOWNLOADS", raising=False)
    monkeypatch.setattr("model_downloads.urlretrieve", fake_urlretrieve)

    first = cached_model_path("example.model", "https://example.invalid/example.model")
    second = cached_model_path("example.model", "https://example.invalid/example.model")

    assert first == cache_dir / "example.model"
    assert second == first
    assert first.read_text() == "model"
    assert [url for url, _ in calls] == ["https://example.invalid/example.model"]
    # The transfer target lives in the cache directory so publishing is a rename.
    assert all(target.parent == cache_dir for _, target in calls)
    assert repo_cache not in first.parents


def test_cached_model_path_accepts_existing_env_override(monkeypatch, tmp_path):
    from model_downloads import cached_model_path

    override = tmp_path / "local.model"
    override.write_text("local")
    monkeypatch.setenv("SYMMETRIX_MACEFIELD_MODEL", str(override))

    path = cached_model_path(
        "MACEField-MH-0-omat-dielectric.model",
        "https://example.invalid/MACEField-MH-0-omat-dielectric.model",
        env_var="SYMMETRIX_MACEFIELD_MODEL",
    )

    assert path == override


def test_cached_model_path_replaces_corrupt_cached_download(monkeypatch, tmp_path):
    from model_downloads import cached_model_path

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    destination = cache_dir / "example.model"
    destination.write_bytes(b"corrupt")
    expected = b"verified model"
    expected_sha256 = hashlib.sha256(expected).hexdigest()
    calls = []

    def fake_urlretrieve(url, path):
        calls.append((url, Path(path)))
        Path(path).write_bytes(expected)
        return str(path), None

    monkeypatch.setenv("SYMMETRIX_TEST_MODEL_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("SYMMETRIX_TEST_MODEL_DOWNLOADS", raising=False)
    monkeypatch.setattr("model_downloads.urlretrieve", fake_urlretrieve)

    path = cached_model_path(
        "example.model",
        "https://example.invalid/example.model",
        sha256=expected_sha256,
    )

    assert path.read_bytes() == expected
    assert [url for url, _ in calls] == ["https://example.invalid/example.model"]
    assert all(Path(target).parent == cache_dir for _, target in calls)


def test_cached_model_path_fails_closed_when_downloads_are_disabled(
    monkeypatch, tmp_path
):
    from model_downloads import ModelDownloadDisabledError, cached_model_path

    calls = []
    monkeypatch.setenv("SYMMETRIX_TEST_MODEL_DOWNLOADS", "0")
    monkeypatch.setenv("SYMMETRIX_TEST_MODEL_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(
        "model_downloads.urlretrieve",
        lambda *args: calls.append(args),
    )

    import pytest

    with pytest.raises(ModelDownloadDisabledError):
        cached_model_path("example.model", "https://example.invalid/example.model")
    assert calls == []


def test_cached_model_path_never_exposes_a_partial_download(monkeypatch, tmp_path):
    """A sibling process reading the cache mid-transfer sees no partial file."""
    from model_downloads import cached_model_path

    cache_dir = tmp_path / "cache"
    destination = cache_dir / "example.model"
    observed = {}

    def fake_urlretrieve(url, path):
        # Like urllib, the transfer target exists with partial content while
        # the download is still running.
        Path(path).write_bytes(b"par")
        observed["target"] = Path(path)
        observed["partial_visible_at_destination"] = destination.exists()
        Path(path).write_bytes(b"model")
        return str(path), None

    monkeypatch.setenv("SYMMETRIX_TEST_MODEL_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("SYMMETRIX_TEST_MODEL_DOWNLOADS", raising=False)
    monkeypatch.setattr("model_downloads.urlretrieve", fake_urlretrieve)

    path = cached_model_path("example.model", "https://example.invalid/example.model")

    assert path.read_bytes() == b"model"
    assert observed["partial_visible_at_destination"] is False
    # The staging file must share the cache directory so publishing is a rename.
    assert observed["target"].parent == cache_dir
    assert [entry.name for entry in cache_dir.iterdir()] == ["example.model"]

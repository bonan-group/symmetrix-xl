from __future__ import annotations

from types import SimpleNamespace


import conftest


class _CollectedItem:
    def __init__(self, *markers: str, keywords: tuple[str, ...] = ()):
        self.keywords = {
            **{marker: True for marker in markers},
            **{keyword: True for keyword in keywords},
        }
        self._applied_markers = [SimpleNamespace(name=marker) for marker in markers]
        self.markers = []

    def iter_markers(self):
        return iter(self._applied_markers)

    def add_marker(self, marker):
        self.markers.append(marker)


def test_backend_independent_collection_does_not_load_native_backend(monkeypatch):
    monkeypatch.delenv("SYMMETRIX_REQUIRED_TEST_MANIFEST", raising=False)

    def unexpected_query():
        raise AssertionError("backend-independent collection queried native state")

    monkeypatch.setattr(conftest, "_native_capabilities", unexpected_query)

    conftest.pytest_collection_modifyitems(
        SimpleNamespace(), [_CollectedItem("ordinary_test")]
    )


def test_host_tests_are_skipped_on_device_backends(monkeypatch):
    monkeypatch.delenv("SYMMETRIX_REQUIRED_TEST_MANIFEST", raising=False)
    monkeypatch.setattr(
        conftest,
        "_native_capabilities",
        lambda: {"available": True, "backend": "hip"},
    )
    item = _CollectedItem("host")

    conftest.pytest_collection_modifyitems(SimpleNamespace(), [item])

    assert len(item.markers) == 1
    assert item.markers[0].mark.name == "skip"
    assert item.markers[0].mark.kwargs == {"reason": "requires a host backend"}

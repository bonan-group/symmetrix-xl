"""The evaluation contract every staged session exposes.

A staged session owns one admitted stage bundle and evaluates a geometry in
one call.  The public :class:`symmetrix.pipeline.PipelineSession` serves the
checkpoint-stepped surface of the same bundle; this protocol is the narrower
evaluation contract the calculator consumes, so a caller that only needs
``atoms -> result`` does not depend on which session object it holds.

The shape is declared here and nowhere else: a new staged entry point that
wants to serve the calculator implements these four members, and the
calculator's stored session is typed by this protocol rather than by the
concrete class that built it.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

__all__ = ["StagedSession"]


@runtime_checkable
class StagedSession(Protocol):
    """One admitted staged bundle plus a per-geometry evaluation.

    ``family`` is the resolved cursor family (``"foundation"`` or ``"mh1"``),
    ``stages`` the admitted stage order, and ``bundle`` the prepared record
    the session admitted.  The two concrete implementations publish different
    bundle shapes -- the route a mapping, the session its ``PreparedArtifacts``
    record -- so ``bundle`` stays ``Any``: the shapes are deliberate and a
    caller that needs one reads it from the object it knows, never through a
    conversion this protocol would impose.  ``evaluate`` prepares the
    evaluation state it needs on first call and returns the same reduced
    result mapping the staged calculator consumes.  ``close`` releases the
    session; a closed session refuses further evaluations.
    """

    @property
    def family(self) -> str:
        """The resolved cursor family."""
        ...

    @property
    def stages(self) -> tuple[str, ...]:
        """The admitted stage order."""
        ...

    @property
    def bundle(self) -> Any:
        """The prepared stage-bundle record this session admitted."""
        ...

    def evaluate(
        self,
        atoms: Any,
        *,
        electric_field: Any = None,
        neighbor_backend: str = "automatic",
        alchemical: Any = None,
    ) -> dict[str, Any]:
        """Run one complete staged evaluation over ``atoms``."""
        ...

    def close(self) -> None:
        """Release the session's evaluator and cursor."""
        ...

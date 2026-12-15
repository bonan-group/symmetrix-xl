from symmetrix import Symmetrix


def debug_factorized_symmetrix(*args, **kwargs):
    """Construct a calculator on the prepared direct route, artifact-free at run time.

    ``streamed_edges='direct'`` selects the prepared direct path.  Direct
    execution refuses to prepare a graph, or to run a production evaluation,
    without a qualified R1 artifact, so the artifact-free reference is the
    stateful route the execution observer admits: the evaluator keeps its
    ``serial_reference`` plan and launches no generated module.
    """

    kwargs["streamed_edges"] = "direct"
    calculator = Symmetrix(*args, **kwargs)
    calculator.evaluator._set_factorized_observer(True)
    return calculator

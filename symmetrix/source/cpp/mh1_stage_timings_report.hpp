// The one serialization of the MH1 stage timing records.
//
// Every binding translation unit that publishes a native forward or reverse
// report (direct composition, walk accessors) renders the timing record here,
// so a stage name means the same thing wherever it appears and the vocabulary
// cannot drift between the direct and walk seams.
//
// Nothing here evaluates anything, and nothing here is a public capability: the
// header is included by the evaluator's binding translation unit only.

#ifndef SYMMETRIX_MH1_STAGE_TIMINGS_REPORT_HPP
#define SYMMETRIX_MH1_STAGE_TIMINGS_REPORT_HPP

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "mh1_pipeline_forward.hpp"
#include "mh1_pipeline_reverse.hpp"

namespace py = pybind11;

namespace symmetrix::mh1_pipeline::binding {

// One stage's timing in seconds, with the count of completed executions.
[[nodiscard]] inline py::dict stage_timing_report(const StageTiming& timing)
{
    py::dict report;
    report["last_seconds"] = timing.last_seconds;
    report["cumulative_seconds"] = timing.cumulative_seconds;
    report["count"] = timing.count;
    return report;
}

// The forward record in the evaluator's own forward order, or None when the
// composition was not timed.  A missing record is never rendered as a set of
// zero durations that would read like measurements.
[[nodiscard]] inline py::object forward_stage_timing_report(
    const Mh1PipelineForwardReport& report)
{
    if (!report.stage_timing_enabled) {
        return py::none();
    }
    const auto& timings = report.timings;
    py::dict rendered;
    rendered["begin"] = stage_timing_report(timings.begin.timing());
    rendered["e"] = stage_timing_report(timings.e.timing());
    rendered["h0_up_interlude"] =
        stage_timing_report(timings.h0_up_interlude.timing());
    rendered["h0_forward_probe"] =
        stage_timing_report(timings.h0_forward_probe.timing());
    rendered["r0_forward"] =
        stage_timing_report(timings.r0_forward.timing());
    rendered["h0_forward"] =
        stage_timing_report(timings.h0_forward.timing());
    rendered["h1_up_interlude"] =
        stage_timing_report(timings.h1_up_interlude.timing());
    rendered["h1_forward_probe"] =
        stage_timing_report(timings.h1_forward_probe.timing());
    rendered["r1_forward"] =
        stage_timing_report(timings.r1_forward.timing());
    rendered["h1_forward"] =
        stage_timing_report(timings.h1_forward.timing());
    rendered["readout"] = stage_timing_report(timings.readout.timing());
    rendered["energy_tail"] =
        stage_timing_report(timings.energy_tail.timing());
    return rendered;
}

// The reverse record in the evaluator's own reverse order, or None when the
// composition was not timed.
[[nodiscard]] inline py::object reverse_stage_timing_report(
    const Mh1PipelineReverseReport& report)
{
    if (!report.stage_timing_enabled) {
        return py::none();
    }
    const auto& timings = report.timings;
    py::dict rendered;
    rendered["begin"] = stage_timing_report(timings.begin.timing());
    rendered["h1_reverse"] =
        stage_timing_report(timings.h1_reverse.timing());
    rendered["m1_reverse"] =
        stage_timing_report(timings.m1_reverse.timing());
    rendered["r1_reverse"] =
        stage_timing_report(timings.r1_reverse.timing());
    rendered["fold"] = stage_timing_report(timings.fold.timing());
    rendered["h0_reverse"] =
        stage_timing_report(timings.h0_reverse.timing());
    rendered["m0_reverse"] =
        stage_timing_report(timings.m0_reverse.timing());
    rendered["r0_reverse"] =
        stage_timing_report(timings.r0_reverse.timing());
    rendered["zbl"] = stage_timing_report(timings.zbl.timing());
    rendered["node_forces"] =
        stage_timing_report(timings.node_forces.timing());
    rendered["stress"] = stage_timing_report(timings.stress.timing());
    return rendered;
}

}  // namespace symmetrix::mh1_pipeline::binding

#endif  // SYMMETRIX_MH1_STAGE_TIMINGS_REPORT_HPP

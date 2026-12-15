#ifndef SYMMETRIX_MH1_STAGE_TIMING_HPP
#define SYMMETRIX_MH1_STAGE_TIMING_HPP

// Opt-in, synchronized stage timing for the MH1 staged composition.
//
// The stages a profile needs are the stage boundaries the composition already
// has, so the timing seam is a counter beside each of them rather than a second
// implementation.  The rules match the reciprocal-space timing policy
// (`fourier_d3_timing.hpp`) but this record is MH1's own: it does not depend on
// the FourierD3 path's types or diagnostics.
//
//   * opt-in only.  The timer follows `SYMMETRIX_MH1_STAGE_TIMING` at evaluator
//     construction and the evaluator setter; a disabled timer records nothing,
//     and a caller reads "no timing was collected" from the absent
//     `stage_timing` record rather than from a zero that looks like a
//     measurement.
//   * synchronized.  A stage is bracketed by a Kokkos fence before it starts
//     and after it finishes, so the interval covers the device work the stage
//     launched instead of the time spent enqueueing it.  Without the fences a
//     GPU stage would be timed as microseconds of host submission.
//   * one owner per interval.  Each stage names exactly one seam; a stage that
//     did not run keeps `count == 0` (the memoized first-evaluation probes and
//     message proofs are the expected cases) and is never rendered as a zero
//     duration.
//
// The unit is seconds, `count` is the number of completed executions of the
// stage, `last_seconds` the most recent one, and `cumulative_seconds` the sum
// over every completed one.  A throwing stage records nothing because it never
// reaches `StageObservation::stop()`.
//
// Nothing here is a performance claim: an enabled run fences between stages and
// therefore perturbs the execution it measures.  These numbers locate where an
// evaluation spends time; benchmark drivers measure performance with their own
// protocols.

#include <chrono>
#include <cstdint>

#include <Kokkos_Core.hpp>

namespace symmetrix::mh1_pipeline {

// One stage's timing record.
struct StageTiming {
    std::uint64_t count = 0;
    double last_seconds = 0.0;
    double cumulative_seconds = 0.0;
};

// Accumulates one stage across every completed execution.
class StageTimer {
public:
    void record(const double seconds) noexcept
    {
        ++timing_.count;
        timing_.last_seconds = seconds;
        timing_.cumulative_seconds += seconds;
    }

    [[nodiscard]] const StageTiming& timing() const noexcept { return timing_; }

private:
    StageTiming timing_{};
};

// Brackets one execution of a stage.  The start marker is the constructor and
// the record step is the explicit `stop()`, so a body that throws on its way out
// (a validation refusal) records nothing -- unlike a destructor, `stop()` only
// runs on the completed path.  Disabled: the constructor and `stop()` each
// return after one branch, with no fence, clock read, allocation, or string
// work.
class StageObservation {
public:
    StageObservation(StageTimer& timer, const bool enabled)
        : timer_(&timer), enabled_(enabled)
    {
        if (enabled_) {
            Kokkos::fence();
            start_ = std::chrono::steady_clock::now();
        }
    }

    StageObservation(const StageObservation&) = delete;
    StageObservation& operator=(const StageObservation&) = delete;

    void stop()
    {
        if (!enabled_)
            return;
        Kokkos::fence();
        timer_->record(std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start_).count());
    }

private:
    StageTimer* timer_;
    bool enabled_;
    std::chrono::steady_clock::time_point start_{};
};

}  // namespace symmetrix::mh1_pipeline

#endif  // SYMMETRIX_MH1_STAGE_TIMING_HPP

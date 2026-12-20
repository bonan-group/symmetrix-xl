#pragma once

#include "jit_schedule_cache.hpp"

#include <cuda.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace symmetrix::execution {

// A set of equivalent kernels with a target-specific incumbent. No timing,
// allocations, file I/O or synchronization on the resolved launch path.
class CudaScheduleTuner {
    using Json = nlohmann::json;
    static constexpr int samples = 7;
    static constexpr double minimum_gain = 0.02;

    struct Event {
        CUevent handle = nullptr;
        Event() { check(cuEventCreate(&handle, CU_EVENT_DEFAULT)); }
        ~Event() { cuEventDestroy(handle); }
        Event(const Event&) = delete;
        Event& operator=(const Event&) = delete;
    };

    static void check(CUresult status)
    {
        if (status != CUDA_SUCCESS) {
            const char* message = nullptr;
            cuGetErrorString(status, &message);
            throw std::runtime_error(std::string("CUDA schedule tuning failed: ")
                + (message ? message : "unknown error"));
        }
    }

public:
    CudaScheduleTuner(ScheduleCache cache, int incumbent, int count,
        std::string stage)
        : cache_(std::move(cache)), incumbent_(incumbent), count_(count),
          stage_(std::move(stage))
    {
        if (auto cached = cache_.read(); cached && valid(*cached)) {
            result_ = std::move(*cached);
            status_ = "hit";
            winner_.store(result_.at("index").get<int>());
        }
    }

    int winner() const noexcept { return winner_.load(std::memory_order_acquire); }

    Json report() const
    {
        std::lock_guard lock(mutex_);
        return {{"status", status_}, {"cache_key", cache_.key()},
            {"cache_path", cache_.path()}, {"result", result_}};
    }

    // The caller supplies private output buffers. Preparation, comparison and
    // scratch resets stay outside the measured event pairs.
    template<class Prepare, class Launch, class Validate>
    int measure(CUstream stream, Prepare prepare, Launch launch,
        Validate validate, Json workload)
    {
        std::lock_guard lock(mutex_);
        if (const int ready = winner(); ready >= 0)
            return ready;
        Event start, stop;
        // Retain the reference until every other candidate has passed.
        // The trial buffer can then be reused for every timing sample.
        for (int i = 0; i < count_; ++i) {
            const int slot = i == 0 ? 0 : 1;
            prepare(slot);
            launch(i, slot);
            if (i == 0)
                continue;
            check(cuStreamSynchronize(stream));
            if (!validate())
                throw std::runtime_error(
                    stage_ + " autotune parity check failed for candidate "
                    + std::to_string(i) + "; no selection was cached");
        }

        std::vector<std::array<float, samples>> times(count_);
        for (int round = 0; round < samples; ++round) {
            for (int turn = 0; turn < count_; ++turn) {
                const int i = round % 2 ? count_ - 1 - turn : turn;
                prepare(0);
                check(cuEventRecord(start.handle, stream));
                launch(i, 0);
                check(cuEventRecord(stop.handle, stream));
                check(cuEventSynchronize(stop.handle));
                float ms = 0;
                check(cuEventElapsedTime(&ms, start.handle, stop.handle));
                if (!(ms > 0) || !std::isfinite(ms))
                    throw std::runtime_error("Invalid CUDA autotune event time");
                times[i][round] = ms * 1000.0f;
            }
        }
        std::vector<double> medians;
        for (auto& row : times) {
            std::sort(row.begin(), row.end());
            medians.push_back(row[samples/2]);
        }
        const int index = select(medians);
        result_ = {{"index", index}, {"median_us", medians},
            {"samples", samples}, {"parity", true}, {"workload", std::move(workload)}};
        status_ = cache_.write(result_) ? "measured" : "memory_only";
        winner_.store(index, std::memory_order_release);
        return index;
    }

private:
    int select(const std::vector<double>& times) const
    {
        const auto best = std::min_element(times.begin(), times.end());
        return *best < (1-minimum_gain)*times[incumbent_]
            ? static_cast<int>(best-times.begin()) : incumbent_;
    }

    bool valid(const Json& result) const
    {
        if (!result.contains("index") || !result.at("index").is_number_integer()
            || !result.contains("parity") || result.at("parity") != true
            || !result.contains("samples") || result.at("samples") != samples
            || !result.contains("median_us") || !result.contains("workload")
            || !result.at("workload").is_object())
            return false;
        const auto& times = result.at("median_us");
        if (!times.is_array() || times.size() != static_cast<std::size_t>(count_))
            return false;
        for (const auto& time : times)
            if (!time.is_number() || !(time.get<double>() > 0)
                || !std::isfinite(time.get<double>()))
                return false;
        return result.at("index") == select(times.get<std::vector<double>>());
    }

    ScheduleCache cache_;
    int incumbent_;
    int count_;
    std::string stage_;
    mutable std::mutex mutex_;
    std::atomic<int> winner_{-1};
    std::string status_ = "pending";
    Json result_;
};

} // namespace symmetrix::execution

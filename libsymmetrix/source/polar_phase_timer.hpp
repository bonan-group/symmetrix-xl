#pragma once

#include <Kokkos_Core.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

namespace symmetrix::mace_polar {

// Opt-in serial phase timing. Nested intervals are exclusive so a layer
// exchange is attributed to communication even inside the backbone walk.
class PhaseTimer {
    using Clock = std::chrono::steady_clock;
    struct Record {
        std::map<std::string, double> seconds;
        Clock::time_point last;
        const char* current = nullptr;
    };
    static Record& record()
    {
        static thread_local Record r;
        return r;
    }
    const char* previous_ = nullptr;
    static void transition(const char* name)
    {
        auto& r = record();
        Kokkos::fence("Polar profiling boundary");
        const auto now = Clock::now();
        if (r.current)
            r.seconds[r.current] += std::chrono::duration<double>(now - r.last).count();
        r.last = now;
        r.current = name;
    }

public:
    static bool enabled()
    {
        static const bool value = [] {
            const auto* setting = std::getenv("SYMMETRIX_POLAR_PROFILE");
            return setting && std::strcmp(setting, "1") == 0;
        }();
        return value;
    }

    explicit PhaseTimer(const char* name)
    {
        if (enabled()) {
            previous_ = record().current;
            transition(name);
        }
    }
    ~PhaseTimer()
    {
        if (enabled()) transition(previous_);
    }
    static void report(int rank, long long step)
    {
        if (!enabled()) return;
        std::string row = "Polar phases_us rank=" + std::to_string(rank)
            + " step=" + std::to_string(step);
        for (auto& [name, seconds] : record().seconds) {
            row += " " + name + "=" + std::to_string(seconds * 1e6);
            seconds = 0;
        }
        std::fprintf(stderr, "%s\n", row.c_str());
    }
};

}  // namespace symmetrix::mace_polar

#pragma once

#include <Kokkos_Core.hpp>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>

namespace symmetrix {
// A nonblocking stream is required when Kokkos uses the legacy default
// stream. The two events order packet reuse across the streams.
struct HaloStream {
  hipStream_t stream = nullptr;
  hipEvent_t packed = nullptr, received = nullptr;
  std::optional<Kokkos::HIP> execution;
  bool wait_for_pack = true;

  static void check(hipError_t status)
  {
    if (status != hipSuccess)
      throw std::runtime_error(std::string("HIP halo stream: ")+hipGetErrorString(status));
  }

  void initialize()
  {
    check(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    check(hipEventCreateWithFlags(&packed,hipEventDisableTiming));
    check(hipEventCreateWithFlags(&received,hipEventDisableTiming));
    execution.emplace(stream);
  }

  ~HaloStream()
  {
    execution.reset();
    if (received) (void)hipEventDestroy(received);
    if (packed) (void)hipEventDestroy(packed);
    if (stream) (void)hipStreamDestroy(stream);
  }

  template<class Exchange>
  void run(hipStream_t compute, Exchange exchange, const std::function<void()>& interior)
  {
    check(hipEventRecord(packed,compute));
    // On gfx906, queuing both launches behind a pending pack lets
    // interior R1 occupy the device before RCCL can make progress.
    // Wait only for the pack event, then enqueue RCCL first. There
    // is no host wait for transfer completion or artificial delay.
    if (wait_for_pack) check(hipEventSynchronize(packed));
    check(hipStreamWaitEvent(stream,packed,0));
    exchange(*execution);
    check(hipEventRecord(received,stream));
    interior();
    check(hipStreamWaitEvent(compute,received,0));
  }
};
}  // namespace symmetrix

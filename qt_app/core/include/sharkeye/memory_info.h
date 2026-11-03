// Process memory numbers used to log the pipeline's stages and to decide whether SAM can
// safely run. Header-only so it needs no entry in the three platforms' source lists.
#pragma once

#include <cstdint>
#include <cstdlib>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <mach/mach.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#endif

namespace sharkeye {

// Physical footprint: the number iOS compares against the app's memory limit. Note that it does
// not include IOSurface pixel buffers on macOS. Returns -1 where the platform has no equivalent.
inline int64_t PhysFootprintBytes() {
#if defined(__APPLE__)
  task_vm_info_data_t info;
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) !=
      KERN_SUCCESS) {
    return -1;
  }
  return static_cast<int64_t>(info.phys_footprint);
#else
  return -1;
#endif
}

// Highest physical footprint so far in this process's life, or -1 if unavailable.
inline int64_t PeakFootprintBytes() {
#if defined(__APPLE__)
  task_vm_info_data_t info;
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) !=
      KERN_SUCCESS) {
    return -1;
  }
  return info.ledger_phys_footprint_peak;
#else
  return -1;
#endif
}

// Bytes this process can still allocate before iOS kills it, or -1 when no limit is known
// (desktop, simulator). SHARKEYE_FAKE_AVAILABLE_MB overrides it so the low-memory path can be
// tested from the CLI.
inline int64_t AvailableMemoryBytes() {
  if (const char* fake = std::getenv("SHARKEYE_FAKE_AVAILABLE_MB")) {
    return static_cast<int64_t>(std::atoll(fake)) * 1000 * 1000;
  }
#if defined(__APPLE__) && TARGET_OS_IPHONE
  const size_t available = os_proc_available_memory();
  return available > 0 ? static_cast<int64_t>(available) : -1;  // 0: no limit (simulator)
#else
  return -1;
#endif
}

}  // namespace sharkeye

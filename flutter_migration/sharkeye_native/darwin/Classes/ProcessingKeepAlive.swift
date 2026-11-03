// SKETCH — not compiled. iPad-only: keep a long analysis running.
//
// This has no Mac/Windows equivalent and is the iPad-specific work you can't avoid with
// ANY framework (Flutter, Qt, native): iPadOS suspends a backgrounded app within seconds.
// API names below follow iPadOS 26's continued-processing tasks — verify against the
// current SDK before relying on them.
#if os(iOS)
import BackgroundTasks
import UIKit

final class ProcessingKeepAlive {
  static let shared = ProcessingKeepAlive()

  // Must match a BGTaskSchedulerPermittedIdentifiers entry in Info.plist
  // (e.g. "org.bosl.sharkeye.process.*").
  private let identifierPrefix = "org.bosl.sharkeye.process"
  private var task: AnyObject?  // BGContinuedProcessingTask on iOS 26+
  private var onExpire: (() -> Void)?

  func begin(jobId: String, onExpire: @escaping () -> Void) {
    self.onExpire = onExpire
    DispatchQueue.main.async {
      // 1. While on screen: don't let auto-lock suspend us mid-video.
      UIApplication.shared.isIdleTimerDisabled = true
    }

    // 2. If the user switches apps: ask the system to keep running this user-initiated job
    //    (shows a system progress UI). Without this, plan for checkpoint + resume per video.
    if #available(iOS 26.0, *) {
      let id = "\(identifierPrefix).\(jobId)"
      BGTaskScheduler.shared.register(forTaskWithIdentifier: id, using: nil) { [weak self] task in
        guard let task = task as? BGContinuedProcessingTask else { return }
        self?.task = task
        task.progress.totalUnitCount = 1000
        task.expirationHandler = { self?.onExpire?() }  // system reclaimed resources -> cancel
      }
      let request = BGContinuedProcessingTaskRequest(
        identifier: id, title: "Analyzing drone footage", subtitle: "Starting…")
      request.strategy = .fail
      // Background GPU/Neural Engine use needs an extra entitlement and device support.
      if BGTaskScheduler.supportedResources.contains(.gpu) {
        request.requiredResources = .gpu
      }
      try? BGTaskScheduler.shared.submit(request)
    }
  }

  func update(fraction: Double) {
    if #available(iOS 26.0, *), let task = task as? BGContinuedProcessingTask {
      task.progress.completedUnitCount = Int64(fraction * 1000)
    }
  }

  func end(jobId: String) {
    if #available(iOS 26.0, *), let task = task as? BGContinuedProcessingTask {
      task.setTaskCompleted(success: true)
    }
    task = nil
    DispatchQueue.main.async { UIApplication.shared.isIdleTimerDisabled = false }
  }
}
#endif

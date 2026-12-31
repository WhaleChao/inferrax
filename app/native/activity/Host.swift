// Shows the engine in the Dynamic Island, or in the menu bar on Macs without one. macOS places it
// next to its own indicators, which a window of the app could only cover.

import ActivityKit
import Foundation
import os

private let logger = Logger(subsystem: "com.inferrax.app", category: "activity")

/// What `irx_activity_show` returns. The numbers are known to src/gui.rs.
private enum Outcome: Int32 {
    case refused, shown
    /// macOS only starts an activity while the app is in front.
    case later
}

/// A state older than this is shown as out of date, in case the app crashed.
private let lifetime: TimeInterval = 90
/// macOS ends an activity after eight hours. An older one that is gone was not swiped away.
private let longest: TimeInterval = 7.9 * 3600

@available(macOS 27.3, *)
private final class Host: @unchecked Sendable {
    static let shared = Host()

    private let queue = DispatchQueue(label: "com.inferrax.activity")
    private var activity: Activity<EngineActivity>?
    private var started = Date.distantPast
    private var last: Task<Void, Never>?

    /// Work that has to happen in order, off the main thread.
    private func then(_ work: @escaping @Sendable () async -> Void) {
        let before = last
        last = Task.detached {
            await before?.value
            await work()
        }
    }

    func show(_ state: EngineActivity.ContentState) -> Outcome {
        queue.sync {
            let content = ActivityContent(state: state, staleDate: Date(timeIntervalSinceNow: lifetime))
            if let activity {
                // The user can swipe it away. It then stays away until the next load.
                if activity.activityState == .active || activity.activityState == .stale {
                    then { await activity.update(content) }
                }
                return .shown
            }
            // Left over from an app that did not quit normally.
            for old in Activity<EngineActivity>.activities {
                then { await old.end(nil, dismissalPolicy: .immediate) }
            }
            do {
                activity = try Activity.request(attributes: EngineActivity(), content: content)
                started = Date()
                return .shown
            } catch ActivityAuthorizationError.visibility {
                return .later
            } catch {
                logger.error("macOS did not show the live activity: \(String(describing: error), privacy: .public)")
                return .refused
            }
        }
    }

    /// Forget an activity that reached the time limit. The next `show` starts a new one.
    func renew() -> Bool {
        queue.sync {
            guard let old = activity, old.activityState != .active, old.activityState != .stale,
                Date().timeIntervalSince(started) > longest
            else { return false }
            activity = nil
            return true
        }
    }

    func end(wait: Bool) {
        let finished = DispatchSemaphore(value: 0)
        queue.sync {
            for old in Activity<EngineActivity>.activities {
                then { await old.end(nil, dismissalPolicy: .immediate) }
            }
            activity = nil
            then { finished.signal() }
        }
        if wait { _ = finished.wait(timeout: .now() + 1) }
    }
}

/// 0: not possible here. 1: turned off in System Settings. 2: ready.
@_cdecl("irx_activity_support")
public func activitySupport() -> Int32 {
    guard #available(macOS 27.3, *), let plugins = Bundle.main.builtInPlugInsURL else { return 0 }
    // Only the packaged app has the extension that draws it.
    let widget = plugins.appendingPathComponent("InferraxActivity.appex")
    guard FileManager.default.fileExists(atPath: widget.path) else { return 0 }
    return ActivityAuthorizationInfo().areActivitiesEnabled ? 2 : 1
}

/// `state` is `EngineActivity.ContentState` as JSON.
@_cdecl("irx_activity_show")
public func activityShow(state: UnsafePointer<CChar>) -> Int32 {
    guard #available(macOS 27.3, *) else { return Outcome.refused.rawValue }
    do {
        let json = Data(String(cString: state).utf8)
        return Host.shared.show(try JSONDecoder().decode(EngineActivity.ContentState.self, from: json)).rawValue
    } catch {
        logger.error("the live activity could not be read: \(String(describing: error), privacy: .public)")
        return Outcome.refused.rawValue
    }
}

@_cdecl("irx_activity_renew")
public func activityRenew() -> Bool {
    guard #available(macOS 27.3, *) else { return false }
    return Host.shared.renew()
}

@_cdecl("irx_activity_end")
public func activityEnd(wait: Bool) {
    if #available(macOS 27.3, *) { Host.shared.end(wait: wait) }
}

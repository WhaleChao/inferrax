// What the app tells macOS about the running model. The app and its extension both compile this.

import ActivityKit
import Foundation

@available(macOS 27.3, *)
struct EngineActivity: ActivityAttributes {
    enum Phase: Int, Codable {
        case busy, running, notResponding, failed
    }

    /// The same as `Glance` in src/glance.rs, which describes the fields.
    struct ContentState: Codable, Hashable {
        var phase: Phase
        var model: String
        var label: String
        var short: String
        var badge: String
        var status: String
        var value: String
        var unit: String
        var fill: Double?
        var note: String
    }
}

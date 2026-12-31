// Draws the engine in the Dynamic Island. This is the whole app extension.

import ActivityKit
import SwiftUI
import WidgetKit

private let cyan = Color(red: 0.122, green: 0.839, blue: 0.949)
private let unlit = Color(white: 0.24)
/// The app brings up the running model for it.
private let link = URL(string: "inferrax://active")

extension EngineActivity.Phase {
    var color: Color {
        switch self {
        case .busy, .notResponding: Color(red: 1.0, green: 0.74, blue: 0.29)
        case .running: Color(red: 0.27, green: 0.83, blue: 0.51)
        case .failed: Color(red: 1.0, green: 0.49, blue: 0.46)
        }
    }
}

/// Polygons of the logo, on the grid of assets/icon.swift.
struct Mark: Shape {
    let shapes: [[(CGFloat, CGFloat)]]
    func path(in area: CGRect) -> Path {
        let scale = min(area.width / 1051, area.height / 914)
        var path = Path()
        for shape in shapes {
            path.addLines(shape.map { CGPoint(x: area.minX + ($0.0 - 28) * scale, y: area.minY + ($0.1 - 45) * scale) })
            path.closeSubpath()
        }
        return path
    }
}

struct Logo: View {
    var body: some View {
        ZStack {
            Mark(shapes: [
                [(28, 250), (235, 45), (235, 297), (28, 297)],
                [
                    (340, 45), (478, 45), (698, 320), (917, 45), (1079, 45), (341, 959), (28, 959), (28, 500),
                    (235, 297), (235, 753), (345, 753), (547, 505), (383, 297), (235, 297), (340, 192),
                ],
                [(847, 505), (1079, 790), (1079, 959), (917, 959), (700, 690)],
            ]).fill(.white)
            Mark(shapes: [[(1079, 130), (1079, 215), (482, 959), (410, 959)]]).fill(cyan)
        }
        .frame(width: 21, height: 18.3)
    }
}

/// Slanted strokes, like the slash in the logo.
struct Strokes: Shape {
    let count: Int
    let shown: Int
    func path(in area: CGRect) -> Path {
        let lean = area.height * 0.445
        let pitch = (area.width - lean) / CGFloat(count)
        var path = Path()
        for i in 0..<shown {
            let x = area.minX + CGFloat(i) * pitch
            path.move(to: CGPoint(x: x, y: area.maxY))
            path.addLine(to: CGPoint(x: x + pitch * 0.7, y: area.maxY))
            path.addLine(to: CGPoint(x: x + pitch * 0.7 + lean, y: area.minY))
            path.addLine(to: CGPoint(x: x + lean, y: area.minY))
            path.closeSubpath()
        }
        return path
    }
}

struct Meter: View {
    let fill: Double
    private let count = 32
    var body: some View {
        let lit = fill <= 0 ? 0 : min(max(Int((fill * Double(count)).rounded()), 1), count)
        ZStack {
            Strokes(count: count, shown: count).fill(unlit)
            Strokes(count: count, shown: lit).fill(cyan)
        }
        .frame(height: 13)
        .accessibilityHidden(true)
    }
}

/// The speed is white. A state has its colour.
struct Short: View {
    let state: EngineActivity.ContentState
    var body: some View {
        Text(state.short)
            .font(.caption).fontWeight(.semibold).monospacedDigit().lineLimit(1).minimumScaleFactor(0.8)
            .foregroundStyle(state.badge.isEmpty ? state.phase.color : .white)
    }
}

struct Name: View {
    let state: EngineActivity.ContentState
    var body: some View {
        HStack(spacing: 8) {
            Logo().accessibilityHidden(true)
            Text(state.model).font(.callout).fontWeight(.semibold).lineLimit(1).truncationMode(.middle)
        }
    }
}

struct Status: View {
    let state: EngineActivity.ContentState
    var body: some View {
        Text(state.status).font(.callout).fontWeight(.semibold).lineLimit(1)
            .foregroundStyle(state.status == state.label ? state.phase.color : .primary)
    }
}

/// The main figure or the problem, and what it means.
struct Details: View {
    let state: EngineActivity.ContentState
    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            if state.phase == .failed {
                Text(state.value).font(.body).fontWeight(.semibold).lineLimit(2)
            } else {
                HStack(alignment: .firstTextBaseline, spacing: 7) {
                    Text(state.value).font(.system(size: 30, weight: .semibold)).monospacedDigit()
                    Text(state.unit).font(.callout).foregroundStyle(.secondary)
                }
                .lineLimit(1)
            }
            HStack(spacing: 14) {
                if let fill = state.fill { Meter(fill: fill) }
                if !state.note.isEmpty {
                    Text(state.note).font(.callout).monospacedDigit().foregroundStyle(.secondary).lineLimit(1).layoutPriority(1)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
    }
}

struct EngineWidget: Widget {
    var body: some WidgetConfiguration {
        ActivityConfiguration(for: EngineActivity.self) { context in
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Name(state: context.state)
                    Spacer()
                    Status(state: context.state)
                }
                Details(state: context.state)
            }
            .padding(14)
            // The logo is white.
            .environment(\.colorScheme, .dark)
            .activityBackgroundTint(.black)
            .opacity(context.isStale ? 0.5 : 1)
            .widgetURL(link)
        } dynamicIsland: { context in
            let state = context.state
            return DynamicIsland {
                DynamicIslandExpandedRegion(.leading, priority: 1) { Name(state: state).padding(.leading, 4) }
                DynamicIslandExpandedRegion(.trailing) { Status(state: state).padding(.trailing, 4) }
                DynamicIslandExpandedRegion(.bottom) { Details(state: state).padding(.horizontal, 4) }
            } compactLeading: {
                Logo().accessibilityLabel("Inferrax, \(state.model)")
            } compactTrailing: {
                Short(state: state)
            } minimal: {
                // With other activities around there is only room for the speed.
                if state.badge.isEmpty {
                    Logo().accessibilityLabel("Inferrax, \(state.short)")
                } else {
                    HStack(spacing: 3) {
                        Strokes(count: 1, shown: 1).fill(cyan).frame(width: 9, height: 13)
                        Text(state.badge).font(.caption).fontWeight(.semibold).monospacedDigit()
                    }
                    .accessibilityElement(children: .ignore)
                    .accessibilityLabel("Inferrax, \(state.short)")
                }
            }
            .keylineTint(cyan)
            .widgetURL(link)
        }
    }
}

@main
struct InferraxActivity: WidgetBundle {
    var body: some Widget { EngineWidget() }
}

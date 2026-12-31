// Draws the app icon from the mark in docs/logo-dark.png and writes Inferrax.icns next to this file.
// Run it with: swift app/assets/icon.swift

import AppKit

/// The mark, traced on a grid with y pointing down.
let bounds = CGRect(x: 28, y: 45, width: 1051, height: 914)
let white: [[(CGFloat, CGFloat)]] = [
    [(28, 250), (235, 45), (235, 297), (28, 297)],
    [
        (340, 45), (478, 45), (698, 320), (917, 45), (1079, 45), (341, 959), (28, 959), (28, 500), (235, 297),
        (235, 753), (345, 753), (547, 505), (383, 297), (235, 297), (340, 192),
    ],
    [(847, 505), (1079, 790), (1079, 959), (917, 959), (700, 690)],
]
let cyan: [[(CGFloat, CGFloat)]] = [[(1079, 130), (1079, 215), (482, 959), (410, 959)]]

func rgb(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat) -> CGColor { CGColor(srgbRed: r, green: g, blue: b, alpha: 1) }

func draw(_ size: Int) -> CGImage {
    let context = CGContext(
        data: nil, width: size, height: size, bitsPerComponent: 8, bytesPerRow: 0,
        space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    let unit = CGFloat(size) / 1024
    context.scaleBy(x: unit, y: unit)
    let plate = CGRect(x: 100, y: 100, width: 824, height: 824)
    context.addPath(CGPath(roundedRect: plate, cornerWidth: 186, cornerHeight: 186, transform: nil))
    context.clip()
    let shades = [rgb(0.155, 0.165, 0.19), rgb(0.055, 0.06, 0.07)] as CFArray
    let gradient = CGGradient(colorsSpace: nil, colors: shades, locations: [0, 1])!
    context.drawLinearGradient(gradient, start: CGPoint(x: 0, y: 924), end: CGPoint(x: 0, y: 100), options: [])

    let width: CGFloat = 520
    let scale = width / bounds.width
    let origin = CGPoint(x: 512 - width / 2, y: 512 + bounds.height * scale / 2)
    for (shapes, color) in [(white, rgb(0.945, 0.96, 0.98)), (cyan, rgb(0.0, 0.88, 1.0))] {
        for shape in shapes {
            context.addLines(between: shape.map {
                CGPoint(x: origin.x + ($0.0 - bounds.minX) * scale, y: origin.y - ($0.1 - bounds.minY) * scale)
            })
            context.closePath()
        }
        context.setFillColor(color)
        context.fillPath()
    }
    return context.makeImage()!
}

let folder = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
let set = FileManager.default.temporaryDirectory.appendingPathComponent("Inferrax-\(getpid()).iconset")
try FileManager.default.createDirectory(at: set, withIntermediateDirectories: true)
for size in [16, 32, 128, 256, 512] {
    for (scale, suffix) in [(1, ""), (2, "@2x")] {
        let png = NSBitmapImageRep(cgImage: draw(size * scale)).representation(using: .png, properties: [:])!
        try png.write(to: set.appendingPathComponent("icon_\(size)x\(size)\(suffix).png"))
    }
}
let tool = try Process.run(
    URL(fileURLWithPath: "/usr/bin/iconutil"),
    arguments: ["-c", "icns", set.path, "-o", folder.appendingPathComponent("Inferrax.icns").path])
tool.waitUntilExit()
try FileManager.default.removeItem(at: set)
exit(tool.terminationStatus)

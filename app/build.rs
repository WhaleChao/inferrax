use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    assert!(
        std::env::var("TARGET").as_deref() == Ok("aarch64-apple-darwin"),
        "the Inferrax app requires Apple Silicon and macOS"
    );
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let source = "native/bridge.m";
    let object = out.join("bridge.o");
    println!("cargo::rerun-if-changed={source}");
    let compile = Command::new("clang")
        .args(["-arch", "arm64", "-mmacosx-version-min=14.0", "-fobjc-arc", "-O2"])
        .args(["-Wall", "-Wextra", "-c", source, "-o"])
        .arg(&object)
        .status()
        .expect("could not launch Apple Clang");
    assert!(compile.success(), "compiling {source} failed");
    let archive = Command::new("ar")
        .arg("rcs")
        .arg(out.join("libinferrax_bridge.a"))
        .arg(&object)
        .status()
        .expect("could not launch ar");
    assert!(archive.success(), "archiving the AppKit bridge failed");
    println!("cargo::rustc-link-search=native={}", out.display());
    println!("cargo::rustc-link-lib=static=inferrax_bridge");
    for framework in ["AppKit", "Foundation", "CoreFoundation", "CoreGraphics", "CoreText", "QuartzCore"] {
        println!("cargo::rustc-link-lib=framework={framework}");
    }
    println!("cargo::rustc-link-lib=objc");
    live_activity(&out);
}

/// Compile the Swift part: a library for the app, and the extension that draws the activity. It
/// needs the macOS 27.3 SDK. With an older one the app is built without it.
fn live_activity(out: &Path) {
    println!("cargo::rustc-check-cfg=cfg(live_activity)");
    println!("cargo::rerun-if-changed=native/activity");
    let output = |args: &[&str]| {
        let run = Command::new("xcrun").args(args).output().ok().filter(|o| o.status.success())?;
        Some(String::from_utf8_lossy(&run.stdout).trim().to_owned())
    };
    let version = output(&["--sdk", "macosx", "--show-sdk-version"]).unwrap_or_default();
    let mut parts = version.split('.').map(|p| p.parse::<u32>().unwrap_or(0));
    let version = (parts.next().unwrap_or(0), parts.next().unwrap_or(0));
    let sdk = output(&["--sdk", "macosx", "--show-sdk-path"]);
    let Some(sdk) = sdk.filter(|_| version >= (27, 3)) else {
        println!("cargo::warning=the macOS 27.3 SDK is missing, so the app is built without its live activity");
        return;
    };
    let swift = |args: &[&str], sources: &[&str], to: &str| {
        let status = Command::new("xcrun")
            .args(["swiftc", "-O", "-parse-as-library", "-swift-version", "5", "-sdk", &sdk])
            .args(args)
            .args(sources.iter().map(|s| format!("native/activity/{s}.swift")))
            .arg("-o")
            .arg(out.join(to))
            .status()
            .expect("could not launch the Swift compiler");
        assert!(status.success(), "compiling {to} failed");
    };
    swift(
        &["-target", "arm64-apple-macos14.0", "-module-name", "InferraxHost", "-emit-library", "-static"],
        &["Shared", "Host"],
        "libinferrax_activity.a",
    );
    swift(
        &[
            "-target", "arm64-apple-macos27.3", "-module-name", "InferraxActivity", "-application-extension",
            "-Xlinker", "-e", "-Xlinker", "_NSExtensionMain",
        ],
        &["Shared", "Widget"],
        "InferraxActivity",
    );
    println!("cargo::rustc-link-lib=static=inferrax_activity");
    println!("cargo::rustc-link-search=native={sdk}/usr/lib/swift");
    println!("cargo::rustc-link-search=framework={sdk}/System/Library/Frameworks");
    // Older systems do not have it. The app checks before it uses it.
    println!("cargo::rustc-link-arg=-Wl,-weak_framework,ActivityKit");
    println!("cargo::rustc-link-arg=-Wl,-rpath,/usr/lib/swift");
    println!("cargo::rustc-cfg=live_activity");
}

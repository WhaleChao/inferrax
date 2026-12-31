mod support;

use serde_json::Value;
use std::fs;
use std::path::Path;
use std::process::{Command, Output};
use support::TempDir;

const APP: &str = env!("CARGO_BIN_EXE_inferrax-app");
const BUNDLE: &str = env!("CARGO_BIN_EXE_bundle");

fn bundle(args: &[&Path]) -> Output {
    Command::new(BUNDLE).args(args).output().unwrap()
}

fn assert_signed(path: &Path) {
    let verify = Command::new("/usr/bin/codesign")
        .args(["--verify", "--deep", "--strict"])
        .arg(path)
        .output()
        .unwrap();
    assert!(verify.status.success(), "{}", String::from_utf8_lossy(&verify.stderr));
    let shown = Command::new("/usr/bin/codesign").args(["-d", "-vv"]).arg(path).output().unwrap();
    let text = String::from_utf8_lossy(&shown.stderr).into_owned();
    assert!(text.contains("Signature=adhoc"), "{text}");
}

fn plist(app: &Path) -> Value {
    let output = Command::new("/usr/bin/plutil")
        .args(["-convert", "json", "-o", "-"])
        .arg(app.join("Contents/Info.plist"))
        .output()
        .unwrap();
    assert!(output.status.success());
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn the_app_links_appkit_and_starts() {
    let binary = fs::read(APP).unwrap();
    let needle = b"/System/Library/Frameworks/AppKit.framework";
    assert!(binary.windows(needle.len()).any(|w| w == needle));
    let version = Command::new(APP).arg("--version").output().unwrap();
    assert!(version.status.success());
    assert!(String::from_utf8_lossy(&version.stdout).contains(env!("CARGO_PKG_VERSION")));
}

#[test]
fn bundles_and_signs_the_app() {
    let dir = TempDir::new();
    let out = dir.path("out");
    fs::create_dir(&out).unwrap();
    let app = out.join("Inferrax.app");
    let result = bundle(&[Path::new(APP), &out]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    assert_signed(&app);
    assert!(!app.join("Contents/Helpers").exists());

    let info = plist(&app);
    assert_eq!(info["NSAppTransportSecurity"]["NSAllowsLocalNetworking"], true);
    assert_eq!(info["LSMinimumSystemVersion"], "14.0");
    let icon = app.join("Contents/Resources").join(format!("{}.icns", info["CFBundleIconFile"].as_str().unwrap()));
    assert!(fs::read(icon).unwrap().starts_with(b"icns"));
    assert_eq!(info["NSSupportsLiveActivities"], true);
    // A click on the live activity opens this.
    assert_eq!(info["CFBundleURLTypes"][0]["CFBundleURLSchemes"][0], "inferrax");
    let extension = app.join("Contents/PlugIns/InferraxActivity.appex");
    if cfg!(live_activity) {
        assert_signed(&extension);
        let info = plist(&extension);
        assert_eq!(info["CFBundleIdentifier"], "com.inferrax.app.activity");
        assert_eq!(info["NSExtension"]["NSExtensionPointIdentifier"], "com.apple.widgetkit-extension");
    } else {
        assert!(!extension.exists());
    }
    let executable = app.join("Contents/MacOS").join(info["CFBundleExecutable"].as_str().unwrap());
    let version = Command::new(executable).arg("--version").output().unwrap();
    assert!(version.status.success(), "the bundled app does not start");

    // Bundling again replaces the old one, this time with an engine. Any program will do.
    let result = bundle(&[Path::new(APP), &out, Path::new("--engine"), Path::new(BUNDLE)]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    assert_signed(&app);
    assert_signed(&app.join("Contents/Helpers/inferrax"));
    let names: Vec<_> = fs::read_dir(&out).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(names, ["Inferrax.app"], "temporary files or the test stub were left behind");
}

#[test]
fn refuses_bad_input_and_keeps_unrelated_files() {
    let dir = TempDir::new();
    let out = dir.path("out");
    let mine = out.join("Inferrax.app/notes.txt");
    fs::create_dir_all(mine.parent().unwrap()).unwrap();
    fs::write(&mine, "keep").unwrap();
    assert!(!bundle(&[Path::new(APP), &out]).status.success());
    assert_eq!(fs::read_to_string(&mine).unwrap(), "keep");

    let clean = dir.path("clean");
    fs::create_dir(&clean).unwrap();
    let missing = dir.path("missing");
    assert!(!bundle(&[&missing, &clean]).status.success());
    assert!(!bundle(&[Path::new(APP), &clean, Path::new("--engine"), &missing]).status.success());
    assert!(!bundle(&[Path::new(APP)]).status.success());
    assert_eq!(fs::read_dir(&clean).unwrap().count(), 0);
}

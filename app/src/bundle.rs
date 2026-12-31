//! Builds an ad-hoc signed `Inferrax.app`.

use crate::locate::is_executable;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

const IDENTIFIER: &str = "com.inferrax.app";
/// Made by `assets/icon.swift`.
const ICON: &[u8] = include_bytes!("../assets/Inferrax.icns");
/// Draws the live activity. Made by `build.rs`.
#[cfg(live_activity)]
const EXTENSION: Option<&[u8]> = Some(include_bytes!(concat!(env!("OUT_DIR"), "/InferraxActivity")));
#[cfg(not(live_activity))]
const EXTENSION: Option<&[u8]> = None;

/// Extensions only run in a sandbox. This one reads nothing.
const ENTITLEMENTS: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>com.apple.security.app-sandbox</key>
	<true/>
</dict>
</plist>
"#;

fn extension_plist() -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleIdentifier</key>
	<string>{IDENTIFIER}.activity</string>
	<key>CFBundleName</key>
	<string>InferraxActivity</string>
	<key>CFBundleDisplayName</key>
	<string>Inferrax</string>
	<key>CFBundleExecutable</key>
	<string>InferraxActivity</string>
	<key>CFBundlePackageType</key>
	<string>XPC!</string>
	<key>CFBundleInfoDictionaryVersion</key>
	<string>6.0</string>
	<key>CFBundleShortVersionString</key>
	<string>{version}</string>
	<key>CFBundleVersion</key>
	<string>{version}</string>
	<key>LSMinimumSystemVersion</key>
	<string>27.3</string>
	<key>NSExtension</key>
	<dict>
		<key>NSExtensionPointIdentifier</key>
		<string>com.apple.widgetkit-extension</string>
	</dict>
</dict>
</plist>
"#,
        version = env!("CARGO_PKG_VERSION")
    )
}

fn info_plist() -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleIdentifier</key>
	<string>{IDENTIFIER}</string>
	<key>CFBundleName</key>
	<string>Inferrax</string>
	<key>CFBundleDisplayName</key>
	<string>Inferrax</string>
	<key>CFBundleExecutable</key>
	<string>Inferrax</string>
	<key>CFBundleIconFile</key>
	<string>Inferrax</string>
	<key>CFBundlePackageType</key>
	<string>APPL</string>
	<key>CFBundleInfoDictionaryVersion</key>
	<string>6.0</string>
	<key>CFBundleShortVersionString</key>
	<string>{version}</string>
	<key>CFBundleVersion</key>
	<string>{version}</string>
	<key>LSMinimumSystemVersion</key>
	<string>14.0</string>
	<key>LSApplicationCategoryType</key>
	<string>public.app-category.developer-tools</string>
	<key>NSHighResolutionCapable</key>
	<true/>
	<key>NSPrincipalClass</key>
	<string>NSApplication</string>
	<key>NSSupportsLiveActivities</key>
	<true/>
	<key>CFBundleURLTypes</key>
	<array>
		<dict>
			<key>CFBundleURLName</key>
			<string>{IDENTIFIER}</string>
			<key>CFBundleURLSchemes</key>
			<array>
				<string>inferrax</string>
			</array>
		</dict>
	</array>
	<key>NSAppTransportSecurity</key>
	<dict>
		<key>NSAllowsLocalNetworking</key>
		<true/>
	</dict>
</dict>
</plist>
"#,
        version = env!("CARGO_PKG_VERSION")
    )
}

/// Package the app executable, and the engine if given, into `out/Inferrax.app`.
///
/// An earlier bundle made by this tool is replaced. Anything else at that path is left alone.
pub fn create(app: &Path, engine: Option<&Path>, out: &Path) -> Result<PathBuf, String> {
    for binary in std::iter::once(app).chain(engine) {
        if !is_executable(binary) {
            return Err(format!("{} is not an executable file", binary.display()));
        }
    }
    let target = out.join("Inferrax.app");
    let exists = target.symlink_metadata().is_ok();
    if exists {
        let ours = fs::read_to_string(target.join("Contents/Info.plist"))
            .is_ok_and(|text| text.contains(&format!("<string>{IDENTIFIER}</string>")));
        if !ours {
            return Err(format!("{} exists and was not made by this tool", target.display()));
        }
    }

    // Build next to the target, so a failure leaves an earlier bundle as it was.
    let staging = out.join(format!(".Inferrax-{}.app", std::process::id()));
    let result = assemble(app, engine, &staging).and_then(|()| {
        if exists {
            fs::remove_dir_all(&target).map_err(|e| failed("replace", &target, e))?;
        }
        fs::rename(&staging, &target).map_err(|e| failed("create", &target, e))
    });
    if result.is_err() {
        let _ = fs::remove_dir_all(&staging);
    }
    result.map(|()| target)
}

fn assemble(app: &Path, engine: Option<&Path>, bundle: &Path) -> Result<(), String> {
    let contents = bundle.join("Contents");
    let macos = contents.join("MacOS");
    fs::create_dir_all(&macos).map_err(|e| failed("create", &macos, e))?;
    copy(app, &macos.join("Inferrax"))?;
    let plist = contents.join("Info.plist");
    fs::write(&plist, info_plist()).map_err(|e| failed("write", &plist, e))?;
    let resources = contents.join("Resources");
    fs::create_dir_all(&resources).map_err(|e| failed("create", &resources, e))?;
    let icon = resources.join("Inferrax.icns");
    fs::write(&icon, ICON).map_err(|e| failed("write", &icon, e))?;
    if let Some(engine) = engine {
        let helpers = contents.join("Helpers");
        fs::create_dir_all(&helpers).map_err(|e| failed("create", &helpers, e))?;
        let helper = helpers.join("inferrax");
        copy(engine, &helper)?;
        // Nested code has to be signed before the bundle that contains it.
        codesign(&["--force", "--sign", "-"], &helper)?;
    }
    if let Some(program) = EXTENSION {
        add_extension(program, bundle)?;
    }
    codesign(&["--force", "--sign", "-"], bundle)?;
    codesign(&["--verify", "--deep", "--strict"], bundle)
}

fn add_extension(program: &[u8], bundle: &Path) -> Result<(), String> {
    let extension = bundle.join("Contents/PlugIns/InferraxActivity.appex");
    let macos = extension.join("Contents/MacOS");
    fs::create_dir_all(&macos).map_err(|e| failed("create", &macos, e))?;
    let binary = macos.join("InferraxActivity");
    fs::write(&binary, program).map_err(|e| failed("write", &binary, e))?;
    fs::set_permissions(&binary, fs::Permissions::from_mode(0o755)).map_err(|e| failed("write", &binary, e))?;
    let plist = extension.join("Contents/Info.plist");
    fs::write(&plist, extension_plist()).map_err(|e| failed("write", &plist, e))?;
    let entitlements = bundle.with_extension("entitlements");
    fs::write(&entitlements, ENTITLEMENTS).map_err(|e| failed("write", &entitlements, e))?;
    let path = entitlements.to_string_lossy().into_owned();
    let signed = codesign(&["--force", "--sign", "-", "--entitlements", &path], &extension);
    let _ = fs::remove_file(&entitlements);
    signed
}

fn copy(from: &Path, to: &Path) -> Result<(), String> {
    fs::copy(from, to).map(drop).map_err(|e| failed("copy", from, e))
}

fn failed(what: &str, path: &Path, error: std::io::Error) -> String {
    format!("could not {what} {}: {error}", path.display())
}

fn codesign(args: &[&str], path: &Path) -> Result<(), String> {
    let output = Command::new("/usr/bin/codesign")
        .args(args)
        .arg(path)
        .output()
        .map_err(|e| format!("could not run codesign: {e}"))?;
    if output.status.success() {
        return Ok(());
    }
    let error = String::from_utf8_lossy(&output.stderr);
    Err(format!("codesign failed for {}: {}", path.display(), error.trim()))
}

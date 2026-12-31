# Inferrax for macOS

A native app that loads Inferrax models, sets their `serve` arguments, and shows live telemetry in a window and at the top of the screen. It needs macOS 14 or later on Apple Silicon.

## Build and run

Run these from the project root. The app starts the engine binary, so build that first.

```bash
cargo build --release --locked
cargo run --release --locked --manifest-path app/Cargo.toml
```

To make a signed `Inferrax.app` in `dist/`, with the engine inside:

```bash
mkdir -p dist
cargo build --release --locked --manifest-path app/Cargo.toml
./app/target/release/bundle app/target/release/inferrax-app dist --engine target/release/inferrax
```

The Live Activity needs the macOS 27.3 SDK or later when you build. With an older SDK the app still builds, without it. macOS does not start activities for apps in a temporary folder.

The signature is ad hoc, so the bundle is meant for your own Mac. It is not notarized.

## Use

- **Models**: pick one from the list, or press Add Model to add a model folder, a `.rax` file or a Hugging Face `org/repo`. You can also drop a model anywhere on the window. The list is grouped by whether a model is on this Mac, and shows sizes. Double-click a model or press Return to load it; this never starts a download. Right-click it for more, or press Delete to remove it. One model runs at a time; loading another stops the current one first. If that would cut off open requests, the app asks.
- **Overview** shows the state of the selected model. Before a download it compares the size with the free disk space. Once a model has answered requests, it shows the most memory that model used last time. The app does not guess the memory from the size of a model, because the engine loads experts on demand. Before the first request it shows how to connect an app. After that: speed, time to first token, requests, tokens, memory compared with what the Mac has, and cache hits. Point at the speed chart, or use the arrow keys in it, to read a value. If a load fails: the reason and what the engine printed.
- **Send a Test Message** asks the running model one short question and shows the answer.
- **Settings**: each model has its own, in groups. The common ones come first and the rest are under Advanced. For the context length, pick a common one or Custom. A changed setting is marked and can be reset. An empty field adds no flag and shows the engine's default in grey. A field with a mistake says so next to it. Extra arguments come after the others, so they win. The app sets the model, host and port itself and does not accept those flags as extra arguments. "Command that Load runs" is exactly that; no shell is involved. After a change, a running model offers Reload.
- **Log**: everything the engine printed. You can wrap long lines and search it (⌘F, then ⌘G for the next match).
- **Downloads**: loading a model that is not on this Mac downloads it first. The window shows how much has arrived, how fast, and how long it will still take. For that the app asks Hugging Face for the size of the files, without a token and not while "Work offline" is on. Stopping keeps what is there, and the next load continues.
- **Busy port**: the app suggests a free one. "Use Port …" takes it and loads the model.
- **Sidebar**: drag its edge to resize it, or hide it with the button in the toolbar.
- **Top of the screen**: turn it off in Inferrax > Settings or in the View menu.
  - Dynamic Island, with macOS 27.3 or later: the app uses a Live Activity, so macOS places it next to the microphone, music and other activities. A click opens the running model. macOS only starts an activity while Inferrax is in front, so after a load in the background it starts when you next open Inferrax. If you turned Live Activities off for Inferrax in System Settings, nothing shows there. macOS removes an activity after eight hours; it comes back when you next open Inferrax.
  - The fixed notch of older MacBooks: the app draws its own panel on every macOS version. Point at it or click it for details. It takes no room while no model runs.
  - No notch: a Live Activity in the menu bar, or before macOS 27.3 a pill at the top of the screen while a model is active.
- Closing the window keeps the model and the notch panel running. Quitting stops the engine.

The app looks for the engine in this order: the binary you chose, the one inside the app, then `target/release/inferrax` in the folders above the app and above the current directory.

Settings are in `~/Library/Application Support/Inferrax/settings.json`. The app does not store Hugging Face tokens.

## Code

- `src/engine.rs` runs the engine process and polls `/health`. A reply counts only if the engine's own process holds the listening socket (`src/sockets.rs`).
- `src/args.rs`, `src/library.rs`: arguments, model list and settings.
- `src/disk.rs`, `src/hub.rs`: whether a model is on this Mac, the progress of a download and its full size. `src/hub.rs` picks the same files as `select_repo_files` in the engine's `src/hf.rs`.
- `src/trial.rs`: the test message.
- `src/telemetry.rs`, `src/chart.rs`, `src/cg.rs`: history and chart drawing.
- `src/window.rs`: layout and content of the page, the dialog and the app settings, and what is in the sidebar and the toolbar. AppKit places those two.
- `src/glance.rs`: what the top of the screen says, for the Live Activity and the panel.
- `src/notch.rs`: the panel at a fixed notch.
- `src/activity.rs`, `native/activity/`: the Live Activity. The Rust part decides when to send it; the Swift part passes it to macOS and draws it.
- `src/gui.rs`, `native/bridge.m`: the connection to AppKit. The bridge has no app logic.
- `assets/`: the app icon and the script that draws it.
- `fixtures/`: JSON shared by the app's tests and the engine's `macos_app_*` tests.

## Test

```bash
cargo test --locked --manifest-path app/Cargo.toml
cargo test --locked --test macos_app_arguments --test macos_app_health
```

The tests use a stub engine and open no windows.

#![allow(dead_code)]

use inferrax_app::app::{Action, App, Request, Tab};
use inferrax_app::engine::{EngineConfig, EngineSnapshot, EngineState, LaunchSpec};
use inferrax_app::health::Health;
use inferrax_app::hub::HubConfig;
use inferrax_app::library::SettingsStore;
use inferrax_app::locate::EngineLocator;
use inferrax_app::sockets::{LibprocSockets, SocketOwnership, port_guard};
use inferrax_app::window::{self, Control};
use serde_json::{Value, json};
use std::fs;
use std::net::{SocketAddr, TcpListener};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

pub const HEALTH: &str = include_str!("../../fixtures/health.json");

pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "inferrax-app-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir.canonicalize().unwrap())
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    /// Create a folder that looks like a model.
    pub fn model(&self, name: &str) -> String {
        let dir = self.path(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), "{}").unwrap();
        dir.to_str().unwrap().to_owned()
    }

    pub fn executable(&self, name: &str) -> PathBuf {
        let path = self.path(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, "#!/bin/sh\n").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn stub() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_stub-engine"))
}

/// A free port that no other test is given, with the ports the app may suggest after it.
///
/// Asking the system for port 0 is not enough. macOS can hand out temporary ports in sequence, so
/// the port the app suggests, the next one up, is also the one a parallel test would get. These
/// ports are below the temporary range and further apart than the app searches.
pub fn free_port() -> u16 {
    const FIRST: usize = 20_000;
    const SPACING: usize = 80;
    const BLOCKS: usize = 360;
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    // Test programs that run at the same time start in different places.
    let start = std::process::id() as usize * 37;
    let _guard = port_guard();
    for _ in 0..BLOCKS {
        let block = (start + NEXT.fetch_add(1, Ordering::Relaxed)) % BLOCKS;
        let port = (FIRST + block * SPACING) as u16;
        if ["127.0.0.1", "0.0.0.0"].iter().all(|host| TcpListener::bind((*host, port)).is_ok()) {
            return port;
        }
    }
    panic!("no free port for the tests");
}

pub fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while !done() {
        assert!(Instant::now() < deadline, "timed out waiting for: {what}");
        thread::sleep(Duration::from_millis(5));
    }
}

pub fn alive(pid: u32) -> bool {
    unsafe { libc::kill(pid as i32, 0) == 0 }
}

pub fn quote(path: &Path) -> String {
    shlex::try_quote(path.to_str().unwrap()).unwrap().into_owned()
}

/// Real transport and socket checks, but quicker.
pub fn quick() -> EngineConfig {
    EngineConfig {
        poll_interval: Duration::from_millis(40),
        request_timeout: Duration::from_millis(500),
        stop_grace: Duration::from_millis(400),
        ..EngineConfig::default()
    }
}

/// The shared health reply with other token totals.
pub fn health_reply(output: u64, prompt: u64) -> String {
    let mut health: Value = serde_json::from_str(HEALTH).unwrap();
    health["throughput"]["output_tokens_total"] = json!(output);
    health["throughput"]["prompt_tokens_total"] = json!(prompt);
    health.to_string()
}

pub fn health(output: u64) -> Health {
    Health::decode(&health_reply(output, 0)).unwrap()
}

/// Launch the stub directly, without going through the app.
pub fn launch(port: u16, extra: &[&str]) -> LaunchSpec {
    let mut args: Vec<String> = ["serve", "--model", "test-model", "--host", "127.0.0.1", "--port"]
        .map(str::to_owned)
        .into();
    args.push(port.to_string());
    args.extend(extra.iter().map(|a| (*a).to_owned()));
    LaunchSpec {
        program: stub(),
        args,
        host: "127.0.0.1".into(),
        port,
        model: "test-model".into(),
        model_name: "test-model".into(),
    }
}

/// Lines written by `--stub-record`.
pub fn records(path: &Path) -> Vec<Value> {
    fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect()
}

/// An unrelated server that answers `/health` like an Inferrax engine.
pub struct ForeignServer(Child);

impl ForeignServer {
    pub fn start(port: u16, health_file: &Path) -> Self {
        let guard = port_guard();
        let child = Command::new(stub())
            .args(["serve", "--model", "test-model", "--host", "127.0.0.1", "--port"])
            .arg(port.to_string())
            .arg("--stub-health")
            .arg(health_file)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        drop(guard);
        let server = Self(child);
        // A connection alone would not show that it is this server that answers.
        let addr = SocketAddr::from(([127, 0, 0, 1], port));
        wait_until("the foreign server", || LibprocSockets.owns_listener(server.0.id(), addr));
        server
    }

    pub fn running(&mut self) -> bool {
        self.0.try_wait().unwrap().is_none()
    }
}

impl Drop for ForeignServer {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The whole app without windows, with its own settings file.
pub struct Rig {
    pub app: App,
    pub dir: TempDir,
}

impl Rig {
    /// An app that has no engine binary yet.
    pub fn without_engine() -> Self {
        let dir = TempDir::new();
        let app = Self::open(&dir);
        Self { app, dir }
    }

    /// An app using the stub engine, with one local model selected.
    pub fn new() -> Self {
        let mut rig = Self::without_engine();
        rig.app.perform(Action::ChooseEngine(stub()));
        let model = rig.dir.model("My Model");
        rig.app.perform(Action::AddModel(model));
        rig
    }

    /// The same, on a free port, for tests that start the engine.
    pub fn on_free_port() -> Self {
        let mut rig = Self::new();
        rig.enter("port", &free_port().to_string());
        rig
    }

    pub fn open(dir: &TempDir) -> App {
        // No test asks the real Hugging Face.
        Self::open_with_hub(dir, |_| None)
    }

    pub fn open_with_hub(dir: &TempDir, fetch: fn(&str) -> Option<String>) -> App {
        App::new(
            SettingsStore::new(dir.path("settings/settings.json")),
            EngineLocator {
                executable: dir.path("bin/inferrax-app"),
                current_dir: PathBuf::from("/"),
            },
            quick(),
            HubConfig { cache: dir.path("hub"), endpoint: "https://hub.test".into(), fetch },
        )
    }

    pub fn engine(&self) -> EngineSnapshot {
        self.app.snapshot()
    }

    /// Everything in the window, in the dialog on top of it and in the settings of the app.
    pub fn controls(&self) -> Vec<Control> {
        let mut controls = window::controls(&self.app, &self.engine(), window::DEFAULT_PAGE);
        controls.extend(window::dialog(&self.app).into_iter().flat_map(|d| d.controls));
        controls.extend(window::preferences(&self.app).into_iter().flat_map(|d| d.controls));
        controls
    }

    pub fn menu_item(&self, id: &str) -> Control {
        window::menu(&self.app, &self.engine()).into_iter().find(|c| c.id == id).unwrap()
    }

    pub fn show(&mut self, tab: Tab) {
        self.app.perform(Action::ShowTab(tab));
    }

    /// Look for a control on the tab that is open, then on the others, as a user would.
    pub fn find(&mut self, id: &str) -> Option<Control> {
        let open = self.app.tab();
        self.app.perform(Action::ShowAdvanced(true));
        if ["show_notch", "choose_engine"].contains(&id) {
            self.app.perform(Action::ShowPreferences);
        }
        for tab in [open, Tab::Activity, Tab::Settings, Tab::Log] {
            self.show(tab);
            if let Some(control) = self.controls().into_iter().find(|c| c.id == id) {
                return Some(control);
            }
        }
        self.show(open);
        None
    }

    pub fn control(&mut self, id: &str) -> Control {
        self.find(id).unwrap_or_else(|| panic!("no control named {id}"))
    }

    /// Whether a button is there and can be pressed.
    pub fn enabled(&mut self, id: &str) -> bool {
        self.find(id).is_some_and(|c| c.enabled)
    }

    /// Everything the Activity tab warns about, from top to bottom.
    pub fn messages(&mut self) -> String {
        self.show(Tab::Activity);
        let banner = |c: &Control| ["notice", "engine", "message", "failure"].contains(&c.id.as_str());
        let texts: Vec<_> = self.controls().into_iter().filter(banner).map(|c| c.value).collect();
        texts.join("\n")
    }

    pub fn click(&mut self, id: &str) -> Option<Request> {
        let control = self.control(id);
        assert!(control.enabled, "{id} is disabled");
        window::handle(&mut self.app, id, "", 0)
    }

    pub fn enter(&mut self, id: &str, text: &str) {
        if id == "context_length" && self.find(id).is_none() {
            self.choose("context_preset", "Custom…");
        }
        assert!(self.control(id).enabled, "{id} is disabled");
        window::handle(&mut self.app, id, text, 0);
    }

    pub fn choose(&mut self, id: &str, option: &str) {
        let control = self.control(id);
        let index = control.options.iter().position(|o| o == option).unwrap();
        window::handle(&mut self.app, id, "", index as i64);
    }

    /// Select a model in the list by its source.
    pub fn select(&mut self, model: &str) {
        window::handle(&mut self.app, "models", model, 0);
        assert_eq!(self.selected(), model);
    }

    pub fn selected(&self) -> String {
        self.app.selected().unwrap().source.value().to_owned()
    }

    /// Fill in the form for a new model.
    pub fn add(&mut self, model: &str) {
        if !self.app.adding() {
            assert_eq!(self.click("start_adding"), Some(Request::Focus("new_model")));
        }
        self.enter("new_model", model);
        self.click("add_model");
    }

    /// Wait until the disk has been looked at once.
    pub fn wait_for_disk(&self) {
        let source = &self.app.selected().unwrap().source;
        wait_until("the disk", || self.app.presence(source).is_some());
    }

    pub fn wait_for(&self, state: EngineState) -> EngineSnapshot {
        wait_until(state.label(), || self.engine().state == state);
        self.engine()
    }
}

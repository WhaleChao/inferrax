mod support;

use inferrax_app::engine::{EngineConfig, EngineController, EngineState, LaunchSpec};
use inferrax_app::locate::EngineLocator;
use inferrax_app::net::{HealthTransport, PortProbe, probe};
use inferrax_app::sockets::{LibprocSockets, SocketOwnership, port_guard};
use std::fs;
use std::io;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;
use support::*;

fn wait(engine: &EngineController, state: EngineState) {
    wait_until(state.label(), || engine.snapshot().state == state);
}

#[test]
fn passes_the_chosen_arguments_and_follows_the_engine() {
    let mut rig = Rig::on_free_port();
    let record = rig.dir.path("record");
    let port = rig.control("port").value;
    rig.enter("context_length", "32k");
    rig.enter("concurrency", "2");
    rig.choose("kv_cache", "int8");
    rig.enter(
        "extra",
        &format!("--cc 4 --model-name \"My Model\" --stub-record {}", quote(&record)),
    );
    let model = rig.dir.path("My Model").to_str().unwrap().to_owned();
    assert_eq!(rig.engine().state, EngineState::Stopped);
    rig.click("load");
    let running = rig.wait_for(EngineState::Running);
    let pid = running.pid.unwrap();
    let expected = [
        "serve", "--model", &model, "--host", "127.0.0.1", "--port", &port, "--max-model-len", "32k",
        "--cc", "2", "--kv-cache", "int8", "--cc", "4", "--model-name", "My Model", "--stub-record",
        record.to_str().unwrap(), "--plain",
    ];
    assert_eq!(records(&record)[0]["args"], serde_json::json!(expected));
    wait_until("the engine log", || rig.engine().log.iter().any(|l| l.starts_with("listening on")));
    // Colour codes are removed.
    wait_until("the first log line", || rig.engine().log.contains(&format!("Booting {model}")));

    rig.click("unload");
    assert_ne!(rig.engine().state, EngineState::Running);
    rig.wait_for(EngineState::Stopped);
    assert!(!alive(pid));
}

#[test]
fn an_open_port_is_not_enough_to_be_running() {
    let dir = TempDir::new();
    let (bind, serve) = (dir.path("bind"), dir.path("serve"));
    let port = free_port();
    let engine = EngineController::new(quick());
    engine.load(launch(
        port,
        &["--stub-bind-when", bind.to_str().unwrap(), "--stub-serve-when", serve.to_str().unwrap()],
    ));
    thread::sleep(Duration::from_millis(150));
    assert_eq!(engine.snapshot().state, EngineState::Loading);
    fs::write(&bind, "").unwrap();
    wait_until("the socket", || TcpStream::connect(("127.0.0.1", port)).is_ok());
    // Health requests now time out, as they do while a real model loads.
    thread::sleep(Duration::from_millis(700));
    let loading = engine.snapshot();
    assert_eq!(loading.state, EngineState::Loading);
    assert!(loading.telemetry.samples().is_empty());
    fs::write(&serve, "").unwrap();
    wait(&engine, EngineState::Running);
}

struct FixedReply;

impl HealthTransport for FixedReply {
    fn get_health(&self, _: SocketAddr, _: Duration) -> io::Result<String> {
        Ok(HEALTH.to_owned())
    }
}

struct Switch(AtomicBool);

impl SocketOwnership for Switch {
    fn owns_listener(&self, _: u32, _: SocketAddr) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

/// Real child processes, but no sockets: the children never bind.
fn without_sockets(owned: &Arc<Switch>) -> EngineController {
    EngineController::new(EngineConfig {
        probe: |_, _| PortProbe::Free,
        transport: Arc::new(FixedReply),
        sockets: owned.clone(),
        ..quick()
    })
}

fn load_unbound(engine: &EngineController, extra: &[&str]) {
    let mut args = vec!["--stub-bind-when", "/nonexistent/never"];
    args.extend(extra);
    engine.load(launch(11559, &args));
}

/// Wait until the stub has finished its set-up, including its signal handling.
fn wait_for_boot(engine: &EngineController) {
    wait(engine, EngineState::Running);
    wait_until("the stub to boot", || {
        engine.snapshot().log.iter().any(|l| l.starts_with("Booting"))
    });
}

#[test]
fn every_sample_needs_the_child_to_own_the_socket() {
    let owned = Arc::new(Switch(AtomicBool::new(false)));
    let engine = without_sockets(&owned);
    load_unbound(&engine, &[]);
    thread::sleep(Duration::from_millis(300));
    assert_eq!(engine.snapshot().state, EngineState::Loading);
    owned.0.store(true, Ordering::Relaxed);
    wait(&engine, EngineState::Running);
    wait_until("a sample", || engine.snapshot().telemetry.current().is_some());

    // Values from before the loss of the socket do not stay on screen.
    owned.0.store(false, Ordering::Relaxed);
    wait_until("values to expire", || engine.snapshot().telemetry.current().is_none());
    let samples = engine.snapshot().telemetry.samples().len();
    thread::sleep(Duration::from_millis(200));
    assert_eq!(engine.snapshot().telemetry.samples().len(), samples);
}

#[test]
fn libproc_names_the_owner_of_a_listening_socket() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let wildcard = TcpListener::bind("[::]:0").unwrap();
    let wildcard_addr = SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 1], wildcard.local_addr().unwrap().port()));
    let me = std::process::id();
    assert!(LibprocSockets.owns_listener(me, addr));
    assert!(LibprocSockets.owns_listener(me, wildcard_addr));
    assert!(!LibprocSockets.owns_listener(unsafe { libc::getppid() } as u32, addr));
    drop(listener);
    assert!(!LibprocSockets.owns_listener(me, addr));
}

#[test]
fn a_wildcard_listener_does_not_own_an_address_held_by_another_process() {
    let dir = TempDir::new();
    let file = dir.path("health.json");
    fs::write(&file, HEALTH).unwrap();
    let port = free_port();
    let _foreign = ForeignServer::start(port, &file);
    let Ok(_wildcard) = TcpListener::bind(("0.0.0.0", port)) else {
        // Some systems refuse the bind, which rules the situation out.
        return;
    };
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    assert!(!LibprocSockets.owns_listener(std::process::id(), addr));
}

#[test]
fn open_connections_do_not_hide_a_wildcard_listener() {
    for (wildcard, loopback) in [("0.0.0.0", "127.0.0.1"), ("::", "::1")] {
        let listener = TcpListener::bind((wildcard, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let addr = SocketAddr::new(loopback.parse().unwrap(), port);
        let _client = TcpStream::connect(addr).unwrap();
        let _served = listener.accept().unwrap();
        assert!(LibprocSockets.owns_listener(std::process::id(), addr), "{addr}");
    }
}

// A process started while a port is bound for a check can inherit that socket and keep the port in
// use. The overlap is too short to hit reliably, so these two tests check that it cannot happen.

#[test]
fn an_engine_does_not_start_during_a_port_check() {
    let engine = without_sockets(&Arc::new(Switch(AtomicBool::new(false))));
    let check = port_guard();
    load_unbound(&engine, &[]);
    thread::sleep(Duration::from_millis(300));
    let waiting = engine.snapshot();
    assert_eq!(waiting.state, EngineState::Loading);
    assert_eq!(waiting.pid, None, "the engine started during a port check");
    drop(check);
    wait_until("the child", || engine.snapshot().pid.is_some());
}

#[test]
fn port_checks_wait_while_a_process_starts() {
    let port = free_port();
    let wildcard = TcpListener::bind("0.0.0.0:0").unwrap();
    let addr = SocketAddr::from(([127, 0, 0, 1], wildcard.local_addr().unwrap().port()));
    thread::scope(|scope| {
        let start = port_guard();
        let probed = scope.spawn(|| probe("127.0.0.1", port));
        let owned = scope.spawn(|| LibprocSockets.owns_listener(std::process::id(), addr));
        thread::sleep(Duration::from_millis(300));
        assert!(!probed.is_finished(), "the port was probed while a process was starting");
        assert!(!owned.is_finished(), "the owner was checked while a process was starting");
        drop(start);
        assert_eq!(probed.join().unwrap(), PortProbe::Free);
        assert!(owned.join().unwrap());
    });
}

fn launch_on_all_addresses(port: u16, extra: &[&str]) -> LaunchSpec {
    let mut spec = launch(port, extra);
    let host = spec.args.iter().position(|a| a == "--host").unwrap() + 1;
    spec.args[host] = "0.0.0.0".into();
    spec.host = "0.0.0.0".into();
    spec
}

#[test]
fn an_engine_on_all_addresses_is_followed_and_stays_reachable() {
    let port = free_port();
    let engine = EngineController::new(quick());
    engine.load(launch_on_all_addresses(port, &[]));
    wait(&engine, EngineState::Running);
    // Ownership still holds after the engine has served connections on the loopback address.
    wait_until("several samples", || engine.snapshot().telemetry.samples().len() >= 5);
    assert_eq!(engine.snapshot().state, EngineState::Running);

    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    assert!(LibprocSockets.owns_listener(engine.snapshot().pid.unwrap(), addr));
    wait_until("a connection", || TcpStream::connect(addr).is_ok());
}

#[test]
fn an_engine_on_all_addresses_ignores_a_foreign_server_on_loopback() {
    let dir = TempDir::new();
    let (bind, file) = (dir.path("bind"), dir.path("health.json"));
    fs::write(&file, HEALTH).unwrap();
    let port = free_port();
    let engine = EngineController::new(quick());
    engine.load(launch_on_all_addresses(port, &["--stub-bind-when", bind.to_str().unwrap()]));
    // The child runs, so the check before the launch has passed.
    wait_until("the child", || engine.snapshot().pid.is_some());
    let mut foreign = ForeignServer::start(port, &file);
    fs::write(&bind, "").unwrap();
    wait_until("the engine's own socket", || {
        engine.snapshot().log.iter().any(|l| l.starts_with("listening on"))
    });
    thread::sleep(Duration::from_millis(400));
    let loading = engine.snapshot();
    assert_eq!(loading.state, EngineState::Loading);
    assert!(loading.telemetry.samples().is_empty());
    assert!(foreign.running());

    // Once the other server is gone, the engine itself answers on loopback.
    drop(foreign);
    wait(&engine, EngineState::Running);
}

#[test]
fn switching_stops_the_old_engine_before_starting_the_next() {
    let dir = TempDir::new();
    let record = dir.path("record");
    let record = record.to_str().unwrap();
    // Both use one port, so the second can only bind once the first is gone.
    let port = free_port();
    let engine = EngineController::new(quick());
    engine.load(launch(port, &["--stub-record", record]));
    wait(&engine, EngineState::Running);
    let first = engine.snapshot().pid.unwrap();

    let mut next = launch(port, &["--stub-record", record]);
    next.model_name = "second".into();
    engine.load(next);
    assert_eq!(engine.snapshot().state, EngineState::Stopping);
    wait_until("the second model", || {
        let now = engine.snapshot();
        now.state == EngineState::Running && now.launch.unwrap().model_name == "second"
    });
    let second = engine.snapshot().pid.unwrap();
    assert_ne!(first, second);
    assert!(!alive(first));
    assert_eq!(records(record.as_ref()).len(), 2);
}

#[test]
fn switching_ends_the_old_process_even_if_it_ignores_sigterm() {
    let dir = TempDir::new();
    let record = dir.path("record");
    let record = record.to_str().unwrap();
    let engine = without_sockets(&Arc::new(Switch(AtomicBool::new(true))));
    load_unbound(&engine, &["--stub-ignore-term", "--stub-record", record]);
    wait_for_boot(&engine);
    let first = engine.snapshot().pid.unwrap();
    load_unbound(&engine, &["--stub-record", record]);
    while alive(first) {
        assert_eq!(records(record.as_ref()).len(), 1, "two engines ran at once");
        assert!(engine.snapshot().telemetry.samples().is_empty());
        thread::sleep(Duration::from_millis(5));
    }
    wait_until("the second engine", || records(record.as_ref()).len() == 2);
    wait_for_boot(&engine);
    assert_ne!(engine.snapshot().pid.unwrap(), first);
}

#[test]
fn an_unexpected_exit_fails_with_the_last_log_line() {
    let engine = without_sockets(&Arc::new(Switch(AtomicBool::new(false))));
    load_unbound(&engine, &["--stub-exit", "3"]);
    wait(&engine, EngineState::Failed);
    let failed = engine.snapshot();
    assert_eq!(failed.pid, None);
    assert!(failed.failure.unwrap().reason.starts_with("Checkpoint is damaged"));
    assert!(failed.log.iter().any(|l| l.contains("checkpoint is damaged")));
}

#[test]
fn a_busy_port_starts_no_process() {
    let engine = EngineController::new(EngineConfig {
        probe: |_, _| PortProbe::Busy,
        ..quick()
    });
    engine.load(launch(11559, &[]));
    wait(&engine, EngineState::Failed);
    let failed = engine.snapshot();
    assert_eq!(failed.pid, None);
    assert!(failed.failure.unwrap().reason.contains("Port 11559 is already in use"));
    assert_eq!(failed.log.len(), 1, "only the command is logged");
}

#[test]
fn reloads_at_once_on_a_port_that_just_served_connections() {
    let port = free_port();
    let engine = EngineController::new(quick());
    for _ in 0..3 {
        engine.load(launch(port, &[]));
        wait(&engine, EngineState::Running);
        wait_until("a few served polls", || engine.snapshot().telemetry.samples().len() >= 3);
        engine.stop();
        wait(&engine, EngineState::Stopped);
        assert!(engine.snapshot().telemetry.samples().is_empty());
    }
}

#[test]
fn an_engine_that_ignores_sigterm_is_killed_after_the_grace_period() {
    let engine = without_sockets(&Arc::new(Switch(AtomicBool::new(true))));
    load_unbound(&engine, &["--stub-ignore-term"]);
    wait_for_boot(&engine);
    let pid = engine.snapshot().pid.unwrap();
    engine.stop();
    thread::sleep(Duration::from_millis(100));
    assert_eq!(engine.snapshot().state, EngineState::Stopping);
    assert!(alive(pid), "killed before the grace period");
    wait(&engine, EngineState::Stopped);
    assert!(!alive(pid));
}

#[test]
fn quitting_leaves_no_engine_running() {
    for extra in [&[][..], &["--stub-ignore-term"][..]] {
        let mut engine = without_sockets(&Arc::new(Switch(AtomicBool::new(true))));
        load_unbound(&engine, extra);
        wait_for_boot(&engine);
        let pid = engine.snapshot().pid.unwrap();
        engine.quit();
        assert!(!alive(pid));
        assert_eq!(engine.snapshot().state, EngineState::Stopped);
    }
}

#[test]
fn engine_lookup_follows_the_stated_order() {
    let dir = TempDir::new();
    let chosen = dir.executable("chosen/inferrax");
    let bundled = dir.executable("repo/out/Inferrax.app/Contents/Helpers/inferrax");
    let above_app = dir.executable("repo/target/release/inferrax");
    let above_cwd = dir.executable("work/target/release/inferrax");
    let locator = EngineLocator {
        executable: dir.path("repo/out/Inferrax.app/Contents/MacOS/Inferrax"),
        current_dir: dir.path("work/deep/er"),
    };
    assert_eq!(locator.locate(Some(&chosen)), Some(chosen.clone()));
    fs::remove_file(&chosen).unwrap();
    assert_eq!(locator.locate(Some(&chosen)), Some(bundled.clone()));
    assert_eq!(locator.locate(None), Some(bundled.clone()));
    fs::remove_file(bundled).unwrap();
    // Finder starts apps in /, so the folders above the executable have to be enough.
    let from_root = EngineLocator { current_dir: PathBuf::from("/"), ..locator.clone() };
    assert_eq!(from_root.locate(None), Some(above_app.clone()));
    assert_eq!(locator.locate(None), Some(above_app.clone()));
    fs::remove_file(above_app).unwrap();
    assert_eq!(locator.locate(None), Some(above_cwd));
    assert_eq!(from_root.locate(None), None);
}

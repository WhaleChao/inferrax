mod support;

use inferrax_app::app::{Action, Request};
use inferrax_app::engine::EngineState;
use inferrax_app::glance::Phase;
use inferrax_app::net::{PortProbe, probe};
use std::fs;
use std::thread;
use std::time::Duration;
use support::*;

const FOREIGN_TOTAL: u64 = 987_654_321;

#[test]
fn a_missing_engine_offers_the_picker_and_then_loads() {
    let mut rig = Rig::without_engine();
    let model = rig.dir.model("model");
    rig.app.perform(Action::AddModel(model));
    rig.enter("port", &free_port().to_string());
    assert!(rig.messages().contains("not found"));
    assert_eq!(rig.click("load"), Some(Request::PickEngine));
    assert_eq!(rig.engine().state, EngineState::Stopped);

    let text = rig.dir.path("notes.txt");
    fs::write(&text, "x").unwrap();
    rig.app.perform(Action::ChooseEngine(text));
    assert!(rig.app.notice().unwrap().contains("not an executable"));
    assert_eq!(rig.app.settings().engine_path, None);

    // Picking a real binary carries on with the load.
    rig.app.perform(Action::ChooseEngine(stub()));
    rig.wait_for(EngineState::Running);
}

#[test]
fn an_early_exit_shows_the_reason_and_the_log() {
    let mut rig = Rig::on_free_port();
    rig.enter("extra", "--stub-exit 3");
    rig.click("load");
    let failed = rig.wait_for(EngineState::Failed);
    let failure = failed.failure.unwrap();
    assert!(failure.reason.starts_with("Checkpoint is damaged"), "{}", failure.reason);
    assert_eq!(failure.suggested_port, None);
    assert_eq!(failed.pid, None);
    assert!(rig.control("log").value.contains("inferrax: checkpoint is damaged"));
    assert!(rig.messages().contains("Checkpoint is damaged"));
    assert!(rig.find("use_port").is_none());
    assert_eq!(rig.control("load").value, "Try Again");
    assert!(rig.enabled("load"));
}

#[test]
fn a_program_that_cannot_start_is_reported() {
    let mut rig = Rig::on_free_port();
    let broken = rig.dir.executable("broken");
    fs::write(&broken, "#!/no/such/interpreter\n").unwrap();
    rig.app.perform(Action::ChooseEngine(broken));
    rig.click("load");
    let failure = rig.wait_for(EngineState::Failed).failure.unwrap();
    assert!(failure.reason.contains("Could not start"), "{}", failure.reason);
}

#[test]
fn a_busy_port_fails_before_launch_and_can_be_changed() {
    let mut rig = Rig::on_free_port();
    let record = rig.dir.path("record");
    let file = rig.dir.path("health.json");
    fs::write(&file, health_reply(FOREIGN_TOTAL, FOREIGN_TOTAL)).unwrap();
    let port: u16 = rig.control("port").value.parse().unwrap();
    let mut foreign = ForeignServer::start(port, &file);
    rig.enter("extra", &format!("--stub-record {}", quote(&record)));

    rig.click("load");
    let failed = rig.wait_for(EngineState::Failed);
    assert!(failed.failure.unwrap().reason.contains(&port.to_string()));
    assert!(records(&record).is_empty(), "the engine was started");
    recover(&mut rig, port);
    assert_eq!(records(&record).len(), 1);
    assert!(foreign.running());
}

#[test]
fn another_server_that_takes_the_port_is_never_the_loaded_model() {
    let mut rig = Rig::on_free_port();
    let (record, bind) = (rig.dir.path("record"), rig.dir.path("bind"));
    let file = rig.dir.path("health.json");
    fs::write(&file, health_reply(FOREIGN_TOTAL, FOREIGN_TOTAL)).unwrap();
    let port: u16 = rig.control("port").value.parse().unwrap();
    rig.enter("concurrency", "2");
    rig.enter(
        "extra",
        &format!("--stub-record {} --stub-bind-when {}", quote(&record), quote(&bind)),
    );
    rig.click("load");
    wait_until("the child", || records(&record).len() == 1);
    let child = rig.engine().pid.unwrap();

    let mut foreign = ForeignServer::start(port, &file);
    for _ in 0..20 {
        thread::sleep(Duration::from_millis(20));
        let engine = rig.engine();
        assert_eq!(engine.state, EngineState::Loading);
        assert!(engine.telemetry.samples().is_empty());
        assert!(rig.find("chart.token_usage").is_none(), "values without a loaded model");
    }

    fs::write(&bind, "").unwrap();
    let failed = rig.wait_for(EngineState::Failed);
    let reason = failed.failure.clone().unwrap().reason;
    assert!(reason.contains(&port.to_string()) && reason.contains("in use"), "{reason}");
    let log = rig.control("log").value;
    assert!(log.contains(&format!("failed to bind 127.0.0.1:{port}: Address already in use")), "{log}");
    assert!(!alive(child));
    assert!(foreign.running());
    for id in ["chart.tokens_per_second", "chart.memory", "prefix_hit_rate", "draft_acceptance"] {
        assert!(rig.find(id).is_none(), "{id}");
    }
    let glance = rig.app.glance(&failed);
    assert_eq!((glance.phase, glance.fill, glance.badge.as_str()), (Phase::Failed, None, ""));

    recover(&mut rig, port);
    let running = rig.engine();
    assert_ne!(running.pid.unwrap(), child);
    for sample in running.telemetry.samples() {
        assert_ne!(sample.health.output_tokens_total, Some(FOREIGN_TOTAL));
        assert!(sample.tokens_per_second.is_none_or(|v| v == 0.0));
    }
    assert!(foreign.running());
}

/// Take the suggested port, checking that nothing changes on its own.
fn recover(rig: &mut Rig, busy: u16) {
    let suggested = rig.engine().failure.unwrap().suggested_port.unwrap();
    assert_ne!(suggested, busy);
    assert_eq!(probe("127.0.0.1", suggested), PortProbe::Free);
    assert_eq!(rig.control("port").value, busy.to_string());
    let before = rig.app.selected().unwrap().clone();

    assert_eq!(rig.control("use_port").value, format!("Use Port {suggested}"));
    // One click changes the port and loads the model.
    rig.click("use_port");
    assert_eq!(rig.control("port").value, suggested.to_string());
    assert!(rig.control("command").value.contains(&format!("--port {suggested}")));
    let mut after = rig.app.selected().unwrap().clone();
    after.options.port = before.options.port.clone();
    assert_eq!(after, before);

    rig.wait_for(EngineState::Running);
    assert!(rig.find("use_port").is_none());
    assert_eq!(rig.engine().launch.unwrap().port, suggested);
}

#[test]
fn running_out_of_memory_is_explained() {
    let mut rig = Rig::on_free_port();
    rig.click("load");
    let pid = rig.wait_for(EngineState::Running).pid.unwrap();
    // This is how macOS ends a process when memory runs out.
    unsafe { libc::kill(pid as i32, libc::SIGKILL) };
    rig.wait_for(EngineState::Failed);
    assert!(rig.messages().contains("ran out of memory"));
}

mod support;

use inferrax_app::activity::{Feed, Step};
use inferrax_app::engine::EngineState;
use inferrax_app::glance::{Glance, Phase};
use serde_json::Value;
use std::fs;
use std::time::{Duration, Instant};
use support::*;

fn glance(speed: &str) -> Glance {
    Glance {
        phase: Phase::Running,
        model: "My Model".into(),
        label: "Answering".into(),
        value: speed.into(),
        ..Glance::default()
    }
}

#[test]
fn follows_the_engine() {
    let mut rig = Rig::on_free_port();
    let serve = rig.dir.path("serve");
    let now = |rig: &Rig| rig.app.glance(&rig.engine());

    rig.enter("extra", &format!("--stub-serve-when {}", quote(&serve)));
    rig.click("load");
    let loading = now(&rig);
    assert_eq!((loading.phase, loading.model.as_str(), loading.short.as_str()), (Phase::Busy, "My Model", "Loading"));
    assert_eq!((loading.unit.as_str(), loading.badge.as_str()), ("so far", ""));

    fs::write(&serve, "").unwrap();
    rig.wait_for(EngineState::Running);
    wait_until("a rate", || now(&rig).short == "0 tok/s");
    assert_eq!((now(&rig).phase, now(&rig).badge.as_str()), (Phase::Running, "0"));

    unsafe { libc::kill(rig.engine().pid.unwrap() as i32, libc::SIGKILL) };
    rig.wait_for(EngineState::Failed);
    assert_eq!((now(&rig).phase, now(&rig).badge.as_str()), (Phase::Failed, ""));
}

#[test]
fn sends_what_the_extension_reads() {
    let shared = include_str!("../native/activity/Shared.swift");
    let state: Value = serde_json::from_str(&glance("61.5").activity_state()).unwrap();
    let state = state.as_object().unwrap();
    for name in state.keys() {
        assert!(shared.contains(&format!("var {name}: ")), "{name} is unknown in Swift");
    }
    assert_eq!(shared.matches("        var ").count(), state.len(), "a field is missing");
    assert_eq!(state["phase"], 1);

    // macOS accepts 4 KB.
    let long = Glance { value: "é".repeat(160), model: "m".repeat(255), ..glance("") };
    assert!(long.activity_state().len() < 2_000);
}

#[test]
fn sends_changes_once_a_second_and_new_states_at_once() {
    let start = Instant::now();
    let at = |ms| start + Duration::from_millis(ms);
    let mut feed = Feed::default();
    assert_eq!(feed.next(None, at(0)), None, "nothing to end");
    assert_eq!(feed.next(Some(glance("1.0")), at(0)), Some(Step::Show(glance("1.0"))));
    assert_eq!(feed.next(Some(glance("2.0")), at(250)), None);
    assert_eq!(feed.next(Some(glance("3.0")), at(1_000)), Some(Step::Show(glance("3.0"))));
    assert_eq!(feed.next(Some(glance("3.0")), at(5_000)), None, "nothing new");
    assert!(feed.next(Some(glance("3.0")), at(31_000)).is_some(), "it would look out of date");

    let failed = Glance { phase: Phase::Failed, ..glance("Failed") };
    assert_eq!(feed.next(Some(failed.clone()), at(31_100)), Some(Step::Show(failed)));
    assert_eq!(feed.next(Some(Glance::default()), at(31_200)), Some(Step::End), "idle ends it");
    assert_eq!(feed.next(None, at(31_300)), None, "it ends once");
}

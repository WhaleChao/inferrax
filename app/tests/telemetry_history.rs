mod support;

use inferrax_app::engine::{EngineController, EngineState};
use inferrax_app::health::Health;
use inferrax_app::telemetry::{HISTORY_LIMIT, Telemetry};
use std::fs;
use std::time::{Duration, Instant};
use support::*;

fn at(start: Instant, seconds: f64) -> Instant {
    start + Duration::from_secs_f64(seconds)
}

#[test]
fn the_history_grows_up_to_its_limit() {
    let start = Instant::now();
    let mut telemetry = Telemetry::default();
    let samples = HISTORY_LIMIT + 50;
    for i in 0..samples {
        telemetry.record(health(i as u64 * 10), at(start, i as f64));
        assert_eq!(telemetry.points(|s| s.tokens_per_second).len(), (i + 1).min(HISTORY_LIMIT));
    }
    let last = *telemetry.points(|s| s.tokens_per_second).last().unwrap();
    assert_eq!(last, ((samples - 1) as f64, Some(10.0)));
}

#[test]
fn the_last_speed_outlives_a_pause() {
    let start = Instant::now();
    let mut telemetry = Telemetry::default();
    telemetry.record(health(100), start);
    assert_eq!(telemetry.last_speed(), None);
    telemetry.record(health(130), at(start, 1.0));
    telemetry.record(health(130), at(start, 2.0));
    assert_eq!(telemetry.tokens_per_second(), Some(0.0));
    assert_eq!(telemetry.last_speed(), Some(30.0));
    // The next answer ends early in its last second, which says nothing about its speed.
    for (second, total) in [(3.0, 190), (4.0, 195), (5.0, 195)] {
        telemetry.record(health(total), at(start, second));
    }
    assert_eq!(telemetry.last_speed(), Some(60.0));
}

#[test]
fn tokens_per_second_is_the_change_over_elapsed_time() {
    let start = Instant::now();
    let mut telemetry = Telemetry::default();
    telemetry.record(health(100), start);
    assert_eq!(telemetry.tokens_per_second(), None, "one sample is not a rate");
    // A short request ran and finished between two polls: nothing is active, but it counts.
    let mut idle = health(130);
    idle.active_requests = Some(0);
    idle.live_tok_s = Some(0.0);
    telemetry.record(idle, at(start, 2.0));
    assert_eq!(telemetry.tokens_per_second(), Some(15.0));
    telemetry.record(health(130), at(start, 3.0));
    assert_eq!(telemetry.tokens_per_second(), Some(0.0));
}

#[test]
fn an_engine_restart_causes_no_spike() {
    let start = Instant::now();
    let mut telemetry = Telemetry::default();
    for (second, total) in [(0.0, 5000), (1.0, 5010), (2.0, 3), (3.0, 8)] {
        telemetry.record(health(total), at(start, second));
    }
    let rates: Vec<_> = telemetry.samples().iter().map(|s| s.tokens_per_second).collect();
    assert_eq!(rates, [None, Some(10.0), None, Some(5.0)]);
}

#[test]
fn a_reply_without_totals_leaves_a_gap() {
    let start = Instant::now();
    let mut telemetry = Telemetry::default();
    telemetry.record(health(10), start);
    telemetry.record(Health::default(), at(start, 1.0));
    assert_eq!(telemetry.tokens_per_second(), None);
    telemetry.record(health(30), at(start, 2.0));
    assert_eq!(telemetry.tokens_per_second(), Some(10.0));
}

#[test]
fn values_expire_when_the_engine_stops_answering() {
    let start = Instant::now();
    let mut telemetry = Telemetry::default();
    telemetry.record(health(10), start);
    telemetry.miss(at(start, 1.0));
    assert!(telemetry.current().is_some(), "one slow reply is not an outage");
    telemetry.miss(at(start, 2.0));
    telemetry.miss(at(start, 3.0));
    assert!(telemetry.current().is_none());
    assert_eq!(telemetry.points(|s| s.tokens_per_second).last().unwrap().1, None);
}

#[test]
fn new_loads_stops_and_failures_clear_everything() {
    let dir = TempDir::new();
    let file = dir.path("health.json");
    fs::write(&file, health_reply(90_000, 10)).unwrap();
    let port = free_port();
    let engine = EngineController::new(quick());
    let sampled = || {
        wait_until("samples", || engine.snapshot().telemetry.samples().len() >= 2);
    };
    let empty = || {
        let telemetry = engine.snapshot().telemetry;
        telemetry.samples().is_empty() && telemetry.current().is_none()
    };
    engine.load(launch(port, &["--stub-health", file.to_str().unwrap()]));
    sampled();

    // A new load: the old values go at once, and the first new sample has no rate.
    engine.load(launch(port, &[]));
    assert!(empty());
    sampled();
    let first = engine.snapshot().telemetry.samples()[0].clone();
    assert_eq!(first.health.output_tokens_total, Some(4200));
    assert_eq!(first.tokens_per_second, None);

    engine.stop();
    assert!(empty());
    wait_until("stopped", || engine.snapshot().state == EngineState::Stopped);
    assert!(empty());

    engine.load(launch(port, &[]));
    sampled();
    unsafe { libc::kill(engine.snapshot().pid.unwrap() as i32, libc::SIGKILL) };
    wait_until("failed", || engine.snapshot().state == EngineState::Failed);
    assert!(empty());
}

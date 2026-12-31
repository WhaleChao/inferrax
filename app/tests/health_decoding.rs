use inferrax_app::chart;
use inferrax_app::format::{self, UNAVAILABLE};
use inferrax_app::health::Health;
use inferrax_app::telemetry::{Metric, Telemetry};
use serde_json::{Value, json};
use std::time::Instant;

fn fixture() -> Value {
    serde_json::from_str(include_str!("../fixtures/health.json")).unwrap()
}

#[test]
fn decodes_the_shared_fixture() {
    let health = Health::decode(&fixture().to_string()).unwrap();
    assert_eq!(
        health,
        Health {
            model: Some("test-model".into()),
            active_requests: Some(2),
            total_requests: Some(17),
            output_tokens_total: Some(4200),
            prompt_tokens_total: Some(9100),
            live_tok_s: Some(61.5),
            last_ttft_ms: Some(182.25),
            memory_bytes: Some(13_421_772_800),
            memory_peak_bytes: Some(15_032_385_536),
            prefix_hit_rate: Some(0.75),
            expert_hit_rate: Some(0.95),
            draft_acceptance: Some(0.75),
        }
    );
    assert_eq!(format::bytes(health.memory_bytes), "12.5 GB");
    assert_eq!(format::percent(health.expert_hit_rate), "95%");
    assert_eq!(format::count(health.prompt_tokens_total), "9,100");
}

#[test]
fn missing_values_are_unavailable_and_not_zero() {
    let mut without_throughput = fixture();
    without_throughput.as_object_mut().unwrap().remove("throughput");
    let health = Health::decode(&without_throughput.to_string()).unwrap();
    assert_eq!(health.output_tokens_total, None);
    assert_eq!(health.live_tok_s, None);
    assert_eq!(health.active_requests, Some(2));
    let mut telemetry = Telemetry::default();
    telemetry.record(health, Instant::now());
    for metric in [Metric::TokensPerSecond, Metric::TimeToFirstToken, Metric::TokenUsage] {
        assert_eq!(chart::current(metric, &telemetry), UNAVAILABLE);
    }

    let mut idle = fixture();
    idle["throughput"]["last_ttft_ms"] = Value::Null;
    idle["prefix_cache"]["hits"] = json!(0);
    idle["prefix_cache"]["misses"] = json!(0);
    idle["speculative"]["verified"] = json!(0);
    idle["speculative"]["accepted"] = json!(0);
    let health = Health::decode(&idle.to_string()).unwrap();
    assert_eq!(format::millis(health.last_ttft_ms), UNAVAILABLE);
    assert_eq!(format::percent(health.prefix_hit_rate), UNAVAILABLE);
    assert_eq!(format::percent(health.draft_acceptance), UNAVAILABLE);

    // A real zero is still a zero.
    idle["active_requests"] = json!(0);
    let health = Health::decode(&idle.to_string()).unwrap();
    assert_eq!(format::count(health.active_requests), "0");
}

#[test]
fn refuses_replies_that_are_not_a_healthy_engine() {
    let mut loading = fixture();
    loading["status"] = json!("loading");
    let mut other = fixture();
    other["engine"] = json!("something-else");
    for body in [loading.to_string(), other.to_string(), "{}".into(), "<html>".into(), String::new()] {
        assert!(Health::decode(&body).is_err(), "{body} was accepted");
    }
}

#[test]
fn values_are_short_enough_to_read_at_a_glance() {
    assert_eq!(format::millis(Some(84.4)), "84 ms");
    assert_eq!(format::millis(Some(999.7)), "1.00 s");
    assert_eq!(format::millis(Some(12_345.0)), "12.3 s");
    assert_eq!(format::disk_size(12_884_901_888), "12.9 GB");
    assert_eq!(format::disk_size(1), "1 KB");
    assert_eq!(format::count(Some(1_234_567)), "1,234,567");
    let short = |v| format::short_count(Some(v));
    assert_eq!([short(999), short(1_234), short(999_999), short(98_765_432)], ["999", "1.2k", "1.0M", "98.8M"]);
    assert_eq!(format::memory_of(13_421_772_800, 64 << 30), "12.5 of 64 GB");
    assert_eq!(format::memory_of(13_421_772_800, 0), "12.5 GB");
    let left = [20.0, 350.0, 7_300.0].map(format::time_left);
    assert_eq!(left, ["less than a minute left", "about 6 min left", "about 2 h left"]);
    let time = |s| format::duration(std::time::Duration::from_secs(s));
    assert_eq!([time(37), time(61), time(3_661)], ["37 s", "1 min 1 s", "1 h 1 min"]);
}

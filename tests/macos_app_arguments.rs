//! The engine's own parser reads the argument lists that the macOS app produces.

use inferrax::cli::{CliCommand, ServeArgs, parse_cli_args};
use serde_json::{Value, json};

fn parse(args: &[String]) -> ServeArgs {
    match parse_cli_args(args) {
        Ok(CliCommand::Serve(serve)) => serve,
        other => panic!("{args:?} parsed as {other:?}"),
    }
}

fn field(args: &ServeArgs, name: &str) -> Value {
    match name {
        "model" => json!(args.model),
        "model_name" => json!(args.model_name),
        "host" => json!(args.host),
        "port" => json!(args.port),
        "max_model_len" => json!(args.max_model_len),
        "max_sequences" => json!(args.max_sequences),
        "expert_cache_bytes" => json!(args.expert_cache_bytes),
        "kv_cache" => json!(args.kv_cache.name()),
        "target_quant" => json!(args.target_quant.map(|q| q.name())),
        "draft" => json!(args.draft),
        "no_draft" => json!(args.no_draft),
        "default_thinking" => json!(args.default_thinking),
        "prefix_cache_entries" => json!(args.prefix_cache_entries),
        "prefix_cache_disk_bytes" => json!(args.prefix_cache_disk_bytes),
        "token_budget" => json!(args.token_budget),
        "offline" => json!(args.offline),
        _ => panic!("the fixture expects an unknown field: {name}"),
    }
}

#[test]
fn the_serve_parser_reads_the_app_argument_lists() {
    let fixture: Value =
        serde_json::from_str(include_str!("../app/fixtures/serve_arguments.json")).unwrap();
    let mut checked_defaults = false;
    for case in fixture["cases"].as_array().unwrap() {
        let name = &case["name"];
        let args: Vec<String> = serde_json::from_value(case["args"].clone()).unwrap();
        let parsed = parse(&args);
        assert!(parsed.plain_mode, "{name}");
        assert!(parsed.harness_args.is_empty() && !parsed.config_only, "{name}");
        for (key, expected) in case["expect"].as_object().unwrap() {
            assert_eq!(&field(&parsed, key), expected, "{name}: {key}");
        }
        if case["engine_defaults"] == true {
            let mut defaults = parse(&["serve".into(), "--model".into(), parsed.model.clone()]);
            defaults.plain_mode = true;
            defaults.port_explicit = true;
            assert_eq!(parsed, defaults, "{name}");
            checked_defaults = true;
        }
    }
    assert!(checked_defaults);
}

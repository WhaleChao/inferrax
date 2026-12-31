use inferrax_app::args::{ServeOptions, health_authority, health_host, parse_extra, parse_port, preview};
use serde_json::Value;
use std::path::Path;

fn fixture() -> Value {
    serde_json::from_str(include_str!("../fixtures/serve_arguments.json")).unwrap()
}

fn options(change: impl FnOnce(&mut ServeOptions)) -> ServeOptions {
    let mut options = ServeOptions::default();
    change(&mut options);
    options
}

#[test]
fn produces_the_argument_lists_in_the_shared_fixture() {
    let fixture = fixture();
    let cases = fixture["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let options: ServeOptions = serde_json::from_value(case["options"].clone()).unwrap();
        let command = options.command(case["model"].as_str().unwrap()).unwrap();
        let expected: Vec<String> = serde_json::from_value(case["args"].clone()).unwrap();
        assert_eq!(command.args, expected, "{}", case["name"]);
        assert_eq!(command.args.last().unwrap(), "--plain");
    }
}

#[test]
fn rejects_managed_flags_with_a_useful_message() {
    for case in fixture()["rejected_extra"].as_array().unwrap() {
        let extra = case["extra"].as_str().unwrap();
        let error = options(|o| o.extra = extra.into()).command("org/model").unwrap_err();
        let mentions = case["mentions"].as_str().unwrap();
        assert!(error.contains(mentions), "{extra}: {error}");
    }
}

#[test]
fn passes_other_flags_through_unchanged() {
    assert_eq!(
        parse_extra("--model-name 'A B' --model-format=mxfp4 --hostname x --unknown=1").unwrap(),
        ["--model-name", "A B", "--model-format=mxfp4", "--hostname", "x", "--unknown=1"]
    );
    // Shell syntax has no meaning here.
    assert_eq!(parse_extra("--x '$(id)' ;").unwrap(), ["--x", "$(id)", ";"]);
}

#[test]
fn refuses_values_the_engine_would_not_accept() {
    for port in ["", "0", "65536", "-1", "+80", "80a", "1.5", "99999999999999999999999"] {
        assert!(parse_port(port).is_err(), "port {port:?} was accepted");
        assert!(options(|o| o.port = port.into()).command("org/model").is_err());
    }
    assert_eq!(parse_port("1"), Ok(1));
    assert_eq!(parse_port(" 65535 "), Ok(65535));

    let bad: [fn(&mut ServeOptions); 9] = [
        |o| o.host = String::new(),
        |o| o.host = "127.0.0.1:80".into(),
        |o| o.host = "a b".into(),
        |o| o.context_length = "lots".into(),
        |o| o.concurrency = "0".into(),
        |o| o.expert_cap = "16x".into(),
        |o| o.kv_cache = "int9".into(),
        |o| o.prefix_cache_entries = "-1".into(),
        |o| o.draft = inferrax_app::args::DraftMode::Custom,
    ];
    for (i, change) in bad.into_iter().enumerate() {
        assert!(options(change).command("org/model").is_err(), "case {i} was accepted");
    }
}

#[test]
fn health_requests_use_a_reachable_address() {
    for (host, authority) in [
        ("127.0.0.1", "127.0.0.1:80"),
        ("0.0.0.0", "127.0.0.1:80"),
        ("::", "[::1]:80"),
        ("[::]", "[::1]:80"),
        ("fe80::1", "[fe80::1]:80"),
        ("[2001:db8::2]", "[2001:db8::2]:80"),
        ("my-mac.local", "my-mac.local:80"),
    ] {
        assert_eq!(health_authority(host, 80), authority);
    }
    assert_eq!(health_host("::"), "::1");
}

#[test]
fn preview_quotes_words_with_spaces() {
    let command = options(|o| o.extra = "--model-name \"My Model\"".into())
        .command("/a b/c")
        .unwrap();
    let text = preview(Path::new("/opt/inferrax"), &command.args);
    let words = shlex::split(&text).unwrap();
    assert_eq!(words[0], "/opt/inferrax");
    assert_eq!(words[1..], command.args);
}

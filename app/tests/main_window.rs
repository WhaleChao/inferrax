mod support;

use inferrax_app::app::{Action, Request, Tab};
use inferrax_app::engine::EngineState;
use inferrax_app::format::UNAVAILABLE;
use inferrax_app::library::{Client, HUB_MODELS};
use inferrax_app::sockets::port_guard;
use inferrax_app::trial::{Trial, decode};
use inferrax_app::window::{self, Control, Kind};
use std::fs;
use std::net::TcpListener;
use support::*;

const CHARTS: [&str; 5] = [
    "chart.tokens_per_second",
    "chart.time_to_first_token",
    "chart.memory",
    "chart.active_requests",
    "chart.token_usage",
];
const RATES: [&str; 3] = ["prefix_hit_rate", "expert_hit_rate", "draft_acceptance"];

/// Whether the model can be loaded and stopped.
fn buttons(rig: &mut Rig) -> [bool; 2] {
    let menu = window::menu(&rig.app, &rig.engine());
    let buttons = ["load", "unload"].map(|id| rig.enabled(id));
    let items = ["load", "unload"].map(|id| menu.iter().find(|c| c.id == id).unwrap().enabled);
    assert_eq!(buttons, items, "the menu and the window disagree");
    buttons
}

#[test]
fn has_every_control_chart_and_rate() {
    let mut rig = Rig::on_free_port();
    for (id, kind) in [
        ("models", Kind::List),
        ("host", Kind::Text),
        ("port", Kind::Text),
        ("context_preset", Kind::Popup),
        ("concurrency", Kind::Text),
        ("expert_cap", Kind::Text),
        ("kv_cache", Kind::Popup),
        ("quantization", Kind::Popup),
        ("draft", Kind::Popup),
        ("thinking", Kind::Popup),
        ("prefix_cache_entries", Kind::Text),
        ("prefix_cache_disk", Kind::Text),
        ("offline", Kind::Switch),
        ("extra", Kind::Text),
        ("show_notch", Kind::Switch),
        ("choose_engine", Kind::Button),
        ("command", Kind::Label),
    ] {
        assert_eq!(rig.control(id).kind, kind, "{id}");
    }
    // Values and output only show up once there is something to show.
    for id in CHARTS.into_iter().chain(RATES).chain(["log"]) {
        assert!(rig.find(id).is_none(), "{id}");
    }
    rig.click("load");
    rig.wait_for(EngineState::Running);
    for id in CHARTS {
        assert_eq!(rig.control(id).kind, Kind::Canvas);
    }
    for id in RATES {
        assert_eq!(rig.control(id).kind, Kind::Label);
    }
    assert_eq!(rig.control("log").kind, Kind::Log);
}

/// Controls of one window or scroll area are inside it and do not cover each other. Backgrounds
/// may lie under other controls.
fn assert_apart(controls: &[Control], size: (f64, f64), what: &str) {
    let parent = |c: &Control| controls.iter().find(|p| p.id == c.parent);
    let front: Vec<_> = controls
        .iter()
        .filter(|c| !c.kind.is_background())
        // AppKit places these.
        .filter(|c| ![window::SIDEBAR, window::TOOLBAR].contains(&c.parent.as_str()))
        .collect();
    for (i, a) in front.iter().enumerate() {
        let f = a.frame;
        let (right, bottom) = parent(a).map_or(size, |p| (p.frame.w, p.selected as f64));
        assert!(f.x >= 0.0 && f.y >= 0.0 && f.w > 0.0 && f.h > 0.0, "{what}: {} {f:?}", a.id);
        assert!(f.right() <= right && f.bottom() <= bottom, "{what}: {} {f:?}", a.id);
        for b in &front[i + 1..] {
            let g = b.frame;
            let apart = f.right() <= g.x || g.right() <= f.x || f.bottom() <= g.y || g.bottom() <= f.y;
            assert!(apart || a.parent != b.parent, "{what}: {} {f:?} overlaps {} {g:?} at {size:?}", a.id, b.id);
        }
    }
}

fn assert_fits(rig: &mut Rig, what: &str) {
    for (tab, advanced) in [(Tab::Activity, false), (Tab::Settings, false), (Tab::Settings, true), (Tab::Log, false)] {
        rig.show(tab);
        rig.app.perform(Action::ShowAdvanced(advanced));
        for size in [window::MIN_PAGE, window::DEFAULT_PAGE, (1800.0, 1100.0)] {
            let controls = window::controls(&rig.app, &rig.engine(), size);
            assert_apart(&controls, size, &format!("{what}, {tab:?}"));
            let mut ids: Vec<_> = controls.iter().map(|c| &c.id).collect();
            ids.sort();
            assert!(ids.windows(2).all(|w| w[0] != w[1]), "{what}, {tab:?}: two controls share a name");
        }
    }
    if let Some(dialog) = window::dialog(&rig.app) {
        assert_apart(&dialog.controls, dialog.size, &format!("{what}, dialog"));
    }
    if let Some(content) = window::preferences(&rig.app) {
        assert_apart(&content.controls, content.size, &format!("{what}, app settings"));
    }
}

#[test]
fn controls_fit_the_window_in_every_state() {
    let mut rig = Rig::on_free_port();
    let serve = rig.dir.path("serve");
    assert_fits(&mut rig, "idle");
    rig.choose("draft", "Custom model");
    assert_fits(&mut rig, "draft model");
    rig.choose("draft", "Automatic");
    rig.enter("context_length", "lots");
    rig.enter("port", "99999");
    assert_fits(&mut rig, "problems");
    rig.enter("context_length", "");
    rig.enter("port", &free_port().to_string());
    rig.click("start_adding");
    rig.enter("new_model", "nonsense");
    rig.click("add_model");
    assert_fits(&mut rig, "adding");
    rig.click("cancel_adding");
    let model = rig.selected();
    rig.select(HUB_MODELS[1]);
    window::handle(&mut rig.app, "remove_model", "", 0);
    rig.select(&model);
    rig.click("start_adding");
    assert_fits(&mut rig, "adding with a suggestion");
    rig.click("cancel_adding");
    rig.app.perform(Action::ShowPreferences);
    assert_fits(&mut rig, "preferences");
    window::handle(&mut rig.app, "close_preferences", "", 0);
    assert!(window::preferences(&rig.app).is_none());

    rig.enter("extra", &format!("--stub-serve-when {}", quote(&serve)));
    rig.click("load");
    assert_fits(&mut rig, "loading");
    rig.select(HUB_MODELS[0]);
    assert_fits(&mut rig, "another model loads");
    rig.select(&model);
    fs::write(&serve, "").unwrap();
    rig.wait_for(EngineState::Running);
    assert_fits(&mut rig, "running");
    rig.click("show_connect");
    for client in ["Claude Code", "OpenAI apps", "Anthropic apps", "Claude Code"] {
        rig.choose("client", client);
        assert_fits(&mut rig, client);
    }
    rig.click("send_test");
    assert_fits(&mut rig, "test message");
    wait_until("the answer", || matches!(rig.app.trial(), Some(Trial::Answered { .. })));
    assert_fits(&mut rig, "test answer");
    rig.enter("concurrency", "2");
    assert_fits(&mut rig, "changed settings and connecting");
    rig.app.perform(Action::ShowConnect(false));
    assert_fits(&mut rig, "changed settings");

    rig.click("unload");
    rig.wait_for(EngineState::Stopped);
    rig.enter("extra", "--stub-exit 1");
    rig.click("load");
    rig.wait_for(EngineState::Failed);
    assert_fits(&mut rig, "failed");

    let mut rig = Rig::without_engine();
    assert_fits(&mut rig, "no engine");
    while !rig.app.settings().models.is_empty() {
        window::handle(&mut rig.app, "remove_model", "", 0);
    }
    assert_fits(&mut rig, "no models");
}

#[test]
fn argument_controls_change_the_command_preview() {
    let mut rig = Rig::new();
    let port = rig.control("port").value;
    assert_eq!(port, "11559");
    let words = |rig: &mut Rig| shlex::split(&rig.control("command").value).unwrap();
    let model = rig.dir.path("My Model").to_str().unwrap().to_owned();
    let base = [stub().to_str().unwrap(), "serve", "--model", &model, "--host", "127.0.0.1", "--port", &port]
        .map(str::to_owned)
        .to_vec();
    let expect = |tail: &[&str]| {
        let mut all = base.clone();
        all.extend(tail.iter().map(|w| (*w).to_owned()));
        all
    };
    assert_eq!(words(&mut rig), expect(&["--plain"]));

    rig.enter("context_length", "32k");
    rig.enter("concurrency", "2");
    rig.enter("expert_cap", "16g");
    rig.choose("kv_cache", "int8");
    rig.choose("quantization", "nvfp4");
    assert!(rig.find("draft_model").is_none());
    rig.choose("draft", "Custom model");
    rig.enter("draft_model", "org/draft");
    rig.choose("thinking", "High");
    rig.enter("prefix_cache_entries", "0");
    rig.enter("prefix_cache_disk", "8g");
    window::handle(&mut rig.app, "offline", "", 1);
    rig.enter("extra", "--token-budget 4k");
    assert_eq!(
        words(&mut rig),
        expect(&[
            "--max-model-len", "32k", "--cc", "2", "--expert-cap", "16g", "--kv-cache", "int8", "--quant",
            "nvfp4", "--draft", "org/draft", "--thinking", "high", "--prefix-cache-entries", "0",
            "--prefix-cache-disk-size", "8g", "--offline", "--token-budget", "4k", "--plain",
        ])
    );

    // Back to the engine default means no flag.
    rig.choose("kv_cache", "Default (fp16)");
    assert!(!words(&mut rig).contains(&"--kv-cache".to_owned()));
}

#[test]
fn invalid_arguments_explain_themselves_and_block_loading() {
    let mut rig = Rig::new();
    let port = rig.control("port").value;
    for (id, bad, good, hint) in [
        ("extra", "--port=1", "", "Use the Port field"),
        ("extra", "--port 9000", "", "Use the Port field"),
        ("extra", "\"open", "", "unfinished quote"),
        ("port", "99999", port.as_str(), "from 1 to 65535"),
        ("port", "", port.as_str(), "from 1 to 65535"),
        ("context_length", "lots", "", "Context length must be"),
    ] {
        rig.enter(id, bad);
        // The field says what is wrong, and so does the tab that is shown first.
        assert!(rig.control(&format!("{id}.hint")).value.contains(hint), "{id} {bad}");
        assert!(rig.messages().contains(hint), "{id} {bad}");
        assert!(rig.find("command").is_none(), "{id} {bad}");
        assert_eq!(buttons(&mut rig), [false, false], "{id} {bad}");
        rig.show(Tab::Settings);
        assert!(rig.controls().iter().all(|c| c.id != "message"), "said twice on one tab");
        rig.enter(id, good);
        assert_eq!(rig.messages(), "");
        assert_eq!(buttons(&mut rig), [true, false], "{id} {bad}");
    }
    rig.enter("extra", "--port=1");
    window::handle(&mut rig.app, "load", "", 0);
    assert_eq!(rig.engine().state, EngineState::Stopped);
    rig.show(Tab::Activity);
    rig.click("open_settings");
    assert_eq!(rig.app.tab(), Tab::Settings);
}

#[test]
fn every_field_with_a_problem_says_so() {
    let mut rig = Rig::new();
    rig.enter("port", "0");
    rig.enter("context_length", "lots");
    rig.enter("concurrency", "none");
    for (id, wrong) in [("port", true), ("context_length", true), ("concurrency", true), ("expert_cap", false)] {
        let style = rig.control(&format!("{id}.hint")).style;
        assert_eq!(style == window::Style::Bad, wrong, "{id}");
    }
}

#[test]
fn a_suggested_port_does_not_hide_other_problems() {
    let mut rig = Rig::on_free_port();
    let port = rig.control("port").value;
    let guard = port_guard();
    let busy = TcpListener::bind(format!("127.0.0.1:{port}")).unwrap();
    drop(guard);
    rig.click("load");
    rig.wait_for(EngineState::Failed);
    let failure = format!("Port {port} is already in use");
    assert!(rig.messages().contains(&failure));
    assert_eq!(buttons(&mut rig), [true, false]);

    rig.enter("extra", "--port=1");
    let messages = rig.messages();
    let (hint, failed) = (messages.find("Use the Port field"), messages.find(&failure));
    assert!(hint.is_some() && failed.is_some(), "{messages}");
    rig.click("use_port");
    assert!(rig.messages().contains("Use the Port field"));
    assert_eq!(rig.engine().state, EngineState::Failed);

    // Another model is not to blame for this one's failure.
    let failed = rig.selected();
    rig.select(HUB_MODELS[0]);
    assert_eq!(rig.messages(), "");
    assert_eq!(buttons(&mut rig), [true, false]);
    rig.select(&failed);

    rig.enter("extra", "");
    rig.click("load");
    rig.wait_for(EngineState::Running);
    assert_eq!(rig.messages(), "");
    drop(busy);
}

#[test]
fn offers_the_actions_that_fit_each_state() {
    let mut rig = Rig::on_free_port();
    let serve = rig.dir.path("serve");
    let first = rig.selected();
    rig.enter("extra", &format!("--stub-serve-when {} --stub-ignore-term", quote(&serve)));
    assert_eq!(buttons(&mut rig), [true, false]);
    assert!(rig.menu_item("ask_remove").enabled);

    rig.show(Tab::Settings);
    rig.click("load");
    assert_eq!(rig.app.tab(), Tab::Activity, "loading shows the progress");
    assert_eq!(rig.engine().state, EngineState::Loading);
    assert_eq!(buttons(&mut rig), [false, true]);
    assert!(rig.find("progress").is_some());
    assert!(!rig.menu_item("ask_remove").enabled, "a model in use stays in the list");
    // The Delete key does not know that.
    assert_eq!(window::handle(&mut rig.app, "ask_remove", "", 0), None);
    assert!(rig.app.notice().unwrap().starts_with("Stop My Model"));

    fs::write(&serve, "").unwrap();
    rig.wait_for(EngineState::Running);
    assert_eq!(buttons(&mut rig), [false, true]);
    assert_eq!(rig.control("state").value, "Answering 2 requests");
    wait_until("telemetry", || rig.control("chart.tokens_per_second").value != UNAVAILABLE);
    for id in CHARTS.into_iter().chain(RATES) {
        assert_ne!(rig.control(id).value, UNAVAILABLE, "{id}");
    }
    assert!(rig.control("log").value.contains("listening on"));

    // Changed arguments need another load.
    rig.enter("concurrency", "3");
    assert!(rig.messages().contains("settings changed"));
    let menu = window::menu(&rig.app, &rig.engine());
    let load = menu.iter().find(|c| c.id == "load").unwrap();
    assert_eq!((load.value.as_str(), load.enabled), ("Reload", true));
    assert_eq!(rig.control("load").value, "Reload");
    rig.enter("concurrency", "");
    assert_eq!(rig.messages(), "");

    // Another model can be loaded without stopping this one first. The way back is one click.
    rig.select(HUB_MODELS[0]);
    assert!(rig.enabled("load"));
    assert!(rig.control("other").value.contains("My Model is running"));
    rig.click("show_active");
    assert_eq!(rig.selected(), first);

    rig.click("unload");
    assert_eq!(rig.engine().state, EngineState::Stopping);
    assert_eq!(buttons(&mut rig), [false, false]);
    rig.wait_for(EngineState::Stopped);
    assert_eq!(buttons(&mut rig), [true, false]);
    for id in CHARTS.into_iter().chain(RATES) {
        assert!(rig.find(id).is_none(), "{id}");
    }

    rig.enter("extra", "--stub-exit 1");
    rig.click("load");
    rig.wait_for(EngineState::Failed);
    assert_eq!(buttons(&mut rig), [true, false]);
    assert_eq!(rig.control("load").value, "Try Again");
    rig.enter("extra", "");
    rig.click("load");
    rig.wait_for(EngineState::Running);
}

#[test]
fn switching_shows_which_model_waits() {
    let mut rig = Rig::on_free_port();
    let first = rig.selected();
    let port = rig.control("port").value;
    rig.enter("extra", "--stub-ignore-term");
    rig.click("load");
    rig.wait_for(EngineState::Running);
    // The stub ignores the first signal only once it has set that up.
    wait_until("the stub", || rig.engine().log.iter().any(|l| l.starts_with("listening on")));

    let second = rig.dir.model("Second");
    rig.add(&second);
    rig.enter("port", &port);
    assert!(matches!(rig.click("load"), Some(Request::ConfirmLoad { .. })));
    window::handle(&mut rig.app, "load_anyway", "", 0);
    assert_eq!(rig.control("state").value, "Starts when My Model has stopped");
    assert_eq!(rig.control("page.title").value, "Stopping My Model");
    assert!(!rig.menu_item("ask_remove").enabled, "it is about to start");
    rig.select(&first);
    assert_eq!(rig.control("state").value, "Stopping");
    wait_until("the second model", || {
        let now = rig.engine();
        now.state == EngineState::Running && now.launch.unwrap().model == second
    });
    assert_eq!(rig.control("state").value, "Not loaded");
}

#[test]
fn a_load_asks_before_it_cuts_off_requests() {
    let mut rig = Rig::on_free_port();
    let first = rig.selected();
    let file = rig.dir.path("health.json");
    fs::write(&file, HEALTH).unwrap();
    rig.enter("extra", &format!("--stub-health {}", quote(&file)));
    assert_eq!(rig.click("load"), None, "nothing runs yet");
    let pid = rig.wait_for(EngineState::Running).pid;

    let question = |next: &str| {
        Some(Request::ConfirmLoad { running: "My Model".into(), next: next.into(), requests: 2 })
    };
    rig.enter("concurrency", "2");
    assert_eq!(rig.click("load"), question("My Model"), "a reload cuts them off as well");
    let second = rig.dir.model("Second");
    rig.add(&second);
    rig.enter("port", &free_port().to_string());
    for tab in [Tab::Activity, Tab::Settings, Tab::Log] {
        rig.show(tab);
        assert_eq!(rig.click("load"), question("Second"), "{tab:?}");
    }
    let engine = rig.engine();
    assert_eq!((engine.state, engine.pid), (EngineState::Running, pid), "it waits for the answer");
    assert_eq!(engine.launch.unwrap().model, first);

    // Without open requests there is nothing to ask.
    let idle = HEALTH.replace("\"active_requests\": 2", "\"active_requests\": 0");
    assert_ne!(idle, HEALTH);
    let new = file.with_extension("new");
    fs::write(&new, idle).unwrap();
    fs::rename(new, &file).unwrap();
    wait_until("the end", || rig.engine().telemetry.latest(|h| h.active_requests) == Some(0));
    assert_eq!(rig.click("load"), None);
    wait_until("the second model", || {
        let now = rig.engine();
        now.state == EngineState::Running && now.launch.unwrap().model == second
    });
}

#[test]
fn the_memory_of_the_last_run_is_remembered() {
    let mut rig = Rig::on_free_port();
    rig.wait_for_disk();
    assert!(rig.find("room").is_none(), "nothing is known yet");
    rig.click("load");
    rig.wait_for(EngineState::Running);
    rig.app.tick();
    rig.click("unload");
    rig.wait_for(EngineState::Stopped);
    rig.app.tick();
    assert_eq!(rig.app.selected().unwrap().memory_peak, Some(14 << 30));
    let value = rig.control("room.value").value;
    assert!(value.starts_with("14.0 of "), "{value}");
    assert_fits(&mut rig, "known memory");
}

#[test]
fn a_load_is_timed_for_the_next_one() {
    let mut rig = Rig::on_free_port();
    let serve = rig.dir.path("serve");
    rig.enter("extra", &format!("--stub-serve-when {}", quote(&serve)));
    rig.click("load");
    assert!(rig.control("progress.note").value.contains("can take a minute"));
    rig.app.tick();
    fs::write(&serve, "").unwrap();
    rig.wait_for(EngineState::Running);
    rig.app.tick();
    assert!(rig.app.selected().unwrap().load_seconds.is_some());
    rig.click("unload");
    rig.wait_for(EngineState::Stopped);
    fs::remove_file(&serve).unwrap();
    rig.click("load");
    let note = rig.control("progress.note").value;
    assert!(note.starts_with("Took ") && note.ends_with(" last time"), "{note}");
}

#[test]
fn shows_and_copies_how_to_connect() {
    let mut rig = Rig::on_free_port();
    assert_eq!(window::handle(&mut rig.app, "copy.openai", "", 0), None);
    let command = rig.control("command").value;
    assert_eq!(rig.click("copy.command"), Some(Request::Copy(command)));
    rig.click("load");
    rig.wait_for(EngineState::Running);
    let base = format!("http://127.0.0.1:{}", rig.control("port").value);
    assert!(rig.control("connect.claude_code").value.contains(&base), "it stays in view");
    rig.choose("client", "OpenAI apps");
    assert_eq!(rig.control("connect.openai").value, format!("{base}/v1"), "it follows the choice");
    rig.click("show_connect");
    for (id, client, text) in
        [("openai", "OpenAI apps", format!("{base}/v1")), ("anthropic", "Anthropic apps", base.clone())]
    {
        rig.choose("client", client);
        assert_eq!(rig.control(&format!("connect.{id}")).value, text);
        assert_eq!(rig.click(&format!("copy.{id}")), Some(Request::Copy(text)));
    }
    rig.choose("client", "Claude Code");
    let shown = rig.control("connect.claude_code").value;
    let Some(Request::Copy(line)) = rig.click("copy.claude_code") else {
        panic!("nothing was copied");
    };
    assert_eq!(shown, line);
    assert!(line.contains(&format!("ANTHROPIC_BASE_URL={base} ")) && line.contains("claude --model "), "{line}");
    let Some(Request::Copy(log)) = rig.click("copy.log") else {
        panic!("nothing was copied");
    };
    assert!(log.contains("listening on"));
}

#[test]
fn the_kind_of_app_is_remembered() {
    let mut rig = Rig::new();
    assert_eq!(rig.app.client(), Client::ClaudeCode);
    window::handle(&mut rig.app, "client", "", 1);
    let Rig { app, dir } = rig;
    drop(app);
    assert_eq!(Rig::open(&dir).client(), Client::OpenAi);
}

#[test]
fn a_model_that_stops_answering_says_what_helps() {
    let mut rig = Rig::on_free_port();
    let file = rig.dir.path("health.json");
    fs::write(&file, HEALTH).unwrap();
    rig.enter("extra", &format!("--stub-health {}", quote(&file)));
    rig.click("load");
    rig.wait_for(EngineState::Running);
    assert!(rig.find("silent").is_none());
    fs::write(&file, "busy").unwrap();
    wait_until("the silence", || rig.engine().telemetry.stale());
    assert_eq!(rig.control("state").value, "Not responding");
    assert_fits(&mut rig, "not responding");
    rig.click("show_log");
    assert_eq!(rig.app.tab(), Tab::Log);
    rig.click("unload.page");
    rig.wait_for(EngineState::Stopped);
}

#[test]
fn the_list_offers_what_fits_the_model() {
    let mut rig = Rig::on_free_port();
    rig.wait_for_disk();
    let model = rig.selected();
    let offers = |rig: &mut Rig, item: &str| {
        let menu = rig.control("models").placeholder;
        menu.split('\u{1f}').any(|i| i.replace('\u{1e}', " ") == item)
    };
    assert!(offers(&mut rig, "load Load 1") && offers(&mut rig, "show_in_finder Show in Finder 1"));
    let folder = rig.dir.path("My Model");
    assert_eq!(window::handle(&mut rig.app, "show_in_finder", "", 0), Some(Request::Reveal(folder)));
    assert_eq!(window::handle(&mut rig.app, "copy.model", "", 0), Some(Request::Copy(model.clone())));

    // A double click must not start a large download.
    rig.select(HUB_MODELS[0]);
    assert!(offers(&mut rig, "load Download and Load 1") && offers(&mut rig, "show_in_finder Show in Finder 0"));
    rig.show(Tab::Log);
    window::handle(&mut rig.app, "models.open", "", 0);
    assert_eq!((rig.engine().state, rig.app.tab()), (EngineState::Stopped, Tab::Activity));

    rig.select(&model);
    window::handle(&mut rig.app, "models.open", "", 0);
    let pid = rig.wait_for(EngineState::Running).pid;
    assert!(offers(&mut rig, "unload Stop 1") && !offers(&mut rig, "load Load 1"));
    assert!(offers(&mut rig, "ask_remove Remove from List… 0"));
    rig.enter("concurrency", "2");
    assert!(offers(&mut rig, "load Reload 1"));
    // The model already runs, so opening it only shows it.
    assert_eq!(window::handle(&mut rig.app, "models.open", "", 0), None);
    assert_eq!((rig.engine().state, rig.engine().pid), (EngineState::Running, pid));
}

#[test]
fn connecting_comes_first_until_the_first_request() {
    let mut rig = Rig::on_free_port();
    let file = rig.dir.path("health.json");
    let requests = |active: u64, total: u64| {
        let mut health: serde_json::Value = serde_json::from_str(HEALTH).unwrap();
        health["active_requests"] = active.into();
        health["total_requests"] = total.into();
        // The engine may read the file at any moment.
        let new = file.with_extension("new");
        fs::write(&new, health.to_string()).unwrap();
        fs::rename(new, &file).unwrap();
    };
    requests(0, 0);
    rig.enter("extra", &format!("--stub-health {}", quote(&file)));
    rig.click("load");
    rig.wait_for(EngineState::Running);
    assert_eq!(rig.control("state").value, "Ready");
    assert_eq!(rig.control("page.title").value, "Ready for its first request");
    assert!(rig.find("chart.tokens_per_second").is_none());
    assert!(rig.find("show_speed").is_none(), "there is no speed yet");
    requests(1, 0);
    wait_until("the request", || rig.find("chart.tokens_per_second").is_some());
    assert_eq!(rig.control("state").value, "Answering 1 request");
    requests(0, 1);
    wait_until("the end", || rig.control("state").value == "Ready");
    assert!(rig.find("chart.tokens_per_second").is_some());
    rig.click("show_connect");
    assert!(rig.find("chart.tokens_per_second").is_none());
    rig.click("show_speed");
    assert!(rig.find("chart.tokens_per_second").is_some());
}

#[test]
fn a_test_message_shows_the_answer() {
    let mut rig = Rig::on_free_port();
    rig.app.perform(Action::SendTest);
    assert_eq!(rig.app.trial(), None, "nothing runs");
    rig.click("load");
    rig.wait_for(EngineState::Running);
    rig.select(HUB_MODELS[0]);
    assert!(rig.menu_item("send_test").enabled);
    window::handle(&mut rig.app, "send_test", "", 0);
    wait_until("the answer", || rig.app.trial() != Some(Trial::Waiting));
    // It leads to the model that answered, under the name the engine uses.
    assert_eq!(rig.control("model").value, "My Model");
    assert_eq!(rig.control("trial").value, "Hello from test-model.");
    assert!(rig.control("trial.note").value.starts_with("Answered in"));
    rig.click("show_speed");
    assert_eq!(rig.app.trial(), None);

    let reply = |message: &str| decode(&format!(r#"{{"choices":[{{"message":{message}}}]}}"#));
    assert_eq!(reply(r#"{"content":" Hi. "}"#), Ok("Hi.".into()));
    assert!(reply(r#"{"content":null,"reasoning_content":"Hm"}"#).unwrap().contains("works"));
    assert!(reply(r#"{"content":""}"#).is_err());
    assert!(decode("<html>").is_err());
}

#[test]
fn changed_settings_are_marked_and_can_be_reset() {
    let mut rig = Rig::new();
    let before = rig.app.selected().unwrap().clone();
    assert!(rig.controls().iter().all(|c| !c.id.starts_with("reset.")));
    rig.enter("port", "9000");
    rig.choose("kv_cache", "int8");
    rig.choose("draft", "Off");
    window::handle(&mut rig.app, "offline", "", 1);
    for id in ["port", "kv_cache", "draft", "offline"] {
        assert!(rig.find(&format!("{id}.changed")).is_some(), "{id}");
        rig.click(&format!("reset.{id}"));
        assert!(rig.find(&format!("reset.{id}")).is_none(), "{id}");
    }
    assert_eq!(rig.app.selected().unwrap(), &before);
}

#[test]
fn a_hidden_field_with_a_problem_is_revealed() {
    let mut rig = Rig::new();
    window::handle(&mut rig.app, "port", "0", 0);
    rig.app.perform(Action::ShowAdvanced(false));
    rig.show(Tab::Activity);
    window::handle(&mut rig.app, "open_settings", "", 0);
    assert!(rig.controls().iter().any(|c| c.id == "port"));
}

#[test]
fn the_log_can_be_searched_and_wrapped() {
    let mut rig = Rig::on_free_port();
    rig.click("load");
    rig.wait_for(EngineState::Running);
    rig.show(Tab::Log);
    rig.enter("log.find", "listening");
    assert_eq!(rig.control("log").placeholder, "listening");
    window::handle(&mut rig.app, "log.find", "", 2);
    assert_eq!(rig.control("log").placeholder, "", "Escape ends the search");
    assert_eq!(rig.control("log").selected, 0);
    window::handle(&mut rig.app, "log.wrap", "", 1);
    assert_eq!((rig.control("log").selected, rig.control("log.wrap").selected), (1, 1));
}

#[test]
fn the_search_says_what_it_found() {
    let mut rig = Rig::on_free_port();
    rig.click("load");
    rig.wait_for(EngineState::Running);
    wait_until("the stub", || rig.engine().log.iter().any(|l| l.starts_with("listening on")));
    rig.show(Tab::Settings);
    assert_eq!(window::handle(&mut rig.app, "log.start_find", "", 0), Some(Request::Focus("log.find")));
    assert_eq!(rig.app.tab(), Tab::Log);
    assert!(rig.find("log.count").is_none());
    assert!(!rig.enabled("log.next"));

    // Upper and lower case are the same.
    rig.enter("log.find", "E");
    let count = rig.app.log_matches(&rig.engine());
    assert!(count > 2);
    let place = |rig: &mut Rig, id: &str| {
        rig.click(id);
        (rig.control("log.count").value, rig.control("log").options)
    };
    let at = |n: usize| (format!("{n} of {count}"), vec![(n - 1).to_string()]);
    assert_eq!(place(&mut rig, "log.next"), at(2));
    assert_eq!(place(&mut rig, "log.previous"), at(1));
    assert_eq!(place(&mut rig, "log.previous"), at(count), "it goes around");
    assert_fits(&mut rig, "searching");

    rig.enter("log.find", "not in there");
    assert_eq!(rig.control("log.count").value, "Not found");
    assert!(!rig.enabled("log.next"));
}

#[test]
fn context_lengths_can_be_picked_or_typed() {
    let mut rig = Rig::new();
    assert!(rig.find("context_length").is_none(), "there is nothing to type yet");
    rig.choose("context_preset", "32,768 tokens");
    assert!(rig.control("command").value.contains("--max-model-len 32k"));
    assert!(rig.find("context_length").is_none());
    let custom = rig.control("context_preset").options.len() as i64 - 1;
    assert_eq!(window::handle(&mut rig.app, "context_preset", "", custom), Some(Request::Focus("context_length")));
    assert_eq!(rig.control("context_length").value, "32k");
    // The field stays while its text happens to be one of the offered lengths.
    for text in ["12", "128", "128k", "64k"] {
        window::handle(&mut rig.app, "context_length", text, 0);
        assert_eq!(rig.control("context_length").value, text);
        assert_eq!(rig.control("context_preset").selected, custom);
    }
    assert_fits(&mut rig, "a typed context length");
    rig.click("reset.context_length");
    assert_eq!(rig.control("context_preset").selected, 0);
    assert!(!rig.control("command").value.contains("--max-model-len"));
}

#[test]
fn only_another_page_fades_in() {
    let mut rig = Rig::new();
    rig.wait_for_disk();
    let scene = |rig: &Rig| window::scene(&rig.app, &window::controls(&rig.app, &rig.engine(), window::DEFAULT_PAGE));
    let overview = scene(&rig);
    rig.show(Tab::Settings);
    let settings = scene(&rig);
    assert_ne!(overview, settings);
    window::handle(&mut rig.app, "concurrency", "2", 0);
    assert_eq!(scene(&rig), settings, "typing does not make the page blink");
    rig.app.perform(Action::ShowAdvanced(true));
    assert_ne!(scene(&rig), settings);
    rig.show(Tab::Activity);
    rig.select(HUB_MODELS[0]);
    assert_ne!(scene(&rig), overview);
}

#[test]
fn a_reload_floats_above_the_settings() {
    let mut rig = Rig::on_free_port();
    rig.click("load");
    rig.wait_for(EngineState::Running);
    rig.show(Tab::Settings);
    let reload = |rig: &Rig| rig.controls().into_iter().find(|c| c.id == "reload");
    assert!(reload(&rig).is_none());
    rig.enter("concurrency", "2");
    rig.show(Tab::Settings);
    assert!(reload(&rig).is_some_and(|c| c.enabled && c.parent == "reload.box"));
    assert!(matches!(window::handle(&mut rig.app, "reload", "", 0), Some(Request::ConfirmLoad { .. })));
}

#[test]
fn adds_models_and_asks_for_files() {
    let mut rig = Rig::new();
    rig.click("start_adding");
    assert!(!rig.control("add_model").enabled);
    rig.add("nonsense");
    let note = rig.control("adding.note").value;
    assert!(note.contains("not a Hugging Face"), "{note}");
    assert_eq!(rig.messages(), "", "the form already says it");
    assert_eq!(rig.control("new_model").value, "nonsense", "the text stays for correction");
    rig.add("org/new-model");
    assert!(!rig.app.adding(), "the form closes");
    let list = rig.control("models");
    assert!(list.options[list.selected as usize].starts_with("new model\u{1e}org"));
    assert_eq!(rig.click("start_adding"), Some(Request::Focus("new_model")));
    assert_eq!(rig.click("browse_model"), Some(Request::PickModel));
    // The bridge sends 2 for Escape and 1 for Return.
    rig.enter("new_model", "org/other");
    window::handle(&mut rig.app, "new_model", "", 2);
    assert!(!rig.app.adding());
    rig.click("start_adding");
    assert_eq!(rig.control("new_model").value, "");
    rig.enter("new_model", "org/other");
    window::handle(&mut rig.app, "new_model", "org/other", 1);
    assert!(rig.app.settings().index_of("org/other").is_some());
    assert_eq!(rig.click("choose_engine"), Some(Request::PickEngine));
}

#[test]
fn an_empty_list_leads_to_the_form() {
    let mut rig = Rig::new();
    while !rig.app.settings().models.is_empty() {
        window::handle(&mut rig.app, "remove_model", "", 0);
    }
    assert!(!rig.menu_item("ask_remove").enabled);
    assert_eq!(rig.click("add_first"), Some(Request::Focus("new_model")));
    let model = rig.dir.path("My Model").to_str().unwrap().to_owned();
    rig.add(&model);
    assert!(rig.enabled("load"));
}

#[test]
fn a_model_whose_files_are_gone_cannot_be_loaded() {
    let mut rig = Rig::on_free_port();
    rig.wait_for_disk();
    assert!(rig.enabled("load"));
    fs::remove_dir_all(rig.dir.path("My Model")).unwrap();
    wait_until("the missing folder", || !rig.enabled("load"));
    assert!(rig.control("state").value.contains("Files are missing"));
    assert_eq!(rig.control("page.title").value, "The model is not where it was");
    window::handle(&mut rig.app, "load", "", 0);
    assert_eq!(rig.engine().state, EngineState::Stopped);
    assert!(rig.menu_item("ask_remove").enabled);
}

#[test]
fn every_menu_item_does_something() {
    let mut rig = Rig::new();
    for item in window::menu(&rig.app, &rig.engine()) {
        assert!(["Model", "Edit", "View"].contains(&item.parent.as_str()), "{}", item.id);
    }
    for (i, tab) in [Tab::Activity, Tab::Settings, Tab::Log].into_iter().enumerate() {
        window::handle(&mut rig.app, &format!("tab.{i}"), "", 0);
        assert_eq!(rig.app.tab(), tab);
        let menu = window::menu(&rig.app, &rig.engine());
        let ticked: Vec<_> = menu.iter().filter(|c| c.id.starts_with("tab.") && c.selected == 1).collect();
        assert_eq!(ticked.len(), 1);
        assert_eq!(ticked[0].id, format!("tab.{i}"));
    }
    window::handle(&mut rig.app, "toggle_notch", "", 0);
    assert!(!rig.app.settings().show_notch);
}

#[test]
fn looking_around_keeps_a_notice() {
    let dir = TempDir::new();
    fs::create_dir(dir.path("settings")).unwrap();
    fs::write(dir.path("settings/settings.json"), "{ not json").unwrap();
    let app = Rig::open(&dir);
    let mut rig = Rig { app, dir };
    assert!(rig.messages().contains("damaged"));
    for tab in [Tab::Log, Tab::Settings, Tab::Activity] {
        rig.show(tab);
    }
    assert!(rig.messages().contains("damaged"));
    rig.click("dismiss");
    assert!(!rig.messages().contains("damaged"));
}

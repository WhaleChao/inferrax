mod support;

use inferrax_app::engine::EngineState;
use inferrax_app::hub::{HubConfig, download_size};
use serde_json::{Value, json};
use std::fs;
use support::*;

fn repo(files: &[(&str, u64)]) -> Value {
    let files: Vec<_> = files.iter().map(|(name, size)| json!({ "rfilename": name, "size": size })).collect();
    json!({ "sha": "0123", "siblings": files })
}

/// The same choices as `select_repo_files` in the engine.
#[test]
fn counts_the_files_the_engine_downloads() {
    let other = [("README.md", 1), ("assets/a.png", 2), ("config.json", 10), ("draft/model.safetensors", 20)];
    let with = |files: &[(&str, u64)]| repo(&[&other[..], files].concat());

    let sharded = with(&[("manifest.rax.json", 100), ("model-1.rax", 1_000), ("model-2.rax", 2_000)]);
    assert_eq!(download_size(&sharded, None), Some(3_130));
    assert_eq!(download_size(&with(&[("model.rax", 1_000)]), None), Some(1_030));
    let variants = with(&[("int4.rax", 1_000), ("int8.rax", 2_000)]);
    assert_eq!(download_size(&variants, None), None, "the engine's choice is not known");
    assert_eq!(download_size(&variants, Some("int8.rax")), Some(2_010));

    let tensors = [("model.safetensors.index.json", 100), ("a.safetensors", 1_000), ("consolidated.safetensors", 9_000)];
    assert_eq!(download_size(&with(&tensors), None), Some(1_130));
    assert_eq!(download_size(&with(&tensors[1..]), None), Some(10_030));
    assert_eq!(download_size(&with(&[("small/a.safetensors", 7), ("small/b.txt", 8)]), Some("small")), Some(15));

    let mut unknown = with(&[("model.rax", 1_000)]);
    unknown["siblings"][4]["size"] = Value::Null;
    assert_eq!(download_size(&unknown, None), None, "a sum without one part is wrong");
    assert_eq!(download_size(&json!({ "error": "not found" }), None), None);
}

#[test]
fn asks_the_hub_the_engine_uses() {
    let with = |vars: &[(&str, &str)]| {
        HubConfig::new(|name| vars.iter().find(|(n, _)| *n == name).map(|(_, v)| (*v).to_owned()))
    };
    assert_eq!(with(&[]).endpoint, "https://huggingface.co");
    assert_eq!(with(&[("HF_ENDPOINT", " https://hub.example/ ")]).endpoint, "https://hub.example");
    // Asking must not even try the network.
    let offline = with(&[("HF_HUB_OFFLINE", "1"), ("HF_ENDPOINT", "http://127.0.0.1:1")]);
    assert_eq!((offline.fetch)("http://127.0.0.1:1"), None);
}

#[test]
fn compares_a_download_with_the_free_disk_space() {
    fn hub(url: &str) -> Option<String> {
        let size = if url.contains("/org/small/") {
            12_000_000
        } else if url.contains("/org/huge/") {
            // More than any disk has.
            1_000_000_000_000_000_000
        } else {
            return None;
        };
        Some(repo(&[("model.rax", size)]).to_string())
    }
    let dir = TempDir::new();
    let app = Rig::open_with_hub(&dir, hub);
    let mut rig = Rig { app, dir };
    rig.app.perform(inferrax_app::app::Action::ChooseEngine(stub()));
    for (name, short) in [("org/small", false), ("org/huge", true)] {
        rig.add(name);
        rig.wait_for_disk();
        let source = rig.app.selected().unwrap().source.clone();
        rig.app.tick();
        wait_until("the size", || rig.app.download_size(&source).is_some());
        let room = inferrax_app::window::room(&rig.app).unwrap();
        assert_eq!((room.short, room.share > 1.0), (short, short), "{name}");
        let load = rig.control("load");
        assert_eq!((load.value.as_str(), load.enabled), ("Download and Load", true));
        assert_eq!(load.style == inferrax_app::window::Style::Primary, !short, "{name}");
        assert!(rig.control("load.note").value.ends_with(" download"));
    }
    // The size is in the list too, also for a model that is not selected.
    let list = rig.control("models").options;
    assert!(list.iter().any(|row| row.starts_with("small\u{1e}12 MB")), "{list:?}");
}

#[test]
fn suggestions_say_how_large_they_are() {
    fn hub(_: &str) -> Option<String> {
        Some(repo(&[("model.rax", 18_900_000_000)]).to_string())
    }
    let dir = TempDir::new();
    let app = Rig::open_with_hub(&dir, hub);
    let mut rig = Rig { app, dir };
    rig.select(inferrax_app::library::HUB_MODELS[1]);
    inferrax_app::window::handle(&mut rig.app, "remove_model", "", 0);
    rig.click("start_adding");
    rig.app.tick();
    wait_until("the size", || rig.controls().iter().any(|c| c.id == "suggest.1.size"));
    assert_eq!(rig.control("suggest.1.size").value, "18.9 GB");
}

#[test]
fn shows_how_much_is_left() {
    fn hub(url: &str) -> Option<String> {
        let ours = url == "https://hub.test/api/models/org/half/revision/main?blobs=true";
        ours.then(|| repo(&[("model.rax", 12_000_000), ("README.md", 5)]).to_string())
    }
    let dir = TempDir::new();
    let blob = dir.path("hub/models--org--half/blobs/a.incomplete");
    fs::create_dir_all(blob.parent().unwrap()).unwrap();
    fs::write(&blob, vec![0; 3_000_000]).unwrap();
    let app = Rig::open_with_hub(&dir, hub);
    let mut rig = Rig { app, dir };
    rig.app.perform(inferrax_app::app::Action::ChooseEngine(stub()));
    rig.add("org/half");
    rig.wait_for_disk();
    let source = rig.app.selected().unwrap().source.clone();

    rig.enter("extra", &format!("--stub-serve-when {}", quote(&rig.dir.path("never"))));
    rig.enter("port", &free_port().to_string());
    inferrax_app::window::handle(&mut rig.app, "offline", "", 1);
    rig.app.tick();
    assert_eq!(rig.app.download_size(&source), None, "offline means offline");
    inferrax_app::window::handle(&mut rig.app, "offline", "", 0);
    rig.app.tick();
    wait_until("the size", || rig.app.download_size(&source).is_some());
    assert_eq!(rig.control("info.size").value, "3 MB of 12 MB");

    rig.click("load");
    let engine = rig.wait_for(EngineState::Loading);
    let progress = rig.app.progress(&engine).unwrap();
    assert_eq!((progress.downloading, progress.share), (true, Some(0.25)));
    assert_eq!(rig.control("page.title").value, "Downloading half");
    assert_eq!(rig.control("progress.value").value, "3 MB of 12 MB");
    assert_eq!(rig.app.glance(&engine).short, "Download");
}

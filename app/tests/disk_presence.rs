mod support;

use inferrax_app::app::Action;
use inferrax_app::disk::{DiskWatch, Presence, hub_cache, presence};
use inferrax_app::library::ModelSource;
use inferrax_app::window;
use std::fs;
use std::path::{Path, PathBuf};
use support::{Rig, TempDir, stub, wait_until};

fn write(path: &Path, bytes: usize) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, vec![0; bytes]).unwrap();
}

fn hub(text: &str) -> ModelSource {
    ModelSource::HuggingFace(text.into())
}

#[test]
fn local_files_are_there_or_missing() {
    let dir = TempDir::new();
    let folder = dir.model("model");
    write(&dir.path("model/weights/a.safetensors"), 1_000);
    let source = ModelSource::Folder(folder.clone());
    assert_eq!(presence(&source, &dir.path("hub")), Presence::OnDisk(1_002));
    fs::remove_dir_all(folder).unwrap();
    assert_eq!(presence(&source, &dir.path("hub")), Presence::Missing);

    let file = dir.path("small.rax");
    write(&file, 50);
    let source = ModelSource::RaxFile(file.to_str().unwrap().into());
    assert_eq!(presence(&source, &dir.path("hub")), Presence::OnDisk(50));
}

/// The order in which the engine writes its cache.
#[test]
fn a_download_counts_as_partial_until_it_is_complete() {
    let dir = TempDir::new();
    let cache = dir.path("hub");
    let repo = cache.join("models--org--model");
    let source = hub("org/model");
    assert_eq!(presence(&source, &cache), Presence::Remote);

    write(&repo.join("blobs/abc.incomplete"), 300);
    let partial = |bytes| Presence::Partial { bytes, bytes_per_second: 0.0 };
    assert_eq!(presence(&source, &cache), partial(300));

    // One of several files is complete, but the reference is still missing.
    write(&repo.join("blobs/abc"), 400);
    fs::remove_file(repo.join("blobs/abc.incomplete")).unwrap();
    let snapshot = repo.join("snapshots/0123");
    fs::create_dir_all(&snapshot).unwrap();
    std::os::unix::fs::symlink("../../blobs/abc", snapshot.join("a.safetensors")).unwrap();
    assert_eq!(presence(&source, &cache), partial(400));

    write(&repo.join("refs/main"), 0);
    fs::write(repo.join("refs/main"), "0123\n").unwrap();
    // The link does not count twice.
    assert_eq!(presence(&source, &cache), Presence::OnDisk(405));
    assert_eq!(presence(&hub("org/model@main:sub"), &cache), Presence::OnDisk(405));
    assert_eq!(presence(&hub("org/model@0123"), &cache), Presence::OnDisk(405));
    assert_eq!(presence(&hub("org/model@other"), &cache), partial(405));

    fs::remove_file(repo.join("blobs/abc")).unwrap();
    assert!(matches!(presence(&source, &cache), Presence::Partial { .. }), "the link leads nowhere");
}

#[test]
fn finds_the_cache_the_engine_uses() {
    let with = |vars: &[(&str, &str)]| {
        hub_cache(|name| vars.iter().find(|(n, _)| *n == name).map(|(_, v)| (*v).to_owned()))
    };
    let home = ("HOME", "/Users/me");
    assert_eq!(with(&[home]), PathBuf::from("/Users/me/.cache/huggingface/hub"));
    assert_eq!(with(&[home, ("XDG_CACHE_HOME", "/x")]), PathBuf::from("/x/huggingface/hub"));
    assert_eq!(with(&[home, ("XDG_CACHE_HOME", "/x"), ("HF_HOME", "~/hf")]), PathBuf::from("/Users/me/hf/hub"));
    assert_eq!(with(&[home, ("HF_HOME", "/hf"), ("HF_HUB_CACHE", "/hub")]), PathBuf::from("/hub"));
    assert_eq!(with(&[home, ("HF_HUB_CACHE", " ")]), PathBuf::from("/Users/me/.cache/huggingface/hub"));
}

#[test]
fn follows_changes_and_measures_the_speed() {
    let dir = TempDir::new();
    let cache = dir.path("hub");
    let watch = DiskWatch::new(cache.clone());
    assert_eq!(watch.get("org/model"), None);
    watch.watch(vec![hub("org/model")]);
    wait_until("the first look", || watch.get("org/model") == Some(Presence::Remote));
    let file = cache.join("models--org--model/blobs/a.incomplete");
    write(&file, 1_000);
    wait_until("the download", || matches!(watch.get("org/model"), Some(Presence::Partial { .. })));
    write(&file, 500_000);
    wait_until("its speed", || {
        matches!(watch.get("org/model"), Some(Presence::Partial { bytes_per_second, .. }) if bytes_per_second > 0.0)
    });
    watch.watch(Vec::new());
    wait_until("the empty list", || watch.get("org/model").is_none());
}

#[test]
fn the_window_says_what_loading_will_do() {
    let dir = TempDir::new();
    let blob = dir.path("hub/models--org--half/blobs/a.incomplete");
    write(&blob, 3_000_000);
    let app = Rig::open(&dir);
    let mut rig = Rig { app, dir };
    assert_eq!(rig.control("page.title").value, "The engine is missing");
    rig.app.perform(Action::ChooseEngine(stub()));
    for (repo, title, size) in [("org/none", "Not downloaded yet", None), ("org/half", "Partly downloaded", Some("3 MB"))] {
        rig.add(repo);
        rig.wait_for_disk();
        assert_eq!(rig.control("state").value, "Not loaded");
        assert_eq!(rig.find("info.size").map(|c| c.value).as_deref(), size);
        assert_eq!(rig.control("page.title").value, title);
        assert!(rig.enabled("load"));
        window::handle(&mut rig.app, "offline", "", 1);
        assert_eq!(rig.control("page.title").value, "Not on this Mac");
    }
}

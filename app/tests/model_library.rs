mod support;

use inferrax_app::app::{Action, Request};
use inferrax_app::library::{HUB_MODELS, ModelSource, Settings, SettingsStore};
use inferrax_app::window;
use std::fs;
use support::{Rig, TempDir};

#[test]
fn starts_with_the_hub_checkpoints_from_the_readme() {
    let readme = include_str!("../../README.md");
    let mut rig = Rig::without_engine();
    let list = rig.control("models");
    let sources: Vec<_> = rig.app.settings().models.iter().map(|m| m.source.value()).collect();
    assert_eq!(sources, HUB_MODELS);
    // The first item names the group.
    for (row, repo) in list.options[1..].iter().zip(HUB_MODELS) {
        let name = ModelSource::HuggingFace(repo.into()).display_name();
        let parts: Vec<_> = row.split('\x1e').collect();
        assert_eq!((parts[0], parts[3]), (name.as_str(), repo));
        assert!(!name.contains("rax") && !name.contains('-'), "{name}");
    }
    assert_eq!(list.selected, 1);
    for repo in HUB_MODELS {
        assert!(readme.contains(&format!("[`{repo}`]")), "{repo} is not in the README");
    }
}

#[test]
fn accepts_folders_rax_files_and_repos() {
    let dir = TempDir::new();
    let folder = dir.model("My Model");
    assert_eq!(ModelSource::parse(&folder), Ok(ModelSource::Folder(folder.clone())));

    let file = dir.path("small.rax");
    fs::write(&file, "x").unwrap();
    let file = file.to_str().unwrap().to_owned();
    assert_eq!(ModelSource::parse(&format!(" {file} ")), Ok(ModelSource::RaxFile(file.clone())));

    let packed = dir.path("packed");
    fs::create_dir(&packed).unwrap();
    fs::write(packed.join("model.rax"), "x").unwrap();
    assert!(matches!(ModelSource::parse(packed.to_str().unwrap()), Ok(ModelSource::Folder(_))));

    let repo = "mlx-community/Some_Model-4.5";
    for repo in [repo, "org/model@v1.2", "org/model@main:small", "org/model:sub/folder"] {
        assert_eq!(ModelSource::parse(repo), Ok(ModelSource::HuggingFace(repo.into())));
    }
}

#[test]
fn models_are_grouped_by_whether_they_are_here() {
    let mut rig = Rig::new();
    rig.wait_for_disk();
    let list = rig.control("models");
    let names: Vec<_> = list.options.iter().map(|row| row.split('\x1e').next().unwrap()).collect();
    assert_eq!(names[..3], ["\u{1d}On this Mac", "My Model", "\u{1d}Not downloaded"]);
    assert_eq!(names.len(), 3 + HUB_MODELS.len());
    assert_eq!(list.selected, 1);
    rig.select(HUB_MODELS[0]);
    assert_eq!(rig.control("models").selected, 3);
}

#[test]
fn removed_checkpoints_are_suggested_again() {
    let mut rig = Rig::new();
    rig.click("start_adding");
    assert!(rig.find("suggest.title").is_none());
    rig.click("cancel_adding");
    rig.select(HUB_MODELS[1]);
    window::handle(&mut rig.app, "remove_model", "", 0);
    rig.click("start_adding");
    rig.click("suggest.1");
    assert!(!rig.app.adding());
    assert_eq!(rig.selected(), HUB_MODELS[1]);
}

#[test]
fn refuses_invalid_entries() {
    let dir = TempDir::new();
    fs::create_dir(dir.path("empty")).unwrap();
    fs::write(dir.path("notes.txt"), "x").unwrap();
    let mut entries: Vec<String> = [
        "", "  ", "justaname", "a/b/c", "/", "org/", "org/..", "or g/model", "org/model.rax",
        "https://huggingface.co/org/model",
    ]
    .map(str::to_owned)
    .into();
    for name in ["empty", "notes.txt", "missing", "missing.rax"] {
        entries.push(dir.path(name).to_str().unwrap().to_owned());
    }
    for entry in entries {
        let mut settings = Settings::default();
        assert!(settings.add(&entry).is_err(), "{entry:?} was accepted");
        assert_eq!(settings, Settings::default());
    }
}

#[test]
fn refuses_a_model_that_is_already_listed() {
    let mut rig = Rig::without_engine();
    rig.app.perform(Action::AddModel(HUB_MODELS[1].into()));
    assert!(rig.app.notice().unwrap().contains("already"));
    assert_eq!(rig.app.settings().models.len(), HUB_MODELS.len());
}

#[test]
fn models_and_their_settings_survive_a_relaunch() {
    let mut rig = Rig::without_engine();
    let model = rig.dir.model("My Model");
    rig.add(&model);
    rig.enter("context_length", "32k");
    rig.choose("kv_cache", "int8");
    rig.enter("extra", "--model-name \"My Model\"");
    // Another model keeps its own settings.
    rig.select(HUB_MODELS[0]);
    rig.enter("concurrency", "3");
    let asked = window::handle(&mut rig.app, "ask_remove", "", 0);
    assert_eq!(asked, Some(Request::ConfirmRemoval("Qwen4 35B A3B".into())));
    assert_eq!(rig.app.settings().models.len(), HUB_MODELS.len() + 1, "it asks first");
    window::handle(&mut rig.app, "remove_model", "", 0);
    let before = rig.app.settings().clone();

    let Rig { app, dir } = rig;
    drop(app);
    let app = Rig::open(&dir);
    assert_eq!(app.settings(), &before);
    assert!(app.settings().index_of(HUB_MODELS[0]).is_none());
    let saved = &app.settings().models[app.settings().index_of(&model).unwrap()].options;
    assert_eq!(saved.context_length, "32k");
    assert_eq!(saved.kv_cache, "int8");
    assert_eq!(saved.extra, "--model-name \"My Model\"");
    assert_eq!(saved.concurrency, "");
}

#[test]
fn a_damaged_settings_file_is_reported_and_kept() {
    let dir = TempDir::new();
    let path = dir.path("settings.json");
    fs::write(&path, "{ not json").unwrap();
    let (settings, notice) = SettingsStore::new(path).load();
    assert_eq!(settings, Settings::default());
    assert!(notice.unwrap().contains("damaged"));
    assert_eq!(fs::read_to_string(dir.path("settings.json.damaged")).unwrap(), "{ not json");
}

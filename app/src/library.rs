//! The saved model list and app settings.

use crate::args::ServeOptions;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

/// The hub checkpoints listed in the project README.
pub const HUB_MODELS: [&str; 5] = [
    "Inferrax/Qwen4-35B-A3B-rax",
    "Inferrax/Inkling-2-Mini-rax",
    "Inferrax/Muse-Glimmer-1.5-30B-rax",
    "Inferrax/Mistral-Large-5-95B-A7B-mxfp4-rax",
    "Inferrax/DeepSeek-V4.1-Flash-1.4bit-rax",
];

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum ModelSource {
    Folder(String),
    RaxFile(String),
    HuggingFace(String),
}

impl ModelSource {
    /// Check what the user typed or picked. Paths must be absolute or start with `~`, `.` or `..`.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let text = raw.trim();
        if text.is_empty() {
            return Err("Enter a model folder, a .rax file or a Hugging Face org/repo.".into());
        }
        let is_path = text.starts_with(['/', '~'])
            || matches!(text, "." | "..")
            || text.starts_with("./")
            || text.starts_with("../");
        if is_path {
            return Self::from_path(&expand_home(text)?);
        }
        // The engine also accepts `org/repo@revision:subpath`.
        let hub = HubRef::parse(text);
        let named = |part: &str| {
            !part.is_empty()
                && part != "."
                && !part.contains("..")
                && part
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        };
        let repo_ok = hub.repo.split('/').count() == 2 && hub.repo.split('/').all(named);
        let rest_ok = [hub.revision, hub.subpath]
            .into_iter()
            .flatten()
            .all(|path| path.split('/').all(named));
        if !repo_ok || !rest_ok || (hub.subpath.is_none() && has_rax_extension(Path::new(text))) {
            return Err(format!(
                "\"{text}\" is not a Hugging Face org/repo. For a local model, give its full path."
            ));
        }
        Ok(Self::HuggingFace(text.to_owned()))
    }

    fn from_path(path: &Path) -> Result<Self, String> {
        let path = std::path::absolute(path).map_err(|e| format!("Could not read the path: {e}"))?;
        let text = path
            .to_str()
            .ok_or("The path contains characters the engine cannot read.")?
            .to_owned();
        let info = fs::metadata(&path).map_err(|e| format!("Could not open {text}: {e}"))?;
        if info.is_dir() {
            let has_rax = || {
                fs::read_dir(&path)
                    .is_ok_and(|entries| entries.flatten().any(|e| has_rax_extension(&e.path())))
            };
            if path.join("config.json").is_file() || has_rax() {
                Ok(Self::Folder(text))
            } else {
                Err(format!("{text} has no config.json or .rax file, so it is not a model folder."))
            }
        } else if has_rax_extension(&path) {
            Ok(Self::RaxFile(text))
        } else {
            Err(format!("{text} is not a .rax file or a model folder."))
        }
    }

    /// The value passed to `--model`. It also identifies the entry in the list.
    pub fn value(&self) -> &str {
        match self {
            Self::Folder(v) | Self::RaxFile(v) | Self::HuggingFace(v) => v,
        }
    }

    /// The model's own name, without its owner or folder. A repository name is made readable:
    /// `Qwen4-35B-A3B-rax` becomes `Qwen4 35B A3B`. Files and folders keep the name the user sees
    /// in Finder.
    pub fn display_name(&self) -> String {
        match self {
            Self::HuggingFace(repo) => {
                let name = repo.split_once('/').map_or(repo.as_str(), |(_, name)| name);
                name.strip_suffix("-rax").unwrap_or(name).replace('-', " ")
            }
            Self::Folder(path) | Self::RaxFile(path) => Path::new(path)
                .file_name()
                .map_or_else(|| path.clone(), |name| name.to_string_lossy().into_owned()),
        }
    }

    /// Where the model comes from: the Hugging Face owner or the folder that holds it.
    pub fn origin(&self) -> String {
        match self {
            Self::HuggingFace(repo) => repo.split_once('/').map_or("", |(owner, _)| owner).to_owned(),
            Self::Folder(path) | Self::RaxFile(path) => {
                let parent = Path::new(path).parent().unwrap_or(Path::new("/"));
                let home = std::env::var_os("HOME").map(PathBuf::from).filter(|h| !h.as_os_str().is_empty());
                match home.and_then(|home| parent.strip_prefix(home).ok().map(Path::to_path_buf)) {
                    Some(rest) if rest.as_os_str().is_empty() => "~".to_owned(),
                    Some(rest) => format!("~/{}", rest.display()),
                    None => parent.display().to_string(),
                }
            }
        }
    }
}

/// `org/repo[@revision][:subpath]`, split but not checked.
pub struct HubRef<'a> {
    pub repo: &'a str,
    pub revision: Option<&'a str>,
    pub subpath: Option<&'a str>,
}

impl<'a> HubRef<'a> {
    pub fn parse(text: &'a str) -> Self {
        let (head, subpath) = match text.split_once(':') {
            Some((head, subpath)) => (head, Some(subpath)),
            None => (text, None),
        };
        let (repo, revision) = match head.split_once('@') {
            Some((repo, revision)) => (repo, Some(revision)),
            None => (head, None),
        };
        Self { repo, revision, subpath }
    }
}

pub fn has_rax_extension(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("rax"))
}

fn expand_home(text: &str) -> Result<PathBuf, String> {
    match text.strip_prefix('~') {
        None => Ok(PathBuf::from(text)),
        Some(rest) if rest.is_empty() || rest.starts_with('/') => {
            let home = std::env::var_os("HOME").ok_or("The home folder is not known.")?;
            Ok(PathBuf::from(home).join(rest.trim_start_matches('/')))
        }
        Some(_) => Err("Only ~/ is supported, not another user's home folder.".into()),
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelEntry {
    pub source: ModelSource,
    #[serde(default)]
    pub options: ServeOptions,
    /// How long the last successful load took, to say what to expect next time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_seconds: Option<u64>,
    /// The most memory it used the last time it answered requests, in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_peak: Option<u64>,
}

impl ModelEntry {
    pub fn new(source: ModelSource) -> Self {
        Self {
            source,
            options: ServeOptions::default(),
            load_seconds: None,
            memory_peak: None,
        }
    }
}

/// The kind of program to connect.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Client {
    #[default]
    ClaudeCode,
    OpenAi,
    Anthropic,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub models: Vec<ModelEntry>,
    /// Value of the selected model's source.
    pub selected: Option<String>,
    /// Engine binary the user picked.
    pub engine_path: Option<PathBuf>,
    pub show_notch: bool,
    /// What the user connected last.
    pub client: Client,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            models: HUB_MODELS
                .iter()
                .map(|repo| ModelEntry::new(ModelSource::HuggingFace((*repo).to_owned())))
                .collect(),
            selected: Some(HUB_MODELS[0].to_owned()),
            engine_path: None,
            show_notch: true,
            client: Client::default(),
        }
    }
}

impl Settings {
    pub fn index_of(&self, value: &str) -> Option<usize> {
        self.models.iter().position(|m| m.source.value() == value)
    }

    pub fn selected_index(&self) -> Option<usize> {
        self.index_of(self.selected.as_deref()?)
    }

    /// The hub checkpoints that are not in the list.
    pub fn suggestions(&self) -> impl Iterator<Item = &'static str> {
        HUB_MODELS.into_iter().filter(|repo| self.index_of(repo).is_none())
    }

    /// Add a model and select it.
    pub fn add(&mut self, raw: &str) -> Result<(), String> {
        let source = ModelSource::parse(raw)?;
        if self.index_of(source.value()).is_some() {
            return Err(format!("{} is already in the list.", source.display_name()));
        }
        self.selected = Some(source.value().to_owned());
        self.models.push(ModelEntry::new(source));
        Ok(())
    }

    /// Remove the selected model and select its neighbour.
    pub fn remove_selected(&mut self) {
        if let Some(index) = self.selected_index() {
            self.models.remove(index);
            let next = index.min(self.models.len().saturating_sub(1));
            self.selected = self.models.get(next).map(|m| m.source.value().to_owned());
        }
    }
}

/// Reads and writes the settings file.
#[derive(Clone, Debug)]
pub struct SettingsStore {
    path: PathBuf,
}

impl SettingsStore {
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }

    pub fn default_path() -> Option<PathBuf> {
        let home = PathBuf::from(std::env::var_os("HOME")?);
        Some(home.join("Library/Application Support/Inferrax/settings.json"))
    }

    /// Load the settings. An unreadable file is kept under another name and reported.
    pub fn load(&self) -> (Settings, Option<String>) {
        let text = match fs::read_to_string(&self.path) {
            Ok(text) => text,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return (Settings::default(), None),
            Err(e) => return (Settings::default(), Some(format!("Could not read settings: {e}"))),
        };
        match serde_json::from_str(&text) {
            Ok(settings) => (settings, None),
            Err(e) => {
                let backup = self.path.with_extension("json.damaged");
                let kept = match fs::rename(&self.path, &backup) {
                    Ok(()) => format!("The old file was kept as {}.", backup.display()),
                    Err(e) => format!("The old file could not be moved: {e}."),
                };
                let notice = format!("The settings file is damaged ({e}), so the app started with new settings. {kept}");
                (Settings::default(), Some(notice))
            }
        }
    }

    /// Replace the settings file in one step, so an app crash cannot leave half of it.
    pub fn save(&self, settings: &Settings) -> io::Result<()> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        let temporary = self.path.with_extension("json.new");
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&temporary)?;
        file.write_all(&serde_json::to_vec_pretty(settings)?)?;
        drop(file);
        fs::rename(&temporary, &self.path)
    }
}

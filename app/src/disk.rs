//! Finds out whether a model is on this Mac, and follows a download the engine is doing.
//!
//! The engine prints nothing while it downloads, unless it runs in a terminal. The size of the
//! files in the Hugging Face cache shows the progress instead.

use crate::library::{HubRef, ModelSource, has_rax_extension};
use crate::system::free_bytes;
use std::collections::HashMap;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// Enough for a sharded model with subfolders, without walking a whole disk.
const MAX_DEPTH: usize = 4;
/// How often to look while something downloads, and otherwise.
const BUSY: Duration = Duration::from_secs(1);
const QUIET: Duration = Duration::from_secs(4);

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Presence {
    /// Complete, with its size in bytes.
    OnDisk(u64),
    /// A download that has not finished.
    Partial { bytes: u64, bytes_per_second: f64 },
    /// On Hugging Face only.
    Remote,
    /// The local folder or file is gone.
    Missing,
}

/// The cache folder the engine uses, by the same rules.
pub fn hub_cache(var: impl Fn(&str) -> Option<String>) -> PathBuf {
    let home = PathBuf::from(var("HOME").unwrap_or_else(|| ".".into()));
    let set = |name: &str| {
        let value = var(name)?;
        let value = value.trim();
        let path = match value.strip_prefix("~/") {
            Some(rest) => home.join(rest),
            None => PathBuf::from(value),
        };
        (!value.is_empty()).then_some(path)
    };
    set("HF_HUB_CACHE")
        .or_else(|| Some(set("HF_HOME")?.join("hub")))
        .or_else(|| Some(set("XDG_CACHE_HOME")?.join("huggingface/hub")))
        .unwrap_or_else(|| home.join(".cache/huggingface/hub"))
}

/// Where the files of a model are, or would be after a download.
pub fn location(source: &ModelSource, cache: &Path) -> PathBuf {
    match source {
        ModelSource::RaxFile(path) | ModelSource::Folder(path) => PathBuf::from(path),
        ModelSource::HuggingFace(text) => cache.join(format!("models--{}", HubRef::parse(text).repo.replace('/', "--"))),
    }
}

pub fn presence(source: &ModelSource, cache: &Path) -> Presence {
    match source {
        ModelSource::RaxFile(path) | ModelSource::Folder(path) => match fs::metadata(path) {
            Ok(info) if info.is_file() => Presence::OnDisk(info.len()),
            Ok(_) => Presence::OnDisk(size(Path::new(path), MAX_DEPTH)),
            Err(_) => Presence::Missing,
        },
        ModelSource::HuggingFace(text) => {
            let hub = HubRef::parse(text);
            let folder = location(source, cache);
            let revision = hub.revision.unwrap_or("main");
            // The engine writes the reference last, so it marks a finished download.
            let commit = fs::read_to_string(folder.join("refs").join(revision))
                .map_or_else(|_| revision.to_owned(), |text| text.trim().to_owned());
            if has_weights(&folder.join("snapshots").join(commit), MAX_DEPTH) {
                return Presence::OnDisk(size(&folder, MAX_DEPTH));
            }
            match size(&folder, MAX_DEPTH) {
                0 => Presence::Remote,
                bytes => Presence::Partial { bytes, bytes_per_second: 0.0 },
            }
        }
    }
}

fn has_weights(folder: &Path, depth: usize) -> bool {
    let is_weights = |path: &Path| {
        has_rax_extension(path) || path.extension().is_some_and(|e| e == OsStr::new("safetensors"))
    };
    fs::read_dir(folder).is_ok_and(|entries| {
        entries.flatten().any(|entry| {
            let path = entry.path();
            // Links lead to the downloaded file, which has to exist.
            if path.is_dir() { depth > 0 && has_weights(&path, depth - 1) } else { is_weights(&path) && path.exists() }
        })
    })
}

/// Bytes of the files in a folder. Links are not followed, so nothing counts twice.
fn size(folder: &Path, depth: usize) -> u64 {
    let Ok(entries) = fs::read_dir(folder) else {
        return 0;
    };
    entries
        .flatten()
        .map(|entry| match entry.metadata() {
            Ok(info) if info.is_dir() && depth > 0 => size(&entry.path(), depth - 1),
            Ok(info) if info.is_file() => info.len(),
            _ => 0,
        })
        .sum()
}

type Found = HashMap<String, Presence>;

/// Stands for free space that is not known.
const UNKNOWN: u64 = u64::MAX;

/// Looks at the disk on its own thread, because an external drive can take seconds to answer.
pub struct DiskWatch {
    found: Arc<Mutex<Found>>,
    /// Free bytes where downloads go.
    free: Arc<AtomicU64>,
    cache: PathBuf,
    models: Sender<Vec<ModelSource>>,
}

impl DiskWatch {
    pub fn new(cache: PathBuf) -> Self {
        let found = Arc::new(Mutex::new(Found::new()));
        let kept = cache.clone();
        let (models, inbox) = mpsc::channel::<Vec<ModelSource>>();
        let shared = Arc::clone(&found);
        let free = Arc::new(AtomicU64::new(UNKNOWN));
        let shared_free = Arc::clone(&free);
        // Without this thread the app still works. It then shows no sizes.
        let _ = thread::Builder::new().name("disk-watch".into()).spawn(move || {
            let mut sources = Vec::new();
            let mut last: HashMap<String, (Instant, u64)> = HashMap::new();
            let mut wait = QUIET;
            loop {
                match inbox.recv_timeout(wait) {
                    Ok(new) => sources = new,
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => return,
                }
                let mut next = Found::new();
                for source in &sources {
                    let mut state = presence(source, &cache);
                    let now = Instant::now();
                    if let Presence::Partial { bytes, bytes_per_second } = &mut state {
                        if let Some((then, before)) = last.insert(source.value().to_owned(), (now, *bytes)) {
                            let seconds = now.duration_since(then).as_secs_f64().max(0.001);
                            *bytes_per_second = bytes.saturating_sub(before) as f64 / seconds;
                        }
                    }
                    next.insert(source.value().to_owned(), state);
                }
                let downloading = next.values().any(|p| matches!(p, Presence::Partial { bytes_per_second, .. } if *bytes_per_second > 0.0));
                wait = if downloading { BUSY } else { QUIET };
                shared_free.store(free_bytes(&cache).unwrap_or(UNKNOWN), Ordering::Relaxed);
                *shared.lock().unwrap_or_else(|e| e.into_inner()) = next;
            }
        });
        Self { found, free, cache: kept, models }
    }

    pub fn watch(&self, models: Vec<ModelSource>) {
        let _ = self.models.send(models);
    }

    pub fn location(&self, source: &ModelSource) -> PathBuf {
        location(source, &self.cache)
    }

    /// Free bytes on the volume that holds the downloads, once they are known.
    pub fn free(&self) -> Option<u64> {
        Some(self.free.load(Ordering::Relaxed)).filter(|&bytes| bytes != UNKNOWN)
    }

    /// `None` until the first look has finished.
    pub fn get(&self, model: &str) -> Option<Presence> {
        self.found.lock().unwrap_or_else(|e| e.into_inner()).get(model).copied()
    }
}

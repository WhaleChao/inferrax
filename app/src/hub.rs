//! Asks Hugging Face how large a model's download is.
//!
//! The engine downloads the files but says nothing about their size. This module picks the same
//! files as `select_repo_files` in the engine's `src/hf.rs`. If it cannot be sure, the size stays
//! unknown.

use crate::disk::hub_cache;
use crate::library::HubRef;
use serde_json::Value;
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

const RETRY: Duration = Duration::from_secs(60);

#[derive(Clone, Debug)]
pub struct HubConfig {
    /// Where the engine keeps its downloads.
    pub cache: PathBuf,
    pub endpoint: String,
    /// Fetches a URL and returns the body of a successful reply.
    pub fetch: fn(&str) -> Option<String>,
}

impl HubConfig {
    /// The same places as the engine, from the variables it reads.
    pub fn new(var: impl Fn(&str) -> Option<String>) -> Self {
        let endpoint = var("HF_ENDPOINT").map(|e| e.trim().trim_end_matches('/').to_owned());
        let offline = var("HF_HUB_OFFLINE").is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"));
        Self {
            endpoint: endpoint.filter(|e| !e.is_empty()).unwrap_or_else(|| "https://huggingface.co".to_owned()),
            cache: hub_cache(var),
            fetch: if offline { |_| None } else { curl },
        }
    }
}

/// curl is part of macOS and brings its own TLS. No token is sent, so the size of a private model
/// stays unknown.
fn curl(url: &str) -> Option<String> {
    let output = Command::new("/usr/bin/curl")
        .args(["-q", "--silent", "--fail", "--location", "--proto", "=http,https", "--max-time", "20"])
        .args(["--max-filesize", "16000000", "--", url])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    output.status.success().then(|| String::from_utf8(output.stdout).ok())?
}

#[derive(Clone, Copy)]
enum Lookup {
    Asked,
    Known(u64),
    Failed(Instant),
}

type Found = HashMap<String, Lookup>;

pub struct HubSizes {
    config: HubConfig,
    found: Arc<Mutex<Found>>,
}

fn lock(found: &Mutex<Found>) -> MutexGuard<'_, Found> {
    found.lock().unwrap_or_else(|e| e.into_inner())
}

impl HubSizes {
    pub fn new(config: HubConfig) -> Self {
        Self { config, found: Arc::default() }
    }

    /// Look up `org/repo[@revision][:subpath]` in the background, unless that was done already.
    pub fn ask(&self, model: &str) {
        {
            let mut found = lock(&self.found);
            match found.get(model) {
                Some(Lookup::Failed(at)) if at.elapsed() >= RETRY => {}
                Some(_) => return,
                None => {}
            }
            found.insert(model.to_owned(), Lookup::Asked);
        }
        let (config, shared, name) = (self.config.clone(), Arc::clone(&self.found), model.to_owned());
        let started = thread::Builder::new().name("hub-size".into()).spawn(move || {
            let hub = HubRef::parse(&name);
            let size = (config.fetch)(&info_url(&config.endpoint, &hub))
                .and_then(|body| serde_json::from_str(&body).ok())
                .and_then(|info| download_size(&info, hub.subpath));
            let result = size.map_or_else(|| Lookup::Failed(Instant::now()), Lookup::Known);
            lock(&shared).insert(name, result);
        });
        if started.is_err() {
            lock(&self.found).insert(model.to_owned(), Lookup::Failed(Instant::now()));
        }
    }

    pub fn get(&self, model: &str) -> Option<u64> {
        match lock(&self.found).get(model) {
            Some(Lookup::Known(bytes)) => Some(*bytes),
            _ => None,
        }
    }
}

fn info_url(endpoint: &str, hub: &HubRef) -> String {
    // The model list only accepts letters, digits and `-_./` here.
    let revision = hub.revision.unwrap_or("main").replace('/', "%2F");
    format!("{endpoint}/api/models/{}/revision/{revision}?blobs=true", hub.repo)
}

/// Bytes the engine will download, from the hub's description of a repository.
pub fn download_size(info: &Value, subpath: Option<&str>) -> Option<u64> {
    let files: Vec<(&str, Option<u64>)> = info["siblings"]
        .as_array()?
        .iter()
        .filter_map(|file| Some((file["rfilename"].as_str()?, file["size"].as_u64())))
        .collect();
    let has = |name: &str| files.iter().any(|(file, _)| *file == name);
    let wanted: Box<dyn Fn(&str) -> bool> = match subpath {
        Some(sub) if has(sub) => Box::new(move |file| {
            file == sub
                || matches!(
                    file,
                    "config.json" | "tokenizer.json" | "tokenizer_config.json" | "generation_config.json" | "chat_template.jinja"
                )
        }),
        Some(sub) => {
            let folder = format!("{}/", sub.trim_end_matches('/'));
            Box::new(move |file| file.starts_with(&folder))
        }
        None => {
            let rax = |file: &str| !file.contains('/') && file.ends_with(".rax");
            let variants = files.iter().filter(|(file, _)| rax(file)).count();
            let manifest = has("manifest.rax.json");
            if variants > 1 && !manifest {
                // The engine picks one of them by its settings.
                return None;
            }
            let index = has("model.safetensors.index.json");
            Box::new(move |file| {
                let weights = if manifest || variants > 0 {
                    rax(file) || file == "manifest.rax.json"
                } else {
                    !file.contains('/')
                        && (file.ends_with(".safetensors") || file == "model.safetensors.index.json")
                        && !(index && file == "consolidated.safetensors")
                };
                weights || is_companion(file)
            })
        }
    };
    let sizes: Vec<_> = files.iter().filter(|(file, _)| wanted(file)).map(|(_, size)| *size).collect();
    // One unknown size makes the sum wrong.
    sizes.into_iter().sum::<Option<u64>>().filter(|&bytes| bytes > 0)
}

fn is_companion(file: &str) -> bool {
    let known = matches!(
        file,
        "config.json"
            | "generation_config.json"
            | "preprocessor_config.json"
            | "tokenizer.json"
            | "tokenizer_config.json"
            | "chat_template.jinja"
            | "tokenizer-compat/tokenizer.json"
            | "hadamard.json"
            | "jang_config.json"
            | "mtp.safetensors"
    );
    let sidecar = ["draft/", "engram/", "dspark/"].iter().any(|folder| file.starts_with(folder))
        && [".json", ".safetensors", ".rax"].iter().any(|end| file.ends_with(end));
    known || sidecar
}

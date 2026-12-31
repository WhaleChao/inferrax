//! Per-model serve options and the exact argument list they produce.

use serde::{Deserialize, Serialize};
use std::net::{IpAddr, Ipv6Addr, SocketAddr, ToSocketAddrs};
use std::path::Path;

pub const DEFAULT_HOST: &str = "127.0.0.1";
pub const DEFAULT_PORT: u16 = 11559;

pub const KV_CACHE_CHOICES: &[&str] = &["fp16", "fp32", "int8"];
pub const QUANTIZATION_CHOICES: &[&str] = &[
    "fp16", "bf16", "int8", "int8-row", "mxint8", "int4", "int4-row", "mxint4", "mxfp8", "mxfp4",
    "nvfp8", "nvfp4",
];
pub const THINKING_CHOICES: &[&str] = &["off", "low", "medium", "high", "xhigh"];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftMode {
    /// Leave the choice to the engine, which attaches a bundled draft if there is one.
    #[default]
    EngineDefault,
    Off,
    Custom,
}

/// What the user entered for one model. Text is kept as typed; an empty value means unset.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ServeOptions {
    pub host: String,
    pub port: String,
    pub context_length: String,
    pub concurrency: String,
    pub expert_cap: String,
    pub kv_cache: String,
    pub quantization: String,
    pub draft: DraftMode,
    pub draft_model: String,
    pub thinking: String,
    pub prefix_cache_entries: String,
    pub prefix_cache_disk: String,
    pub offline: bool,
    pub extra: String,
}

impl Default for ServeOptions {
    fn default() -> Self {
        Self {
            host: DEFAULT_HOST.to_owned(),
            port: DEFAULT_PORT.to_string(),
            context_length: String::new(),
            concurrency: String::new(),
            expert_cap: String::new(),
            kv_cache: String::new(),
            quantization: String::new(),
            draft: DraftMode::EngineDefault,
            draft_model: String::new(),
            thinking: String::new(),
            prefix_cache_entries: String::new(),
            prefix_cache_disk: String::new(),
            offline: false,
            extra: String::new(),
        }
    }
}

/// A validated command, ready to hand to the process as an array.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServeCommand {
    pub args: Vec<String>,
    pub host: String,
    pub port: u16,
}

impl ServeOptions {
    /// Build `serve`, model, host and port, typed flags, free-form flags, then `--plain`.
    pub fn command(&self, model: &str) -> Result<ServeCommand, String> {
        let host = parse_host(&self.host)?;
        let port = parse_port(&self.port)?;
        let mut args: Vec<String> = vec![
            "serve".into(),
            "--model".into(),
            model.into(),
            "--host".into(),
            host.clone(),
            "--port".into(),
            port.to_string(),
        ];
        let mut push = |flag: &str, value: &str| {
            args.push(flag.to_owned());
            args.push(value.to_owned());
        };

        let context = self.context_length.trim();
        if !context.is_empty() {
            if !is_token_count(context) {
                return Err("Context length must be a token count such as 32768, 32k or 1m.".into());
            }
            push("--max-model-len", context);
        }
        let concurrency = self.concurrency.trim();
        if !concurrency.is_empty() {
            if !digits(concurrency).is_some_and(|n| (1..=4096).contains(&n)) {
                return Err("Concurrency must be a whole number from 1 to 4096.".into());
            }
            push("--cc", concurrency);
        }
        let expert_cap = self.expert_cap.trim();
        if !expert_cap.is_empty() {
            if !is_byte_size(expert_cap, 1 << 20) {
                return Err("Expert cap must be a size such as 16g or 8192 (MiB).".into());
            }
            push("--expert-cap", expert_cap);
        }
        for (flag, name, value, choices) in [
            ("--kv-cache", "KV cache", &self.kv_cache, KV_CACHE_CHOICES),
            ("--quant", "Quantization", &self.quantization, QUANTIZATION_CHOICES),
        ] {
            push_choice(&mut push, flag, name, value, choices)?;
        }
        match self.draft {
            DraftMode::EngineDefault => {}
            DraftMode::Off => args.push("--no-draft".into()),
            DraftMode::Custom => {
                let draft = self.draft_model.trim();
                if draft.is_empty() {
                    return Err("Enter a draft model folder, .rax file or org/repo.".into());
                }
                args.push("--draft".into());
                args.push(draft.to_owned());
            }
        }
        let mut push = |flag: &str, value: &str| {
            args.push(flag.to_owned());
            args.push(value.to_owned());
        };
        push_choice(&mut push, "--thinking", "Thinking", &self.thinking, THINKING_CHOICES)?;
        let entries = self.prefix_cache_entries.trim();
        if !entries.is_empty() {
            if digits(entries).is_none() {
                return Err("Prefix cache entries must be a whole number, 0 or more.".into());
            }
            push("--prefix-cache-entries", entries);
        }
        let disk = self.prefix_cache_disk.trim();
        if !disk.is_empty() {
            if !is_byte_size(disk, 1) {
                return Err("Prefix cache disk size must be a size such as 32g, or 0 to turn it off.".into());
            }
            push("--prefix-cache-disk-size", disk);
        }
        if self.offline {
            args.push("--offline".into());
        }
        args.extend(parse_extra(&self.extra)?);
        args.push("--plain".into());
        Ok(ServeCommand { args, host, port })
    }
}

fn push_choice(
    push: &mut impl FnMut(&str, &str),
    flag: &str,
    name: &str,
    value: &str,
    choices: &[&str],
) -> Result<(), String> {
    if value.is_empty() {
        return Ok(());
    }
    if !choices.contains(&value) {
        return Err(format!("{name} must be one of: {}.", choices.join(", ")));
    }
    push(flag, value);
    Ok(())
}

/// Split the free-form field like a shell would, without running one.
pub fn parse_extra(raw: &str) -> Result<Vec<String>, String> {
    let words = shlex::split(raw)
        .ok_or_else(|| "Extra arguments contain an unfinished quote or escape.".to_owned())?;
    for word in &words {
        let name = word.split_once('=').map_or(word.as_str(), |(name, _)| name);
        match name {
            "--model" | "-m" => {
                return Err(format!("{name} is not allowed here. Pick the model in the model list."));
            }
            "--host" => return Err("--host is not allowed here. Use the Host field.".into()),
            "--port" => return Err("--port is not allowed here. Use the Port field.".into()),
            "--harness" | "--config-only" | "--no-launch" => {
                return Err(format!("{name} is not supported: the app only runs the server."));
            }
            "--" => return Err("A bare -- is not supported in extra arguments.".into()),
            _ => {}
        }
    }
    Ok(words)
}

pub fn parse_port(raw: &str) -> Result<u16, String> {
    digits(raw.trim())
        .and_then(|n| u16::try_from(n).ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| "Port must be a number from 1 to 65535.".to_owned())
}

fn parse_host(raw: &str) -> Result<String, String> {
    let host = raw.trim();
    let bare = bare_host(host);
    let valid = if host.contains([':', '[', ']']) {
        let address = bare.split_once('%').map_or(bare, |(address, _)| address);
        address.parse::<Ipv6Addr>().is_ok()
    } else {
        !host.is_empty()
            && host
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
    };
    if valid {
        Ok(host.to_owned())
    } else {
        Err("Host must be a name or an IP address, without a port.".into())
    }
}

/// The host without IPv6 brackets.
pub fn bare_host(host: &str) -> &str {
    host.strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(host)
}

/// The host to use for health requests. A wildcard bind is reached over loopback.
pub fn health_host(host: &str) -> String {
    let bare = bare_host(host);
    match bare.parse::<IpAddr>() {
        Ok(IpAddr::V4(ip)) if ip.is_unspecified() => "127.0.0.1".into(),
        Ok(IpAddr::V6(ip)) if ip.is_unspecified() => "::1".into(),
        _ => bare.to_owned(),
    }
}

/// `host:port` for URLs, with IPv6 hosts in brackets.
pub fn health_authority(host: &str, port: u16) -> String {
    let host = health_host(host);
    if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

pub fn health_addrs(host: &str, port: u16) -> Vec<SocketAddr> {
    (health_host(host).as_str(), port)
        .to_socket_addrs()
        .map(Iterator::collect)
        .unwrap_or_default()
}

/// The command as text for the preview. The process itself gets the array, not this text.
pub fn preview(program: &Path, args: &[String]) -> String {
    let program = program.display().to_string();
    std::iter::once(&program)
        .chain(args)
        .map(|word| shlex::try_quote(word).map_or_else(|_| format!("{word:?}"), |q| q.into_owned()))
        .collect::<Vec<_>>()
        .join(" ")
}

fn digits(raw: &str) -> Option<u64> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    raw.parse().ok()
}

fn split_unit<'a>(text: &'a str, units: &[(&str, u64)]) -> (&'a str, Option<u64>) {
    for (unit, scale) in units {
        if let Some(number) = text.strip_suffix(unit) {
            return (number, Some(*scale));
        }
    }
    (text, None)
}

fn is_token_count(raw: &str) -> bool {
    let text = raw.replace(['_', ','], "").to_ascii_lowercase();
    let (number, scale) = split_unit(
        &text,
        &[
            ("kib", 1 << 10),
            ("ki", 1 << 10),
            ("k", 1 << 10),
            ("mib", 1 << 20),
            ("mi", 1 << 20),
            ("m", 1 << 20),
        ],
    );
    digits(number)
        .and_then(|n| n.checked_mul(scale.unwrap_or(1)))
        .is_some_and(|n| n > 0 && n < i32::MAX as u64)
}

fn is_byte_size(raw: &str, bare_scale: u64) -> bool {
    let text = raw.replace(['_', ','], "").to_ascii_lowercase();
    let (number, scale) = split_unit(
        &text,
        &[
            ("tib", 1 << 40),
            ("tb", 1 << 40),
            ("t", 1 << 40),
            ("gib", 1 << 30),
            ("gb", 1 << 30),
            ("g", 1 << 30),
            ("mib", 1 << 20),
            ("mb", 1 << 20),
            ("m", 1 << 20),
            ("kib", 1 << 10),
            ("kb", 1 << 10),
            ("k", 1 << 10),
            ("b", 1),
        ],
    );
    if let Some((whole, fraction)) = number.split_once('.') {
        let scale = scale.unwrap_or(1);
        return scale > 1
            && digits(whole).is_some()
            && digits(fraction).is_some()
            && number
                .parse::<f64>()
                .is_ok_and(|n| n * (scale as f64) < u64::MAX as f64);
    }
    digits(number)
        .and_then(|n| n.checked_mul(scale.unwrap_or(bare_scale)))
        .is_some()
}

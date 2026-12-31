//! Sends one short message to the running model, to show that it answers.

use crate::net::post_json;
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

pub const MESSAGE: &str = "Say hello in one short sentence.";
/// Other requests may be ahead of this one.
const TIMEOUT: Duration = Duration::from_secs(180);

#[derive(Clone, Debug, PartialEq)]
pub enum Trial {
    Waiting,
    Answered { text: String, seconds: f64 },
    Failed(String),
}

#[derive(Default)]
struct Shared {
    /// Number of the newest message. Answers to earlier ones are dropped.
    number: u64,
    trial: Option<Trial>,
}

#[derive(Default)]
pub struct Trials {
    shared: Arc<Mutex<Shared>>,
}

fn lock(shared: &Mutex<Shared>) -> MutexGuard<'_, Shared> {
    shared.lock().unwrap_or_else(|e| e.into_inner())
}

impl Trials {
    pub fn state(&self) -> Option<Trial> {
        lock(&self.shared).trial.clone()
    }

    pub fn clear(&self) {
        let mut shared = lock(&self.shared);
        shared.number += 1;
        shared.trial = None;
    }

    pub fn send(&self, addresses: Vec<SocketAddr>, model: &str) {
        let number = {
            let mut shared = lock(&self.shared);
            shared.number += 1;
            shared.trial = Some(Trial::Waiting);
            shared.number
        };
        let body = json!({
            "model": model,
            "messages": [{"role": "user", "content": MESSAGE}],
            "reasoning_effort": "none",
            "max_tokens": 512,
            "stream": false,
        })
        .to_string();
        let shared = Arc::clone(&self.shared);
        let started = thread::Builder::new().name("test-message".into()).spawn(move || {
            let start = Instant::now();
            let reply = ask(&addresses, &body);
            let trial = match reply {
                Ok(text) => Trial::Answered { text, seconds: start.elapsed().as_secs_f64() },
                Err(reason) => Trial::Failed(reason),
            };
            let mut shared = lock(&shared);
            if shared.number == number {
                shared.trial = Some(trial);
            }
        });
        if let Err(e) = started {
            lock(&self.shared).trial = Some(Trial::Failed(format!("The message could not be sent: {e}.")));
        }
    }
}

fn ask(addresses: &[SocketAddr], body: &str) -> Result<String, String> {
    let mut problem = "The address of the model is not known.".to_owned();
    for &addr in addresses {
        match post_json(addr, "/v1/chat/completions", body, TIMEOUT) {
            Ok(reply) => return decode(&reply),
            Err(e) => problem = format!("No answer from {addr}: {e}."),
        }
    }
    Err(problem)
}

/// The answer in a chat completion.
pub fn decode(reply: &str) -> Result<String, String> {
    let unreadable = || "The model sent a reply that Inferrax cannot read.".to_owned();
    let reply: Value = serde_json::from_str(reply).map_err(|_| unreadable())?;
    let message = reply.pointer("/choices/0/message").ok_or_else(unreadable)?;
    let text = |name: &str| message[name].as_str().unwrap_or_default().trim().to_owned();
    match (text("content"), text("reasoning_content")) {
        (answer, _) if !answer.is_empty() => Ok(answer),
        (_, thoughts) if !thoughts.is_empty() => {
            Ok("The model works. It spent the whole test thinking, so there is no answer to show.".to_owned())
        }
        _ => Err("The model sent an empty answer.".to_owned()),
    }
}

//! What the top of the screen says about the engine. The Dynamic Island and the panel at a classic
//! notch both show this, so they use the same words.

use crate::engine::{EngineSnapshot, EngineState};
use crate::format;

/// The first four are known to `EngineActivity.Phase` in Swift, in this order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    Busy,
    Running,
    NotResponding,
    Failed,
    #[default]
    Idle,
}

/// How far a load has come.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Progress {
    pub downloading: bool,
    /// From 0 to 1. `None` if the end is not known.
    pub share: Option<f64>,
    /// "9 s" and "so far", or "21.6 GB" and "of 54.0 GB".
    pub value: String,
    pub unit: String,
    /// What to expect, or empty.
    pub note: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Glance {
    pub phase: Phase,
    pub model: String,
    /// The state in one short word or two.
    pub label: String,
    /// The most useful few characters: the speed while answering, or else the state.
    pub short: String,
    /// The speed as a bare number, or empty.
    pub badge: String,
    /// Open requests, or else the state.
    pub status: String,
    /// The main figure or sentence and the words after it.
    pub value: String,
    pub unit: String,
    /// How much of the meter is lit.
    pub fill: Option<f64>,
    /// What the meter means.
    pub note: String,
}

/// macOS accepts 4 KB in total for a live activity.
const LONGEST_REASON: usize = 160;

impl Glance {
    pub fn new(engine: &EngineSnapshot, progress: Option<&Progress>, mac_memory: u64) -> Self {
        let mut glance = Self {
            model: match &engine.launch {
                Some(launch) if engine.state != EngineState::Stopped => launch.model_name.clone(),
                _ => "No model is running".to_owned(),
            },
            ..Self::default()
        };
        let mut say = |phase, label: &str, value: &str| {
            glance.phase = phase;
            glance.label = label.to_owned();
            glance.value = value.to_owned();
        };
        match engine.state {
            EngineState::Stopped => say(Phase::Idle, "Stopped", "Ready to load"),
            EngineState::Stopping => say(Phase::Busy, "Stopping", "Stopping"),
            EngineState::Loading => {
                let downloading = progress.is_some_and(|p| p.downloading);
                say(Phase::Busy, if downloading { "Download" } else { "Loading" }, "Loading");
                if let Some(progress) = progress {
                    glance.value = progress.value.clone();
                    glance.unit = progress.unit.clone();
                    glance.fill = progress.share;
                    glance.note = progress.note.clone();
                }
            }
            EngineState::Failed => {
                let reason = engine.failure.as_ref().map_or("The engine stopped.", |f| f.reason.as_str());
                say(Phase::Failed, "Problem", &reason.chars().take(LONGEST_REASON).collect::<String>());
                glance.note = "Click to fix it in Inferrax".to_owned();
            }
            EngineState::Running if engine.telemetry.stale() => {
                say(Phase::NotResponding, "No reply", "Not responding");
                glance.note = "It may recover by itself".to_owned();
            }
            EngineState::Running => glance.running(engine, mac_memory),
        }
        if glance.short.is_empty() {
            glance.short = glance.label.clone();
        }
        if glance.status.is_empty() {
            glance.status = glance.label.clone();
        }
        glance
    }

    fn running(&mut self, engine: &EngineSnapshot, mac_memory: u64) {
        let telemetry = &engine.telemetry;
        let rate = telemetry.tokens_per_second();
        let requests = telemetry.latest(|h| h.active_requests).unwrap_or(0);
        self.phase = Phase::Running;
        if requests > 0 || rate.is_some_and(|r| r > 0.0) {
            self.label = "Answering".to_owned();
            self.value = format::speed(rate);
            self.unit = "tokens per second".to_owned();
            if let Some(rate) = rate {
                self.badge = format!("{rate:.0}");
                self.short = format!("{rate:.0} tok/s");
            }
        } else {
            self.label = "Ready".to_owned();
            self.value = "Ready".to_owned();
            if let Some(last) = telemetry.last_speed() {
                self.unit = format!("last {} tokens per second", format::speed(Some(last)));
            }
        }
        match requests {
            0 => {}
            1 => self.status = "1 request".to_owned(),
            n => self.status = format!("{n} requests"),
        }
        if let Some(used) = telemetry.latest(|h| h.memory_bytes) {
            self.note = format::memory_of(used, mac_memory);
            self.fill = (mac_memory > 0).then(|| used as f64 / mac_memory as f64);
        }
    }

    /// `EngineActivity.ContentState` in Swift, as JSON.
    pub fn activity_state(&self) -> String {
        serde_json::json!({
            "phase": self.phase as i32,
            "model": self.model,
            "label": self.label,
            "short": self.short,
            "badge": self.badge,
            "status": self.status,
            "value": self.value,
            "unit": self.unit,
            "fill": self.fill,
            "note": self.note,
        })
        .to_string()
    }

    /// Next to a closed classic notch, opposite the state.
    pub fn beside(&self) -> String {
        match self.phase {
            Phase::Running if !self.badge.is_empty() => format!("{} tok/s", self.value),
            Phase::Busy if !self.unit.is_empty() => self.value.clone(),
            _ => String::new(),
        }
    }

    /// Everything the panel shows, for VoiceOver.
    pub fn spoken(&self) -> String {
        let figure = format!("{} {}", self.value, self.unit);
        [self.label.as_str(), &self.model, figure.trim(), &self.note]
            .into_iter()
            .filter(|part| !part.is_empty())
            .collect::<Vec<_>>()
            .join(", ")
    }
}

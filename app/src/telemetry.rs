//! Bounded history of health samples.

use crate::health::Health;
use std::collections::VecDeque;
use std::time::Instant;

/// Five minutes at one sample a second.
pub const HISTORY_LIMIT: usize = 300;
/// Missed polls in a row before the current values stop being shown.
const STALE_AFTER: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    TokensPerSecond,
    TimeToFirstToken,
    Memory,
    ActiveRequests,
    TokenUsage,
}

impl Metric {
    pub const ALL: [Self; 5] = [
        Self::TokensPerSecond,
        Self::TimeToFirstToken,
        Self::Memory,
        Self::ActiveRequests,
        Self::TokenUsage,
    ];
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sample {
    /// Seconds since the first sample of this load.
    pub at: f64,
    pub tokens_per_second: Option<f64>,
    pub health: Health,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Telemetry {
    started: Option<Instant>,
    samples: VecDeque<Sample>,
    current: Option<Sample>,
    last_output: Option<(Instant, u64)>,
    missed: u32,
}

impl Telemetry {
    pub fn record(&mut self, health: Health, at: Instant) {
        let tokens_per_second = match (self.last_output, health.output_tokens_total) {
            // A smaller total means the engine restarted. Start again from the new total.
            (Some((then, before)), Some(total)) if total >= before => {
                let elapsed = at.saturating_duration_since(then).as_secs_f64();
                (elapsed > 0.0).then(|| (total - before) as f64 / elapsed)
            }
            _ => None,
        };
        if let Some(total) = health.output_tokens_total {
            self.last_output = Some((at, total));
        }
        self.missed = 0;
        let sample = Sample {
            at: self.seconds(at),
            tokens_per_second,
            health,
        };
        self.current = Some(sample.clone());
        self.push(sample);
    }

    /// Note a poll without an accepted reply. After a few, the values count as unavailable.
    pub fn miss(&mut self, at: Instant) {
        self.missed = self.missed.saturating_add(1);
        if self.missed == STALE_AFTER && self.current.take().is_some() {
            let at = self.seconds(at);
            self.push(Sample { at, ..Sample::default() });
        }
    }

    /// Whether the engine answered before but has stopped answering.
    pub fn stale(&self) -> bool {
        self.missed >= STALE_AFTER && !self.samples.is_empty()
    }

    /// The highest speed in the history.
    pub fn peak_tokens_per_second(&self) -> Option<f64> {
        self.samples.iter().filter_map(|s| s.tokens_per_second).reduce(f64::max)
    }

    /// The speed at the end of the newest answer in the history. Its very last sample only counts
    /// if there is no other, because the answer ended somewhere within it.
    pub fn last_speed(&self) -> Option<f64> {
        let speeds = self.samples.iter().rev().filter_map(|s| s.tokens_per_second);
        let mut answer = speeds.skip_while(|&speed| speed <= 0.0).take_while(|&speed| speed > 0.0);
        let partial = answer.next();
        answer.next().or(partial)
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn samples(&self) -> &VecDeque<Sample> {
        &self.samples
    }

    pub fn current(&self) -> Option<&Sample> {
        self.current.as_ref()
    }

    /// The newest value from a health field, or `None` if it is unavailable.
    pub fn latest<T>(&self, field: impl FnOnce(&Health) -> Option<T>) -> Option<T> {
        self.current.as_ref().and_then(|s| field(&s.health))
    }

    pub fn tokens_per_second(&self) -> Option<f64> {
        self.current.as_ref().and_then(|s| s.tokens_per_second)
    }

    pub fn points(&self, field: impl Fn(&Sample) -> Option<f64>) -> Vec<(f64, Option<f64>)> {
        self.samples.iter().map(|s| (s.at, field(s))).collect()
    }

    fn seconds(&mut self, at: Instant) -> f64 {
        let started = *self.started.get_or_insert(at);
        at.saturating_duration_since(started).as_secs_f64()
    }

    fn push(&mut self, sample: Sample) {
        if self.samples.len() == HISTORY_LIMIT {
            self.samples.pop_front();
        }
        self.samples.push_back(sample);
    }
}

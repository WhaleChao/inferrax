//! The live activity that macOS 27.3 and later show in the Dynamic Island or the menu bar.
//!
//! This module decides when to send it. The Swift code in `native/activity` passes it on.

use crate::glance::{Glance, Phase};
use std::time::{Duration, Instant};

/// The speed changes with every sample. More often than this only costs energy.
const INTERVAL: Duration = Duration::from_secs(1);
/// macOS marks an activity as out of date when nothing arrives for a while.
const KEEP_ALIVE: Duration = Duration::from_secs(30);

/// Whether macOS can show the activity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Support {
    /// An older macOS, or the app runs outside its bundle.
    #[default]
    Unavailable,
    /// The user turned live activities off for this app.
    Off,
    Ready,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    Show(Glance),
    End,
}

/// Sends the activity only when something has changed, and not too often.
#[derive(Debug, Default)]
pub struct Feed {
    sent: Option<(Glance, Instant)>,
}

impl Feed {
    pub fn next(&mut self, glance: Option<Glance>, now: Instant) -> Option<Step> {
        let Some(glance) = glance.filter(|g| g.phase != Phase::Idle) else {
            return self.sent.take().map(|_| Step::End);
        };
        if let Some((before, at)) = &self.sent {
            let age = now.saturating_duration_since(*at);
            let due = if (before.phase, &before.model, &before.label) != (glance.phase, &glance.model, &glance.label) {
                true
            } else if *before != glance {
                age >= INTERVAL
            } else {
                age >= KEEP_ALIVE
            };
            if !due {
                return None;
            }
        }
        self.sent = Some((glance.clone(), now));
        Some(Step::Show(glance))
    }
}

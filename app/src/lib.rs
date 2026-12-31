//! State, layout, drawing and engine control for the Inferrax macOS app.
//!
//! Everything here is plain Rust and can be tested without a window. `gui` is the only
//! module that talks to the Objective-C bridge.

pub mod activity;
pub mod app;
pub mod args;
pub mod bundle;
pub mod cg;
pub mod chart;
pub mod disk;
pub mod engine;
pub mod format;
pub mod geometry;
pub mod glance;
pub mod gui;
pub mod health;
pub mod hub;
pub mod library;
pub mod locate;
pub mod net;
pub mod notch;
pub mod sockets;
pub mod system;
pub mod telemetry;
pub mod trial;
pub mod window;

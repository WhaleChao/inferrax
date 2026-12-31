//! Runs `inferrax serve` as a child process and follows its health.
//!
//! One supervisor thread owns the child. The UI thread only sends it messages and reads
//! snapshots, so it never waits for the engine except when the app quits.

use crate::args::{health_addrs, preview};
use crate::health::Health;
use crate::net::{HealthTransport, HttpTransport, PortProbe, probe, suggest_port};
use crate::sockets::{LibprocSockets, SocketOwnership, port_guard};
use crate::telemetry::Telemetry;
use std::collections::VecDeque;
use std::io::{ErrorKind, Read};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const LOG_LIMIT: usize = 500;
const MAX_LINE: usize = 4096;
const TICK: Duration = Duration::from_millis(50);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineState {
    Stopped,
    Loading,
    Running,
    Stopping,
    Failed,
}

impl EngineState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Stopped => "Stopped",
            Self::Loading => "Loading",
            Self::Running => "Running",
            Self::Stopping => "Stopping",
            Self::Failed => "Failed",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaunchSpec {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub host: String,
    pub port: u16,
    /// Value of the model's source, which identifies it in the list.
    pub model: String,
    pub model_name: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failure {
    pub reason: String,
    /// A free port, given when the engine could not use the configured one.
    pub suggested_port: Option<u16>,
}

#[derive(Clone, Debug)]
pub struct EngineSnapshot {
    pub state: EngineState,
    /// When the engine entered this state.
    pub since: Instant,
    /// The launch the state refers to. `None` before the first load.
    pub launch: Option<LaunchSpec>,
    /// The model that starts once the current one has stopped.
    pub next: Option<String>,
    pub failure: Option<Failure>,
    pub pid: Option<u32>,
    pub log: Vec<String>,
    pub telemetry: Telemetry,
}

#[derive(Clone)]
pub struct EngineConfig {
    pub poll_interval: Duration,
    pub request_timeout: Duration,
    /// Time between SIGTERM and SIGKILL.
    pub stop_grace: Duration,
    /// Checks the port before a launch.
    pub probe: fn(&str, u16) -> PortProbe,
    pub transport: Arc<dyn HealthTransport>,
    pub sockets: Arc<dyn SocketOwnership>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            poll_interval: Duration::from_secs(1),
            request_timeout: Duration::from_secs(2),
            stop_grace: Duration::from_secs(5),
            probe,
            transport: Arc::new(HttpTransport),
            sockets: Arc::new(LibprocSockets),
        }
    }
}

struct Shared {
    state: EngineState,
    since: Instant,
    next: Option<String>,
    launch: Option<LaunchSpec>,
    failure: Option<Failure>,
    pid: Option<u32>,
    log: VecDeque<String>,
    telemetry: Telemetry,
    /// Launch number. Log lines from earlier launches are dropped.
    session: u64,
}

impl Shared {
    fn enter(&mut self, state: EngineState) {
        if self.state != state {
            self.since = Instant::now();
        }
        self.state = state;
        if state != EngineState::Stopping {
            self.next = None;
        }
        if state != EngineState::Running {
            self.telemetry.clear();
        }
        if state != EngineState::Failed {
            self.failure = None;
        }
    }

    fn push_log(&mut self, line: String) {
        if self.log.len() == LOG_LIMIT {
            self.log.pop_front();
        }
        self.log.push_back(line);
    }
}

fn lock(shared: &Mutex<Shared>) -> MutexGuard<'_, Shared> {
    shared.lock().unwrap_or_else(|e| e.into_inner())
}

enum Message {
    Load(LaunchSpec),
    Stop,
    Quit,
    Health {
        session: u64,
        at: Instant,
        health: Option<Health>,
    },
}

pub struct EngineController {
    shared: Arc<Mutex<Shared>>,
    messages: Sender<Message>,
    supervisor: Option<JoinHandle<()>>,
}

impl EngineController {
    pub fn new(config: EngineConfig) -> Self {
        let shared = Arc::new(Mutex::new(Shared {
            state: EngineState::Stopped,
            since: Instant::now(),
            next: None,
            launch: None,
            failure: None,
            pid: None,
            log: VecDeque::new(),
            telemetry: Telemetry::default(),
            session: 0,
        }));
        let (messages, inbox) = mpsc::channel();
        let supervisor = Supervisor {
            shared: Arc::clone(&shared),
            config,
            messages: messages.clone(),
            inbox,
            session: None,
            pending: None,
        };
        let supervisor = thread::Builder::new()
            .name("engine-supervisor".into())
            .spawn(move || supervisor.run())
            .expect("could not start the engine supervisor thread");
        Self {
            shared,
            messages,
            supervisor: Some(supervisor),
        }
    }

    /// Start a model. If one is loaded, it is stopped first.
    pub fn load(&self, launch: LaunchSpec) {
        if self.supervisor.is_none() {
            return;
        }
        {
            let mut shared = lock(&self.shared);
            let next = match shared.state {
                EngineState::Stopped | EngineState::Failed => {
                    shared.launch = Some(launch.clone());
                    EngineState::Loading
                }
                _ => EngineState::Stopping,
            };
            shared.enter(next);
            if next == EngineState::Stopping {
                shared.next = Some(launch.model.clone());
            }
        }
        let _ = self.messages.send(Message::Load(launch));
    }

    pub fn stop(&self) {
        {
            let mut shared = lock(&self.shared);
            if matches!(shared.state, EngineState::Loading | EngineState::Running) {
                shared.enter(EngineState::Stopping);
            }
            shared.next = None;
        }
        let _ = self.messages.send(Message::Stop);
    }

    pub fn snapshot(&self) -> EngineSnapshot {
        let shared = lock(&self.shared);
        EngineSnapshot {
            state: shared.state,
            since: shared.since,
            next: shared.next.clone(),
            launch: shared.launch.clone(),
            failure: shared.failure.clone(),
            pid: shared.pid,
            log: shared.log.iter().cloned().collect(),
            telemetry: shared.telemetry.clone(),
        }
    }

    /// Stop the engine and wait until its process is gone.
    pub fn quit(&mut self) {
        if let Some(supervisor) = self.supervisor.take() {
            let _ = self.messages.send(Message::Quit);
            let _ = supervisor.join();
        }
    }
}

impl Drop for EngineController {
    fn drop(&mut self) {
        self.quit();
    }
}

struct Session {
    number: u64,
    launch: LaunchSpec,
    child: Child,
    readers: Vec<JoinHandle<()>>,
    stopping_since: Option<Instant>,
    killed: bool,
    last_poll: Option<Instant>,
    polling: bool,
}

struct Supervisor {
    shared: Arc<Mutex<Shared>>,
    config: EngineConfig,
    messages: Sender<Message>,
    inbox: Receiver<Message>,
    session: Option<Session>,
    /// The next launch, waiting for the current child to exit.
    pending: Option<LaunchSpec>,
}

impl Supervisor {
    fn run(mut self) {
        loop {
            let message = if self.session.is_some() {
                self.inbox.recv_timeout(TICK)
            } else {
                self.inbox.recv().map_err(|_| RecvTimeoutError::Disconnected)
            };
            match message {
                Ok(Message::Load(launch)) => {
                    if self.session.is_some() {
                        self.pending = Some(launch);
                        self.begin_stop();
                    } else {
                        self.start(launch);
                    }
                }
                Ok(Message::Stop) => {
                    self.pending = None;
                    if self.session.is_some() {
                        self.begin_stop();
                    } else {
                        let mut shared = lock(&self.shared);
                        if shared.state == EngineState::Stopping {
                            shared.enter(EngineState::Stopped);
                        }
                    }
                }
                Ok(Message::Health { session, at, health }) => self.take_health(session, at, health),
                Ok(Message::Quit) | Err(RecvTimeoutError::Disconnected) => {
                    self.pending = None;
                    self.begin_stop();
                    while self.session.is_some() {
                        self.step();
                        thread::sleep(Duration::from_millis(10));
                    }
                    return;
                }
                Err(RecvTimeoutError::Timeout) => {}
            }
            self.step();
        }
    }

    fn start(&mut self, launch: LaunchSpec) {
        let number = {
            let mut shared = lock(&self.shared);
            shared.enter(EngineState::Loading);
            shared.session += 1;
            shared.log.clear();
            shared.push_log(format!("$ {}", preview(&launch.program, &launch.args)));
            shared.launch = Some(launch.clone());
            shared.session
        };
        match (self.config.probe)(&launch.host, launch.port) {
            PortProbe::Free => {}
            PortProbe::Busy => return self.fail(busy_failure(&launch)),
            PortProbe::Unusable(error) => {
                return self.fail(Failure {
                    reason: format!("The engine cannot listen on {}:{}: {error}", launch.host, launch.port),
                    suggested_port: suggest_port(&launch.host, launch.port),
                });
            }
        }
        // Otherwise the engine could inherit the socket of a port check on another thread.
        let guard = port_guard();
        let spawned = Command::new(&launch.program)
            .args(&launch.args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            // A Ctrl-C in the terminal then reaches only the app, which stops the engine itself.
            .process_group(0)
            .spawn();
        drop(guard);
        let mut child = match spawned {
            Ok(child) => child,
            Err(e) => {
                return self.fail(Failure {
                    reason: format!("Could not start {}: {e}", launch.program.display()),
                    suggested_port: None,
                });
            }
        };
        let readers = [
            child.stdout.take().map(|s| self.follow(s, number)),
            child.stderr.take().map(|s| self.follow(s, number)),
        ]
        .into_iter()
        .flatten()
        .collect();
        lock(&self.shared).pid = Some(child.id());
        self.session = Some(Session {
            number,
            launch,
            child,
            readers,
            stopping_since: None,
            killed: false,
            last_poll: None,
            polling: false,
        });
    }

    fn follow(&self, stream: impl Read + Send + 'static, session: u64) -> JoinHandle<()> {
        let shared = Arc::clone(&self.shared);
        thread::spawn(move || {
            read_lines(stream, |line| {
                let mut shared = lock(&shared);
                if shared.session == session {
                    shared.push_log(line);
                }
            });
        })
    }

    fn fail(&mut self, failure: Failure) {
        let mut shared = lock(&self.shared);
        shared.enter(EngineState::Failed);
        shared.pid = None;
        shared.failure = Some(failure);
    }

    fn begin_stop(&mut self) {
        let Some(session) = self.session.as_mut() else {
            return;
        };
        lock(&self.shared).enter(EngineState::Stopping);
        if session.stopping_since.is_none() {
            session.stopping_since = Some(Instant::now());
            // SAFETY: the child has not been waited for, so its PID cannot have been reused.
            if matches!(session.child.try_wait(), Ok(None)) {
                unsafe { libc::kill(session.child.id() as libc::pid_t, libc::SIGTERM) };
            }
        }
    }

    /// Follow the child: notice an exit, force a late stop, or start the next poll.
    fn step(&mut self) {
        let Some(session) = self.session.as_mut() else {
            return;
        };
        if let Ok(Some(status)) = session.child.try_wait() {
            return self.finish(status);
        }
        if let Some(since) = session.stopping_since {
            if !session.killed && since.elapsed() >= self.config.stop_grace {
                session.killed = session.child.kill().is_ok();
            }
            return;
        }
        let due = session
            .last_poll
            .is_none_or(|at| at.elapsed() >= self.config.poll_interval);
        if due && !session.polling {
            session.last_poll = Some(Instant::now());
            let (config, messages) = (self.config.clone(), self.messages.clone());
            let (number, pid) = (session.number, session.child.id());
            let (host, port) = (session.launch.host.clone(), session.launch.port);
            session.polling = thread::Builder::new()
                .name("engine-health".into())
                .spawn(move || {
                    let health = poll_health(&config, pid, &host, port);
                    let at = Instant::now();
                    let _ = messages.send(Message::Health { session: number, at, health });
                })
                .is_ok();
        }
    }

    fn take_health(&mut self, number: u64, at: Instant, health: Option<Health>) {
        let Some(session) = self.session.as_mut().filter(|s| s.number == number) else {
            return;
        };
        session.polling = false;
        if session.stopping_since.is_some() || !matches!(session.child.try_wait(), Ok(None)) {
            return;
        }
        let mut shared = lock(&self.shared);
        if !matches!(shared.state, EngineState::Loading | EngineState::Running) {
            return;
        }
        match health {
            Some(health) => {
                shared.enter(EngineState::Running);
                shared.telemetry.record(health, at);
            }
            None => shared.telemetry.miss(at),
        }
    }

    fn finish(&mut self, status: ExitStatus) {
        let Some(session) = self.session.take() else {
            return;
        };
        // Let the last log lines arrive, but do not wait forever for a pipe held open elsewhere.
        let deadline = Instant::now() + Duration::from_millis(500);
        while session.readers.iter().any(|r| !r.is_finished()) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        lock(&self.shared).pid = None;
        if session.stopping_since.is_none() {
            let failure = self.exit_failure(&session.launch, status);
            self.fail(failure);
        } else if let Some(next) = self.pending.take() {
            self.start(next);
        } else {
            lock(&self.shared).enter(EngineState::Stopped);
        }
    }

    fn exit_failure(&self, launch: &LaunchSpec, status: ExitStatus) -> Failure {
        let log: Vec<String> = lock(&self.shared).log.iter().skip(1).cloned().collect();
        if log.iter().any(|line| line.contains("Address already in use")) {
            return busy_failure(launch);
        }
        if let Some(line) = log.iter().rev().find(|line| line.contains("failed to bind")) {
            return Failure {
                reason: line.trim().to_owned(),
                suggested_port: suggest_port(&launch.host, launch.port),
            };
        }
        let last = log.iter().rev().find(|line| is_message(line));
        Failure {
            reason: match (status.signal(), last) {
                // macOS ends a process this way when memory runs out.
                (Some(libc::SIGKILL), _) => {
                    "macOS ended the engine. This usually means the Mac ran out of memory. Try a shorter \
                     context or a smaller model."
                        .to_owned()
                }
                (_, Some(line)) => sentence(line.trim().trim_start_matches("inferrax: ")),
                (Some(signal), None) => format!("The engine crashed (signal {signal})."),
                (None, None) => format!("The engine stopped by itself ({status})."),
            },
            suggested_port: None,
        }
    }
}

/// The engine's own words, starting with a capital letter.
fn sentence(text: &str) -> String {
    let mut chars = text.chars();
    chars.next().map_or_else(String::new, |first| first.to_uppercase().chain(chars).collect())
}

fn busy_failure(launch: &LaunchSpec) -> Failure {
    Failure {
        reason: format!("Port {} is already in use by another program.", launch.port),
        suggested_port: suggest_port(&launch.host, launch.port),
    }
}

/// Ask for `/health`, but only from a socket the child itself is listening on. The check runs
/// again after the reply in case the socket changed hands in between.
fn poll_health(config: &EngineConfig, pid: u32, host: &str, port: u16) -> Option<Health> {
    let addr = health_addrs(host, port)
        .into_iter()
        .find(|&addr| config.sockets.owns_listener(pid, addr))?;
    let body = config.transport.get_health(addr, config.request_timeout).ok()?;
    if !config.sockets.owns_listener(pid, addr) {
        return None;
    }
    Health::decode(&body).ok()
}

/// Split a stream into lines, without terminal colour codes.
fn read_lines(mut stream: impl Read, mut emit: impl FnMut(String)) {
    let mut line = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                for &byte in &chunk[..n] {
                    let ends = matches!(byte, b'\n' | b'\r');
                    if !ends {
                        line.push(byte);
                    }
                    if (ends && !line.is_empty()) || line.len() >= MAX_LINE {
                        emit(plain_text(&line));
                        line.clear();
                    }
                }
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
    if !line.is_empty() {
        emit(plain_text(&line));
    }
}

/// Whether a log line says something. The engine's banner and box frames do not.
pub fn is_message(line: &str) -> bool {
    let art = |c: char| ('\u{2500}'..='\u{25ff}').contains(&c);
    line.chars().any(char::is_alphanumeric) && !line.contains(art)
}

fn plain_text(line: &[u8]) -> String {
    let text = String::from_utf8_lossy(line);
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            if chars.next_if_eq(&'[').is_some() {
                // A control sequence ends with a character from @ to ~.
                for c in chars.by_ref() {
                    if ('@'..='~').contains(&c) {
                        break;
                    }
                }
            }
        } else if c == '\t' || !c.is_control() {
            out.push(c);
        }
    }
    out
}

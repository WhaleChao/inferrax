//! The app's state and every action the user can take. No windows are involved here.

use crate::activity::Support;
use crate::args::{
    DraftMode, KV_CACHE_CHOICES, QUANTIZATION_CHOICES, ServeCommand, ServeOptions, THINKING_CHOICES,
    health_addrs, health_authority, preview,
};
use crate::disk::{DiskWatch, Presence};
use crate::engine::{EngineConfig, EngineController, EngineSnapshot, EngineState, Failure, LaunchSpec};
use crate::format;
use crate::glance::{Glance, Progress};
use crate::hub::{HubConfig, HubSizes};
use crate::library::{Client, ModelEntry, ModelSource, Settings, SettingsStore};
use crate::locate::{EngineLocator, is_executable};
use crate::notch::NotchPanel;
use crate::system;
use crate::trial::{Trial, Trials};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// A typed option that is stored as text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    Host,
    Port,
    ContextLength,
    Concurrency,
    ExpertCap,
    KvCache,
    Quantization,
    DraftModel,
    Thinking,
    PrefixCacheEntries,
    PrefixCacheDisk,
    Extra,
}

impl Field {
    pub fn text(self, options: &ServeOptions) -> &str {
        match self {
            Self::Host => &options.host,
            Self::Port => &options.port,
            Self::ContextLength => &options.context_length,
            Self::Concurrency => &options.concurrency,
            Self::ExpertCap => &options.expert_cap,
            Self::KvCache => &options.kv_cache,
            Self::Quantization => &options.quantization,
            Self::DraftModel => &options.draft_model,
            Self::Thinking => &options.thinking,
            Self::PrefixCacheEntries => &options.prefix_cache_entries,
            Self::PrefixCacheDisk => &options.prefix_cache_disk,
            Self::Extra => &options.extra,
        }
    }

    fn text_mut(self, options: &mut ServeOptions) -> &mut String {
        match self {
            Self::Host => &mut options.host,
            Self::Port => &mut options.port,
            Self::ContextLength => &mut options.context_length,
            Self::Concurrency => &mut options.concurrency,
            Self::ExpertCap => &mut options.expert_cap,
            Self::KvCache => &mut options.kv_cache,
            Self::Quantization => &mut options.quantization,
            Self::DraftModel => &mut options.draft_model,
            Self::Thinking => &mut options.thinking,
            Self::PrefixCacheEntries => &mut options.prefix_cache_entries,
            Self::PrefixCacheDisk => &mut options.prefix_cache_disk,
            Self::Extra => &mut options.extra,
        }
    }

    /// The fields that the settings only show under Advanced.
    const ADVANCED: [Self; 6] = [
        Self::Host,
        Self::Port,
        Self::DraftModel,
        Self::PrefixCacheEntries,
        Self::PrefixCacheDisk,
        Self::Extra,
    ];

    /// Whether the user changed it from what a new model has.
    pub fn changed(self, options: &ServeOptions) -> bool {
        self.text(options) != self.text(&ServeOptions::default())
    }

    /// The fixed values of a pop-up field.
    pub fn choices(self) -> Option<&'static [&'static str]> {
        match self {
            Self::KvCache => Some(KV_CACHE_CHOICES),
            Self::Quantization => Some(QUANTIZATION_CHOICES),
            Self::Thinking => Some(THINKING_CHOICES),
            _ => None,
        }
    }
}

/// What the main part of the window shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tab {
    #[default]
    Activity,
    Settings,
    Log,
}

/// A dialog on top of the window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sheet {
    AddModel,
}

/// Something the user can put on the clipboard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Copied {
    OpenAi,
    Anthropic,
    ClaudeCode,
    Command,
    Log,
    /// The name or path of the selected model.
    Model,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Action {
    ShowTab(Tab),
    SelectModel(usize),
    ShowActiveModel,
    /// Bring up the window with the running model.
    OpenActiveModel,
    ShowClient(Client),
    /// Show how to connect, or the speed.
    ShowConnect(bool),
    SendTest,
    ShowAdvanced(bool),
    /// One of the offered context lengths, or `None` to type another one.
    SetContext(Option<&'static str>),
    FindInLog(String),
    WrapLog(bool),
    /// Go to the search field of the log.
    StartFind,
    /// To the next match in the log, or to the one before.
    StepMatch(bool),
    /// The settings of the app itself, not of a model. They have their own window.
    ShowPreferences,
    ClosePreferences,
    CloseSheet,
    StartAdding,
    CancelAdding,
    TypeNewModel(String),
    AddModel(String),
    BrowseModel,
    AskToRemoveModel,
    RemoveModel,
    Edit(Field, String),
    /// Back to what a new model has.
    Reset(Field),
    SetDraft(DraftMode),
    SetOffline(bool),
    BrowseEngine,
    ChooseEngine(PathBuf),
    CancelEngineChoice,
    /// A double click in the list. It never starts a download, which can be very large.
    OpenModel,
    ShowInFinder,
    /// Asks first if that would cut off open requests.
    Load,
    /// The user has agreed to cut them off.
    LoadAnyway,
    Unload,
    UseSuggestedPort,
    DismissNotice,
    Copy(Copied),
    ShowWindow,
    SetShowNotch(bool),
    NotchHover(bool),
    NotchClick,
}

/// Something only the window system can do for the app.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Request {
    PickModel,
    PickEngine,
    /// Ask before the named model leaves the list.
    ConfirmRemoval(String),
    /// Ask before a load cuts off the requests that `running` is answering.
    ConfirmLoad { running: String, next: String, requests: u64 },
    Copy(String),
    /// Show a file or folder in Finder.
    Reveal(PathBuf),
    Focus(&'static str),
    ShowWindow,
}

/// The engine actions that make sense right now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Available {
    /// Load the selected model, or load it again with other arguments.
    pub load: bool,
    pub unload: bool,
    pub remove: bool,
    pub use_port: Option<u16>,
}

/// The addresses other programs use to reach the running model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Connection {
    pub openai: String,
    pub anthropic: String,
    pub claude_code: String,
}

impl Connection {
    pub fn new(launch: &LaunchSpec, served_name: Option<&str>) -> Self {
        let anthropic = format!("http://{}", health_authority(&launch.host, launch.port));
        let model = served_name.unwrap_or(&launch.model);
        let model = shlex::try_quote(model).map_or_else(|_| format!("{model:?}"), |q| q.into_owned());
        Self {
            openai: format!("{anthropic}/v1"),
            claude_code: format!(
                "ANTHROPIC_BASE_URL={anthropic} ANTHROPIC_AUTH_TOKEN=inferrax ANTHROPIC_API_KEY=\"\" claude --model {model}"
            ),
            anthropic,
        }
    }

    /// What the user gives to a program of this kind.
    pub fn text(&self, client: Client) -> &str {
        match client {
            Client::ClaudeCode => &self.claude_code,
            Client::OpenAi => &self.openai,
            Client::Anthropic => &self.anthropic,
        }
    }
}

pub struct App {
    store: SettingsStore,
    locator: EngineLocator,
    settings: Settings,
    engine: EngineController,
    notice: Option<String>,
    new_model: String,
    /// Model to load once the user has picked an engine binary.
    waiting: Option<String>,
    tab: Tab,
    sheet: Option<Sheet>,
    connecting: bool,
    advanced: bool,
    /// The model whose context length the user wants to type.
    custom_context: Option<String>,
    preferences: bool,
    /// Place of the current match in the log.
    log_match: usize,
    log_search: String,
    log_wrapped: bool,
    disk: DiskWatch,
    sizes: HubSizes,
    trials: Trials,
    /// Memory of this Mac in bytes.
    memory: u64,
    /// The state at the last tick, to notice when a load finishes.
    seen: (EngineState, Instant),
    /// When the engine last had to download something. The time a load takes counts from there.
    downloaded_at: Instant,
    /// The running model and the most memory it has used so far.
    peak: Option<(String, u64)>,
    ticks: u64,
    pub notch: NotchPanel,
    /// Whether the user asked macOS for less motion.
    pub still: bool,
    /// Whether macOS shows the state itself. The app then has no panel at the notch.
    pub activity: Support,
}

impl App {
    pub fn new(store: SettingsStore, locator: EngineLocator, engine: EngineConfig, hub: HubConfig) -> Self {
        let (settings, notice) = store.load();
        let app = Self {
            store,
            locator,
            settings,
            engine: EngineController::new(engine),
            notice,
            new_model: String::new(),
            waiting: None,
            tab: Tab::default(),
            sheet: None,
            connecting: false,
            advanced: false,
            custom_context: None,
            preferences: false,
            log_match: 0,
            log_search: String::new(),
            log_wrapped: false,
            disk: DiskWatch::new(hub.cache.clone()),
            sizes: HubSizes::new(hub),
            trials: Trials::default(),
            memory: system::memory_bytes(),
            seen: (EngineState::Stopped, Instant::now()),
            downloaded_at: Instant::now(),
            peak: None,
            ticks: 0,
            notch: NotchPanel::default(),
            still: false,
            activity: Support::default(),
        };
        app.watch_disk();
        app
    }

    /// Call this regularly. It remembers how long a load took and looks up download sizes.
    pub fn tick(&mut self) {
        self.ticks = self.ticks.wrapping_add(1);
        let engine = self.snapshot();
        if engine.state == EngineState::Loading && self.launched(&engine).is_some_and(|m| self.absent(m)) {
            self.downloaded_at = Instant::now();
        }
        if self.adding() {
            self.settings.suggestions().for_each(|repo| self.sizes.ask(repo));
        }
        // The list shows the size of every model that is not here yet.
        for model in &self.settings.models {
            if self.absent(model) && !model.options.offline {
                self.sizes.ask(model.source.value());
            }
        }
        self.follow_memory(&engine);
        let (state, since) = std::mem::replace(&mut self.seen, (engine.state, engine.since));
        if (state, engine.state) != (EngineState::Loading, EngineState::Running) {
            return;
        }
        let index = engine.launch.and_then(|launch| self.settings.index_of(&launch.model));
        if let Some(index) = index {
            let since = since.max(self.downloaded_at);
            let seconds = engine.since.saturating_duration_since(since).as_secs();
            self.settings.models[index].load_seconds = Some(seconds);
            self.save();
        }
    }

    fn follow_memory(&mut self, engine: &EngineSnapshot) {
        let running = engine.launch.as_ref().filter(|_| engine.state == EngineState::Running).map(|l| &l.model);
        if self.peak.as_ref().is_some_and(|(model, _)| Some(model) != running) {
            self.keep_peak();
        }
        // Without a request the figure would be far too low.
        let used = engine.telemetry.latest(|h| h.total_requests).unwrap_or(0) > 0;
        let peak = engine.telemetry.latest(|h| h.memory_peak_bytes).filter(|_| used);
        if let (Some(model), Some(bytes)) = (running, peak) {
            self.peak = Some((model.clone(), bytes));
        }
    }

    /// Save the memory of a model that has stopped, to say what to expect next time.
    fn keep_peak(&mut self) {
        let Some((model, bytes)) = self.peak.take() else {
            return;
        };
        if let Some(index) = self.settings.index_of(&model) {
            self.settings.models[index].memory_peak = Some(bytes);
            self.save();
        }
    }

    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    pub fn notice(&self) -> Option<&str> {
        self.notice.as_deref()
    }

    pub fn new_model(&self) -> &str {
        &self.new_model
    }

    pub fn tab(&self) -> Tab {
        self.tab
    }

    pub fn sheet(&self) -> Option<Sheet> {
        self.sheet
    }

    /// Whether the form for a new model is open.
    pub fn adding(&self) -> bool {
        self.sheet == Some(Sheet::AddModel)
    }

    pub fn client(&self) -> Client {
        self.settings.client
    }

    /// Whether the user asked how to connect.
    pub fn connecting(&self) -> bool {
        self.connecting
    }

    pub fn advanced(&self) -> bool {
        self.advanced
    }

    /// Whether the user wants to type the context length of the selected model.
    pub fn custom_context(&self) -> bool {
        self.custom_context.is_some() && self.custom_context == self.settings.selected
    }

    /// Whether the window with the settings of the app is open.
    pub fn preferences(&self) -> bool {
        self.preferences
    }

    /// How often the search text is in the log.
    pub fn log_matches(&self, engine: &EngineSnapshot) -> usize {
        if self.log_search.is_empty() {
            return 0;
        }
        engine.log.join("\n").to_lowercase().matches(&self.log_search.to_lowercase()).count()
    }

    pub fn log_match(&self) -> usize {
        self.log_match
    }

    pub fn log_search(&self) -> &str {
        &self.log_search
    }

    pub fn log_wrapped(&self) -> bool {
        self.log_wrapped
    }

    pub fn trial(&self) -> Option<Trial> {
        self.trials.state()
    }

    /// Memory of this Mac in bytes, or 0 if it is not known.
    pub fn memory(&self) -> u64 {
        self.memory
    }

    /// Free bytes on the disk that downloads go to, once they are known.
    pub fn disk_free(&self) -> Option<u64> {
        self.disk.free()
    }

    /// Counts up with every tick, to move things that have no end in sight.
    pub fn ticks(&self) -> u64 {
        if self.still { 0 } else { self.ticks }
    }

    /// Bytes to download for a model from Hugging Face, once they are known.
    pub fn download_size(&self, source: &ModelSource) -> Option<u64> {
        self.sizes.get(source.value())
    }

    fn launched(&self, engine: &EngineSnapshot) -> Option<&ModelEntry> {
        self.settings.models.get(self.settings.index_of(&engine.launch.as_ref()?.model)?)
    }

    /// Whether a model still has to be downloaded, at least in part.
    fn absent(&self, model: &ModelEntry) -> bool {
        matches!(self.presence(&model.source), Some(Presence::Remote | Presence::Partial { .. }))
    }

    /// How far the current load is. `None` if nothing loads.
    pub fn progress(&self, engine: &EngineSnapshot) -> Option<Progress> {
        if engine.state != EngineState::Loading {
            return None;
        }
        let model = self.launched(engine);
        let presence = model.and_then(|m| self.presence(&m.source));
        if let (Some(model), Some(Presence::Partial { bytes, bytes_per_second })) = (model, presence) {
            // More than expected means that the folder also holds something else.
            let total = self.download_size(&model.source).filter(|&total| total >= bytes);
            let mut note = Vec::new();
            if bytes_per_second > 0.0 {
                note.push(format!("{}/s", format::disk_size(bytes_per_second as u64)));
                note.extend(total.map(|total| format::time_left((total - bytes) as f64 / bytes_per_second)));
            }
            return Some(Progress {
                downloading: true,
                share: total.map(|total| bytes as f64 / total as f64),
                value: format::disk_size(bytes),
                unit: total.map_or_else(|| "so far".to_owned(), |total| format!("of {}", format::disk_size(total))),
                note: note.join(", "),
            });
        }
        if presence == Some(Presence::Remote) {
            return Some(Progress { downloading: true, value: "Starting".to_owned(), ..Progress::default() });
        }
        let elapsed = engine.since.max(self.downloaded_at).elapsed();
        let last = model.and_then(|m| m.load_seconds);
        Some(Progress {
            downloading: false,
            // An estimate never claims to be complete.
            share: last.filter(|&s| s > 0).map(|last| (elapsed.as_secs_f64() / last as f64).min(0.97)),
            value: format::duration(elapsed),
            unit: "so far".to_owned(),
            note: last.map_or_else(
                || "Large models can take a minute".to_owned(),
                |last| format!("Took {} last time", format::duration(Duration::from_secs(last))),
            ),
        })
    }

    /// What the top of the screen shows.
    pub fn glance(&self, engine: &EngineSnapshot) -> Glance {
        Glance::new(engine, self.progress(engine).as_ref(), self.memory)
    }

    /// Whether a model is on this Mac. `None` while that is not known yet.
    pub fn presence(&self, source: &ModelSource) -> Option<Presence> {
        self.disk.get(source.value())
    }

    /// What is wrong with one field, regardless of the others.
    pub fn field_problem(&self, field: Field) -> Option<String> {
        let entered = &self.selected()?.options;
        let mut alone = ServeOptions::default();
        *field.text_mut(&mut alone) = field.text(entered).to_owned();
        if field == Field::DraftModel {
            alone.draft = entered.draft;
        }
        alone.command("model").err()
    }

    pub fn snapshot(&self) -> EngineSnapshot {
        self.engine.snapshot()
    }

    pub fn selected(&self) -> Option<&ModelEntry> {
        self.settings.models.get(self.settings.selected_index()?)
    }

    pub fn engine_path(&self) -> Option<PathBuf> {
        self.locator.locate(self.settings.engine_path.as_deref())
    }

    fn command(&self) -> Result<ServeCommand, String> {
        let entry = self.selected().ok_or("Select or add a model.")?;
        entry.options.command(entry.source.value())
    }

    /// The exact command that Load would run, or why it cannot run.
    pub fn command_preview(&self) -> Result<String, String> {
        let program = self.engine_path().unwrap_or_else(|| PathBuf::from("inferrax"));
        Ok(preview(&program, &self.command()?.args))
    }

    pub fn available(&self, engine: &EngineSnapshot) -> Available {
        let command = self.command();
        let launch = engine.launch.as_ref();
        let active = !matches!(engine.state, EngineState::Stopped | EngineState::Failed);
        // Without its files the engine could only fail.
        let missing = self.selected().is_some_and(|m| self.presence(&m.source) == Some(Presence::Missing));
        let load = match engine.state {
            _ if missing => false,
            EngineState::Stopped | EngineState::Failed => command.is_ok(),
            // Loading again only helps with another model or other arguments.
            EngineState::Loading | EngineState::Running => {
                command.is_ok_and(|c| launch.is_none_or(|l| l.args != c.args))
            }
            EngineState::Stopping => false,
        };
        let in_use = |model: &str| active && [launch.map(|l| &l.model), engine.next.as_ref()].contains(&Some(&model.to_owned()));
        Available {
            load,
            unload: matches!(engine.state, EngineState::Loading | EngineState::Running),
            remove: self.selected().is_some_and(|m| !in_use(m.source.value())),
            use_port: self.selected_failure(engine).and_then(|failure| failure.suggested_port),
        }
    }

    /// The failure, if it is about the selected model.
    pub fn selected_failure<'a>(&self, engine: &'a EngineSnapshot) -> Option<&'a Failure> {
        let launch = engine.launch.as_ref()?;
        let selected = self.selected()?.source.value() == launch.model;
        engine.failure.as_ref().filter(|_| selected)
    }

    /// Why the selected model cannot be loaded with its arguments as they are now.
    pub fn argument_problem(&self) -> Option<String> {
        self.selected()?;
        self.command().err()
    }

    pub fn perform(&mut self, action: Action) -> Option<Request> {
        if !matches!(
            action,
            Action::NotchHover(_)
                | Action::NotchClick
                | Action::ShowWindow
                | Action::ShowTab(_)
                | Action::ShowClient(_)
                | Action::ShowConnect(_)
                | Action::ShowAdvanced(_)
                | Action::FindInLog(_)
                | Action::WrapLog(_)
                | Action::StartFind
                | Action::StepMatch(_)
                | Action::Copy(_)
        ) {
            self.notice = None;
        }
        match action {
            Action::ShowTab(tab) => {
                self.tab = tab;
                self.reveal_problems();
            }
            Action::ShowActiveModel => {
                let model = self.snapshot().launch?.model;
                if self.settings.index_of(&model).is_some() {
                    self.settings.selected = Some(model);
                    self.save();
                }
            }
            Action::OpenActiveModel => {
                let active = self.snapshot().launch.filter(|_| self.sheet.is_none());
                if let Some(launch) = active.filter(|l| self.settings.index_of(&l.model).is_some()) {
                    self.settings.selected = Some(launch.model);
                    self.tab = Tab::Activity;
                    self.save();
                }
                return Some(Request::ShowWindow);
            }
            Action::ShowClient(client) => {
                self.settings.client = client;
                self.save();
            }
            Action::ShowConnect(show) => {
                self.connecting = show;
                if !show {
                    self.trials.clear();
                }
            }
            Action::SendTest => {
                let engine = self.snapshot();
                let launch = engine.launch.as_ref().filter(|_| engine.state == EngineState::Running)?;
                let name = engine.telemetry.latest(|h| h.model.clone()).unwrap_or_else(|| launch.model.clone());
                self.trials.send(health_addrs(&launch.host, launch.port), &name);
                self.settings.selected = Some(launch.model.clone());
                // The answer shows up there.
                self.tab = Tab::Activity;
                self.connecting = true;
            }
            Action::ShowAdvanced(show) => self.advanced = show,
            // The search field can send the same text twice.
            Action::FindInLog(text) if text == self.log_search => {}
            Action::FindInLog(text) => {
                self.log_search = text;
                self.log_match = 0;
            }
            Action::StartFind if self.sheet.is_none() => {
                self.tab = Tab::Log;
                return Some(Request::Focus("log.find"));
            }
            Action::StepMatch(forward) if self.sheet.is_none() => {
                self.tab = Tab::Log;
                let count = self.log_matches(&self.snapshot());
                if count > 0 {
                    let at = self.log_match.min(count - 1);
                    self.log_match = (at + if forward { 1 } else { count - 1 }) % count;
                }
            }
            Action::StartFind | Action::StepMatch(_) => {}
            Action::SetContext(Some(length)) => {
                self.custom_context = None;
                self.edit(|o| o.context_length = length.to_owned());
            }
            Action::SetContext(None) => {
                self.custom_context = self.settings.selected.clone();
                return Some(Request::Focus("context_length"));
            }
            Action::WrapLog(wrap) => self.log_wrapped = wrap,
            Action::ShowPreferences => self.preferences = true,
            Action::ClosePreferences => self.preferences = false,
            Action::StartAdding => {
                self.sheet = Some(Sheet::AddModel);
                return Some(Request::Focus("new_model"));
            }
            Action::CancelAdding | Action::CloseSheet => {
                self.sheet = None;
                self.new_model.clear();
            }
            Action::DismissNotice => {}
            Action::Copy(what) => return self.copied(what).map(Request::Copy),
            Action::ShowWindow => return Some(Request::ShowWindow),
            Action::SelectModel(index) => {
                if let Some(model) = self.settings.models.get(index) {
                    self.settings.selected = Some(model.source.value().to_owned());
                    self.save();
                    self.reveal_problems();
                }
            }
            Action::TypeNewModel(text) => self.new_model = text,
            Action::AddModel(text) => match self.settings.add(&text) {
                Ok(()) => {
                    self.new_model.clear();
                    self.sheet = None;
                    self.save();
                    self.watch_disk();
                }
                Err(e) => self.notice = Some(e),
            },
            Action::BrowseModel => return Some(Request::PickModel),
            Action::AskToRemoveModel => {
                let name = self.selected()?.source.display_name();
                if self.available(&self.snapshot()).remove {
                    self.sheet = None;
                    return Some(Request::ConfirmRemoval(name));
                }
                self.notice = Some(format!("Stop {name} before you remove it from the list."));
            }
            Action::RemoveModel => {
                if self.available(&self.snapshot()).remove {
                    self.settings.remove_selected();
                    self.save();
                    self.watch_disk();
                }
            }
            Action::Edit(field, text) => self.edit(|o| *field.text_mut(o) = text),
            Action::Reset(field) => {
                if field == Field::ContextLength {
                    self.custom_context = None;
                }
                let usual = field.text(&ServeOptions::default()).to_owned();
                self.edit(|o| *field.text_mut(o) = usual);
            }
            Action::SetDraft(mode) => self.edit(|o| o.draft = mode),
            Action::SetOffline(offline) => self.edit(|o| o.offline = offline),
            Action::BrowseEngine => return Some(Request::PickEngine),
            Action::ChooseEngine(path) => return self.choose_engine(&path),
            Action::CancelEngineChoice => self.waiting = None,
            Action::Load => {
                let engine = self.snapshot();
                if self.available(&engine).load {
                    if let Some(question) = self.cuts_off(&engine) {
                        self.sheet = None;
                        return Some(question);
                    }
                    let model = self.settings.selected.clone()?;
                    return self.launch(&model);
                }
            }
            Action::OpenModel => {
                let engine = self.snapshot();
                let selected = self.selected()?;
                let model = selected.source.value();
                let active = !matches!(engine.state, EngineState::Stopped | EngineState::Failed)
                    && engine.launch.as_ref().is_some_and(|l| l.model == model);
                let waits = engine.next.as_deref() == Some(model);
                let here = matches!(self.presence(&selected.source), Some(Presence::OnDisk(_)));
                if here && !active && !waits {
                    return self.perform(Action::Load);
                }
                self.tab = Tab::Activity;
            }
            Action::ShowInFinder => return Some(Request::Reveal(self.disk.location(&self.selected()?.source))),
            Action::LoadAnyway => {
                if self.available(&self.snapshot()).load {
                    let model = self.settings.selected.clone()?;
                    return self.launch(&model);
                }
            }
            Action::Unload => self.engine.stop(),
            Action::UseSuggestedPort => {
                let port = self.available(&self.snapshot()).use_port?;
                self.edit(|o| o.port = port.to_string());
                let model = self.settings.selected.clone()?;
                return self.launch(&model);
            }
            Action::SetShowNotch(show) => {
                self.settings.show_notch = show;
                self.save();
            }
            Action::NotchHover(inside) => self.notch.hover(inside),
            Action::NotchClick => self.notch.click(),
        }
        None
    }

    /// The question to ask if a load would cut off open requests.
    fn cuts_off(&self, engine: &EngineSnapshot) -> Option<Request> {
        let launch = engine.launch.as_ref().filter(|_| engine.state == EngineState::Running)?;
        let requests = engine.telemetry.latest(|h| h.active_requests).filter(|&n| n > 0)?;
        Some(Request::ConfirmLoad {
            running: launch.model_name.clone(),
            next: self.selected()?.source.display_name(),
            requests,
        })
    }

    pub fn connection(&self, engine: &EngineSnapshot) -> Option<Connection> {
        let launch = engine.launch.as_ref().filter(|_| engine.state == EngineState::Running)?;
        let name = engine.telemetry.latest(|h| h.model.clone());
        Some(Connection::new(launch, name.as_deref()))
    }

    fn copied(&self, what: Copied) -> Option<String> {
        let engine = self.snapshot();
        match what {
            Copied::OpenAi => Some(self.connection(&engine)?.openai),
            Copied::Anthropic => Some(self.connection(&engine)?.anthropic),
            Copied::ClaudeCode => Some(self.connection(&engine)?.claude_code),
            Copied::Command => self.command_preview().ok(),
            Copied::Model => Some(self.selected()?.source.value().to_owned()),
            Copied::Log => Some(engine.log.join("\n")),
        }
    }

    /// Open Advanced if something in it needs attention.
    fn reveal_problems(&mut self) {
        let blocked = self.selected().is_some_and(|m| m.options.offline && self.absent(m));
        if blocked || Field::ADVANCED.iter().any(|&field| self.field_problem(field).is_some()) {
            self.advanced = true;
        }
    }

    fn watch_disk(&self) {
        self.disk.watch(self.settings.models.iter().map(|m| m.source.clone()).collect());
    }

    /// Stop the engine and wait for it. Call this before the process exits.
    pub fn quit(&mut self) {
        self.keep_peak();
        self.engine.quit();
    }

    fn edit(&mut self, change: impl FnOnce(&mut ServeOptions)) {
        if let Some(index) = self.settings.selected_index() {
            change(&mut self.settings.models[index].options);
            self.save();
        }
    }

    fn save(&mut self) {
        if let Err(e) = self.store.save(&self.settings) {
            self.notice = Some(format!("Could not save settings: {e}"));
        }
    }

    fn choose_engine(&mut self, path: &Path) -> Option<Request> {
        if !is_executable(path) {
            self.notice = Some(format!("{} is not an executable file.", path.display()));
            return None;
        }
        self.settings.engine_path = Some(path.to_path_buf());
        self.save();
        let model = self.waiting.take()?;
        self.launch(&model)
    }

    fn launch(&mut self, model: &str) -> Option<Request> {
        let entry = &self.settings.models[self.settings.index_of(model)?];
        let command = match entry.options.command(model) {
            Ok(command) => command,
            Err(e) => {
                self.notice = Some(e);
                return None;
            }
        };
        let Some(program) = self.engine_path() else {
            self.waiting = Some(model.to_owned());
            return Some(Request::PickEngine);
        };
        self.waiting = None;
        self.tab = Tab::Activity;
        self.connecting = false;
        self.trials.clear();
        self.engine.load(LaunchSpec {
            program,
            args: command.args,
            host: command.host,
            port: command.port,
            model: model.to_owned(),
            model_name: entry.source.display_name(),
        });
        None
    }
}

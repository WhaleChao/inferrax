//! The main window and its dialogs as data: which controls they have, where they are and what
//! they do.

use crate::activity::Support;
use crate::app::{Action, App, Available, Copied, Field, Request, Sheet, Tab};
use crate::args::{DraftMode, health_authority, parse_port};
use crate::cg::{text_width, wrapped_lines};
use crate::chart::{self, Lit};
use crate::disk::Presence;
use crate::engine::{EngineSnapshot, EngineState, is_message};
use crate::format;
use crate::geometry::Rect;
use crate::library::{Client, HUB_MODELS, ModelEntry, ModelSource};
use crate::telemetry::{Metric, Telemetry};
use crate::trial::Trial;
use std::time::Duration;

pub const DEFAULT_SIZE: (f64, f64) = (1040.0, 720.0);
pub const MIN_SIZE: (f64, f64) = (880.0, 620.0);
/// The page is what the sidebar and the toolbar leave of the window. The user can move the sidebar's
/// edge, but not further than the smallest page.
pub const DEFAULT_PAGE: (f64, f64) = (788.0, 668.0);
pub const MIN_PAGE: (f64, f64) = (620.0, 568.0);
/// Parents of the controls that AppKit places itself. Their frames are empty.
pub const SIDEBAR: &str = "sidebar";
pub const TOOLBAR: &str = "toolbar";
/// Strokes in the meter of a load.
pub const PROGRESS_STROKES: usize = 40;
/// Strokes in the meter that compares a load with what this Mac has.
pub const ROOM_STROKES: usize = 64;

/// Room around the content of the page.
const LEFT: f64 = 28.0;
const RIGHT: f64 = 28.0;
const BOTTOM: f64 = 26.0;
const TOP: f64 = 16.0;
const BUTTON: f64 = 30.0;
/// The button that loads a model on its page.
const BIG_BUTTON: f64 = 40.0;
/// Form rows wider than this are hard to read across.
const FORM_WIDTH: f64 = 760.0;
const FORM_FIELD: f64 = 236.0;
/// Width of a fixed-width character at the size the bridge uses, and height of a line.
const MONO: (f64, f64) = (7.35, 16.0);
const LINE: f64 = 17.0;
const MEMORY: f64 = 43.0;

/// The numbers are part of the bridge interface.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Label = 0,
    /// A search field if it has a symbol.
    Text = 1,
    Popup = 2,
    Switch = 3,
    Button = 4,
    /// `placeholder` is the menu of the selected item. See `Page::list_menu`.
    List = 5,
    /// `placeholder` is the text to find in it, and the only option is the place of the match to
    /// show. `selected` is 1 if long lines wrap.
    Log = 6,
    /// `selected` is 1 if the pointer reads values from it.
    Canvas = 7,
    Tabs = 8,
    /// Takes files that are dropped on it.
    Drop = 9,
    /// Holds the controls that name it as their parent. `selected` is the height of its content.
    Scroll = 10,
    /// Backgrounds. Other controls may lie on top of them.
    Group = 11,
    Line = 12,
    /// An item of the menu bar.
    Menu = 13,
    /// A bar that floats above the page and holds the controls that name it as their parent.
    /// `selected` is its height.
    Float = 14,
}

impl Kind {
    pub fn is_background(self) -> bool {
        matches!(self, Self::Group | Self::Line | Self::Menu | Self::Drop | Self::Float)
    }
}

/// How a control looks. The numbers are part of the bridge interface.
#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Style {
    #[default]
    Body = 0,
    /// Quieter text.
    Secondary = 1,
    Caption = 2,
    Heading = 3,
    Title = 4,
    /// Fixed-width text on one line, or wrapped.
    Mono = 5,
    MonoWrapped = 6,
    /// Centred text of an empty screen.
    EmptyTitle = 7,
    EmptyText = 8,
    /// Status colours, for text and for the tint of a group.
    Good = 9,
    Busy = 10,
    Bad = 11,
    Quiet = 12,
    /// The one button to press next, and other things in the colour of the logo.
    Primary = 13,
    /// A button that shows only its symbol.
    Icon = 14,
    /// Buttons without a background: small, and with a symbol in front.
    Link = 15,
    Plain = 16,
    /// The largest text of a page.
    Headline = 17,
}

/// One control. Frames are measured from the top left of the page, or of the parent.
#[derive(Clone, Debug, PartialEq)]
pub struct Control {
    pub id: String,
    pub kind: Kind,
    pub style: Style,
    pub frame: Rect,
    /// The scroll area that contains this control, [`SIDEBAR`] or [`TOOLBAR`]. Empty for the page
    /// itself.
    pub parent: String,
    /// Name for VoiceOver.
    pub label: String,
    /// Shown text, or the title of a button.
    pub value: String,
    pub placeholder: String,
    /// Name of an SF Symbol.
    pub symbol: String,
    pub tip: String,
    /// Items of a list, a pop-up or tabs. A list item is made by [`row`] or [`header`].
    pub options: Vec<String>,
    /// Selected item, or 1 for a switch that is on. -1 means none.
    pub selected: i64,
    pub enabled: bool,
    /// Changes when a canvas has to be drawn again.
    pub revision: u64,
}

impl Control {
    pub fn new(id: &str, kind: Kind, frame: Rect, label: &str, value: impl Into<String>) -> Self {
        Self {
            id: id.to_owned(),
            kind,
            style: Style::Body,
            frame,
            parent: String::new(),
            label: label.to_owned(),
            value: value.into(),
            placeholder: String::new(),
            symbol: String::new(),
            tip: String::new(),
            options: Vec::new(),
            selected: -1,
            enabled: true,
            revision: 0,
        }
    }

    fn text(id: &str, style: Style, frame: Rect, value: impl Into<String>) -> Self {
        let value = value.into();
        let mut label = Self::new(id, Kind::Label, frame, &value, value.clone());
        label.style = style;
        label
    }

    pub fn button(id: &str, frame: Rect, title: &str) -> Self {
        Self::new(id, Kind::Button, frame, title, title)
    }

    fn icon(id: &str, frame: Rect, symbol: &str, name: &str) -> Self {
        let mut icon = Self::new(id, Kind::Button, frame, name, "");
        icon.style = Style::Icon;
        icon.symbol = symbol.to_owned();
        icon.tip = name.to_owned();
        icon
    }

    fn background(id: &str, kind: Kind, style: Style, frame: Rect) -> Self {
        Self::new(id, kind, frame, "", "").styled(style)
    }

    pub fn styled(mut self, style: Style) -> Self {
        self.style = style;
        self
    }

    pub fn enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    fn within(mut self, parent: &str) -> Self {
        self.parent = parent.to_owned();
        self
    }

    /// Let a label use several lines.
    pub fn wrapped(mut self) -> Self {
        self.selected = 1;
        self
    }

    fn tip(mut self, tip: &str) -> Self {
        self.tip = tip.to_owned();
        self
    }

    fn symbol(mut self, symbol: &str) -> Self {
        self.symbol = symbol.to_owned();
        self
    }

    fn items(mut self, options: Vec<String>, selected: Option<usize>) -> Self {
        self.options = options;
        self.selected = selected.map_or(-1, |i| i as i64);
        self
    }
}

/// A list item with a name, a note under it, the style of its status dot, if it has one, and the
/// value that a click on it sends. Its place in the list can change at any time.
fn row(name: &str, note: &str, dot: Option<Style>, value: &str) -> String {
    let dot = dot.map_or_else(String::new, |style| (style as i32).to_string());
    [name, note, &dot, value].join("\u{1e}")
}

/// A list item that names the group below it and cannot be selected.
fn header(name: &str) -> String {
    format!("\u{1d}{name}")
}

/// What a field is for, in the order of the form.
struct Entry {
    id: &'static str,
    field: Field,
    name: &'static str,
    hint: &'static str,
    /// The value the engine uses when the field is empty.
    default: &'static str,
    flag: &'static str,
}

const fn entry(
    id: &'static str,
    field: Field,
    name: &'static str,
    hint: &'static str,
    default: &'static str,
    flag: &'static str,
) -> Entry {
    Entry { id, field, name, hint, default, flag }
}

/// What most people change. The rest is under Advanced.
const ANSWERS: [Entry; 3] = [
    entry("context_length", Field::ContextLength, "Context length", "Longest conversation, in tokens", "Model maximum", "--max-model-len"),
    entry("thinking", Field::Thinking, "Thinking", "How much the model reasons before it answers", "Default", "--thinking"),
    entry("concurrency", Field::Concurrency, "Requests at once", "More requests wait their turn", "8", "--cc"),
];
const WEIGHTS: [Entry; 3] = [
    entry("quantization", Field::Quantization, "Weight format", "Smaller formats use less memory", "As packaged", "--quant"),
    entry("kv_cache", Field::KvCache, "Context precision", "int8 halves the memory a long context needs", "Default (fp16)", "--kv-cache"),
    entry("expert_cap", Field::ExpertCap, "Expert cache", "Memory for mixture-of-experts weights, such as 16g", "Automatic", "--expert-cap"),
];
const SERVER: [Entry; 2] = [
    entry("host", Field::Host, "Address", "Use 0.0.0.0 to allow other computers to connect", "127.0.0.1", "--host"),
    entry("port", Field::Port, "Port", "Where programs reach the model", "11559", "--port"),
];
const DRAFT_MODEL: Entry = entry(
    "draft_model", Field::DraftModel, "Draft model", "Folder, .rax file or org/repo", "org/repo", "--draft",
);
const CACHES: [Entry; 2] = [
    entry("prefix_cache_entries", Field::PrefixCacheEntries, "Prompts kept in memory", "Repeated prompt starts are answered faster", "1", "--prefix-cache-entries"),
    entry("prefix_cache_disk", Field::PrefixCacheDisk, "Prompt cache on disk", "Largest size, such as 32g. 0 turns it off", "32g", "--prefix-cache-disk-size"),
];
const EXTRA: Entry = entry(
    "extra", Field::Extra, "Extra arguments", "Added after all others", "--token-budget 16k", "",
);

/// Context lengths to pick from, as the engine takes them and as they are shown.
const CONTEXTS: [(&str, &str); 3] = [("8k", "8,192 tokens"), ("32k", "32,768 tokens"), ("128k", "131,072 tokens")];

const DRAFT_MODES: [(DraftMode, &str); 3] = [
    (DraftMode::EngineDefault, "Automatic"),
    (DraftMode::Off, "Off"),
    (DraftMode::Custom, "Custom model"),
];

const TABS: [(Tab, &str); 3] = [(Tab::Activity, "Overview"), (Tab::Settings, "Settings"), (Tab::Log, "Log")];

const CLIENTS: [(Client, &str); 3] = [
    (Client::ClaudeCode, "Claude Code"),
    (Client::OpenAi, "OpenAI apps"),
    (Client::Anthropic, "Anthropic apps"),
];

const SETTINGS_CHANGED: &str = "The settings changed after this model was loaded.";

/// How the controls for a kind of app are named.
fn client_id(client: Client) -> &'static str {
    match client {
        Client::ClaudeCode => "claude_code",
        Client::OpenAi => "openai",
        Client::Anthropic => "anthropic",
    }
}

fn entries() -> impl Iterator<Item = &'static Entry> {
    ANSWERS.iter().chain(&WEIGHTS).chain(&SERVER).chain([&DRAFT_MODEL]).chain(&CACHES).chain([&EXTRA])
}

/// How a pop-up shows one of the engine's fixed values.
fn choice_name(field: Field, choice: &str) -> String {
    match (field, choice) {
        (Field::Thinking, "xhigh") => "Extra high".to_owned(),
        (Field::Thinking, choice) => {
            let mut chars = choice.chars();
            chars.next().map_or_else(String::new, |first| first.to_uppercase().chain(chars).collect())
        }
        _ => choice.to_owned(),
    }
}

pub fn chart_id(metric: Metric) -> &'static str {
    match metric {
        Metric::TokensPerSecond => "chart.tokens_per_second",
        Metric::TimeToFirstToken => "chart.time_to_first_token",
        Metric::Memory => "chart.memory",
        Metric::ActiveRequests => "chart.active_requests",
        Metric::TokenUsage => "chart.token_usage",
    }
}

pub fn chart_metric(id: &str) -> Option<Metric> {
    Metric::ALL.into_iter().find(|&m| chart_id(m) == id)
}

/// A number that differs whenever the history does.
fn revision(telemetry: &Telemetry) -> u64 {
    let stale = u64::from(telemetry.stale());
    telemetry.samples().back().map_or(0, |s| {
        s.at.to_bits().wrapping_mul(31).wrapping_add(telemetry.samples().len() as u64) ^ stale
    })
}

/// Which strokes of the meter of the current load are lit.
pub fn progress_lit(app: &App, engine: &EngineSnapshot) -> Lit {
    match app.progress(engine).and_then(|p| p.share) {
        Some(share) => Lit::Share(share),
        None => Lit::Moving(app.ticks()),
    }
}

/// What a load needs next to what this Mac has: the download and the free disk space, or the memory
/// that the model used last time.
#[derive(Clone, Debug, PartialEq)]
pub struct Room {
    title: &'static str,
    text: String,
    name: &'static str,
    value: String,
    /// From 0 to 1, or more if it does not fit.
    pub share: f64,
    /// Whether there may not be enough.
    pub short: bool,
}

/// `None` if one of the two figures is not known. The size of a model says little about the memory
/// it needs, because the engine loads experts on demand. So this never guesses from it.
pub fn room(app: &App) -> Option<Room> {
    let model = app.selected()?;
    let done = match app.presence(&model.source)? {
        Presence::Remote => 0,
        Presence::Partial { bytes, .. } => bytes,
        Presence::Missing => return None,
        Presence::OnDisk(_) => {
            let used = model.memory_peak?;
            let installed = Some(app.memory()).filter(|&bytes| bytes > 0)?;
            return Some(Room {
                title: "Memory",
                text: "The most it used the last time it ran. Settings and long conversations change this.".to_owned(),
                name: "Highest last time",
                value: format::memory_of(used, installed),
                share: used as f64 / installed as f64,
                short: false,
            });
        }
    };
    let needed = app.download_size(&model.source)?.checked_sub(done)?;
    let free = app.disk_free()?;
    let short = needed > free;
    Some(Room {
        title: if short { "The download may not fit on this disk" } else { "Fits on this disk" },
        text: if short {
            "Make some room first. Otherwise the download can stop before it is complete.".to_owned()
        } else {
            format!("{} stays free after the download.", format::disk_size(free - needed))
        },
        name: "Download",
        value: format!("{} of {} free", format::disk_size(needed), format::disk_size(free)),
        share: needed as f64 / free.max(1) as f64,
        short,
    })
}

/// How one model in the list is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Status {
    Idle,
    /// Starts once another model has stopped.
    Waiting,
    Loading,
    Ready,
    Answering,
    NotResponding,
    Stopping,
    Failed,
}

impl Status {
    fn of(model: &str, engine: &EngineSnapshot) -> Self {
        if engine.next.as_deref() == Some(model) {
            return Self::Waiting;
        }
        if engine.launch.as_ref().is_none_or(|l| l.model != model) {
            return Self::Idle;
        }
        match engine.state {
            EngineState::Stopped => Self::Idle,
            EngineState::Loading => Self::Loading,
            EngineState::Running if engine.telemetry.stale() => Self::NotResponding,
            EngineState::Running if engine.telemetry.latest(|h| h.active_requests).unwrap_or(0) > 0 => Self::Answering,
            EngineState::Running => Self::Ready,
            EngineState::Stopping => Self::Stopping,
            EngineState::Failed => Self::Failed,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Idle => "Not loaded",
            Self::Waiting => "Waiting",
            Self::Loading => "Loading",
            Self::Ready => "Ready",
            Self::Answering => "Answering",
            Self::NotResponding => "Not responding",
            Self::Stopping => "Stopping",
            Self::Failed => "Stopped with an error",
        }
    }

    fn style(self) -> Style {
        match self {
            Self::Idle => Style::Quiet,
            Self::Ready | Self::Answering => Style::Good,
            Self::Failed => Style::Bad,
            _ => Style::Busy,
        }
    }

    fn is_running(self) -> bool {
        matches!(self, Self::Ready | Self::Answering | Self::NotResponding)
    }
}

/// One line of the model list.
enum Item {
    Header(&'static str),
    /// Place of the model in the settings.
    Model(usize),
}

/// The model list from top to bottom, grouped by whether loading needs a download.
fn list_items(app: &App) -> Vec<Item> {
    let absent = |m: &ModelEntry| matches!(app.presence(&m.source), Some(Presence::Remote | Presence::Partial { .. }));
    let mut items = Vec::new();
    for (title, group) in [("On this Mac", false), ("Not downloaded", true)] {
        let models = app.settings().models.iter().enumerate();
        let mut models = models.filter(|(_, m)| absent(m) == group).map(|(i, _)| Item::Model(i)).peekable();
        if models.peek().is_some() {
            items.push(Item::Header(title));
            items.extend(models);
        }
    }
    items
}

/// What the page is about: its model, tab, title and boxes. Values that change while it is shown are
/// not part of it, so only a different page fades in.
pub fn scene(app: &App, controls: &[Control]) -> Vec<String> {
    let model = app.selected().map_or("", |m| m.source.value());
    let mut scene = vec![format!("{:?}", app.tab()), model.to_owned()];
    scene.extend(controls.iter().filter(|c| c.id == "page.title").map(|c| c.value.clone()));
    scene.extend(controls.iter().filter(|c| c.id.ends_with(".box")).map(|c| c.id.clone()));
    scene
}

/// All controls for the current state, laid out for a page of `size`.
pub fn controls(app: &App, engine: &EngineSnapshot, size: (f64, f64)) -> Vec<Control> {
    let (width, height) = (size.0.max(MIN_PAGE.0), size.1.max(MIN_PAGE.1));
    let mut page = Page {
        app,
        engine,
        available: app.available(engine),
        out: Vec::new(),
    };
    page.sidebar();
    let area = Rect::new(LEFT, 0.0, width - LEFT - RIGHT, height);
    match app.selected() {
        Some(model) => page.model(model, area),
        None => page.no_model(area),
    }
    page.out
}

fn button_width(title: &str) -> f64 {
    text_width(title, 13.0, true) + 30.0
}

fn text_height(text: &str, width: f64) -> f64 {
    wrapped_lines(text, 13.0, false, width - 6.0) as f64 * LINE
}

fn caption_height(text: &str, width: f64) -> f64 {
    wrapped_lines(text, 11.0, false, width - 6.0).min(6) as f64 * 15.0
}

/// Lines that fixed-width text takes. Never too few.
fn mono_lines(text: &str, width: f64) -> usize {
    let per_line = (width / MONO.0).floor().max(8.0) as usize;
    let (mut lines, mut used) = (1, 0);
    for word in text.split(' ') {
        let length = word.chars().count();
        if used > 0 {
            if used + 1 + length > per_line {
                lines += 1;
                used = 0;
            } else {
                used += 1;
            }
        }
        used += length;
        if length > per_line {
            // It is broken at a dash or slash, which can leave some room.
            lines += 1;
        }
        while used > per_line {
            lines += 1;
            used -= per_line;
        }
    }
    lines
}

struct Page<'a> {
    app: &'a App,
    engine: &'a EngineSnapshot,
    available: Available,
    out: Vec<Control>,
}

impl<'a> Page<'a> {
    fn put(&mut self, control: Control) {
        self.out.push(control);
    }

    /// Buttons from left to right. Returns the right edge.
    fn buttons(&mut self, mut x: f64, y: f64, buttons: &[(&str, &str, Style)]) -> f64 {
        for &(id, title, style) in buttons {
            let width = button_width(title);
            self.put(Control::button(id, Rect::new(x, y, width, BUTTON), title).styled(style));
            x += width + 10.0;
        }
        x - 10.0
    }

    /// The title of a page and a sentence below it. Returns the bottom edge.
    fn heading(&mut self, area: Rect, title: &str, text: &str) -> f64 {
        self.put(Control::text("page.title", Style::Headline, Rect::new(area.x, area.y, area.w, 30.0), title));
        let width = area.w.min(580.0);
        let height = text_height(text, width);
        self.put(Control::text("page.text", Style::Secondary, Rect::new(area.x, area.y + 36.0, width, height), text).wrapped());
        area.y + 36.0 + height
    }

    fn sidebar(&mut self) {
        let (app, engine) = (self.app, self.engine);
        let models = &app.settings().models;
        let items = list_items(app);
        let selected = app.settings().selected_index();
        let place = items.iter().position(|item| matches!(item, Item::Model(i) if Some(*i) == selected));
        let rows = items
            .iter()
            .map(|item| match item {
                Item::Header(title) => header(title),
                Item::Model(i) => {
                    let model = &models[*i];
                    let status = Status::of(model.source.value(), engine);
                    let note = match status {
                        Status::Idle => self.presence_note(&model.source),
                        Status::Loading if self.downloading() => "Downloading".to_owned(),
                        status => status.label().to_owned(),
                    };
                    row(&model.source.display_name(), &note, (status != Status::Idle).then(|| status.style()), model.source.value())
                }
            })
            .collect();
        let mut list = Control::new("models", Kind::List, Rect::default(), "Models", "").items(rows, place).within(SIDEBAR);
        list.placeholder = self.list_menu();
        self.put(list);
        let add = Control::button("start_adding", Rect::default(), "Add Model").styled(Style::Plain).symbol("plus");
        self.put(add.within(SIDEBAR));
    }

    /// What a right click on the selected model offers. Each item has the event it sends, its title
    /// and whether it can be used. An empty item is a line.
    fn list_menu(&self) -> String {
        let Some(model) = self.app.selected() else {
            return String::new();
        };
        let status = Status::of(model.source.value(), self.engine);
        let presence = self.app.presence(&model.source);
        let load = match presence {
            _ if status == Status::Failed => "Try Again",
            Some(Presence::Remote) => "Download and Load",
            Some(Presence::Partial { .. }) => "Continue Download",
            _ => "Load",
        };
        let mut items = Vec::new();
        if matches!(status, Status::Idle | Status::Failed) {
            items.push(("load", load, self.available.load));
        } else if !matches!(status, Status::Waiting | Status::Stopping) {
            if self.needs_reload(status) {
                items.push(("load", "Reload", true));
            }
            items.push(("unload", "Stop", self.available.unload));
        }
        if !items.is_empty() {
            items.push(("", "", false));
        }
        let here = matches!(presence, Some(Presence::OnDisk(_) | Presence::Partial { .. }));
        items.extend([
            ("copy.model", "Copy Name", true),
            ("show_in_finder", "Show in Finder", here),
            ("", "", false),
            ("ask_remove", "Remove from List…", self.available.remove),
        ]);
        let encode = |(id, title, enabled): (&str, &str, bool)| {
            if id.is_empty() { String::new() } else { [id, title, if enabled { "1" } else { "0" }].join("\u{1e}") }
        };
        items.into_iter().map(encode).collect::<Vec<_>>().join("\u{1f}")
    }

    /// Whether the current load is still fetching files.
    fn downloading(&self) -> bool {
        self.app.progress(self.engine).is_some_and(|p| p.downloading)
    }

    /// A few words for the list.
    fn presence_note(&self, source: &ModelSource) -> String {
        match self.app.presence(source) {
            None | Some(Presence::Remote) => self.app.download_size(source).map_or_else(|| source.origin(), format::disk_size),
            Some(Presence::OnDisk(bytes)) => format::disk_size(bytes),
            Some(Presence::Partial { bytes, .. }) => match self.app.download_size(source) {
                Some(total) => format!("{} of {}", format::disk_size(bytes), format::disk_size(total)),
                None => "Partly downloaded".into(),
            },
            Some(Presence::Missing) => "Files are missing".into(),
        }
    }

    fn no_model(&mut self, area: Rect) {
        let y = self.banners(None, Rect::new(area.x, area.y + 14.0, area.w, 0.0));
        let area = Rect::new(area.x, y, area.w, area.bottom() - y);
        let text = "Drop a model folder or a .rax file on this window, or type the name of a Hugging Face repository.";
        let y = self.empty(area, "Add your first model", text, 18.0 + BIG_BUTTON);
        let width = text_width("Add Model", 15.0, true) + 48.0;
        let frame = Rect::new(area.mid_x() - width / 2.0, y, width, BIG_BUTTON);
        self.put(Control::button("add_first", frame, "Add Model").styled(Style::Primary));
    }

    fn model(&mut self, model: &'a ModelEntry, area: Rect) {
        let status = Status::of(model.source.value(), self.engine);
        self.toolbar(model, status);
        let y = self.banners(Some(status), Rect::new(area.x, area.y + TOP, area.w, 0.0));
        let body = Rect::new(area.x, y, area.w, area.bottom() - BOTTOM - y);
        match self.app.tab() {
            Tab::Activity => self.overview(model, status, body),
            Tab::Settings => {
                let reload = self.needs_reload(status);
                // The form reaches the window's right edge, so its scroll bar does not cover a field.
                let form = Rect::new(area.x, y, area.w + RIGHT, area.bottom() - y);
                // The last row can be scrolled above the bar.
                self.settings(model, form, if reload { 62.0 } else { 0.0 });
                if reload {
                    self.reload_bar(area);
                }
            }
            Tab::Log => self.log(model, body),
        }
    }

    /// Name and state are the title of the window. The tabs and the main button are next to it.
    fn toolbar(&mut self, model: &ModelEntry, status: Status) {
        let (id, title, enabled) = match status {
            Status::Loading | Status::Ready | Status::Answering | Status::NotResponding => {
                ("unload", "Stop", self.available.unload)
            }
            Status::Waiting | Status::Stopping => ("unload", "Stop", false),
            Status::Failed => ("load", "Try Again", self.available.load),
            Status::Idle => ("load", "Load", self.available.load),
        };
        // With a free port to offer, that is the button to press.
        let primary = id == "load" && self.available.use_port.is_none();
        let style = if primary { Style::Primary } else { Style::Body };
        // On the overview the page has this button, next to what it is going to do.
        if self.app.tab() != Tab::Activity || !matches!(status, Status::Idle | Status::Failed) {
            let button = Control::button(id, Rect::default(), title).styled(style).enabled(enabled);
            self.put(button.within(TOOLBAR));
        }
        let names = TABS.iter().map(|(_, name)| (*name).to_owned()).collect();
        let selected = TABS.iter().position(|(tab, _)| *tab == self.app.tab());
        self.put(Control::new("tab", Kind::Tabs, Rect::default(), "View", "").items(names, selected).within(TOOLBAR));
        let name = Control::text("model", Style::Title, Rect::default(), model.source.display_name());
        self.put(name.within(TOOLBAR));
        let state = Control::text("state", status.style(), Rect::default(), self.status_text(model, status));
        self.put(state.within(TOOLBAR));
    }

    fn status_text(&self, model: &ModelEntry, status: Status) -> String {
        let engine = self.engine;
        match (status, &engine.launch) {
            (Status::Idle, _) if self.app.presence(&model.source) == Some(Presence::Missing) => "Files are missing".to_owned(),
            (Status::Waiting, Some(launch)) => format!("Starts when {} has stopped", launch.model_name),
            (Status::Loading, _) if self.downloading() => "Downloading".to_owned(),
            (Status::Answering, _) => match engine.telemetry.latest(|h| h.active_requests) {
                Some(1) => "Answering 1 request".to_owned(),
                n => format!("Answering {} requests", format::count(n)),
            },
            _ => status.label().to_owned(),
        }
    }

    fn needs_reload(&self, status: Status) -> bool {
        (status.is_running() || status == Status::Loading) && self.available.load
    }

    fn reload_banner(&mut self, area: Rect) -> f64 {
        self.banner("message", Style::Primary, SETTINGS_CHANGED, &[("load", "Reload".into())], area)
    }

    /// The same above the form, where it does not push the fields around.
    fn reload_bar(&mut self, area: Rect) {
        const HEIGHT: f64 = 44.0;
        const ID: &str = "reload.box";
        let (text, button) = (text_width(SETTINGS_CHANGED, 13.0, false) + 4.0, button_width("Reload"));
        let width = 18.0 + text + 14.0 + button + 7.0;
        let frame = Rect::new((area.mid_x() - width / 2.0).floor(), area.bottom() - 18.0 - HEIGHT, width, HEIGHT);
        let mut bar = Control::background(ID, Kind::Float, Style::Body, frame);
        bar.selected = HEIGHT as i64;
        self.put(bar);
        self.put(Control::text("reload.text", Style::Body, Rect::new(18.0, 13.0, text, LINE), SETTINGS_CHANGED).within(ID));
        let frame = Rect::new(width - 7.0 - button, 7.0, button, BUTTON);
        self.put(Control::button("reload", frame, "Reload").styled(Style::Primary).within(ID));
    }

    /// Everything that needs attention. Returns where the content can start.
    fn banners(&mut self, status: Option<Status>, area: Rect) -> f64 {
        let app = self.app;
        let mut y = area.y;
        let at = |y| Rect::new(area.x, y, area.w, 0.0);
        // While a dialog is open, it shows this.
        if let Some(notice) = app.notice().filter(|_| app.sheet().is_none()) {
            y = self.banner("notice", Style::Busy, notice, &[("dismiss", "Dismiss".into())], at(y)) + 12.0;
        }
        if app.engine_path().is_none() {
            let text = "The Inferrax engine was not found. Choose the inferrax program to load models.";
            y = self.banner("engine", Style::Busy, text, &[("choose_engine.banner", "Choose…".into())], at(y)) + 12.0;
        }
        let Some(status) = status else {
            return y;
        };
        let settings = app.tab() == Tab::Settings;
        if let Some(problem) = app.argument_problem() {
            // On the settings tab the field itself shows this.
            if !(settings && entries().any(|e| app.field_problem(e.field).is_some())) {
                y = self.banner("message", Style::Busy, &problem, &[("open_settings", "Open Settings".into())], at(y)) + 12.0;
            }
        } else if self.needs_reload(status) && !settings {
            y = self.reload_banner(at(y)) + 12.0;
        }
        y
    }

    /// Returns the bottom edge.
    fn banner(&mut self, id: &str, style: Style, text: &str, buttons: &[(&str, String)], area: Rect) -> f64 {
        let widths: Vec<f64> = buttons.iter().map(|(_, title)| button_width(title)).collect();
        let taken: f64 = widths.iter().map(|w| w + 8.0).sum();
        let width = area.w - 28.0 - taken - 8.0;
        // A long engine message stays readable in the log.
        let lines = wrapped_lines(text, 13.0, false, width - 6.0).min(5) as f64;
        let height = lines * LINE + 27.0;
        self.put(Control::background(&format!("{id}.box"), Kind::Group, style, Rect::new(area.x, area.y, area.w, height)));
        let frame = Rect::new(area.x + 14.0, area.y + 13.0, width, lines * LINE);
        self.put(Control::text(id, Style::Body, frame, text).wrapped());
        let mut x = area.right() - 8.0;
        for ((id, title), w) in buttons.iter().zip(widths).rev() {
            x -= w;
            self.put(Control::button(id, Rect::new(x, area.y + (height - 28.0) / 2.0, w, 28.0), title));
            x -= 8.0;
        }
        area.y + height
    }

    /// Centred text for a screen without data. Returns where a button can go below it.
    fn empty(&mut self, area: Rect, title: &str, text: &str, below: f64) -> f64 {
        let width = area.w.min(440.0);
        let lines = text_height(text, width);
        let height = 30.0 + 8.0 + lines + below;
        // A little above the middle looks centred.
        let y = area.y + ((area.h - height) * 0.42).max(0.0);
        let x = area.mid_x() - width / 2.0;
        self.put(Control::text("page.title", Style::EmptyTitle, Rect::new(x, y, width, 30.0), title));
        self.put(Control::text("page.text", Style::EmptyText, Rect::new(x, y + 38.0, width, lines), text).wrapped());
        y + 38.0 + lines + 18.0
    }

    fn overview(&mut self, model: &ModelEntry, status: Status, area: Rect) {
        match status {
            Status::Ready | Status::Answering | Status::NotResponding => {
                let telemetry = &self.engine.telemetry;
                let used = telemetry.latest(|h| h.total_requests) != Some(0) || status == Status::Answering;
                if status != Status::NotResponding && (self.app.connecting() || !used) {
                    self.connect(area, used);
                } else {
                    self.running(area, status == Status::NotResponding);
                }
            }
            Status::Loading | Status::Waiting | Status::Stopping => self.progress(model, status, area),
            Status::Failed => self.failed(model, area),
            Status::Idle => self.idle(model, area),
        }
    }

    fn idle(&mut self, model: &ModelEntry, area: Rect) {
        let (app, engine) = (self.app, self.engine);
        let options = &model.options;
        let presence = app.presence(&model.source);
        let absent = matches!(presence, Some(Presence::Remote | Presence::Partial { .. }));
        let (title, text) = match presence {
            Some(Presence::Missing) => (
                "The model is not where it was",
                "It was moved, renamed or deleted. Put it back, or remove it from the list and add it again.",
            ),
            _ if app.engine_path().is_none() => {
                ("The engine is missing", "Load asks you for the inferrax program first, then loads the model.")
            }
            _ if absent && options.offline => (
                "Not on this Mac",
                "\"Work offline\" is on in Settings, so the model cannot be downloaded. Turn it off to get the model.",
            ),
            Some(Presence::Remote) => (
                "Not downloaded yet",
                "Loading downloads it from Hugging Face first. You can stop at any time and continue later.",
            ),
            Some(Presence::Partial { .. }) => ("Partly downloaded", "Loading continues the download where it stopped."),
            _ => ("Ready to load", "Loading starts a server on this Mac that your apps can use."),
        };
        let mut y = self.heading(area, title, text) + 20.0;

        let total = app.download_size(&model.source);
        let room = room(app);
        let blocked = absent && options.offline;
        let (id, title, enabled) = match presence {
            Some(Presence::Missing) => ("ask_remove", "Remove from List…", self.available.remove),
            Some(Presence::Remote) if app.engine_path().is_some() => ("load", "Download and Load", self.available.load),
            Some(Presence::Partial { .. }) if app.engine_path().is_some() => ("load", "Continue Download", self.available.load),
            _ => ("load", "Load", self.available.load),
        };
        // It should not look like the obvious next step if it is likely to fail.
        let doubtful = id != "load" || blocked || room.as_ref().is_some_and(|r| r.short);
        let width = text_width(title, 15.0, true) + 48.0;
        let button = Control::button(id, Rect::new(area.x, y, width, BIG_BUTTON), title);
        self.put(button.styled(if doubtful { Style::Body } else { Style::Primary }).enabled(enabled));
        let note = match presence {
            Some(Presence::Missing) => None,
            Some(Presence::Remote) => total.map(|total| format!("{} download", format::disk_size(total))),
            Some(Presence::Partial { bytes, .. }) => total
                .and_then(|total| total.checked_sub(bytes))
                .map(|rest| format!("{} still to download", format::disk_size(rest))),
            _ => model.load_seconds.map(|s| format!("Took {} last time", format::duration(Duration::from_secs(s)))),
        };
        let x = area.x + width + 14.0;
        if blocked {
            let width = text_width("Change Settings", 12.0, false) + 4.0;
            let link = Rect::new(x, y + (BIG_BUTTON - 19.0) / 2.0, width, 19.0);
            self.put(Control::button("open_settings.offline", link, "Change Settings").styled(Style::Link));
        } else if let Some(note) = note {
            let frame = Rect::new(x, y + (BIG_BUTTON - LINE) / 2.0, area.right() - x, LINE);
            self.put(Control::text("load.note", Style::Secondary, frame, note));
        }
        y += BIG_BUTTON + 26.0;

        let other = engine
            .launch
            .as_ref()
            .filter(|_| matches!(engine.state, EngineState::Loading | EngineState::Running | EngineState::Stopping));
        if let Some(other) = other {
            let state = engine.state.label().to_lowercase();
            let text = format!("{} is {state}. Loading this model stops it first.", other.model_name);
            let mut buttons = Vec::new();
            if app.settings().index_of(&other.model).is_some() {
                buttons.push(("show_active", "Show Running Model".to_owned()));
            }
            y = self.banner("other", Style::Body, &text, &buttons, Rect::new(area.x, y, area.w, 0.0)) + 14.0;
        }

        if let Some(room) = room {
            let width = area.w.min(580.0);
            let height = text_height(&room.text, width);
            self.put(Control::text("room.title", Style::Heading, Rect::new(area.x, y, area.w, LINE), room.title));
            self.put(Control::text("room.text", Style::Secondary, Rect::new(area.x, y + 20.0, width, height), room.text).wrapped());
            y += 20.0 + height + 11.0;
            let mut meter = Control::new("room", Kind::Canvas, Rect::new(area.x, y, area.w, 20.0), room.title, room.value.clone());
            meter.revision = (room.share * 1_000.0) as u64 * 2 + u64::from(room.short);
            self.put(meter);
            y += 28.0;
            let width = (text_width(&room.value, 13.0, true) + 4.0).min(area.w / 2.0);
            self.put(Control::text("room.name", Style::Secondary, Rect::new(area.x, y, area.w - width - 12.0, LINE), room.name));
            self.put(Control::text("room.value", Style::Heading, Rect::new(area.right() - width, y, width, LINE), room.value));
            y += LINE + 26.0;
        }

        let total = total.map(format::disk_size);
        let mut rows = vec![("source", "Source", model.source.value().to_owned())];
        match presence {
            Some(Presence::OnDisk(bytes)) => rows.push(("size", "Size on disk", format::disk_size(bytes))),
            Some(Presence::Remote) => rows.extend(total.map(|total| ("size", "Download size", total))),
            Some(Presence::Partial { bytes, .. }) => {
                let bytes = format::disk_size(bytes);
                rows.push(("size", "Downloaded", total.map_or(bytes.clone(), |total| format!("{bytes} of {total}"))));
            }
            _ => {}
        }
        if let Ok(port) = parse_port(&options.port) {
            rows.push(("address", "Address", health_authority(options.host.trim(), port)));
        }
        let or = |text: &str, default: &str| if text.trim().is_empty() { default.to_owned() } else { text.trim().to_owned() };
        rows.push(("context", "Context length", or(&options.context_length, "Model maximum")));
        rows.push(("thinking", "Thinking", or(&choice_name(Field::Thinking, &options.thinking), "Default")));
        const ROW: f64 = 38.0;
        const PAD: f64 = 14.0;
        const TITLE: f64 = 25.0;
        // In a small window the last ones are left out. They are in the settings as well.
        rows.truncate(((area.bottom() - y - TITLE) / ROW).floor().max(0.0) as usize);
        if rows.is_empty() {
            return;
        }
        let width = text_width("Change Settings", 12.0, false) + 4.0;
        self.put(Control::text("info.title", Style::Heading, Rect::new(area.x, y, area.w - width - 12.0, LINE), "Loads with"));
        let link = Rect::new(area.right() - width, y - 1.0, width, 19.0);
        self.put(Control::button("open_settings.info", link, "Change Settings").styled(Style::Link));
        y += TITLE;
        let height = rows.len() as f64 * ROW;
        self.put(Control::background("info.box", Kind::Group, Style::Body, Rect::new(area.x, y, area.w, height)));
        for (i, (id, name, value)) in rows.into_iter().enumerate() {
            let (x, inner) = (area.x + PAD, area.w - 2.0 * PAD);
            if i > 0 {
                self.put(Control::background(&format!("info.{id}.line"), Kind::Line, Style::Body, Rect::new(x, y, inner, 1.0)));
            }
            self.put(Control::text(&format!("info.{id}.label"), Style::Body, Rect::new(x, y + 11.0, 150.0, LINE), name));
            let frame = Rect::new(x + 160.0, y + 11.0, inner - 160.0, LINE);
            self.put(Control::text(&format!("info.{id}"), Style::Secondary, frame, value.clone()).tip(&value));
            y += ROW;
        }
    }

    fn progress(&mut self, model: &ModelEntry, status: Status, area: Rect) {
        let (app, engine) = (self.app, self.engine);
        let name = model.source.display_name();
        let progress = app.progress(engine).filter(|_| status == Status::Loading);
        let (title, text) = match (status, &progress) {
            (Status::Loading, Some(p)) if p.downloading => (
                format!("Downloading {name}"),
                "It loads by itself when the download is complete. You can stop and continue later.".to_owned(),
            ),
            (Status::Loading, _) => (
                format!("Loading {name}"),
                if app.settings().show_notch {
                    "You can close this window. The top of the screen shows when the model is ready.".to_owned()
                } else {
                    "You can close this window. Loading continues.".to_owned()
                },
            ),
            (Status::Waiting, _) => {
                let other = engine.launch.as_ref().map_or("the other model", |l| &l.model_name);
                (format!("Stopping {other}"), format!("{name} loads next."))
            }
            _ => (format!("Stopping {name}"), "Open requests are cancelled.".to_owned()),
        };
        let top = area.y + ((area.h - 190.0) * 0.4).max(0.0);
        let y = self.heading(Rect::new(area.x, top, area.w, 0.0), &title, &text) + 26.0;
        let (value, note) = progress.map_or_else(Default::default, |p| (format!("{} {}", p.value, p.unit), p.note));
        let spoken = [value.as_str(), &note].into_iter().filter(|t| !t.is_empty()).collect::<Vec<_>>().join(", ");
        let mut meter = Control::new("progress", Kind::Canvas, Rect::new(area.x, y, area.w, 34.0), &title, spoken);
        meter.revision = match progress_lit(app, engine) {
            Lit::Share(share) => (share * PROGRESS_STROKES as f64).round() as u64,
            Lit::Moving(step) => 1_000 + step,
        };
        self.put(meter);
        if !value.is_empty() {
            let half = area.w / 2.0 - 8.0;
            self.put(Control::text("progress.value", Style::Heading, Rect::new(area.x, y + 46.0, half, LINE), value));
            let width = (text_width(&note, 13.0, false) + 4.0).min(half);
            if !note.is_empty() {
                self.put(Control::text("progress.note", Style::Secondary, Rect::new(area.right() - width, y + 46.0, width, LINE), note));
            }
        }
        let line = engine.log.iter().skip(1).rev().find(|line| is_message(line));
        if let (Status::Loading, Some(line)) = (status, line) {
            self.put(Control::text("progress.line", Style::Caption, Rect::new(area.x, y + 74.0, area.w, 15.0), line.trim()));
        }
    }

    fn failed(&mut self, model: &ModelEntry, area: Rect) {
        let (app, engine) = (self.app, self.engine);
        let Some(failure) = app.selected_failure(engine) else {
            return;
        };
        let port = self.available.use_port;
        let title = match (&engine.launch, port) {
            (Some(launch), Some(_)) => format!("Port {} is not available", launch.port),
            _ => format!("{} stopped", model.source.display_name()),
        };
        const PAD: f64 = 24.0;
        let inner = area.w - 2.0 * PAD;
        let mut text = failure.reason.clone();
        if let Some(port) = port {
            text += &format!(" Port {port} is free. Apps that you already connected will need the new address.");
        }
        // A long engine message stays readable below.
        let lines = text_height(&text, inner).min(6.0 * LINE);
        let height = PAD + 36.0 + lines + 18.0 + BUTTON + PAD;
        self.put(Control::background("failure.box", Kind::Group, Style::Bad, Rect::new(area.x, area.y, area.w, height)));
        let (x, y) = (area.x + PAD, area.y + PAD);
        self.put(Control::text("page.title", Style::Headline, Rect::new(x, y, inner, 30.0), title));
        self.put(Control::text("failure", Style::Body, Rect::new(x, y + 36.0, inner, lines), text).wrapped());
        let y = y + 36.0 + lines + 18.0;
        let settings = ("open_settings.failure", "Change Settings", Style::Body);
        match port.map(|port| format!("Use Port {port}")) {
            Some(title) => {
                self.buttons(x, y, &[("use_port", &title, Style::Primary), ("load", "Try Again", Style::Body), settings]);
            }
            None => {
                self.buttons(x, y, &[("load", "Try Again", Style::Primary), settings]);
            }
        }
        let load = self.available.load;
        if let Some(button) = self.out.iter_mut().find(|c| c.id == "load") {
            button.enabled = load;
        }

        // The first line is the command.
        let below = Rect::new(area.x, area.y + height + 20.0, area.w, area.h - height - 20.0);
        if engine.log.len() > 1 && below.h >= 90.0 {
            self.put(Control::text("log.title", Style::Heading, Rect::new(below.x, below.y, below.w, LINE), "What the engine said"));
            let lines: Vec<&str> = engine.log.iter().map(|line| line.trim_end()).collect();
            self.log_box(Rect::new(below.x, below.y + 26.0, below.w, below.h - 26.0), lines.join("\n"), "", 0, false);
        }
    }

    fn chart(&self, metric: Metric, frame: Rect) -> Control {
        let telemetry = &self.engine.telemetry;
        let value = chart::current(metric, telemetry);
        let mut control = Control::new(chart_id(metric), Kind::Canvas, frame, chart::title(metric), value);
        control.revision = revision(telemetry);
        control.selected = if metric == Metric::TokensPerSecond { 1 } else { -1 };
        control
    }

    /// How other programs reach the model, with everything needed to try it.
    fn connect(&mut self, area: Rect, used: bool) {
        let app = self.app;
        let Some(connection) = app.connection(self.engine) else {
            return;
        };
        let (title, text) = if used {
            ("Connect an app", "The model keeps running, and other apps stay connected.")
        } else {
            (
                "Ready for its first request",
                "Connect an app to start. Speed and usage show up here as soon as it sends something.",
            )
        };
        let top = self.heading(area, title, text) + 20.0;
        let (id, hint, line, copy) = match app.client() {
            Client::ClaudeCode => (
                "claude_code",
                "Paste this into Terminal. Claude Code starts with this model.",
                connection.claude_code,
                "Copy Command",
            ),
            Client::OpenAi => (
                "openai",
                "Use this as the base URL in an app that works with the OpenAI API.",
                connection.openai,
                "Copy Address",
            ),
            Client::Anthropic => (
                "anthropic",
                "Use this as the base URL in an app that works with the Anthropic API.",
                connection.anthropic,
                "Copy Address",
            ),
        };
        const GAP: f64 = 18.0;
        let (x, inner) = (area.x, area.w);
        let names = CLIENTS.iter().map(|(_, name)| (*name).to_owned()).collect();
        let selected = CLIENTS.iter().position(|(client, _)| *client == app.client());
        self.put(Control::new("client", Kind::Tabs, Rect::new(x, top, 350.0, 26.0), "Kind of app", "").items(names, selected));
        self.put(Control::text("connect.hint", Style::Secondary, Rect::new(x, top + 40.0, inner, LINE), hint));
        let code = mono_lines(&line, inner - 28.0) as f64 * MONO.1;
        self.put(Control::background("connect.code", Kind::Group, Style::Body, Rect::new(x, top + 66.0, inner, code + 24.0)));
        let frame = Rect::new(x + 14.0, top + 78.0, inner - 28.0, code);
        self.put(Control::text(&format!("connect.{id}"), Style::MonoWrapped, frame, line).wrapped());
        let y = top + 66.0 + code + 24.0 + 14.0;
        let trial = app.trial();
        self.buttons(x, y, &[(&format!("copy.{id}"), copy, Style::Primary), ("send_test", "Send a Test Message", Style::Body)]);
        if let Some(button) = self.out.last_mut() {
            button.enabled = trial != Some(Trial::Waiting);
        }
        if used {
            let width = button_width("Show Speed");
            self.put(Control::button("show_speed", Rect::new(x + inner - width, y, width, BUTTON), "Show Speed"));
        }
        let mut bottom = y + BUTTON + GAP;

        let memory = area.bottom() - MEMORY;
        let free = memory - 20.0 - bottom;
        let (style, text, note) = match trial {
            None => (Style::Body, String::new(), String::new()),
            Some(Trial::Waiting) => (Style::Secondary, "Waiting for the model to answer…".to_owned(), String::new()),
            Some(Trial::Answered { text, seconds }) => {
                (Style::Body, text, format!("Answered in {}", format::millis(Some(seconds * 1_000.0))))
            }
            Some(Trial::Failed(reason)) => (Style::Bad, reason, String::new()),
        };
        if !text.is_empty() {
            let most = ((free - 36.0) / LINE).floor().clamp(1.0, 6.0);
            let height = text_height(&text, inner).min(most * LINE);
            self.put(Control::text("trial", style, Rect::new(x, bottom - 2.0, inner, height), text.clone()).wrapped().tip(&text));
            bottom += height + 2.0;
            if !note.is_empty() {
                self.put(Control::text("trial.note", Style::Caption, Rect::new(x, bottom, inner, 15.0), note));
                bottom += 15.0;
            }
            bottom += GAP - 2.0;
        }
        if memory >= bottom + 12.0 {
            self.put(self.chart(Metric::Memory, Rect::new(area.x, memory, area.w, MEMORY)));
        }
    }

    /// What it means that the model does not answer, and what helps. Returns its height.
    fn silent(&mut self, area: Rect) -> f64 {
        const PAD: f64 = 18.0;
        let (x, inner) = (area.x + PAD, area.w - 2.0 * PAD);
        let text = "It may recover by itself. If it does not, stop it and load it again. The log can show what it was doing.";
        let lines = text_height(text, inner);
        let height = PAD + 22.0 + lines + 14.0 + BUTTON + PAD;
        self.put(Control::background("silent.box", Kind::Group, Style::Busy, Rect::new(area.x, area.y, area.w, height)));
        let mut y = area.y + PAD;
        self.put(Control::text("silent.title", Style::Heading, Rect::new(x, y, inner, LINE), "The model has stopped answering"));
        y += 22.0;
        self.put(Control::text("silent", Style::Body, Rect::new(x, y, inner, lines), text).wrapped());
        y += lines + 14.0;
        self.buttons(x, y, &[("show_log", "Show Log", Style::Body), ("unload.page", "Stop", Style::Body)]);
        height
    }

    fn running(&mut self, mut area: Rect, silent: bool) {
        if silent {
            let taken = self.silent(area) + 20.0;
            area.y += taken;
            area.h -= taken;
        }
        let telemetry = &self.engine.telemetry;
        const FACTS: f64 = 42.0;
        const RATES: f64 = LINE;
        const ADDRESS: f64 = 46.0;
        let rest = 24.0 + FACTS + 22.0 + MEMORY + 16.0 + RATES;
        // With several banners in a small window there is no room for the address.
        let address = !silent && area.h - rest - 20.0 - ADDRESS >= 130.0;
        let hero = area.h - rest - if address { 20.0 + ADDRESS } else { 0.0 };
        self.put(self.chart(Metric::TokensPerSecond, Rect::new(area.x, area.y, area.w, hero)));

        let mut y = area.y + hero + 24.0;
        let gap = 24.0;
        let mut x = area.x;
        for (metric, share) in [(Metric::TimeToFirstToken, 0.24), (Metric::ActiveRequests, 0.36), (Metric::TokenUsage, 0.40)] {
            let width = (area.w - 2.0 * gap) * share;
            self.put(self.chart(metric, Rect::new(x, y, width, FACTS)));
            x += width + gap;
        }
        y += FACTS + 22.0;
        self.put(self.chart(Metric::Memory, Rect::new(area.x, y, area.w, MEMORY)));
        y += MEMORY + 16.0;

        let mut x = area.x;
        for (id, name, value) in [
            ("prefix_hit_rate", "Prompt cache hits", telemetry.latest(|h| h.prefix_hit_rate)),
            ("expert_hit_rate", "Expert cache hits", telemetry.latest(|h| h.expert_hit_rate)),
            ("draft_acceptance", "Draft tokens used", telemetry.latest(|h| h.draft_acceptance)),
        ] {
            // A figure without a value would only be a dash.
            if value.is_none() {
                continue;
            }
            let width = text_width(name, 13.0, false) + 4.0;
            self.put(Control::text(&format!("{id}.label"), Style::Secondary, Rect::new(x, y, width, RATES), name));
            let mut value = Control::text(id, Style::Heading, Rect::new(x + width + 4.0, y, 42.0, RATES), format::percent(value));
            value.label = name.to_owned();
            self.put(value);
            x += width + 4.0 + 42.0 + 18.0;
        }
        y += RATES + 20.0;
        let Some(connection) = self.app.connection(self.engine).filter(|_| address) else {
            return;
        };
        self.put(Control::background("connect.box", Kind::Group, Style::Body, Rect::new(area.x, y, area.w, ADDRESS)));
        const KIND: f64 = 148.0;
        let client = self.app.client();
        let names = CLIENTS.iter().map(|(_, name)| (*name).to_owned()).collect();
        let selected = CLIENTS.iter().position(|(c, _)| *c == client);
        let kind = Rect::new(area.x + 9.0, y + 11.0, KIND, 24.0);
        self.put(Control::new("client", Kind::Popup, kind, "Kind of app", "").items(names, selected));
        let (copy, more) = ("Copy", "Details");
        let left = kind.right() + 12.0;
        let x = area.right() - 8.0 - button_width(copy) - 10.0 - button_width(more);
        let (id, line) = (client_id(client), connection.text(client));
        let frame = Rect::new(left, y + 15.0, x - left - 12.0, 16.0);
        self.put(Control::text(&format!("connect.{id}"), Style::Mono, frame, line).tip(line));
        self.buttons(x, y + 8.0, &[(&format!("copy.{id}"), copy, Style::Body), ("show_connect", more, Style::Body)]);
    }

    fn log(&mut self, model: &ModelEntry, area: Rect) {
        let (app, engine) = (self.app, self.engine);
        let Some(launch) = engine.launch.as_ref().filter(|_| !engine.log.is_empty()) else {
            self.empty(area, "No output yet", "Everything the engine prints shows up here after you load a model.", 0.0);
            return;
        };
        let matches = app.log_matches(engine);
        let at = app.log_match().min(matches.saturating_sub(1));
        // From the right edge to the left. The search field takes the rest.
        let width = button_width("Copy All");
        let copy = Rect::new(area.right() - width, area.y - 4.0, width, BUTTON);
        let line = copy.y + 6.0;
        let toggle = switch("log.wrap", Rect::new(copy.x - 56.0, copy.y + 3.0, 42.0, 24.0), "Wrap Lines", app.log_wrapped());
        let width = text_width("Wrap Lines", 13.0, false) + 4.0;
        let wrap = Rect::new(toggle.frame.x - 6.0 - width, line, width, LINE);
        let next = Rect::new(wrap.x - 14.0 - 26.0, copy.y + 2.0, 26.0, 26.0);
        let previous = Rect::new(next.x - 26.0, next.y, 26.0, 26.0);
        let count = Rect::new(previous.x - 4.0 - 76.0, line, 76.0, LINE);
        let mut find = Control::new("log.find", Kind::Text, Rect::new(area.x, area.y - 1.0, count.x - 8.0 - area.x, 24.0), "Find in log", app.log_search());
        find.placeholder = "Find in log".into();
        self.put(find.symbol("magnifyingglass"));
        if !app.log_search().is_empty() {
            let text = if matches == 0 { "Not found".to_owned() } else { format!("{} of {matches}", at + 1) };
            self.put(Control::text("log.count", Style::Secondary, count, text));
        }
        self.put(Control::icon("log.previous", previous, "chevron.up", "Previous match").enabled(matches > 0));
        self.put(Control::icon("log.next", next, "chevron.down", "Next match").enabled(matches > 0));
        self.put(Control::text("log.wrap.label", Style::Body, wrap, "Wrap Lines"));
        self.put(toggle);
        self.put(Control::button("copy.log", copy, "Copy All"));
        let mut y = area.y + 38.0;
        if launch.model != model.source.value() {
            let text = format!("This is from {}, the last model that was loaded.", launch.model_name);
            self.put(Control::text("log.source", Style::Secondary, Rect::new(area.x, y, area.w, LINE), text));
            y += 27.0;
        }
        self.log_box(Rect::new(area.x, y, area.w, area.bottom() - y), engine.log.join("\n"), app.log_search(), at, app.log_wrapped());
    }

    fn log_box(&mut self, frame: Rect, text: String, find: &str, at: usize, wrapped: bool) {
        self.put(Control::background("log.box", Kind::Group, Style::Body, frame));
        let inside = Rect::new(frame.x + 4.0, frame.y + 4.0, frame.w - 8.0, frame.h - 8.0);
        let mut log = Control::new("log", Kind::Log, inside, "Engine log", text);
        log.placeholder = find.to_owned();
        log.options = vec![at.to_string()];
        log.selected = i64::from(wrapped);
        self.put(log);
    }

    /// `room` is left free below the last row.
    fn settings(&mut self, model: &ModelEntry, area: Rect, room: f64) {
        let app = self.app;
        let options = &model.options;
        let mut form = Form::new(app, (area.w - RIGHT).min(FORM_WIDTH), FORM_FIELD);
        form.open("answers", "Answers");
        ANSWERS.iter().for_each(|e| form.entry(e, model));
        form.close("answers");
        form.open("weights", "Memory");
        WEIGHTS.iter().for_each(|e| form.entry(e, model));
        form.close("weights");
        let chevron = if app.advanced() { "chevron.down" } else { "chevron.right" };
        let width = 104.0;
        form.out.push(Control::button("advanced", Rect::new(0.0, form.y, width, 24.0), "Advanced").styled(Style::Plain).symbol(chevron));
        let note = Rect::new(width + 8.0, form.y + 3.0, form.width - width - 8.0, LINE);
        form.out.push(Control::text("advanced.note", Style::Secondary, note, "Address, drafting, prompt caches and extra arguments"));
        form.y += 38.0;
        if app.advanced() {
            form.open("server", "Address");
            SERVER.iter().for_each(|e| form.entry(e, model));
            form.close("server");
            form.open("speed", "Speed");
            let names = DRAFT_MODES.iter().map(|(_, name)| (*name).to_owned()).collect();
            let index = DRAFT_MODES.iter().position(|(mode, _)| *mode == options.draft);
            let row = Row {
                id: "draft",
                name: "Drafting",
                hint: "A small second model that makes answers faster",
                flag: "--draft, --no-draft",
                changed: options.draft != DraftMode::EngineDefault,
                problem: None,
            };
            form.row(row, |frame| Control::new("draft", Kind::Popup, frame, "Drafting", "").items(names, index));
            if options.draft == DraftMode::Custom {
                form.entry(&DRAFT_MODEL, model);
            }
            CACHES.iter().for_each(|e| form.entry(e, model));
            form.close("speed");
            form.open("other", "Other");
            let row = Row {
                id: "offline",
                name: "Work offline",
                hint: "Use only files that are already on this Mac",
                flag: "--offline",
                changed: options.offline,
                problem: None,
            };
            form.row(row, |frame| switch("offline", frame, "Work offline", options.offline));
            form.entry(&EXTRA, model);
            form.close("other");
            form.command();
        }
        let mut scroll = Control::new("settings", Kind::Scroll, area, "Settings", "");
        scroll.selected = (form.y + 6.0 + room).ceil() as i64;
        self.put(scroll);
        self.out.extend(form.out.into_iter().map(|mut control| {
            control.parent = "settings".to_owned();
            control
        }));
    }
}

fn switch(id: &str, frame: Rect, name: &str, on: bool) -> Control {
    // AppKit draws it a little wider than its frame.
    let frame = Rect::new(frame.right() - 42.0, frame.y + 1.0, 40.0, 22.0);
    let mut switch = Control::new(id, Kind::Switch, frame, name, "");
    switch.selected = i64::from(on);
    switch
}

struct Row<'a> {
    id: &'a str,
    name: &'a str,
    hint: &'a str,
    flag: &'a str,
    /// Whether to offer a way back to the usual value.
    changed: bool,
    problem: Option<String>,
}

/// Builds groups of settings from top to bottom.
struct Form<'a> {
    app: &'a App,
    out: Vec<Control>,
    width: f64,
    /// Width of the controls at the right.
    field: f64,
    y: f64,
    /// Top of the open group, and how many rows it has.
    group: (f64, usize),
}

/// Room inside a group of settings, at its left and right.
const ROW_PAD: f64 = 14.0;

impl<'a> Form<'a> {
    fn new(app: &'a App, width: f64, field: f64) -> Self {
        Self { app, out: Vec::new(), width, field, y: 0.0, group: (0.0, 0) }
    }

    /// The rows that follow share a box, below a title if there is one.
    fn open(&mut self, id: &str, title: &str) {
        if !title.is_empty() {
            let frame = Rect::new(2.0, self.y, self.width - 2.0, LINE);
            self.out.push(Control::text(&format!("section.{id}"), Style::Heading, frame, title));
            self.y += 25.0;
        }
        self.group = (self.y, 0);
    }

    fn close(&mut self, id: &str) {
        let frame = Rect::new(0.0, self.group.0, self.width, self.y - self.group.0);
        self.out.push(Control::background(&format!("section.{id}.box"), Kind::Group, Style::Body, frame));
        self.y += 20.0;
    }

    fn describe(&self, entry: &Entry, model: &ModelEntry) -> Row<'static> {
        Row {
            id: entry.id,
            name: entry.name,
            hint: entry.hint,
            flag: entry.flag,
            changed: entry.field.changed(&model.options),
            problem: self.app.field_problem(entry.field),
        }
    }

    /// The context length: a few common ones, and a field for any other.
    fn context(&mut self, entry: &Entry, model: &ModelEntry) {
        const FIELD: f64 = 84.0;
        let text = entry.field.text(&model.options);
        let known = match text.trim() {
            "" => Some(0),
            length => CONTEXTS.iter().position(|(value, _)| *value == length).map(|i| i + 1),
        };
        let known = known.filter(|_| !self.app.custom_context());
        let names = std::iter::once(entry.default).chain(CONTEXTS.map(|(_, name)| name)).chain(["Custom…"]);
        let names = names.map(str::to_owned).collect();
        let mut typed = None;
        self.row(self.describe(entry, model), |mut frame| {
            if known.is_none() {
                typed = Some(Rect::new(frame.x, frame.y, FIELD, frame.h));
                frame.x += FIELD + 8.0;
                frame.w -= FIELD + 8.0;
            }
            let place = known.unwrap_or(CONTEXTS.len() + 1);
            Control::new("context_preset", Kind::Popup, frame, entry.name, "").items(names, Some(place))
        });
        if let Some(frame) = typed {
            let mut field = Control::new(entry.id, Kind::Text, frame, "Custom context length", text);
            field.placeholder = "64k".to_owned();
            self.out.push(field.tip(entry.flag));
        }
    }

    fn entry(&mut self, entry: &Entry, model: &ModelEntry) {
        if entry.field == Field::ContextLength {
            return self.context(entry, model);
        }
        let text = entry.field.text(&model.options);
        self.row(self.describe(entry, model), |frame| match entry.field.choices() {
            Some(choices) => {
                let names = std::iter::once(entry.default.to_owned())
                    .chain(choices.iter().map(|c| choice_name(entry.field, c)))
                    .collect();
                let index = choices.iter().position(|c| *c == text).map_or(0, |i| i + 1);
                Control::new(entry.id, Kind::Popup, frame, entry.name, "").items(names, Some(index))
            }
            None => {
                let mut control = Control::new(entry.id, Kind::Text, frame, entry.name, text);
                control.placeholder = entry.default.to_owned();
                control
            }
        });
    }

    fn row(&mut self, row: Row, build: impl FnOnce(Rect) -> Control) {
        let (id, x, y) = (row.id, ROW_PAD, self.y);
        let text_width_ = self.width - 2.0 * ROW_PAD - self.field - 24.0;
        if self.group.1 > 0 {
            let line = Rect::new(x, y, self.width - 2.0 * ROW_PAD, 1.0);
            self.out.push(Control::background(&format!("{id}.line"), Kind::Line, Style::Body, line));
        }
        self.group.1 += 1;
        let (style, note) = match row.problem {
            Some(problem) => (Style::Bad, problem),
            None => (Style::Caption, row.hint.to_owned()),
        };
        let note_height = caption_height(&note, text_width_);
        let height = 31.0 + note_height + 12.0;
        let name = text_width(row.name, 13.0, true) + 4.0;
        self.out.push(Control::text(&format!("{id}.label"), Style::Body, Rect::new(x, y + 11.0, name, LINE), row.name).tip(row.flag));
        if row.changed {
            let changed = text_width("Changed", 11.0, true) + 4.0;
            self.out.push(Control::text(&format!("{id}.changed"), Style::Primary, Rect::new(x + name + 8.0, y + 13.0, changed, 15.0), "Changed"));
            let reset = Rect::new(x + name + 8.0 + changed + 4.0, y + 11.0, 42.0, 18.0);
            let mut reset = Control::button(&format!("reset.{id}"), reset, "Reset").styled(Style::Link);
            reset.label = format!("Reset {}", row.name);
            self.out.push(reset);
        }
        self.out.push(
            Control::text(&format!("{id}.hint"), style, Rect::new(x, y + 31.0, text_width_, note_height), note)
                .tip(row.flag)
                .wrapped(),
        );
        let frame = Rect::new(self.width - ROW_PAD - self.field, y + (height - 24.0) / 2.0, self.field, 24.0);
        self.out.push(build(frame).tip(row.flag));
        self.y += height;
    }

    fn command(&mut self) {
        let Ok(command) = self.app.command_preview() else {
            return;
        };
        let title = Rect::new(2.0, self.y, self.width - 42.0, LINE);
        self.out.push(Control::text("section.command", Style::Heading, title, "Command that Load runs"));
        let icon = Rect::new(self.width - 26.0, self.y - 5.0, 26.0, 26.0);
        self.out.push(Control::icon("copy.command", icon, "doc.on.doc", "Copy the command"));
        let y = self.y + 28.0;
        let height = mono_lines(&command, self.width - 28.0) as f64 * MONO.1;
        self.out.push(Control::background("command.box", Kind::Group, Style::Body, Rect::new(0.0, y, self.width, height + 24.0)));
        let mut code = Control::text("command", Style::MonoWrapped, Rect::new(14.0, y + 12.0, self.width - 28.0, height), command);
        code.label = "Command".into();
        self.out.push(code.wrapped());
        self.y = y + height + 24.0 + 20.0;
    }
}

/// A dialog with its content.
pub struct Dialog {
    pub size: (f64, f64),
    pub controls: Vec<Control>,
}

const DIALOG_PAD: f64 = 24.0;

/// The dialog on top of the window, if there is one.
pub fn dialog(app: &App) -> Option<Dialog> {
    Some(match app.sheet()? {
        Sheet::AddModel => add_model(app),
    })
}

fn add_model(app: &App) -> Dialog {
    const WIDTH: f64 = 520.0;
    let (x, inner) = (DIALOG_PAD, WIDTH - 2.0 * DIALOG_PAD);
    let mut out = vec![Control::text("dialog.title", Style::Title, Rect::new(x, 20.0, inner, 20.0), "Add a model")];
    let mut field = Control::new("new_model", Kind::Text, Rect::new(x, 52.0, inner, 26.0), "Hugging Face name or path", app.new_model());
    field.placeholder = "org/repo or a path".into();
    out.push(field);
    let (style, note) = match app.notice() {
        Some(problem) => (Style::Bad, problem),
        None => (Style::Caption, "A name from Hugging Face, or a path on this Mac."),
    };
    let height = caption_height(note, inner);
    out.push(Control::text("adding.note", style, Rect::new(x, 85.0, inner, height), note).wrapped());
    let mut y = 85.0 + height + 14.0;

    out.push(Control::new("drop_model", Kind::Drop, Rect::new(x, y, inner, 92.0), "", "Drop a model folder or .rax file here"));
    let width = button_width("Choose File…");
    out.push(Control::button("browse_model", Rect::new(WIDTH / 2.0 - width / 2.0, y + 48.0, width, 28.0), "Choose File…"));
    y += 92.0 + 18.0;

    let suggestions: Vec<_> = app.settings().suggestions().collect();
    if !suggestions.is_empty() {
        out.push(Control::text("suggest.title", Style::Heading, Rect::new(x, y, inner, LINE), "From Inferrax"));
        y += 24.0;
    }
    for repo in suggestions {
        let place = HUB_MODELS.iter().position(|r| *r == repo).unwrap_or_default();
        let source = ModelSource::HuggingFace(repo.to_owned());
        let name = source.display_name();
        let width = button_width("Add");
        let mut room = inner - width - 12.0;
        if let Some(size) = app.download_size(&source).map(format::disk_size) {
            let width = text_width(&size, 13.0, false) + 4.0;
            let frame = Rect::new(x + room - width, y + 9.0, width, LINE);
            out.push(Control::text(&format!("suggest.{place}.size"), Style::Secondary, frame, size));
            room -= width + 12.0;
        }
        out.push(Control::text(&format!("suggest.{place}.label"), Style::Body, Rect::new(x, y + 9.0, room, LINE), name.clone()).tip(repo));
        let mut add = Control::button(&format!("suggest.{place}"), Rect::new(x + inner - width, y + 4.0, width, 26.0), "Add");
        add.label = format!("Add {name}");
        out.push(add);
        y += 34.0;
        out.push(Control::background(&format!("suggest.{place}.line"), Kind::Line, Style::Body, Rect::new(x, y, inner, 1.0)));
    }
    y += 18.0;
    let (add, cancel) = (button_width("Add Model"), button_width("Cancel"));
    let right = x + inner;
    out.push(Control::button("cancel_adding", Rect::new(right - add - 10.0 - cancel, y, cancel, BUTTON), "Cancel"));
    out.push(
        Control::button("add_model", Rect::new(right - add, y, add, BUTTON), "Add Model")
            .styled(Style::Primary)
            .enabled(!app.new_model().trim().is_empty()),
    );
    Dialog { size: (WIDTH, y + BUTTON + 22.0), controls: out }
}

/// The window with the settings of the app itself, if it is open.
pub fn preferences(app: &App) -> Option<Dialog> {
    if !app.preferences() {
        return None;
    }
    const WIDTH: f64 = 500.0;
    let inner = WIDTH - 2.0 * DIALOG_PAD;
    let mut form = Form::new(app, inner, 100.0);
    form.y = 20.0;
    form.open("app", "");
    // The hint names what this Mac has.
    let hint = match app.activity {
        _ if app.notch.classic() => "Speed and state at the notch",
        Support::Off => "Live Activities are off for Inferrax in System Settings",
        Support::Ready if app.notch.island() => "Speed and state in the Dynamic Island",
        Support::Ready => "Speed and state in the menu bar",
        Support::Unavailable => "Speed and state while a model is active",
    };
    let row = |id, name, hint, flag| Row { id, name, hint, flag, changed: false, problem: None };
    form.row(row("show_notch", "Show at the top of the screen", hint, ""), |frame| {
        switch("show_notch", frame, "Show at the top of the screen", app.settings().show_notch)
    });
    let path = app.engine_path().map_or_else(|| "Not found".to_owned(), |p| p.display().to_string());
    form.row(row("choose_engine", "Engine program", &path, &path), |frame| {
        let width = button_width("Choose…");
        let frame = Rect::new(frame.right() - width, frame.y - 2.0, width, 28.0);
        Control::new("choose_engine", Kind::Button, frame, "Choose the engine program", "Choose…")
    });
    form.close("app");
    if let Some(problem) = app.notice() {
        let height = caption_height(problem, inner);
        form.out.push(Control::text("dialog.note", Style::Bad, Rect::new(0.0, form.y - 8.0, inner, height), problem).wrapped());
        form.y += height + 8.0;
    }
    let height = form.y;
    let controls = form
        .out
        .into_iter()
        .map(|mut control| {
            control.frame.x += DIALOG_PAD;
            control
        })
        .collect();
    Some(Dialog { size: (WIDTH, height), controls })
}

/// The items of the menu bar. The bridge puts each into the menu that its parent names.
pub fn menu(app: &App, engine: &EngineSnapshot) -> Vec<Control> {
    let available = app.available(engine);
    let connected = app.connection(engine).is_some();
    let item = |menu: &str, id: &str, title: &str, key: &str, enabled: bool| {
        let mut item = Control::new(id, Kind::Menu, Rect::default(), title, title).enabled(enabled);
        item.parent = menu.to_owned();
        item.symbol = key.to_owned();
        item.selected = 0;
        item
    };
    let running = matches!(engine.state, EngineState::Loading | EngineState::Running);
    let active = engine.launch.as_ref().map(|l| l.model.as_str());
    let reload = running && app.selected().is_some_and(|m| active == Some(m.source.value()));
    let load = if reload { "Reload" } else { "Load" };
    let here = app
        .selected()
        .is_some_and(|m| matches!(app.presence(&m.source), Some(Presence::OnDisk(_) | Presence::Partial { .. })));
    let mut items = vec![
        item("Model", "load", load, "r", available.load),
        item("Model", "unload", "Stop", ".", available.unload),
        item("Model", "start_adding", "Add Model…", "n", true),
        item("Model", "browse_model", "Add from Folder…", "o", true),
        item("Model", "copy.model", "Copy Name", "", app.selected().is_some()),
        item("Model", "show_in_finder", "Show in Finder", "", here),
        item("Model", "ask_remove", "Remove from List…", "", available.remove),
        item("Model", "send_test", "Send a Test Message", "", connected && app.trial() != Some(Trial::Waiting)),
        item("Model", "copy.openai", "Copy OpenAI Address", "C", connected),
        item("Model", "copy.claude_code", "Copy Claude Code Command", "", connected),
        item("Edit", "log.start_find", "Find in Log", "f", true),
        item("Edit", "log.next", "Find Next", "g", true),
        item("Edit", "log.previous", "Find Previous", "G", true),
    ];
    for (i, (tab, name)) in TABS.into_iter().enumerate() {
        let mut item = item("View", &format!("tab.{i}"), name, &(i + 1).to_string(), app.selected().is_some());
        item.selected = i64::from(app.tab() == tab);
        items.push(item);
    }
    let mut notch = item("View", "toggle_notch", "Show at the Top of the Screen", "", true);
    notch.selected = i64::from(app.settings().show_notch);
    items.push(notch);
    items
}

/// The control's id, unless it is one of `entries`.
fn fixed_action(app: &App, id: &str, text: &str, number: i64) -> Option<Action> {
    let index = usize::try_from(number).ok();
    if let Some(place) = id.strip_prefix("suggest.") {
        return Some(Action::AddModel((*HUB_MODELS.get(place.parse::<usize>().ok()?)?).to_owned()));
    }
    Some(match id {
        "tab" => Action::ShowTab(TABS.get(index?)?.0),
        "tab.0" | "tab.1" | "tab.2" => Action::ShowTab(TABS[id[4..].parse::<usize>().ok()?].0),
        "open_settings" | "open_settings.info" | "open_settings.failure" | "open_settings.offline" => Action::ShowTab(Tab::Settings),
        "models" => Action::SelectModel(app.settings().index_of(text)?),
        "models.open" => Action::OpenModel,
        "show_in_finder" => Action::ShowInFinder,
        "show_log" => Action::ShowTab(Tab::Log),
        "show_active" => Action::ShowActiveModel,
        "open_active" | "notch.open" => Action::OpenActiveModel,
        "client" => Action::ShowClient(CLIENTS.get(index?)?.0),
        "show_connect" => Action::ShowConnect(true),
        "show_speed" => Action::ShowConnect(false),
        "send_test" => Action::SendTest,
        "start_adding" | "add_first" => Action::StartAdding,
        "cancel_adding" => Action::CancelAdding,
        // The bridge sends 1 for the Return key and 2 for Escape.
        "new_model" if number == 1 => Action::AddModel(app.new_model().to_owned()),
        "new_model" if number == 2 => Action::CancelAdding,
        "new_model" => Action::TypeNewModel(text.to_owned()),
        "add_model" => Action::AddModel(app.new_model().to_owned()),
        "drop_model" => Action::AddModel(text.to_owned()),
        "browse_model" => Action::BrowseModel,
        "ask_remove" => Action::AskToRemoveModel,
        "remove_model" => Action::RemoveModel,
        "preferences" => Action::ShowPreferences,
        "close_preferences" => Action::ClosePreferences,
        "context_preset" => Action::SetContext(match index? {
            0 => Some(""),
            i => CONTEXTS.get(i - 1).map(|(value, _)| *value),
        }),
        "close_sheet" => Action::CloseSheet,
        "advanced" => Action::ShowAdvanced(!app.advanced()),
        "draft" => Action::SetDraft(DRAFT_MODES.get(index?)?.0),
        "reset.draft" => Action::SetDraft(DraftMode::EngineDefault),
        "offline" => Action::SetOffline(number != 0),
        "reset.offline" => Action::SetOffline(false),
        "choose_engine" | "choose_engine.banner" => Action::BrowseEngine,
        "load" | "reload" | "notch.load" => Action::Load,
        "load_anyway" => Action::LoadAnyway,
        "unload" | "unload.page" | "notch.unload" => Action::Unload,
        "use_port" => Action::UseSuggestedPort,
        "dismiss" => Action::DismissNotice,
        "log.find" if number == 2 => Action::FindInLog(String::new()),
        "log.find" if number == 0 => Action::FindInLog(text.to_owned()),
        "log.start_find" => Action::StartFind,
        "log.next" => Action::StepMatch(true),
        "log.previous" => Action::StepMatch(false),
        "log.wrap" => Action::WrapLog(number != 0),
        "copy.openai" => Action::Copy(Copied::OpenAi),
        "copy.anthropic" => Action::Copy(Copied::Anthropic),
        "copy.claude_code" => Action::Copy(Copied::ClaudeCode),
        "copy.command" => Action::Copy(Copied::Command),
        "copy.log" => Action::Copy(Copied::Log),
        "copy.model" => Action::Copy(Copied::Model),
        "show_notch" => Action::SetShowNotch(number != 0),
        "toggle_notch" => Action::SetShowNotch(!app.settings().show_notch),
        _ => return None,
    })
}

/// Handle a control event. `text` comes from text fields, `number` is the selected item or the
/// state of a switch.
pub fn handle(app: &mut App, id: &str, text: &str, number: i64) -> Option<Request> {
    if let Some(action) = fixed_action(app, id, text, number) {
        return app.perform(action);
    }
    if let Some(id) = id.strip_prefix("reset.") {
        let field = entries().find(|e| e.id == id)?.field;
        return app.perform(Action::Reset(field));
    }
    let field = entries().find(|e| e.id == id)?.field;
    let value = match field.choices() {
        // The first item is the engine default, which is stored as empty text.
        Some(choices) => match usize::try_from(number).ok()?.checked_sub(1) {
            Some(i) => (*choices.get(i)?).to_owned(),
            None => String::new(),
        },
        // Return and Escape change nothing here.
        None if number != 0 => return None,
        None => text.to_owned(),
    };
    app.perform(Action::Edit(field, value))
}

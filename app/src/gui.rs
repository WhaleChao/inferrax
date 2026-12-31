//! Connects the app to the Objective-C bridge. All of this runs on the main thread.

use crate::activity::{Feed, Step, Support};
use crate::app::{Action, App, Request};
use crate::cg::Canvas;
use crate::chart;
use crate::engine::{EngineSnapshot, EngineState};
use crate::geometry::Rect;
use crate::glance::{Glance, Phase};
use crate::notch::{self, NotchLayout, Screen};
use crate::telemetry::Metric;
use crate::window::{self, Control, Kind, Style};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

const TICK_SECONDS: f64 = 0.25;
const SUPPORT_TICKS: u32 = 20;
const MAIN: i32 = 0;
const PANEL: i32 = 1;
const MENU: i32 = 2;
const DIALOG: i32 = 3;
const PREFERENCES: i32 = 4;
const PICK_MODEL: i32 = 0;
const PICK_ENGINE: i32 = 1;
const MAX_SCREENS: usize = 16;

/// `IrxControl` in the bridge.
#[repr(C)]
struct RawControl {
    id: *const c_char,
    parent: *const c_char,
    label: *const c_char,
    value: *const c_char,
    placeholder: *const c_char,
    symbol: *const c_char,
    tip: *const c_char,
    /// Items separated by U+001F, and the parts of an item by U+001E.
    options: *const c_char,
    selected: i64,
    frame: Rect,
    kind: i32,
    style: i32,
    enabled: bool,
}

/// `IrxCallbacks` in the bridge.
#[repr(C)]
struct Callbacks {
    ready: extern "C" fn(),
    tick: extern "C" fn(),
    event: extern "C" fn(*const c_char, *const c_char, i64),
    /// Width, height, whether it is dark, whether to use more contrast, and where the pointer is,
    /// from the left, or a negative number.
    draw: extern "C" fn(*const c_char, *mut c_void, f64, f64, bool, bool, f64),
    /// Whether the new size of the page was taken over. If not, the bridge sends it again.
    resized: extern "C" fn(f64, f64) -> bool,
    screens: extern "C" fn(),
    hover: extern "C" fn(bool),
    click: extern "C" fn(),
    picked: extern "C" fn(i32, *const c_char),
    quit: extern "C" fn(),
}

unsafe extern "C" {
    fn irx_run(callbacks: *const Callbacks, w: f64, h: f64, min_w: f64, min_h: f64, min_page: f64, interval: f64);
    fn irx_put(window: i32, control: *const RawControl);
    fn irx_remove(window: i32, id: *const c_char);
    fn irx_fade_page();
    fn irx_show_panel(frame: Rect, visible: bool);
    fn irx_show_dialog(width: f64, height: f64, visible: bool);
    fn irx_show_preferences(width: f64, height: f64, visible: bool);
    fn irx_reduce_motion() -> bool;
    fn irx_is_active() -> bool;
    fn irx_pointer_in_panel() -> bool;
    fn irx_screens(out: *mut Screen, capacity: i32) -> i32;
    fn irx_pick(purpose: i32, folders: bool, message: *const c_char);
    fn irx_copy(text: *const c_char);
    fn irx_reveal(path: *const c_char);
    fn irx_confirm(id: *const c_char, title: *const c_char, text: *const c_char, button: *const c_char);
    fn irx_focus(id: *const c_char);
    fn irx_show_window();
    fn irx_terminate();
}

#[cfg(live_activity)]
unsafe extern "C" {
    fn irx_activity_support() -> i32;
    fn irx_activity_show(state: *const c_char) -> i32;
    fn irx_activity_renew() -> bool;
    fn irx_activity_end(wait: bool);
}

fn activity_support() -> Support {
    #[cfg(live_activity)]
    // SAFETY: takes nothing and only reads settings.
    match unsafe { irx_activity_support() } {
        1 => return Support::Off,
        2 => return Support::Ready,
        _ => {}
    }
    Support::Unavailable
}

/// What macOS did with the live activity.
enum Shown {
    Yes,
    /// It only starts one while the app is in front.
    Later,
    No,
}

fn show_activity(glance: &Glance) -> Shown {
    #[cfg(live_activity)]
    {
        let state = c_string(&glance.activity_state());
        // SAFETY: the callee copies the string before it returns.
        match unsafe { irx_activity_show(state.as_ptr()) } {
            1 => Shown::Yes,
            2 => Shown::Later,
            _ => Shown::No,
        }
    }
    #[cfg(not(live_activity))]
    {
        let _ = (glance, Shown::Yes, Shown::Later);
        Shown::No
    }
}

/// macOS removes an activity after eight hours. Whether that happened, so it can be sent again.
fn renew_activity() -> bool {
    #[cfg(live_activity)]
    // SAFETY: takes nothing and only looks at the app's own activity.
    return unsafe { irx_activity_renew() };
    #[cfg(not(live_activity))]
    false
}

fn end_activity(wait: bool) {
    #[cfg(live_activity)]
    // SAFETY: takes no pointers. It waits for one second at most.
    unsafe {
        irx_activity_end(wait);
    }
    #[cfg(not(live_activity))]
    let _ = wait;
}

struct Gui {
    app: App,
    /// Room for the page, next to the sidebar and below the toolbar.
    size: (f64, f64),
    engine: EngineSnapshot,
    glance: Glance,
    layout: Option<NotchLayout>,
    activity: Feed,
    /// The live activity has to wait until the app is in front.
    activity_waits: bool,
    ticks: u32,
    /// What the page shows now, to fade when it becomes another one.
    scene: Vec<String>,
    /// The controls each window shows now, to send only what changed.
    shown: [HashMap<String, Control>; 5],
}

thread_local! {
    static GUI: RefCell<Option<Gui>> = const { RefCell::new(None) };
}

static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_: c_int) {
    STOP_REQUESTED.store(true, Ordering::Relaxed);
}

/// Open the windows and run until the user quits.
pub fn run(app: App) {
    // SAFETY: the handler only stores to an atomic. The next tick then quits normally, which
    // also stops the engine.
    unsafe {
        let handler = on_signal as extern "C" fn(c_int) as libc::sighandler_t;
        libc::signal(libc::SIGTERM, handler);
        libc::signal(libc::SIGINT, handler);
        libc::signal(libc::SIGHUP, handler);
    }
    let engine = app.snapshot();
    GUI.set(Some(Gui {
        app,
        size: window::DEFAULT_PAGE,
        engine,
        glance: Glance::default(),
        layout: None,
        activity: Feed::default(),
        activity_waits: false,
        ticks: 0,
        scene: Vec::new(),
        shown: Default::default(),
    }));
    let callbacks = Callbacks {
        ready: on_ready,
        tick: on_tick,
        event: on_event,
        draw: on_draw,
        resized: on_resized,
        screens: on_screens,
        hover: on_hover,
        click: on_click,
        picked: on_picked,
        quit: on_quit,
    };
    let (size, min) = (window::DEFAULT_SIZE, window::MIN_SIZE);
    // SAFETY: the bridge copies the callbacks and calls them on this thread only.
    unsafe { irx_run(&callbacks, size.0, size.1, min.0, min.1, window::MIN_PAGE.0, TICK_SECONDS) };
    on_quit();
}

/// Change the app, then bring the windows up to date.
fn update(change: impl FnOnce(&mut Gui) -> Option<Request>) {
    GUI.with(|gui| {
        // AppKit can call back while a control is being updated. That change came from here.
        if let Ok(mut gui) = gui.try_borrow_mut() {
            if let Some(gui) = gui.as_mut() {
                let request = change(gui);
                gui.refresh();
                if let Some(request) = request {
                    carry_out(request);
                }
            }
        }
    });
}

fn carry_out(request: Request) {
    // SAFETY: every string outlives its call, and nothing here blocks.
    unsafe {
        match request {
            Request::PickModel => {
                irx_pick(PICK_MODEL, true, c"Choose a model folder or a .rax file.".as_ptr());
            }
            Request::PickEngine => {
                irx_pick(PICK_ENGINE, false, c"Choose the inferrax engine program.".as_ptr());
            }
            Request::ConfirmRemoval(name) => {
                let title = c_string(&format!("Remove {name} from the list?"));
                let text = c"This deletes its settings here. The model's files stay on your Mac.";
                irx_confirm(c"remove_model".as_ptr(), title.as_ptr(), text.as_ptr(), c"Remove".as_ptr());
            }
            Request::ConfirmLoad { running, next, requests } => {
                let (title, button) = if running == next {
                    (format!("Reload {next}?"), c"Reload")
                } else {
                    (format!("Stop {running} and load {next}?"), c"Stop and Load")
                };
                let text = match requests {
                    1 => format!("{running} is answering 1 request. It will be cut off."),
                    n => format!("{running} is answering {n} requests. They will be cut off."),
                };
                let (title, text) = (c_string(&title), c_string(&text));
                irx_confirm(c"load_anyway".as_ptr(), title.as_ptr(), text.as_ptr(), button.as_ptr());
            }
            Request::Copy(text) => irx_copy(c_string(&text).as_ptr()),
            Request::Reveal(path) => irx_reveal(c_string(&path.to_string_lossy()).as_ptr()),
            Request::Focus(id) => irx_focus(c_string(id).as_ptr()),
            Request::ShowWindow => irx_show_window(),
        }
    }
}

fn text(pointer: *const c_char) -> String {
    if pointer.is_null() {
        return String::new();
    }
    // SAFETY: the bridge passes NUL-terminated strings that live for the whole call.
    unsafe { CStr::from_ptr(pointer) }.to_string_lossy().into_owned()
}

extern "C" fn on_screens() {
    update(|gui| {
        let mut screens = [Screen::default(); MAX_SCREENS];
        // SAFETY: the array has room for `MAX_SCREENS` entries.
        let count = unsafe { irx_screens(screens.as_mut_ptr(), MAX_SCREENS as i32) };
        let count = usize::try_from(count).unwrap_or(0).min(MAX_SCREENS);
        gui.app.notch.set_screens(screens[..count].to_vec());
        None
    });
}

extern "C" fn on_ready() {
    update(|gui| {
        gui.app.activity = activity_support();
        // SAFETY: only reads a system setting.
        gui.app.still = unsafe { irx_reduce_motion() };
        if gui.app.activity == Support::Ready {
            // One may be left over if the app was killed.
            end_activity(false);
        }
        None
    });
    on_screens();
}

extern "C" fn on_tick() {
    if STOP_REQUESTED.swap(false, Ordering::Relaxed) {
        // SAFETY: called on the main thread, with no borrow of the state held.
        unsafe { irx_terminate() };
        return;
    }
    update(|gui| {
        gui.app.tick();
        gui.ticks = gui.ticks.wrapping_add(1);
        // Once a second, because macOS can notice a little later that the app is in front.
        // SAFETY: only reads whether the app is active.
        if gui.activity_waits && gui.ticks.is_multiple_of(4) && unsafe { irx_is_active() } {
            gui.activity_waits = false;
        }
        // The user can turn it off and on in System Settings at any time.
        if gui.ticks.is_multiple_of(SUPPORT_TICKS) && gui.app.activity != Support::Unavailable {
            gui.app.activity = activity_support();
        }
        // Resizing the panel can swallow the exit event, so check the pointer as well.
        // SAFETY: only reads the pointer position.
        if gui.app.notch.hovered() && !unsafe { irx_pointer_in_panel() } {
            gui.app.perform(Action::NotchHover(false));
        }
        None
    });
}

extern "C" fn on_event(id: *const c_char, value: *const c_char, number: i64) {
    let (id, value) = (text(id), text(value));
    update(|gui| {
        if id == "activated" {
            // An activity can only start while the app is in front.
            if gui.app.activity == Support::Ready && renew_activity() {
                gui.activity = Feed::default();
            }
            return None;
        }
        window::handle(&mut gui.app, &id, &value, number)
    });
}

extern "C" fn on_resized(width: f64, height: f64) -> bool {
    let mut taken = false;
    update(|gui| {
        gui.size = (width, height);
        taken = true;
        None
    });
    taken
}

extern "C" fn on_hover(inside: bool) {
    update(|gui| gui.app.perform(Action::NotchHover(inside)));
}

extern "C" fn on_click() {
    update(|gui| gui.app.perform(Action::NotchClick));
}

extern "C" fn on_picked(purpose: i32, path: *const c_char) {
    let path = (!path.is_null()).then(|| text(path));
    update(|gui| {
        let action = match (purpose, path) {
            (PICK_MODEL, Some(path)) => Action::AddModel(path),
            (PICK_ENGINE, Some(path)) => Action::ChooseEngine(PathBuf::from(path)),
            (PICK_ENGINE, None) => Action::CancelEngineChoice,
            _ => return None,
        };
        gui.app.perform(action)
    });
}

extern "C" fn on_quit() {
    GUI.with(|gui| {
        if let Ok(mut gui) = gui.try_borrow_mut() {
            if let Some(gui) = gui.as_mut() {
                if gui.app.activity == Support::Ready {
                    end_activity(true);
                }
                gui.app.quit();
            }
        }
    });
}

extern "C" fn on_draw(
    id: *const c_char,
    context: *mut c_void,
    width: f64,
    height: f64,
    dark: bool,
    strong: bool,
    pointer: f64,
) {
    let id = text(id);
    GUI.with(|gui| {
        let Ok(gui) = gui.try_borrow() else {
            return;
        };
        let Some(gui) = gui.as_ref() else {
            return;
        };
        // SAFETY: AppKit keeps the context valid until this callback returns.
        let canvas = unsafe { Canvas::from_raw(context) };
        let rect = Rect::new(0.0, 0.0, width, height);
        let palette = match (dark, strong) {
            (true, false) => &chart::DARK,
            (true, true) => &chart::DARK_STRONG,
            (false, false) => &chart::LIGHT,
            (false, true) => &chart::LIGHT_STRONG,
        };
        if let Some(metric) = window::chart_metric(&id) {
            let telemetry = &gui.engine.telemetry;
            chart::draw_metric(&canvas, rect, metric, telemetry, gui.app.memory(), palette);
            if metric == Metric::TokensPerSecond && pointer >= 0.0 {
                chart::draw_reading(&canvas, rect, telemetry, pointer, palette);
            }
        } else if id == "progress" {
            let lit = window::progress_lit(&gui.app, &gui.engine);
            chart::draw_meter(&canvas, rect, window::PROGRESS_STROKES, lit, palette);
        } else if id == "room" {
            if let Some(room) = window::room(&gui.app) {
                let line = if room.short { palette.warn } else { palette.line };
                let palette = chart::Palette { line, ..*palette };
                chart::draw_meter(&canvas, rect, window::ROOM_STROKES, chart::Lit::Share(room.share), &palette);
            }
        } else if let Some(layout) = &gui.layout {
            notch::draw(&canvas, layout, &gui.glance, gui.app.notch.expanded(), gui.app.ticks());
        }
    });
}

impl Gui {
    fn refresh(&mut self) {
        self.engine = self.app.snapshot();
        self.glance = self.app.glance(&self.engine);
        let controls = window::controls(&self.app, &self.engine, self.size);
        let scene = window::scene(&self.app, &controls);
        let before = std::mem::replace(&mut self.scene, scene);
        if !before.is_empty() && before != self.scene {
            // SAFETY: takes nothing, on the main thread.
            unsafe { irx_fade_page() };
        }
        self.sync(MAIN, controls);
        match window::dialog(&self.app) {
            Some(dialog) => {
                self.sync(DIALOG, dialog.controls);
                // SAFETY: plain values, on the main thread.
                unsafe { irx_show_dialog(dialog.size.0, dialog.size.1, true) };
            }
            // Its controls stay while it slides away.
            // SAFETY: plain values, on the main thread.
            None => unsafe { irx_show_dialog(0.0, 0.0, false) },
        }
        match window::preferences(&self.app) {
            Some(content) => {
                self.sync(PREFERENCES, content.controls);
                // SAFETY: plain values, on the main thread.
                unsafe { irx_show_preferences(content.size.0, content.size.1, true) };
            }
            // SAFETY: plain values, on the main thread.
            None => unsafe { irx_show_preferences(0.0, 0.0, false) },
        }

        self.sync(MENU, window::menu(&self.app, &self.engine));

        let active = self.engine.state != EngineState::Stopped;
        self.refresh_activity();
        // In a Dynamic Island macOS shows its own indicators, so a panel there would be in their way.
        let own_panel = self.app.settings().show_notch
            && (self.app.activity == Support::Unavailable || self.app.notch.classic());
        self.layout = self.app.notch.layout(active).filter(|_| own_panel);
        // SAFETY: plain values, on the main thread.
        unsafe { irx_show_panel(self.layout.map(|l| l.frame).unwrap_or_default(), self.layout.is_some()) };
        let controls = self.layout.map_or_else(Vec::new, |layout| self.panel_controls(&layout));
        self.sync(PANEL, controls);
    }

    fn refresh_activity(&mut self) {
        if self.app.activity != Support::Ready {
            // macOS has removed what was shown.
            self.activity = Feed::default();
            return;
        }
        // At a classic notch the app's own panel says the same and more.
        let wanted = self.app.settings().show_notch && !self.app.notch.classic() && !self.activity_waits;
        let glance = wanted.then(|| self.glance.clone());
        match self.activity.next(glance, Instant::now()) {
            Some(Step::Show(glance)) => {
                match show_activity(&glance) {
                    Shown::Yes => {}
                    Shown::Later => {
                        self.activity = Feed::default();
                        self.activity_waits = true;
                    }
                    Shown::No => {
                        self.activity = Feed::default();
                        self.app.activity = Support::Unavailable;
                    }
                }
            }
            Some(Step::End) => end_activity(false),
            None => {}
        }
    }

    fn panel_controls(&self, layout: &NotchLayout) -> Vec<Control> {
        let glance = &self.glance;
        let frame = Rect::new(0.0, 0.0, layout.frame.w, layout.frame.h);
        let mut canvas = Control::new("notch", Kind::Canvas, frame, "Inferrax status", glance.spoken());
        let step = if glance.phase == Phase::Busy { self.app.ticks() } else { 0 };
        let mut hash = DefaultHasher::new();
        (format!("{glance:?}"), step).hash(&mut hash);
        canvas.revision = hash.finish();
        let mut controls = vec![canvas];
        if self.app.notch.expanded() {
            let available = self.app.available(&self.engine);
            let [open, copy, act] = layout.buttons();
            if glance.phase == Phase::Failed {
                let reason = Control::new("notch.reason", Kind::Label, layout.reason(), "", glance.value.clone());
                controls.push(reason.styled(Style::Secondary).wrapped());
            }
            controls.push(Control::button("notch.open", open, "Open Inferrax"));
            if self.engine.state == EngineState::Running {
                controls.push(Control::button("copy.openai", copy, "Copy Address"));
            }
            controls.push(match self.engine.state {
                EngineState::Stopped | EngineState::Failed => Control::button("notch.load", act, "Load")
                    .styled(Style::Primary)
                    .enabled(available.load),
                _ => Control::button("notch.unload", act, "Stop").enabled(available.unload),
            });
        }
        controls
    }

    fn sync(&mut self, window: i32, controls: Vec<Control>) {
        let shown = &mut self.shown[window as usize];
        shown.retain(|id, before| {
            // One that moves, such as from the toolbar to the page, is made again there.
            let keep = controls.iter().any(|c| c.id == *id && c.parent == before.parent);
            if !keep {
                let id = c_string(id);
                // SAFETY: the string outlives the call.
                unsafe { irx_remove(window, id.as_ptr()) };
            }
            keep
        });
        for control in controls {
            if shown.get(&control.id) != Some(&control) {
                put(window, &control);
                shown.insert(control.id.clone(), control);
            }
        }
    }
}

fn c_string(text: &str) -> CString {
    CString::new(text.replace('\0', "")).unwrap_or_default()
}

fn put(window: i32, control: &Control) {
    let [id, parent, label, value, placeholder, symbol, tip, options] = [
        &control.id,
        &control.parent,
        &control.label,
        &control.value,
        &control.placeholder,
        &control.symbol,
        &control.tip,
        &control.options.join("\u{1f}"),
    ]
    .map(|text| c_string(text));
    let raw = RawControl {
        id: id.as_ptr(),
        parent: parent.as_ptr(),
        label: label.as_ptr(),
        value: value.as_ptr(),
        placeholder: placeholder.as_ptr(),
        symbol: symbol.as_ptr(),
        tip: tip.as_ptr(),
        options: options.as_ptr(),
        selected: control.selected,
        frame: control.frame,
        kind: control.kind as i32,
        style: control.style as i32,
        enabled: control.enabled,
    };
    // SAFETY: the bridge copies the strings before returning.
    unsafe { irx_put(window, &raw) };
}

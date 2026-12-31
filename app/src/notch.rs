//! Position and drawing of the panel at the fixed notch of a MacBook.
//!
//! In a Dynamic Island macOS draws instead. See `activity`.

use crate::cg::{Align, Canvas, Color, TextStyle};
use crate::chart::{DARK, Lit, draw_meter};
use crate::geometry::Rect;
use crate::glance::{Glance, Phase};

/// Room on each side of the notch while an engine is active. The menu bar needs the rest.
const EAR: f64 = 92.0;
const EXPANDED_WIDTH: f64 = 420.0;
const BODY_HEIGHT: f64 = 172.0;
const PILL: (f64, f64) = (196.0, 28.0);
const PILL_GAP: f64 = 6.0;
const PAD: f64 = 22.0;
const BUTTON: f64 = 28.0;
const STROKES: usize = 48;
/// A classic notch takes about 12% of the screen's width, the camera of a Dynamic Island about 3%.
/// The share stays the same when the user scales the display.
const CLASSIC_SHARE: f64 = 0.08;

/// One display, as read from `NSScreen`. Global coordinates with y pointing up.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Screen {
    pub frame: Rect,
    /// The frame without the menu bar and the Dock.
    pub visible: Rect,
    /// The areas left and right of the notch. Empty without a notch.
    pub left: Rect,
    pub right: Rect,
    /// Height of the area the notch takes at the top.
    pub safe_top: f64,
}

impl Screen {
    pub fn notch(&self) -> Option<Rect> {
        let width = self.right.x - self.left.right();
        let real = self.safe_top > 0.0 && self.left.w > 0.0 && self.right.w > 0.0 && width > 0.0;
        real.then(|| {
            let top = self.frame.y + self.frame.h;
            Rect::new(self.left.right(), top - self.safe_top, width, self.safe_top)
        })
    }

    /// Whether the notch is the fixed one of older MacBooks and not a Dynamic Island.
    pub fn has_classic_notch(&self) -> bool {
        self.notch().is_some_and(|notch| notch.w > self.frame.w * CLASSIC_SHARE)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NotchLayout {
    /// Panel frame in global coordinates.
    pub frame: Rect,
    /// Height of the row that is always shown.
    pub header: f64,
    /// Width of the physical notch in the middle of the header, or 0 for a pill.
    pub notch_width: f64,
}

impl NotchLayout {
    /// `None` if there is nothing to show: the engine is idle and there is no notch to hide in.
    pub fn new(screen: &Screen, expanded: bool, active: bool) -> Option<Self> {
        let body = if expanded { BODY_HEIGHT } else { 0.0 };
        let (center, top, header, compact_width, notch_width) = match screen.notch() {
            Some(notch) => (
                notch.mid_x(),
                screen.frame.y + screen.frame.h,
                notch.h,
                // While idle the panel is exactly as large as the notch, so it cannot be seen.
                if active { notch.w + 2.0 * EAR } else { notch.w },
                notch.w,
            ),
            None if !active => return None,
            None => {
                let top = screen.visible.y + screen.visible.h - PILL_GAP;
                (screen.frame.mid_x(), top, PILL.1, PILL.0, 0.0)
            }
        };
        let width = if expanded {
            compact_width.max(EXPANDED_WIDTH)
        } else {
            compact_width
        };
        let width = width.min(screen.frame.w);
        let height = header + body;
        Some(Self {
            frame: Rect::new(center - width / 2.0, top - height, width, height),
            header,
            notch_width,
        })
    }

    /// Frames of the buttons in the expanded panel, measured from its top left: open the window,
    /// copy the address, and load or stop a model.
    pub fn buttons(&self) -> [Rect; 3] {
        let y = self.frame.h - 18.0 - BUTTON;
        [
            Rect::new(PAD, y, 116.0, BUTTON),
            Rect::new(PAD + 124.0, y, 112.0, BUTTON),
            Rect::new(self.frame.w - PAD - 78.0, y, 78.0, BUTTON),
        ]
    }

    /// Where the reason of a failure goes, below the name of the model.
    pub fn reason(&self) -> Rect {
        Rect::new(PAD, self.header + 40.0, self.frame.w - 2.0 * PAD, 72.0)
    }
}

/// Which display the panel is on and whether it is expanded.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NotchPanel {
    screens: Vec<Screen>,
    hovered: bool,
    pinned: bool,
}

impl NotchPanel {
    pub fn set_screens(&mut self, screens: Vec<Screen>) {
        self.screens = screens;
    }

    /// Whether a display has the fixed notch, where the app draws its own panel.
    pub fn classic(&self) -> bool {
        self.screens.iter().any(Screen::has_classic_notch)
    }

    /// Whether a display has a Dynamic Island.
    pub fn island(&self) -> bool {
        self.screens.iter().any(|s| s.notch().is_some() && !s.has_classic_notch())
    }

    pub fn hover(&mut self, inside: bool) {
        self.hovered = inside;
    }

    pub fn hovered(&self) -> bool {
        self.hovered
    }

    /// A click keeps the panel open without the pointer; another click releases it.
    pub fn click(&mut self) {
        self.pinned = !self.pinned;
    }

    pub fn expanded(&self) -> bool {
        self.hovered || self.pinned
    }

    /// On the first display with a notch, or else the main one. `None` without displays, or when
    /// there is nothing to show.
    pub fn layout(&self, active: bool) -> Option<NotchLayout> {
        let screen = self
            .screens
            .iter()
            .find(|s| s.has_classic_notch())
            .or_else(|| self.screens.iter().find(|s| s.notch().is_some()))
            .or_else(|| self.screens.first())?;
        NotchLayout::new(screen, self.expanded(), active)
    }
}

fn phase_color(phase: Phase) -> Color {
    match phase {
        Phase::Idle => DARK.muted,
        Phase::Running => [0.27, 0.83, 0.51, 1.0],
        Phase::Failed => [1.0, 0.49, 0.46, 1.0],
        Phase::Busy | Phase::NotResponding => [1.0, 0.74, 0.29, 1.0],
    }
}

/// Draw the panel into a canvas of the layout's size. `step` moves the meter of work without a
/// known end.
pub fn draw(canvas: &Canvas, layout: &NotchLayout, glance: &Glance, expanded: bool, step: u64) {
    let (w, h) = (layout.frame.w, layout.frame.h);
    let is_notch = layout.notch_width > 0.0;
    let radius = if expanded { 24.0 } else { (layout.header / 2.0 - 2.0).min(14.0) };
    let top_radius = if is_notch { 0.0 } else { radius.min(14.0) };
    canvas.fill_rounded(Rect::new(0.0, 0.0, w, h), top_radius, radius, [0.0, 0.0, 0.0, 1.0]);
    if glance.phase == Phase::Idle && !expanded {
        return;
    }

    let bold = |size, max_width| TextStyle {
        size,
        bold: true,
        color: DARK.text,
        align: Align::Left,
        max_width,
    };
    let muted = |size, max_width| TextStyle {
        bold: false,
        color: DARK.muted,
        ..bold(size, max_width)
    };
    let middle = h - layout.header / 2.0;
    let side = (w - layout.notch_width) / 2.0;
    let edge = if expanded { PAD } else { 14.0 };
    let color = phase_color(glance.phase);
    canvas.fill_rounded(Rect::new(edge, middle - 3.5, 7.0, 7.0), 3.5, 3.5, color);
    let label = TextStyle { color, ..bold(11.5, side - edge - 15.0) };
    canvas.text(&glance.label, edge + 13.0, middle - 4.0, label);
    let beside = match expanded {
        true if glance.status == glance.label => String::new(),
        true => glance.status.clone(),
        false => glance.beside(),
    };
    let room = if is_notch { side - edge - 4.0 } else { side - edge };
    canvas.text(&beside, w - edge, middle - 4.0, TextStyle { align: Align::Right, ..bold(11.5, room) });
    if !expanded {
        return;
    }

    let body = h - layout.header;
    let inner = w - 2.0 * PAD;
    if glance.phase == Phase::Failed {
        // The reason below it is a label, because it can take several lines.
        canvas.text(&glance.model, PAD, body - 28.0, bold(15.0, inner));
        return;
    }
    let width = canvas.text(&glance.value, PAD, body - 44.0, bold(32.0, inner));
    canvas.text(&glance.unit, PAD + width + 8.0, body - 44.0, muted(13.0, (inner - width - 8.0).max(0.0)));
    let note = TextStyle { align: Align::Right, ..bold(12.0, inner / 2.0) };
    let taken = canvas.text(&glance.note, w - PAD, 86.0, note);
    canvas.text(&glance.model, PAD, 86.0, muted(12.0, inner - taken - 12.0));
    let lit = match glance.fill {
        Some(share) => Lit::Share(share),
        None if glance.phase == Phase::Busy => Lit::Moving(step),
        None => return,
    };
    draw_meter(canvas, Rect::new(PAD, 62.0, inner, 14.0), STROKES, lit, &DARK);
}

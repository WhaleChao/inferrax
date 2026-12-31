//! Draws the figures of a running model, and the meter made of the slash in the Inferrax logo.

use crate::cg::{Align, Canvas, Color, TextStyle, text_width};
use crate::format;
use crate::geometry::Rect;
use crate::telemetry::{Metric, Telemetry};

/// Colours of the drawings. The lines use the cyan of the Inferrax logo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Palette {
    pub text: Color,
    pub muted: Color,
    pub grid: Color,
    pub line: Color,
    /// Strokes of a meter that are not lit.
    pub tick: Color,
    /// Lit strokes when there is not enough.
    pub warn: Color,
}

pub const DARK: Palette = Palette {
    text: [0.945, 0.953, 0.957, 1.0],
    muted: [0.647, 0.671, 0.694, 1.0],
    grid: [1.0, 1.0, 1.0, 0.11],
    line: [0.122, 0.839, 0.949, 1.0],
    tick: [0.255, 0.275, 0.294, 1.0],
    warn: [1.0, 0.74, 0.28, 1.0],
};

pub const LIGHT: Palette = Palette {
    text: [0.078, 0.094, 0.106, 1.0],
    muted: [0.349, 0.384, 0.416, 1.0],
    grid: [0.0, 0.0, 0.0, 0.11],
    line: [0.0, 0.455, 0.537, 1.0],
    tick: [0.827, 0.855, 0.875, 1.0],
    warn: [0.62, 0.38, 0.0, 1.0],
};

/// The same for people who asked macOS for more contrast.
pub const DARK_STRONG: Palette = Palette {
    muted: [0.851, 0.867, 0.882, 1.0],
    grid: [1.0, 1.0, 1.0, 0.4],
    tick: [0.38, 0.4, 0.42, 1.0],
    ..DARK
};

pub const LIGHT_STRONG: Palette = Palette {
    muted: [0.2, 0.227, 0.251, 1.0],
    grid: [0.0, 0.0, 0.0, 0.4],
    line: [0.0, 0.35, 0.42, 1.0],
    tick: [0.64, 0.67, 0.7, 1.0],
    ..LIGHT
};

/// Shortest time span shown, so the first samples do not fill the whole width.
const MIN_SPAN: f64 = 30.0;
/// Room for the labels at the right of the chart.
const SCALE_WIDTH: f64 = 44.0;
/// Width that a stroke of the meter leans to the right, per point of height.
const LEAN: f64 = 0.445;
const GIB: f64 = (1u64 << 30) as f64;

pub type Points = Vec<(f64, Option<f64>)>;

pub fn title(metric: Metric) -> &'static str {
    match metric {
        Metric::TokensPerSecond => "Speed",
        Metric::TimeToFirstToken => "First token after",
        Metric::Memory => "Memory",
        Metric::ActiveRequests => "Requests",
        Metric::TokenUsage => "Tokens",
    }
}

/// The newest value in pieces. The important ones are drawn larger.
fn pieces(metric: Metric, telemetry: &Telemetry) -> Vec<(String, bool)> {
    match metric {
        Metric::TokensPerSecond => vec![
            (format::speed(telemetry.tokens_per_second()), true),
            (" tokens per second".to_owned(), false),
        ],
        Metric::TimeToFirstToken => vec![(format::millis(telemetry.latest(|h| h.last_ttft_ms)), true)],
        Metric::Memory => vec![(format::bytes(telemetry.latest(|h| h.memory_bytes)), true)],
        Metric::ActiveRequests => {
            let mut pieces = vec![(format::count(telemetry.latest(|h| h.active_requests)), true)];
            if let Some(total) = telemetry.latest(|h| h.total_requests) {
                pieces.push((format!(" now, {} in total", format::short_count(Some(total))), false));
            }
            pieces
        }
        Metric::TokenUsage => vec![
            (format::short_count(telemetry.latest(|h| h.prompt_tokens_total)), true),
            (" read, ".to_owned(), false),
            (format::short_count(telemetry.latest(|h| h.output_tokens_total)), true),
            (" written".to_owned(), false),
        ],
    }
}

/// The newest value as text, for VoiceOver.
pub fn current(metric: Metric, telemetry: &Telemetry) -> String {
    let pieces = pieces(metric, telemetry);
    if pieces.iter().filter(|(_, large)| *large).all(|(text, _)| text == format::UNAVAILABLE) {
        return format::UNAVAILABLE.to_owned();
    }
    pieces.into_iter().map(|(text, _)| text).collect()
}

/// `mac_memory` is what this Mac has installed, in bytes.
pub fn draw_metric(
    canvas: &Canvas,
    rect: Rect,
    metric: Metric,
    telemetry: &Telemetry,
    mac_memory: u64,
    palette: &Palette,
) {
    match metric {
        Metric::TokensPerSecond => draw_speed(canvas, rect, telemetry, palette),
        Metric::Memory => draw_memory(canvas, rect, telemetry, mac_memory, palette),
        _ => draw_fact(canvas, rect, metric, telemetry, palette),
    }
}

fn style(size: f64, color: Color, max_width: f64) -> TextStyle {
    TextStyle {
        size,
        bold: false,
        color,
        align: Align::Left,
        max_width,
    }
}

/// Where the history of the speed is drawn.
fn speed_plot(rect: Rect) -> Rect {
    Rect::new(rect.x, rect.y + 20.0, rect.w - SCALE_WIDTH, rect.h - 84.0)
}

/// Whether the model runs but has not written anything yet.
fn waits(telemetry: &Telemetry) -> bool {
    telemetry.current().is_some() && telemetry.latest(|h| h.output_tokens_total).unwrap_or(0) == 0
}

/// The speed at the point of the history that is nearest to `x`, on top of the drawn figure.
pub fn draw_reading(canvas: &Canvas, rect: Rect, telemetry: &Telemetry, x: f64, palette: &Palette) {
    let plot = speed_plot(rect);
    if plot.h < 24.0 || waits(telemetry) {
        return;
    }
    let points = telemetry.points(|s| s.tokens_per_second);
    let (Some(&(start, _)), Some(&(end, _))) = (points.first(), points.last()) else {
        return;
    };
    // The same scale as in `draw_line`.
    let span = (end - start).max(MIN_SPAN);
    let width = plot.w - 3.0;
    let wanted = end - (1.0 - (x - plot.x) / width) * span;
    let nearest = points
        .iter()
        .filter_map(|&(at, value)| Some((at, value?)))
        .min_by(|a, b| (a.0 - wanted).abs().total_cmp(&(b.0 - wanted).abs()));
    let Some((at, value)) = nearest else {
        return;
    };
    let (ceiling, _) = round_scale(telemetry.peak_tokens_per_second().unwrap_or(0.0));
    let x = plot.x + (1.0 - (end - at) / span) * width;
    let y = plot.y + (value / ceiling).clamp(0.0, 1.0) * plot.h;
    canvas.fill_rect(Rect::new(x - 0.5, plot.y, 1.0, plot.h), palette.muted);
    canvas.fill_rounded(Rect::new(x - 4.0, y - 4.0, 8.0, 8.0), 4.0, 4.0, palette.line);
    let when = if end - at < 0.5 { "now".to_owned() } else { ago(end - at) };
    let text = format!("{} tokens per second, {when}", format::speed(Some(value)));
    let room = text_width(&text, 12.0, false) + 18.0;
    let right = x + 10.0;
    let left = if right + room <= plot.x + plot.w { right } else { (x - 10.0 - room).max(plot.x) };
    let top = plot.y + plot.h;
    canvas.fill_rounded(Rect::new(left, top - 22.0, room, 22.0), 8.0, 8.0, palette.tick);
    canvas.text(&text, left + 9.0, top - 15.0, style(12.0, palette.text, f64::MAX));
}

/// The current speed in big type above its history.
fn draw_speed(canvas: &Canvas, rect: Rect, telemetry: &Telemetry, palette: &Palette) {
    let base = rect.y + rect.h - 38.0;
    let muted = |size| style(size, palette.muted, rect.w);
    let rate = telemetry.tokens_per_second();
    let resting = rate == Some(0.0) && telemetry.latest(|h| h.active_requests) == Some(0);
    let (value, words) = match (rate, telemetry.last_speed()) {
        (None, _) => ("No reading".to_owned(), String::new()),
        // A zero would look like a problem.
        (_, Some(last)) if resting => ("Idle".to_owned(), format!("last {} tokens per second", format::speed(Some(last)))),
        _ => (format::speed(rate), "tokens per second".to_owned()),
    };
    let size = if rate.is_none() { 24.0 } else { 46.0 };
    let color = if rate.is_none() { palette.muted } else { palette.text };
    let width = canvas.text(&value, rect.x, base, TextStyle { bold: true, ..style(size, color, rect.w) });
    canvas.text(&words, rect.x + width + 9.0, base, muted(15.0));
    if let Some(peak) = telemetry.peak_tokens_per_second().filter(|&peak| peak > 0.0) {
        let right = TextStyle { align: Align::Right, ..muted(13.0) };
        canvas.text(&format!("Highest {}", format::speed(Some(peak))), rect.x + rect.w, base, right);
    }

    let plot = speed_plot(rect);
    if plot.h < 24.0 {
        return;
    }
    if waits(telemetry) {
        // A scale means nothing yet.
        canvas.fill_rect(Rect::new(plot.x, plot.y, rect.w, 1.0), palette.grid);
        let centre = TextStyle { align: Align::Center, ..muted(13.0) };
        canvas.text("Waiting for the first token.", rect.mid_x(), plot.y + plot.h / 2.0 - 4.0, centre);
        return;
    }
    let (ceiling, steps) = round_scale(telemetry.peak_tokens_per_second().unwrap_or(0.0));
    for step in 0..=steps {
        let value = ceiling * f64::from(step) / f64::from(steps);
        let y = (plot.y + plot.h * f64::from(step) / f64::from(steps)).round();
        canvas.fill_rect(Rect::new(plot.x, y, plot.w, 1.0), palette.grid);
        let label = if ceiling < 5.0 { format!("{value:.1}") } else { format!("{value:.0}") };
        let right = TextStyle { align: Align::Right, ..muted(11.0) };
        canvas.text(&label, rect.x + rect.w, y - 3.0, right);
    }
    if let Some(span) = draw_line(canvas, plot, &telemetry.points(|s| s.tokens_per_second), ceiling, palette.line) {
        canvas.text(&ago(span), plot.x, rect.y + 2.0, muted(11.0));
        let right = TextStyle { align: Align::Right, ..muted(11.0) };
        canvas.text("Now", plot.x + plot.w, rect.y + 2.0, right);
    }
}

fn ago(seconds: f64) -> String {
    if seconds < 90.0 {
        format!("{seconds:.0} s ago")
    } else {
        format!("{:.0} min ago", seconds / 60.0)
    }
}

/// A round number above `highest`, and into how many parts to divide it.
fn round_scale(highest: f64) -> (f64, u32) {
    if highest <= 0.0 {
        return (10.0, 2);
    }
    let unit = 10f64.powf(highest.log10().floor());
    [(1.0, 2), (2.0, 2), (3.0, 3), (4.0, 2), (5.0, 2), (6.0, 3), (8.0, 2), (10.0, 2)]
        .into_iter()
        .map(|(factor, steps)| (factor * unit, steps))
        .find(|(ceiling, _)| *ceiling >= highest * 1.02)
        .unwrap_or((20.0 * unit, 2))
}

/// A name with its value below it.
fn draw_fact(canvas: &Canvas, rect: Rect, metric: Metric, telemetry: &Telemetry, palette: &Palette) {
    let top = rect.y + rect.h;
    canvas.text(title(metric), rect.x, top - 13.0, style(13.0, palette.muted, rect.w));
    let mut x = rect.x;
    for (text, large) in pieces(metric, telemetry) {
        let known = text != format::UNAVAILABLE;
        let style = TextStyle {
            bold: large && known,
            ..style(
                if large { 19.0 } else { 13.0 },
                if large && known { palette.text } else { palette.muted },
                (rect.x + rect.w - x).max(0.0),
            )
        };
        x += canvas.text(&text, x, top - 37.0, style);
    }
}

/// Memory of the model next to what the Mac has.
fn draw_memory(canvas: &Canvas, rect: Rect, telemetry: &Telemetry, mac_memory: u64, palette: &Palette) {
    let base = rect.y + rect.h - 13.0;
    let muted = style(13.0, palette.muted, rect.w);
    canvas.text(title(Metric::Memory), rect.x, base, muted);
    let used = telemetry.latest(|h| h.memory_bytes);
    let mut rest = String::new();
    if mac_memory > 0 {
        rest = format!(" of {:.0} GB", mac_memory as f64 / GIB);
    }
    if let Some(peak) = telemetry.latest(|h| h.memory_peak_bytes).filter(|_| used.is_some()) {
        rest += &format!(", highest {}", format::bytes(Some(peak)));
    }
    let right = rect.x + rect.w - text_width(&rest, 13.0, false);
    canvas.text(&rest, right, base, TextStyle { max_width: f64::MAX, ..muted });
    let value = TextStyle { bold: true, align: Align::Right, color: palette.text, ..muted };
    canvas.text(&format::bytes(used), right, base, value);
    let share = used.filter(|_| mac_memory > 0).map_or(0.0, |used| used as f64 / mac_memory as f64);
    let meter = Rect::new(rect.x, rect.y, rect.w, rect.h - 23.0);
    draw_meter(canvas, meter, memory_strokes(mac_memory), Lit::Share(share), palette);
}

/// One stroke for each GB, as long as they stay easy to see.
pub fn memory_strokes(mac_memory: u64) -> usize {
    ((mac_memory as f64 / GIB).round() as usize).clamp(8, 64)
}

/// Which strokes of a meter are lit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lit {
    /// From the left, from 0 to 1.
    Share(f64),
    /// A few strokes that move on with each step, for work without a known end.
    Moving(u64),
}

/// A row of slanted strokes, like the slash in the logo.
pub fn draw_meter(canvas: &Canvas, rect: Rect, strokes: usize, lit: Lit, palette: &Palette) {
    let lean = rect.h * LEAN;
    let pitch = (rect.w - lean) / strokes as f64;
    let width = (pitch * 0.72).max(1.5);
    let on = |i: usize| match lit {
        Lit::Share(share) if share <= 0.0 => false,
        // Something is always more than nothing.
        Lit::Share(share) => i < ((share.min(1.0) * strokes as f64).round() as usize).max(1),
        Lit::Moving(step) => (i + strokes - (step % strokes as u64) as usize) % strokes < 5,
    };
    for i in 0..strokes {
        let x = rect.x + i as f64 * pitch;
        let shape = [
            (x, rect.y),
            (x + width, rect.y),
            (x + width + lean, rect.y + rect.h),
            (x + lean, rect.y + rect.h),
        ];
        canvas.fill_polygon(&shape, if on(i) { palette.line } else { palette.tick });
    }
}

/// Draw the points on a scale from zero to `ceiling`, with the newest sample at the right edge.
/// Returns the time span shown, or `None` if no sample has a value, in which case nothing is drawn.
fn draw_line(canvas: &Canvas, plot: Rect, points: &Points, ceiling: f64, color: Color) -> Option<f64> {
    points.iter().find(|(_, value)| value.is_some())?;
    let (start, end) = (points.first()?.0, points.last()?.0);
    let span = (end - start).max(MIN_SPAN);
    // Keeps the end marker inside the plot.
    let width = plot.w - 3.0;
    let place = |&(at, value): &(f64, Option<f64>)| {
        value.map(|v| {
            let x = plot.x + (1.0 - (end - at) / span) * width;
            (x, plot.y + (v / ceiling).clamp(0.0, 1.0) * plot.h)
        })
    };
    // A missing value leaves a gap instead of dropping the line to zero.
    for run in points.split(|(_, value)| value.is_none()) {
        let line: Vec<(f64, f64)> = run.iter().filter_map(place).collect();
        let (Some(&first), Some(&last)) = (line.first(), line.last()) else {
            continue;
        };
        let mut area = line.clone();
        area.extend([(last.0, plot.y), (first.0, plot.y)]);
        canvas.fill_polygon(&area, [color[0], color[1], color[2], 0.12]);
        // Two points wide, so a line of zeros still covers whole pixels.
        canvas.stroke_line(&line, 2.0, color);
        let newest = run.last().is_some_and(|p| p.0 == end);
        if newest || line.len() == 1 {
            canvas.fill_rounded(Rect::new(last.0 - 2.5, last.1 - 2.5, 5.0, 5.0), 2.5, 2.5, color);
        }
    }
    Some(span)
}

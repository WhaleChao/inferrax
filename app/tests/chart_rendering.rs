mod support;

use inferrax_app::cg::{Bitmap, Canvas, Color};
use inferrax_app::chart::{DARK, DARK_STRONG, LIGHT, LIGHT_STRONG, Lit, Palette, draw_meter, draw_metric, draw_reading};
use inferrax_app::engine::EngineState;
use inferrax_app::geometry::Rect;
use inferrax_app::health::Health;
use inferrax_app::telemetry::{Metric, Telemetry};
use inferrax_app::window;
use std::time::{Duration, Instant};
use support::{Rig, health};

const SIZE: (usize, usize) = (280, 140);
/// Rows above the plot or the meter, which hold the name and the value.
const HEADER: usize = 42;
const AREA: Rect = Rect::new(0.0, 0.0, SIZE.0 as f64, SIZE.1 as f64);
const MAC_MEMORY: u64 = 64 << 30;

fn render(draw: impl FnOnce(&Canvas)) -> Vec<[u8; 4]> {
    let bitmap = Bitmap::new(SIZE.0, SIZE.1).unwrap();
    draw(&bitmap.canvas());
    bitmap.pixels()
}

fn metric(metric: Metric, telemetry: &Telemetry, palette: &Palette) -> Vec<[u8; 4]> {
    render(|c| draw_metric(c, AREA, metric, telemetry, MAC_MEMORY, palette))
}

/// Positions of the pixels that have a line colour.
fn line_pixels(pixels: &[[u8; 4]], color: Color) -> Vec<usize> {
    let near = |p: &[u8; 4]| (0..3).all(|i| (f64::from(p[i]) - color[i] * 255.0).abs() < 6.0) && p[3] == 255;
    (0..pixels.len()).filter(|&i| near(&pixels[i])).collect()
}

/// Every metric rises and falls with `values`.
fn telemetry(values: &[u64]) -> Telemetry {
    let start = Instant::now();
    let mut telemetry = Telemetry::default();
    let mut total = 100;
    for (i, &value) in values.iter().enumerate() {
        total += value;
        let mut sample = health(total);
        sample.prompt_tokens_total = Some(total * 2);
        sample.last_ttft_ms = Some(value as f64);
        sample.memory_bytes = Some(value << 30);
        sample.active_requests = Some(value);
        telemetry.record(sample, start + Duration::from_secs(10 * i as u64));
    }
    telemetry
}

#[test]
fn every_figure_draws_its_data() {
    let rising = telemetry(&[1, 2, 5, 9, 14]);
    // The sum differs as well, because the token figure shows totals.
    let falling = telemetry(&[24, 9, 5, 2, 1]);
    for palette in [&DARK, &LIGHT] {
        for which in Metric::ALL {
            assert!(metric(which, &rising, palette) != metric(which, &falling, palette), "{which:?}");
        }
        let line = line_pixels(&metric(Metric::TokensPerSecond, &rising, palette), palette.line);
        assert!(line.len() > 50, "{} line pixels", line.len());
    }
}

#[test]
fn the_memory_meter_shows_the_share_of_the_mac() {
    let lit = |gb| line_pixels(&metric(Metric::Memory, &telemetry(&[gb]), &DARK), DARK.line).len() as f64;
    let (quarter, half) = (lit(16), lit(32));
    assert!(quarter > 100.0, "nothing is lit");
    assert!((half / quarter - 2.0).abs() < 0.1, "{quarter} and {half}");
}

#[test]
fn a_meter_lights_strokes_from_the_left() {
    let lit = |lit| line_pixels(&render(|c| draw_meter(c, AREA, 20, lit, &DARK)), DARK.line);
    assert!(lit(Lit::Share(0.0)).is_empty());
    let one = lit(Lit::Share(0.001)).len();
    assert!(one > 0, "a little is more than nothing");
    let all = lit(Lit::Share(7.0)).len();
    assert!(all > 19 * one && all < 21 * one, "{one} and {all}");
    assert_ne!(lit(Lit::Moving(1)), lit(Lit::Moving(2)));
    assert_eq!(lit(Lit::Moving(1)), lit(Lit::Moving(21)));
}

/// WCAG contrast between two opaque colours.
fn contrast(a: Color, b: Color) -> f64 {
    let light = |c: Color| {
        let part = |v: f64| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
        0.2126 * part(c[0]) + 0.7152 * part(c[1]) + 0.0722 * part(c[2])
    };
    let (a, b) = (light(a) + 0.05, light(b) + 0.05);
    a.max(b) / a.min(b)
}

#[test]
fn text_and_lines_stand_out_in_both_appearances() {
    let check = |palette: &Palette, page: Color| {
        for color in [palette.text, palette.muted] {
            assert!(contrast(color, page) >= 4.5, "{color:?} on {page:?}");
        }
        assert!(contrast(palette.line, page) >= 3.0, "{page:?}");
        assert!(contrast(palette.line, palette.tick) >= 3.0, "lit strokes look like the others on {page:?}");
    };
    // The page in the bridge.
    let (dark, light) = ([0.106, 0.114, 0.122, 1.0], [1.0, 1.0, 1.0, 1.0]);
    for (usual, strong, page) in [(&DARK, &DARK_STRONG, dark), (&LIGHT, &LIGHT_STRONG, light)] {
        check(usual, page);
        check(strong, page);
        assert!(contrast(strong.muted, page) >= 7.0);
        assert!(contrast(strong.tick, page) > contrast(usual.tick, page));
        // The value read from the chart is on this colour.
        for palette in [usual, strong] {
            assert!(contrast(palette.text, palette.tick) >= 4.5, "{:?}", palette.tick);
        }
    }
}

#[test]
fn titles_and_values_are_never_cut_off() {
    // The rows above the plot, for a figure of this width.
    let header = |width: usize, which: Metric, telemetry: &Telemetry| -> Vec<Vec<[u8; 4]>> {
        let bitmap = Bitmap::new(width, SIZE.1).unwrap();
        let area = Rect::new(0.0, 0.0, width as f64, SIZE.1 as f64);
        draw_metric(&bitmap.canvas(), area, which, telemetry, MAC_MEMORY, &DARK);
        let rows = if which == Metric::Memory { 18 } else { HEADER };
        bitmap.pixels().chunks(width).take(rows).map(<[_]>::to_vec).collect()
    };
    let mut rig = Rig::on_free_port();
    rig.click("load");
    rig.wait_for(EngineState::Running);
    for size in [window::MIN_PAGE, window::DEFAULT_PAGE] {
        let controls = window::controls(&rig.app, &rig.engine(), size);
        for (input, output) in [(12_345, 6_789), (1_234_567, 123_456), (98_765_432_100, 12_345_678_901)] {
            let mut telemetry = Telemetry::default();
            let mut sample = health(output);
            sample.prompt_tokens_total = Some(input);
            sample.last_ttft_ms = Some(9_999.0);
            sample.memory_bytes = Some(511 << 30);
            sample.memory_peak_bytes = Some(511 << 30);
            sample.active_requests = Some(4_096);
            sample.total_requests = Some(98_765);
            let start = Instant::now();
            telemetry.record(health(output - 1_234), start);
            telemetry.record(sample, start + Duration::from_secs(1));
            for which in Metric::ALL {
                let id = window::chart_id(which);
                let width = controls.iter().find(|c| c.id == id).unwrap().frame.w as usize;
                let wide = header(1000, which, &telemetry);
                for (y, (narrow, wide)) in header(width, which, &telemetry).iter().zip(&wide).enumerate() {
                    // Text that fits is the same as on a very wide figure, at the left and the
                    // right edge.
                    let same = narrow.iter().zip(wide).take_while(|(a, b)| a == b).count();
                    let rest = &narrow[same..];
                    assert!(wide.ends_with(rest), "{which:?} is cut off at {width} points, row {y}, {input} in");
                }
            }
        }
    }
}

#[test]
fn missing_values_do_not_look_like_zeros() {
    let blank = render(|_| {});
    for which in Metric::ALL {
        let empty = metric(which, &Telemetry::default(), &DARK);
        assert!(empty != blank, "{which:?}");
        assert!(line_pixels(&empty, DARK.line).is_empty(), "{which:?} drew a line");
        assert!(empty != metric(which, &telemetry(&[0, 0, 0]), &DARK), "{which:?}");
    }
    let zeros = metric(Metric::TokensPerSecond, &telemetry(&[0, 0, 0]), &DARK);
    assert!(line_pixels(&zeros, DARK.line).len() > 50, "real zeros are hidden");
}

#[test]
fn a_missing_value_leaves_a_gap() {
    let speed = |gap: bool| {
        let start = Instant::now();
        let mut telemetry = Telemetry::default();
        for i in 0..5 {
            let sample = if gap && i == 2 { Health::default() } else { health(100 + 50 * i) };
            telemetry.record(sample, start + Duration::from_secs(10 * i));
        }
        metric(Metric::TokensPerSecond, &telemetry, &DARK)
    };
    // The chart leaves room for its scale at the right.
    let middle = (SIZE.0 - 44) / 2;
    let column = |pixels: &[[u8; 4]]| line_pixels(pixels, DARK.line).into_iter().any(|i| i % SIZE.0 == middle);
    assert!(column(&speed(false)));
    assert!(!column(&speed(true)));
}

#[test]
fn pointing_at_the_history_reads_a_value() {
    let read = |telemetry: &Telemetry, x: f64| {
        render(|c| {
            draw_metric(c, AREA, Metric::TokensPerSecond, telemetry, MAC_MEMORY, &DARK);
            draw_reading(c, AREA, telemetry, x, &DARK);
        })
    };
    let plain = |telemetry: &Telemetry| metric(Metric::TokensPerSecond, telemetry, &DARK);
    let history = telemetry(&[1, 2, 5, 9, 14]);
    assert!(read(&history, 20.0) != plain(&history), "nothing is shown");
    assert!(read(&history, 20.0) != read(&history, 200.0), "every point reads the same");
    assert!(read(&history, 0.0) == read(&history, -90.0), "it stays on the history");
    // Without a value there is nothing to read.
    let empty = Telemetry::default();
    assert!(read(&empty, 20.0) == plain(&empty));
}

#[test]
fn says_that_it_waits_before_the_first_token() {
    let start = Instant::now();
    let mut waiting = Telemetry::default();
    waiting.record(health(0), start);
    waiting.record(health(0), start + Duration::from_secs(1));
    let line = |t: &Telemetry| line_pixels(&metric(Metric::TokensPerSecond, t, &DARK), DARK.line).len();
    assert_eq!(line(&waiting), 0);
    waiting.record(health(40), start + Duration::from_secs(2));
    assert!(line(&waiting) > 10);
}

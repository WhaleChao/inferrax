//! Text for telemetry values. A missing value is never shown as zero.

use std::time::Duration;

/// Stands in for a value that is not known.
pub const UNAVAILABLE: &str = "—";

fn or_unavailable<T>(value: Option<T>, show: impl FnOnce(T) -> String) -> String {
    value.map_or_else(|| UNAVAILABLE.to_owned(), show)
}

/// A speed without its unit.
pub fn speed(value: Option<f64>) -> String {
    or_unavailable(value, |v| format!("{v:.1}"))
}

pub fn rate(value: Option<f64>) -> String {
    format!("{} tok/s", speed(value))
}

pub fn millis(value: Option<f64>) -> String {
    or_unavailable(value, |v| match v {
        v if v >= 9_950.0 => format!("{:.1} s", v / 1000.0),
        v if v >= 999.5 => format!("{:.2} s", v / 1000.0),
        v => format!("{v:.0} ms"),
    })
}

/// Memory, in the units that macOS uses for it. A Mac with "64 GB" has 64 times 2^30 bytes.
pub fn bytes(value: Option<u64>) -> String {
    or_unavailable(value, |v| {
        let v = v as f64;
        if v >= (1u64 << 30) as f64 {
            format!("{:.1} GB", v / (1u64 << 30) as f64)
        } else {
            format!("{:.0} MB", v / (1u64 << 20) as f64)
        }
    })
}

/// Used memory next to what the Mac has, such as "18.4 of 64 GB".
pub fn memory_of(used: u64, installed: u64) -> String {
    if installed == 0 {
        return bytes(Some(used));
    }
    let gb = |v: u64| v as f64 / (1u64 << 30) as f64;
    format!("{:.1} of {:.0} GB", gb(used), gb(installed))
}

/// A rough time that is still to come.
pub fn time_left(seconds: f64) -> String {
    match seconds {
        s if s < 60.0 => "less than a minute left".to_owned(),
        s if s < 5_400.0 => format!("about {:.0} min left", (s / 60.0).ceil()),
        s => format!("about {:.0} h left", s / 3_600.0),
    }
}

/// Size on disk, in the decimal units Finder shows.
pub fn disk_size(bytes: u64) -> String {
    let v = bytes as f64;
    match v {
        v if v >= 99.5e9 => format!("{:.0} GB", v / 1e9),
        v if v >= 0.9995e9 => format!("{:.1} GB", v / 1e9),
        v if v >= 1e6 => format!("{:.0} MB", v / 1e6),
        v => format!("{:.0} KB", (v / 1e3).ceil()),
    }
}

pub fn percent(value: Option<f64>) -> String {
    or_unavailable(value, |v| format!("{:.0}%", v * 100.0))
}

pub fn count(value: Option<u64>) -> String {
    or_unavailable(value, |v| {
        let digits = v.to_string();
        let mut out = String::new();
        for (i, c) in digits.chars().enumerate() {
            if i > 0 && (digits.len() - i).is_multiple_of(3) {
                out.push(',');
            }
            out.push(c);
        }
        out
    })
}

/// A large count in a few characters, such as 12.3k.
pub fn short_count(value: Option<u64>) -> String {
    or_unavailable(value, |v| {
        if v < 1_000 {
            return v.to_string();
        }
        let mut scaled = v as f64 / 1e3;
        let mut unit = 0;
        let units = ["k", "M", "B", "T"];
        // 999,999 would round to "1000k".
        while scaled >= 999.5 && unit + 1 < units.len() {
            scaled /= 1e3;
            unit += 1;
        }
        if scaled < 99.95 { format!("{scaled:.1}{}", units[unit]) } else { format!("{scaled:.0}{}", units[unit]) }
    })
}

/// How long something took, in words short enough for a status line.
pub fn duration(time: Duration) -> String {
    match time.as_secs() {
        s if s < 60 => format!("{s} s"),
        s if s < 3600 => format!("{} min {} s", s / 60, s % 60),
        s => format!("{} h {} min", s / 3600, s % 3600 / 60),
    }
}

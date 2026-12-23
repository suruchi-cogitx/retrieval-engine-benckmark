//! Log lines with a UTC timestamp and a level, without an extra library.
//!
//! `log_info!` goes to standard output; `log_warn!` and `log_error!` go to
//! standard error. API keys are never logged: only user names, which come
//! from the keys.

use std::fmt::Arguments;
use std::time::{SystemTime, UNIX_EPOCH};

macro_rules! log_info {
    ($($arg:tt)*) => { $crate::logging::line("INFO", format_args!($($arg)*)) };
}

macro_rules! log_warn {
    ($($arg:tt)*) => { $crate::logging::line("WARN", format_args!($($arg)*)) };
}

macro_rules! log_error {
    ($($arg:tt)*) => { $crate::logging::line("ERROR", format_args!($($arg)*)) };
}

pub(crate) use {log_error, log_info, log_warn};

pub fn line(level: &str, message: Arguments) {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let text = format!("{} {level:<5} {message}", timestamp(now.as_secs(), now.subsec_millis()));
    if level == "INFO" {
        println!("{text}");
    } else {
        eprintln!("{text}");
    }
}

/// `2026-12-22T11:38:48.000Z` for a time in seconds since 1970, in UTC.
fn timestamp(seconds: u64, millis: u32) -> String {
    let (year, month, day) = civil_from_days((seconds / 86_400) as i64);
    let time = seconds % 86_400;
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{millis:03}Z",
        time / 3600,
        time % 3600 / 60,
        time % 60
    )
}

/// The calendar date of a day number (0 is 1970-01-01). Howard Hinnant's
/// well-known algorithm for the proleptic Gregorian calendar.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let day_of_era = z.rem_euclid(146_097);
    let year_of_era = (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = (day_of_year - (153 * shifted_month + 2) / 5 + 1) as u32;
    let month = (if shifted_month < 10 { shifted_month + 3 } else { shifted_month - 9 }) as u32;
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamps_are_utc_dates() {
        assert_eq!(timestamp(0, 0), "1970-01-01T00:00:00.000Z");
        // A leap day.
        assert_eq!(timestamp(951_782_400, 5), "2000-02-29T00:00:00.005Z");
        // When the first key of this project was made.
        assert_eq!(timestamp(1_797_939_528, 123), "2026-12-22T11:38:48.123Z");
        assert_eq!(timestamp(1_798_761_599, 999), "2026-12-31T23:59:59.999Z");
    }
}

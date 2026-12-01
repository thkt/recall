use super::*;

#[test]
fn calendar_dates_and_epoch_days_agree_in_both_directions() {
    for (days, date) in [
        (-719_469, (0, 2, 29)),
        (-719_468, (0, 3, 1)),
        (-25_509, (1900, 2, 28)),
        (-1, (1969, 12, 31)),
        (0, (1970, 1, 1)),
        (1, (1970, 1, 2)),
        (365, (1971, 1, 1)),
        (10_000, (1997, 5, 19)),
        (19_782, (2024, 2, 29)),
        (19_783, (2024, 3, 1)),
        (20_000, (2024, 10, 4)),
    ] {
        assert_eq!(civil_from_days(days), date);
        assert_eq!(days_from_civil(date.0, date.1, date.2), Some(days));
    }
}

#[test]
fn impossible_dates_are_rejected() {
    for (y, m, d) in [
        (2024, 0, 1),
        (2024, 13, 1),
        (2024, 1, 0),
        (2024, 1, 32),
        (1900, 2, 29),
        (2023, 2, 29),
        (2024, 2, 30),
        (2024, 4, 31),
        (2024, 6, 31),
        (2024, 9, 31),
        (2024, 11, 31),
    ] {
        assert_eq!(days_from_civil(y, m, d), None, "{y}-{m}-{d}");
    }
}

#[test]
fn format_timestamp_prints_the_utc_calendar_date_or_unknown() {
    for (input, expected) in [
        (None, "unknown"),
        (Some(0), "1970-01-01"),
        (Some(1709251200000), "2024-03-01"),
        (Some(-1), "1969-12-31"),
        (Some(-MS_PER_DAY), "1969-12-31"),
    ] {
        assert_eq!(format_timestamp(input), expected, "input: {input:?}");
    }
}

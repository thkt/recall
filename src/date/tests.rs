use super::*;

#[test]
fn gregorian_months_match_sqlite_in_both_directions() {
    let conn = rusqlite::Connection::open_in_memory().unwrap();
    let mut month_bounds = conn.prepare(
        "SELECT unixepoch(?1) / 86400, CAST(strftime('%d', ?1, '+1 month', '-1 day') AS INTEGER)"
    ).unwrap();
    for year in 0..=2400 {
        for month in 1..=12 {
            let first = format!("{year:04}-{month:02}-01");
            let (epoch, last): (i64, i64) =
                month_bounds.query_row([&first], |r| r.try_into()).unwrap();
            for day in 1..=last {
                let days = epoch + day - 1;
                assert_eq!(civil_from_days(days), (year, month, day), "{first}");
                assert_eq!(days_from_civil(year, month, day), Some(days), "{first}");
            }
            for day in [0, last + 1] {
                assert_eq!(days_from_civil(year, month, day), None, "{first}");
            }
        }
        for month in [0, 13] {
            assert_eq!(days_from_civil(year, month, 1), None);
        }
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

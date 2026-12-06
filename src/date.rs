pub const MS_PER_DAY: i64 = 86_400_000;

pub(crate) fn day_cutoff(now: i64, days: i64) -> i64 {
    let cutoff = i128::from(now) - i128::from(days) * i128::from(MS_PER_DAY);
    i64::try_from(cutoff.clamp(i128::from(i64::MIN), i128::from(i64::MAX)))
        .expect("clamped timestamp")
}

pub fn days_from_civil(year: i64, month: i64, day: i64) -> Option<i64> {
    let max_day = match month {
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        1..=12 => 31,
        _ => return None,
    };
    if !(1..=max_day).contains(&day) {
        return None;
    }
    let (y, m) = if month <= 2 {
        (year - 1, month + 9)
    } else {
        (year, month - 3)
    };
    let preceding_years = y * 365 + y.div_euclid(4) - y.div_euclid(100) + y.div_euclid(400);
    let doy = (153 * m + 2) / 5 + day - 1;
    Some(preceding_years + doy - 719468)
}

pub fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m, d)
}

fn digits(field: &str) -> Option<i64> {
    field
        .bytes()
        .all(|b| b.is_ascii_digit())
        .then(|| field.parse().ok())
        .flatten()
}

fn three_fields(text: &str, separator: char) -> Option<(&str, &str, &str)> {
    let (first, rest) = text.split_once(separator)?;
    let (second, third) = rest.split_once(separator)?;
    (!third.contains(separator)).then_some((first, second, third))
}

pub(crate) fn parse_calendar_date(date: &str) -> Option<i64> {
    let (year, month, day) = three_fields(date, '-')?;
    if (year.len(), month.len(), day.len()) != (4, 2, 2) {
        return None;
    }
    days_from_civil(digits(year)?, digits(month)?, digits(day)?)
}

pub(crate) fn parse_iso_timestamp(s: &str) -> Option<i64> {
    let (date, time) = s.trim().split_once('T')?;
    let days = parse_calendar_date(date)?;
    let time = time.strip_suffix('Z')?;
    let (clock, fraction) = time.split_once('.').unwrap_or((time, ""));
    let (hour, min, sec) = three_fields(clock, ':')?;
    if [hour, min, sec].iter().any(|field| field.len() != 2) {
        return None;
    }
    let (hour, min, sec) = (digits(hour)?, digits(min)?, digits(sec)?);
    if hour >= 24 || min >= 60 || sec >= 60 || !fraction.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let millis: i64 = fraction
        .bytes()
        .zip([100, 10, 1])
        .map(|(b, place)| i64::from(b - b'0') * place)
        .sum();
    Some(days * MS_PER_DAY + hour * 3_600_000 + min * 60_000 + sec * 1000 + millis)
}

pub fn format_timestamp(ts_ms: Option<i64>) -> String {
    let Some(ts) = ts_ms else {
        return "unknown".to_owned();
    };
    let (y, m, d) = civil_from_days(ts.div_euclid(MS_PER_DAY));
    format!("{y:04}-{m:02}-{d:02}")
}

#[cfg(test)]
mod tests;

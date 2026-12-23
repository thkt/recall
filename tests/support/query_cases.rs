use serde_json::{Value, json};

const TERMS: [&str; 6] = ["認証", "決済", "auth", "fee", "beta", "x"];
type Record = (String, Vec<&'static str>, String);

pub fn records() -> Vec<Record> {
    let mut records = Vec::new();
    for n in 0..64 {
        let id = format!("case-{n:02}");
        let mut words: Vec<_> = TERMS
            .iter()
            .rev()
            .enumerate()
            .filter(|(i, _)| n & (1 << i) != 0)
            .map(|(_, term)| *term)
            .collect();
        words.sort_unstable();
        let text = if words.is_empty() {
            "unrelated".to_owned()
        } else {
            words.join(" ")
        };
        records.push((id, words, text));
    }
    records
}

pub fn ids(hits: &[Value]) -> Vec<&str> {
    let mut ids: Vec<_> = hits
        .iter()
        .map(|r| r["session_id"].as_str().unwrap())
        .collect();
    ids.sort_unstable();
    ids
}

pub fn check(records: &[Record], exhaustive: bool, run: impl Fn(&[&str]) -> Value) {
    for (id, _, text) in records {
        if !exhaustive && !matches!(id.as_str(), "case-00" | "case-01" | "case-63") {
            continue;
        }
        assert_eq!(
            run(&["show", id])["messages"],
            json!([{"role":"user","text":text}])
        );
    }
    for a in TERMS {
        for b in TERMS {
            if !exhaustive
                && !matches!(
                    (a, b),
                    ("認証", "auth") | ("x", "決済") | ("fee", "beta") | ("auth", "auth")
                )
            {
                continue;
            }
            let check = |query: String, matches: fn(bool, bool, bool) -> bool| {
                let expected: Vec<_> = records
                    .iter()
                    .filter(|(_, words, _)| {
                        matches(
                            words.contains(&a),
                            words.contains(&b),
                            words.contains(&"fee"),
                        )
                    })
                    .map(|(id, _, _)| id.as_str())
                    .collect();
                assert_eq!(
                    ids(run(&["search", &query, "--limit", "100"])["results"]
                        .as_array()
                        .unwrap()),
                    expected,
                    "{query}"
                );
            };
            check(format!("{a} AND {b}"), |x, y, _| x && y);
            check(format!("{a} OR {b}"), |x, y, _| x || y);
            check(format!("{a} NOT {b}"), |x, y, _| x && !y);
            check(format!("({a} OR {b}) NOT fee"), |x, y, fee| {
                (x || y) && !fee
            });
        }
    }
}

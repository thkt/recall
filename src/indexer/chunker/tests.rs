use super::*;

use Role::{Assistant, User};

#[track_caller]
fn assert_chunks<S: AsRef<str>>(
    messages: &[(i64, Role, &str)],
    format: ChunkFormat,
    expected: impl IntoIterator<Item = (S, i64, i64)>,
) {
    let messages = messages
        .iter()
        .map(|&(id, role, text)| {
            let text = text.to_owned();
            (id, Message { role, text })
        })
        .collect_vec();
    let mut expected = expected.into_iter();
    let mut seen = 0;
    let count = visit_chunks(&messages, format, |text, lo, hi| {
        let (body, start, end) = expected.next().expect("unexpected extra chunk");
        assert_eq!((text, lo, hi), (body.as_ref(), start, end));
        seen += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(count, seen);
    assert!(expected.next().is_none(), "missing chunk");
}

#[test]
fn each_nonempty_question_owns_the_following_answers_including_their_empty_rows() {
    assert_chunks::<&str>(&[], ChunkFormat::Fragmented, []);
    let messages = [
        (1, Assistant, "orphan"),
        (3, User, "first"),
        (5, Assistant, ""),
        (7, Assistant, "a"),
        (11, Assistant, "b"),
        (13, Assistant, ""),
        (15, User, ""),
        (17, Assistant, "ignored"),
        (19, User, "alone"),
        (23, User, "last"),
        (29, Assistant, ""),
        (31, User, "with a leading newline"),
        (37, Assistant, "\nanswer"),
    ];
    assert_chunks(
        &messages,
        ChunkFormat::Fragmented,
        [
            ("first\na\nb", 3, 13),
            ("alone", 19, 19),
            ("last", 23, 29),
            ("with a leading newline\n\nanswer", 31, 37),
        ],
    );
}

fn assert_turn(question: &str, answers: &[&str], expected: impl IntoIterator<Item = String>) {
    let mut rows = vec![(10, User, question)];
    for (&answer, id) in answers.iter().zip(11..) {
        rows.push((id, Assistant, answer));
    }
    let hi = rows.last().unwrap().0;
    assert_chunks(
        &rows,
        ChunkFormat::Original,
        expected.into_iter().map(|body| (body, 10, hi)),
    );
}

#[test]
fn each_answer_chunk_repeats_the_question_at_a_line_or_merged_paragraph_boundary() {
    let check = |answers: &[&str], parts: [String; 2]| {
        assert_turn("質問", answers, parts.map(|s| format!("質問\n{s}")));
    };
    let line = "line\n";
    check(
        &[&line.repeat(5000)],
        [line.repeat(3198), line.repeat(1802)],
    );
    let half = line.repeat(2000);
    check(&[&half, &half], [format!("{half}\n"), half.clone()]);
    let near_limit = "a".repeat(15_991);
    check(
        &[&format!("{near_limit}\n\n\nz")],
        [format!("{near_limit}\n\n"), "z".into()],
    );
}

#[test]
fn paragraph_splits_keep_utf8_text_with_and_without_a_question_prefix() {
    let first = format!("{}\n\n", "界".repeat(4000));
    let second = "末".repeat(2000);
    let text = format!("{first}{second}");
    assert_turn(
        "質問",
        &[&text],
        [format!("質問\n{first}"), format!("質問\n{second}")],
    );
    assert_turn(&text, &[], [first, second]);
}

#[test]
fn the_question_is_repeated_if_the_answer_fits_or_any_utf8_character_can_fit() {
    for (size, answer, repeats) in [
        (15_998, "こんにちは世界", false),
        (15_998, "x", true),
        (15_995, "日本語のテキスト", true),
        (15_995, "🦀🦀", true),
    ] {
        let question = "a".repeat(size);
        let expected = if repeats {
            answer.chars().map(|c| format!("{question}\n{c}")).collect()
        } else {
            vec![question.clone(), answer.to_owned()]
        };
        assert_turn(&question, &[answer], expected);
    }
}

#[test]
fn only_qa_bodies_over_4096_bytes_are_split() {
    for bytes in [1, 4095, 4096, 4097, 8000, 8001, 15999, 16000, 16001, 32001] {
        let text = "a".repeat(bytes);
        let expected = text
            .as_bytes()
            .chunks(16_000)
            .flat_map(|qa| qa.chunks(4096))
            .map(|bytes| (str::from_utf8(bytes).unwrap(), 1, 1));
        assert_chunks(
            &[(1, User, text.as_str())],
            ChunkFormat::Fragmented,
            expected,
        );
    }
}

#[test]
fn fragments_keep_the_complete_qa_body_and_source_range() {
    let question = "どこ？";
    let answer = format!("{}\n\n{}🦀", "界".repeat(1_000), "界".repeat(2_000));
    let expected = [
        format!("{question}\n{}\n\n", "界".repeat(1_000)),
        "界".repeat(1_365),
        format!("{}🦀", "界".repeat(635)),
    ];
    assert_chunks(
        &[(7, User, question), (11, Assistant, &answer)],
        ChunkFormat::Fragmented,
        expected.map(|body| (body, 7, 11)),
    );
}

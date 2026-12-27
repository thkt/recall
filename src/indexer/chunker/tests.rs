use super::*;

use Role::{Assistant, User};

type Chunk = (String, i64, i64);

fn messages(rows: &[(i64, Role, &str)]) -> Vec<(i64, Message)> {
    rows.iter()
        .map(|&(id, role, text)| {
            let text = text.to_owned();
            (id, Message { role, text })
        })
        .collect()
}

#[track_caller]
fn assert_chunks<S: AsRef<str>>(
    rows: &[(i64, Role, &str)],
    expected: impl IntoIterator<Item = (S, i64, i64)>,
) {
    let mut chunks = Vec::<Chunk>::new();
    let count = visit_chunks(&messages(rows), |text, lo, hi| {
        chunks.push((text.to_owned(), lo, hi));
        Ok(())
    })
    .unwrap();
    assert_eq!(count, chunks.len());
    let expected = expected
        .into_iter()
        .map(|(body, lo, hi)| (body.as_ref().to_owned(), lo, hi))
        .collect_vec();
    assert!(
        chunks == expected,
        "{} chunks, expected {}",
        chunks.len(),
        expected.len()
    );
}

#[test]
fn each_nonempty_question_owns_the_following_answers_including_their_empty_rows() {
    assert_chunks::<&str>(&[], []);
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
    let mut bodies = Vec::<Chunk>::new();
    visit_qa_bodies(&messages(&rows), |text, lo, hi| {
        bodies.push((text.to_owned(), lo, hi));
        Ok(())
    })
    .unwrap();
    let expected = expected
        .into_iter()
        .map(|body| (body, 10, hi))
        .collect_vec();
    assert!(
        bodies == expected,
        "{} bodies, expected {}",
        bodies.len(),
        expected.len()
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
        assert_chunks(&[(1, User, text.as_str())], expected);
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
        expected.map(|body| (body, 7, 11)),
    );
}

#[test]
fn whitespace_only_chunks_are_never_created() {
    assert_chunks::<&str>(&[(1, User, "\n"), (2, Assistant, " \n\t")], []);
    assert_chunks::<&str>(&[(1, User, "\n\n"), (3, User, "  ")], []);
    let text = format!("{}{}", "a".repeat(4096), "\n".repeat(10));
    assert_chunks(&[(1, User, text.as_str())], [("a".repeat(4096), 1, 1)]);
    assert_chunks(&[(1, User, " \u{200d} ")], [(" \u{200d} ", 1, 1)]);
}

#[test]
fn shorter_turns_after_multiple_answers_keep_only_their_own_text_and_rows() {
    assert_chunks(
        &[
            (1, User, "long question"),
            (2, Assistant, "first"),
            (3, Assistant, "second"),
            (4, User, "次"),
            (5, Assistant, "x"),
            (6, User, "q"),
            (7, Assistant, "a"),
            (8, Assistant, ""),
            (9, Assistant, "b"),
        ],
        [
            ("long question\nfirst\nsecond", 1, 3),
            ("次\nx", 4, 5),
            ("q\na\nb", 6, 9),
        ],
    );
}

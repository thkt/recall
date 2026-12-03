use super::*;

use Role::{Assistant, User};

fn row(id: i64, role: Role, text: &str) -> (i64, Message) {
    (
        id,
        Message {
            role,
            text: text.to_owned(),
        },
    )
}

fn chunk(content: &str, lo: i64, hi: i64) -> QAChunk {
    QAChunk {
        content: content.to_owned(),
        src_rowid_lo: lo,
        src_rowid_hi: hi,
    }
}

#[test]
fn each_nonempty_question_owns_the_following_answers_including_their_empty_rows() {
    assert!(chunk_messages(&[]).is_empty());
    let messages = [
        row(1, Assistant, "orphan"),
        row(3, User, "first"),
        row(5, Assistant, ""),
        row(7, Assistant, "a"),
        row(11, Assistant, "b"),
        row(13, Assistant, ""),
        row(15, User, ""),
        row(17, Assistant, "ignored"),
        row(19, User, "alone"),
        row(23, User, "last"),
        row(29, Assistant, ""),
        row(31, User, "with a leading newline"),
        row(37, Assistant, "\nanswer"),
    ];
    assert_eq!(
        chunk_messages(&messages),
        [
            chunk("first\na\nb", 3, 13),
            chunk("alone", 19, 19),
            chunk("last", 23, 29),
            chunk("with a leading newline\n\nanswer", 31, 37),
        ]
    );
}

fn assert_turn(question: &str, answers: &[&str], expected: impl IntoIterator<Item = String>) {
    let mut rows = vec![row(10, User, question)];
    for (&answer, id) in answers.iter().zip(11..) {
        rows.push(row(id, Assistant, answer));
    }
    let hi = rows.last().unwrap().0;
    let expected: Vec<_> = expected.into_iter().map(|s| chunk(&s, 10, hi)).collect();
    let mut actual = Vec::new();
    visit_qa_chunks(&rows, |chunk| actual.push(chunk));
    assert_eq!(actual, expected);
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
    for (bytes, lengths) in [
        (4_095, vec![4_095]),
        (4_096, vec![4_096]),
        (4_097, vec![4_096, 1]),
        (8_000, vec![4_096, 3_904]),
        (8_001, vec![4_096, 3_905]),
        (16_000, vec![4_096, 4_096, 4_096, 3_712]),
        (16_001, vec![4_096, 4_096, 4_096, 3_712, 1]),
    ] {
        let text = "a".repeat(bytes);
        let chunks = chunk_messages(&[row(1, User, &text)]);
        assert_eq!(
            chunks.iter().map(|c| c.content.len()).collect::<Vec<_>>(),
            lengths
        );
        assert_eq!(
            chunks
                .iter()
                .map(|c| c.content.as_str())
                .collect::<String>(),
            text
        );
    }
}

#[test]
fn fragments_keep_the_complete_qa_body_and_source_range() {
    let question = "どこ？";
    let answer = format!("{}\n\n{}🦀", "界".repeat(1_000), "界".repeat(2_000));
    let chunks = chunk_messages(&[row(7, User, question), row(11, Assistant, &answer)]);
    let first = format!("{question}\n{}\n\n", "界".repeat(1_000));
    assert_eq!(
        chunks,
        [
            chunk(&first, 7, 11),
            chunk(&"界".repeat(1_365), 7, 11),
            chunk(&format!("{}🦀", "界".repeat(635)), 7, 11)
        ]
    );
}

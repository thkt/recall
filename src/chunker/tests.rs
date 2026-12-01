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
    ];
    assert_eq!(
        chunk_messages(&messages),
        [
            chunk("first\na\nb", 3, 13),
            chunk("alone", 19, 19),
            chunk("last", 23, 29),
        ]
    );
}

#[test]
fn an_oversized_answer_splits_at_line_breaks_and_each_part_repeats_the_question() {
    let answer = "line\n".repeat(5000);
    let messages = [row(10, User, "質問"), row(11, Assistant, &answer)];

    assert_eq!(
        chunk_messages(&messages),
        [
            chunk(&format!("質問\n{}", "line\n".repeat(3198)), 10, 11),
            chunk(&format!("質問\n{}", "line\n".repeat(1802)), 10, 11),
        ]
    );
}

#[test]
fn an_oversized_merged_answer_splits_at_the_paragraph_break_between_answers() {
    let half = "line\n".repeat(2000);
    let messages = [
        row(1, User, "質問"),
        row(2, Assistant, &half),
        row(3, Assistant, &half),
    ];

    assert_eq!(
        chunk_messages(&messages),
        [
            chunk(&format!("質問\n{half}\n"), 1, 3),
            chunk(&format!("質問\n{half}"), 1, 3),
        ]
    );
}

#[test]
fn paragraph_splits_keep_utf8_text_with_and_without_a_question_prefix() {
    let first = "界".repeat(4000);
    let second = "末".repeat(2000);
    let text = format!("{first}\n\n{second}");

    assert_eq!(
        chunk_messages(&[row(1, User, &text)]),
        [chunk(&format!("{first}\n\n"), 1, 1), chunk(&second, 1, 1)]
    );
    assert_eq!(
        chunk_messages(&[row(1, User, "質問"), row(2, Assistant, &text)]),
        [
            chunk(&format!("質問\n{first}\n\n"), 1, 2),
            chunk(&format!("質問\n{second}"), 1, 2),
        ]
    );
}

#[test]
fn the_question_is_repeated_if_the_answer_fits_or_any_utf8_character_can_fit() {
    for (question_bytes, answer, expected_parts) in [
        (15_998, "こんにちは世界", None),
        (15_998, "x", Some(vec!["x"])),
        (
            15_995,
            "日本語のテキスト",
            Some(vec!["日", "本", "語", "の", "テ", "キ", "ス", "ト"]),
        ),
        (15_995, "🦀🦀", Some(vec!["🦀", "🦀"])),
    ] {
        let question = "a".repeat(question_bytes);
        let expected = match expected_parts {
            Some(parts) => parts
                .into_iter()
                .map(|s| chunk(&format!("{question}\n{s}"), 1, 2))
                .collect(),
            None => vec![chunk(&question, 1, 2), chunk(answer, 1, 2)],
        };
        assert_eq!(
            chunk_messages(&[row(1, User, &question), row(2, Assistant, answer)]),
            expected
        );
    }
}

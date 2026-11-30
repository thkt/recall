use super::*;

fn user(text: &str) -> Message {
    Message {
        role: Role::User,
        text: text.to_owned(),
    }
}

fn assistant(text: &str) -> Message {
    Message {
        role: Role::Assistant,
        text: text.to_owned(),
    }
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
        (1, assistant("orphan")),
        (3, user("first")),
        (5, assistant("")),
        (7, assistant("a")),
        (11, assistant("b")),
        (13, assistant("")),
        (15, user("")),
        (17, assistant("ignored")),
        (19, user("alone")),
        (23, user("last")),
        (29, assistant("")),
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
    let messages = [(10, user("質問")), (11, assistant(&answer))];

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
        (1, user("質問")),
        (2, assistant(&half)),
        (3, assistant(&half)),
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
fn a_split_keeps_every_character_with_and_without_the_question_prefix() {
    let first = "界".repeat(4000);
    let second = "末".repeat(2000);
    let text = format!("{first}\n\n{second}");

    assert_eq!(
        chunk_messages(&[(1, user(&text))]),
        [chunk(&format!("{first}\n\n"), 1, 1), chunk(&second, 1, 1)]
    );
    assert_eq!(
        chunk_messages(&[(1, user("質問")), (2, assistant(&text))]),
        [
            chunk(&format!("質問\n{first}\n\n"), 1, 2),
            chunk(&format!("質問\n{second}"), 1, 2),
        ]
    );
}

#[test]
fn a_question_too_long_to_repeat_is_chunked_apart_from_its_answer() {
    let question = "a".repeat(15_998);
    let messages = [(1, user(&question)), (2, assistant("こんにちは世界"))];

    assert_eq!(
        chunk_messages(&messages),
        [chunk(&question, 1, 2), chunk("こんにちは世界", 1, 2)]
    );
}

#[test]
fn a_question_that_leaves_room_for_one_character_repeats_before_each_character() {
    let question = "a".repeat(15_995);
    let messages = [(1, user(&question)), (2, assistant("日本語のテキスト"))];

    assert_eq!(
        chunk_messages(&messages),
        [
            chunk(&format!("{question}\n日"), 1, 2),
            chunk(&format!("{question}\n本"), 1, 2),
            chunk(&format!("{question}\n語"), 1, 2),
            chunk(&format!("{question}\nの"), 1, 2),
            chunk(&format!("{question}\nテ"), 1, 2),
            chunk(&format!("{question}\nキ"), 1, 2),
            chunk(&format!("{question}\nス"), 1, 2),
            chunk(&format!("{question}\nト"), 1, 2),
        ]
    );
}

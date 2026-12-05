pub(crate) const RECORD_VECTOR_RANGE: &str =
    "UPDATE qa_chunks SET vec_rowid_lo = ?1, vec_rowid_hi = ?2 WHERE id = ?3";

pub(crate) fn is_contiguous_range(lo: i64, hi: i64, count: usize) -> bool {
    i64::try_from(count).is_ok_and(|len| lo.checked_add(len - 1) == Some(hi))
}

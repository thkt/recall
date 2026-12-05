private def keyMatches [DecidableEq α] (key parent : Option α) : Bool :=
  match key, parent with
  | some k, some p => decide (k = p)
  | _, _ => false

private def orphan [DecidableEq α] (key : Option α) (parents : List (Option α)) : Bool :=
  !parents.any (keyMatches key)

theorem null_key_is_orphan [DecidableEq α] (parents : List (Option α)) :
    orphan none parents = true := by
  simp [orphan, keyMatches]

theorem keyed_orphan_iff_missing [DecidableEq α] (key : α) (parents : List (Option α)) :
    orphan (some key) parents = true ↔ some key ∉ parents := by
  induction parents with
  | nil => simp [orphan]
  | cons head rest ih =>
    cases head with
    | none => simpa [orphan, keyMatches] using ih
    | some id =>
      by_cases h : key = id
      · subst id; simp [orphan, keyMatches]
      · simpa [orphan, keyMatches, h] using ih

theorem null_parent_hides_no_orphan [DecidableEq α] (key : Option α) (parents : List (Option α)) :
    orphan key (none :: parents) = orphan key parents := by
  cases key <;> simp [orphan, keyMatches]

private def repair {β : Type} [DecidableEq α] (parents : List (Option α))
    (rows : List (Option α × β)) :=
  rows.filter (fun row => !orphan row.1 parents)

theorem repair_idempotent {β : Type} [DecidableEq α] (parents : List (Option α))
    (rows : List (Option α × β)) :
    repair parents (repair parents rows) = repair parents rows := by
  simp [repair, List.filter_filter]

theorem repaired_row_accounting {β : Type} [DecidableEq α] (parents : List (Option α))
    (rows : List (Option α × β)) :
    (repair parents rows).length + (rows.filter (fun row => orphan row.1 parents)).length =
      rows.length := by
  simpa [repair, List.countP_eq_length_filter, Nat.add_comm] using
    (List.length_eq_countP_add_countP (l := rows) (fun row => orphan row.1 parents)).symm

namespace DoctorReport

def health (checks others : List (Option String)) : Bool :=
  !checks.isEmpty && (checks.filterMap id ++ others.filterMap id).isEmpty

def notes (checks others : List (Option String)) : List String :=
  if checks.isEmpty then ["no index: run `recall index`"]
  else checks.filterMap id ++ others.filterMap id

theorem healthy_iff_no_notes (checks others : List (Option String)) :
    health checks others = true ↔ (notes checks others).isEmpty = true := by
  cases checks <;> simp [health, notes]

end DoctorReport

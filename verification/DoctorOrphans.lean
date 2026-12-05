private def sqlNotIn [DecidableEq α] (key : Option α) : List (Option α) → Option Bool
  | [] => some true
  | id :: rest => match key, id with
    | none, _ => none
    | some k, some i => if i = k then some false else sqlNotIn key rest
    | some _, none => if sqlNotIn key rest = some false then some false else none

theorem orphan_counted_iff [DecidableEq α] (owner : α) (sessions : List (Option α)) :
    sqlNotIn (some owner) sessions = some true ↔
      none ∉ sessions ∧ some owner ∉ sessions := by
  induction sessions with
  | nil => simp [sqlNotIn]
  | cons head rest ih =>
    cases head with
    | none => simp [sqlNotIn]
    | some id =>
      by_cases h : id = owner
      · subst id; simp [sqlNotIn]
      · simp [sqlNotIn, h, ih, Ne.symm h]

private def vectorNotIn (key : Option Int) (ids : List Int) :=
  sqlNotIn key (ids.map some)

theorem null_vector_removed_iff_no_chunks (ids : List Int) :
    vectorNotIn none ids = some true ↔ ids = [] := by
  cases ids <;> simp [vectorNotIn, sqlNotIn]

theorem keyed_vector_removed_iff_missing (key : Int) (ids : List Int) :
    vectorNotIn (some key) ids = some true ↔ key ∉ ids := by
  simpa [vectorNotIn] using orphan_counted_iff key (ids.map some)

private def repairVectors {α : Type} (ids : List Int) (rows : List (Option Int × α)) :=
  rows.filter (fun row => vectorNotIn row.1 ids != some true)

theorem repair_idempotent {α : Type} (ids : List Int) (rows : List (Option Int × α)) :
    repairVectors ids (repairVectors ids rows) = repairVectors ids rows := by
  simp [repairVectors, List.filter_filter]

theorem repaired_row_accounting {α : Type} (ids : List Int) (rows : List (Option Int × α)) :
    (repairVectors ids rows).length +
      (rows.filter (fun row => vectorNotIn row.1 ids == some true)).length = rows.length := by
  simpa [repairVectors, bne, ← beq_iff_eq, List.countP_eq_length_filter, Nat.add_comm] using
    (List.length_eq_countP_add_countP (l := rows) (fun row => vectorNotIn row.1 ids == some true)).symm

namespace DoctorReport

def health (checks : List (Option String)) : Bool :=
  !checks.isEmpty && (checks.filterMap id).isEmpty

def notes (checks repairs : List (Option String)) : List String :=
  if checks.isEmpty then ["no index: run `recall index`"]
  else checks.filterMap id ++ repairs.filterMap id

theorem healthy_with_degraded_output_iff (checks repairs : List (Option String)) :
    (health checks = true ∧ (notes checks repairs).isEmpty = false) ↔
    (checks ≠ [] ∧ checks.filterMap id = [] ∧ repairs.filterMap id ≠ []) := by
  cases checks with
  | nil => simp [health]
  | cons head rest =>
    cases head <;> simp [health, notes, List.filterMap] <;> grind

end DoctorReport

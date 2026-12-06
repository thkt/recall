private def keyMatches [DecidableEq α] (key parent : Option α) : Bool :=
  match key, parent with
  | some k, some p => decide (k = p)
  | _, _ => false

private def orphan [DecidableEq α] (key : Option α) (parents : List (Option α)) : Bool :=
  !parents.any (keyMatches key)

private def repair {β : Type} [DecidableEq α] (parents : List (Option α))
    (rows : List (Option α × β)) :=
  rows.filter (fun row => !orphan row.1 parents)

theorem repair_idempotent {β : Type} [DecidableEq α] (parents : List (Option α))
    (rows : List (Option α × β)) :
    repair parents (repair parents rows) = repair parents rows := by
  simp [repair, List.filter_filter]

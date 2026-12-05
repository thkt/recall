namespace CodexIdentity

structure State where
  id : String
  seen : Bool
  conflict : Bool
  deriving DecidableEq

def observe (s : State) (id : Option String) : State :=
  match id with
  | none | some "" => s
  | some value =>
    let provisional := s.id.startsWith "rollout-"
    { id := if provisional then value else s.id, seen := true,
      conflict := s.conflict || ((s.seen || !provisional) && value != s.id) }

theorem step_keeps_conflict (s : State) (id : Option String) (h : s.conflict = true) :
    (observe s id).conflict = true := by
  cases id with
  | none => exact h
  | some value => by_cases e : value = "" <;> simp_all [observe]

theorem conflict_survives_log (s : State) (ids : List (Option String)) (h : s.conflict = true) :
    (ids.foldl observe s).conflict = true := by
  induction ids generalizing s with
  | nil => exact h
  | cons id rest ih => exact ih _ (step_keeps_conflict s id h)

theorem fixed_id_survives_log (s : State) (ids : List (Option String))
    (fixed : s.id.startsWith "rollout-" = false) : (ids.foldl observe s).id = s.id := by
  induction ids generalizing s with
  | nil => rfl
  | cons id rest ih =>
    have step : (observe s id).id = s.id := by
      cases id with
      | none => rfl
      | some value => by_cases e : value = "" <;> simp_all [observe]
    exact (ih _ (step ▸ fixed)).trans step

#guard ([some "rollout-next", some "fixed", some "fixed"].foldl observe
    ⟨"rollout-test", false, false⟩) = ⟨"fixed", true, true⟩

end CodexIdentity

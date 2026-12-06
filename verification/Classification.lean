namespace Classification

def plan (all : Bool) (stored : Option String) (origin : Option Bool)
    (firstTurn : String) : Option String :=
  if !all && stored.isSome then none else
    match origin with
    | some true => some "automated"
    | some false => some firstTurn
    | none => if stored.isSome then none else some firstTurn

private def label (automated : Bool) := if automated then "automated" else "interactive"

theorem known_origin_plan (all opener origin : Bool) (stored : Option String) :
    plan all stored (some origin) (label opener) =
      if !all && stored.isSome then none else some (label (opener || origin)) := by
  cases all <;> cases stored <;> cases origin <;> cases opener <;> rfl

def apply (stored outcome : Option String) := outcome.or stored

theorem unavailable_preserves_label (all : Bool) (stored firstTurn : String) :
    plan all (some stored) none firstTurn = none := by
  cases all <;> rfl

theorem apply_idempotent (all : Bool) (stored : Option String)
    (origin : Option Bool) (firstTurn : String) :
    let next := apply stored (plan all stored origin firstTurn)
    apply next (plan all next origin firstTurn) = next := by
  cases all <;> cases stored <;> cases origin with
  | none => rfl
  | some b => cases b <;> rfl

example : plan true (some "interactive") (some false) "interactive" = some "interactive" := rfl

end Classification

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

namespace ClaudeOrigin

structure Event where
  turn : Bool
  isMeta : Bool
  sidechain : Bool
  mismatchedId : Bool

def visible (e : Event) := e.turn && !e.isMeta
def sidechain (e : Event) := visible e && e.sidechain
def conflicts (e : Event) := e.turn && e.mismatchedId

structure Origin where
  observed : Bool
  conflict : Bool
  records : Bool

def step (s : Origin) (e : Event) : Origin :=
  ⟨s.observed || sidechain e, s.conflict || conflicts e, s.records || visible e⟩

theorem scan (s : Origin) (events : List Event) :
    events.foldl step s = ⟨s.observed || events.any sidechain,
      s.conflict || events.any conflicts, s.records || events.any visible⟩ := by
  induction events generalizing s with
  | nil => cases s; simp
  | cons e es ih => simp [ih, step, Bool.or_assoc]

end ClaudeOrigin

namespace SearchLabels

def automated (label : Option String) : Prop :=
  label.getD "interactive" = "automated"

def visible (labels : List (Option String)) : Prop :=
  ∃ label ∈ labels, ¬ automated label

def excluded (labels : List (Option String)) : Prop :=
  ∃ label ∈ labels, automated label

theorem singleton_partition (label : Option String) :
    visible [label] ↔ ¬ excluded [label] := by
  simp [visible, excluded]

theorem missing_owner : ¬ visible [] ∧ ¬ excluded [] := by
  simp [visible, excluded]

theorem overlap_requires_distinct_labels (labels : List (Option String))
    (v : visible labels) (e : excluded labels) :
    ∃ x ∈ labels, ∃ y ∈ labels, x ≠ y := by
  obtain ⟨x, hx, hn⟩ := v
  obtain ⟨y, hy, ha⟩ := e
  exact ⟨x, hx, y, hy, fun eq => hn (eq ▸ ha)⟩

example : visible [none, some "automated"] ∧ excluded [none, some "automated"] := by
  simp [visible, excluded, automated]

end SearchLabels

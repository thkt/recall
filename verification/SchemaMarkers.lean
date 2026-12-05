namespace SchemaMarkers

inductive Definition
  | absent | compatible | incompatible
  deriving DecidableEq

def observe (state : Bool × Bool) (d : Definition) : Bool × Bool :=
  (state.1 || decide (d = .incompatible), state.2 && decide (d ≠ .absent))

theorem accumulated (defs : List Definition) (unsupported complete : Bool) :
    defs.foldl observe (unsupported, complete) =
      (unsupported || defs.contains .incompatible, complete && !defs.contains .absent) := by
  induction defs generalizing unsupported complete with
  | nil => simp
  | cons d rest ih =>
    rw [List.foldl_cons]
    cases d <;> cases unsupported <;> cases complete <;> simp [observe, ih]

inductive State | unsupported | empty | incomplete | current
  deriving DecidableEq

def verdict (noSessions : Bool) (flags : Bool × Bool) : State :=
  if flags.1 then .unsupported else if noSessions then .empty
  else if flags.2 then .current else .incomplete

def scan (s : State) : Definition → State
  | .incompatible => .unsupported
  | .absent => if s = .current then .incomplete else s
  | .compatible => s

theorem scan_equiv (missing : Bool) (flags : Bool × Bool) (defs : List Definition) :
    defs.foldl scan (verdict missing flags) = verdict missing (defs.foldl observe flags) := by
  apply List.foldl_hom
  rintro ⟨b, c⟩ d
  cases missing <;> cases b <;> cases c <;> cases d <;> rfl

def classify (sessions : Definition) (others : List Definition) (auxPresent : Bool) : State :=
  let flags := observe (false, true) sessions
  let core := others.foldl scan (verdict (decide (sessions = .absent)) flags)
  if core = .current && !auxPresent then .incomplete else core

theorem current_iff (sessions : Definition) (others : List Definition) (auxPresent : Bool) :
    classify sessions others auxPresent = .current ↔
      sessions = .compatible ∧ (∀ d ∈ others, d = .compatible) ∧ auxPresent = true := by
  simp only [classify, scan_equiv]
  cases sessions <;> by_cases hi : Definition.incompatible ∈ others <;>
    by_cases ha : Definition.absent ∈ others <;> cases auxPresent <;>
    simp_all [observe, accumulated, verdict] <;> grind [cases Definition]

def createMissing : Definition → Definition
  | .absent => .compatible
  | other => other

theorem retry_after_partial_creation (sessions : Definition) (others : List Definition) :
    classify (createMissing sessions) (others.map createMissing) true = .current ↔
      sessions ≠ .incompatible ∧ .incompatible ∉ others := by
  rw [current_iff]
  have filled (d : Definition) : createMissing d = .compatible ↔ d ≠ .incompatible := by
    cases d <;> decide
  simp [filled, List.mem_map]
  grind

end SchemaMarkers

namespace ReadOnlySnapshot

inductive Probe | openFailed | readable | cannotOpen | readOnly | otherError
  deriving DecidableEq
inductive Tier | live | immutable
  deriving DecidableEq
inductive Remedy | copyFiles | checkpoint
  deriving DecidableEq

def opened (probe : Probe) (dirUnwritable immutableOpens : Bool) : Option Tier :=
  match probe with
  | .readable => some .live
  | .cannotOpen | .readOnly => if dirUnwritable && immutableOpens then some .immutable else none
  | _ => none

def remedy (tier : Option Tier) (walBytes : Nat) (dirNowUnwritable : Bool) : Option Remedy :=
  if tier == some .immutable && walBytes > 0 then
    some (if dirNowUnwritable then .copyFiles else .checkpoint)
  else none

theorem needs_checkpoint (probe : Probe) (atOpen immutableOpens atReport : Bool) (bytes : Nat) :
    (remedy (opened probe atOpen immutableOpens) bytes atReport).isSome = true ↔
      (probe = .cannotOpen ∨ probe = .readOnly) ∧ atOpen ∧ immutableOpens ∧ bytes > 0 := by
  cases probe <;> cases atOpen <;> cases immutableOpens <;> cases atReport <;>
    cases bytes <;> simp [opened, remedy]

example : remedy (opened .readOnly true true) 1 false = some .checkpoint := rfl

end ReadOnlySnapshot

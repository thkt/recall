namespace SessionClear

structure Stored where
  path : Option String
  lo : Option Int
  hi : Option Int

inductive Change
  | remove (path : String)
  | replace (reuse : Bool)

inductive Messages
  | keep | allOwned | interval (lo hi : Int)
  deriving DecidableEq

structure Effects where
  messages : Messages
  deleteChunks : Bool
  deleteFiles : Bool
  deleteParent : Bool
  deriving DecidableEq

def untouched : Effects := ⟨.keep, false, false, false⟩

def clear (row : Option Stored) (reuse remove : Bool) : Effects :=
  let messages := match row with
    | none => Messages.keep
    | some s => match s.lo, s.hi with
      | some lo, some hi => .interval lo hi
      | _, _ => .allOwned
  ⟨messages, !reuse, true, remove⟩

def separate (c : Change) (row : Option Stored) : Effects :=
  match c with
  | .remove path =>
    if row.any (fun s => s.path == some path) then clear row false true else untouched
  | .replace reuse => clear row reuse false

def joined (c : Change) (row : Option Stored) : Effects :=
  match c with
  | .remove path =>
    match row.filter (fun s => s.path == some path) with
    | none => untouched
    | some s => clear (some s) false true
  | .replace reuse => clear row reuse false

theorem same_effects (c : Change) (row : Option Stored) : separate c row = joined c row := by
  cases c with
  | replace => rfl
  | remove path =>
    cases row with
    | none => rfl
    | some s => by_cases h : s.path = some path <;> simp [separate, joined, Option.filter, h]

example : joined (.replace false) none = ⟨.keep, true, true, false⟩ := rfl
example (path : String) : joined (.remove path) none = untouched := rfl

theorem deletion_bounds (lo hi : Option Int) (row : Int) (valid : -(2^63) ≤ row ∧ row < 2^63) :
    let bounds : Int × Int := match lo, hi with
      | some l, some h => (l, h) | _, _ => (-(2^63), 2^63 - 1)
    (bounds.1 ≤ row ∧ row ≤ bounds.2) ↔
      (match lo, hi with | some l, some h => l ≤ row ∧ row ≤ h | _, _ => True) := by
  cases lo <;> cases hi <;> simp_all <;> omega

def extend (bounds : Int × Int) (row : Int) := (min bounds.1 row, max bounds.2 row)

theorem enclosed_after_inserts (bounds : Int × Int) (rows : List Int) (id : Int) :
    ((rows.foldl extend bounds).1 ≤ id ∧ id ≤ (rows.foldl extend bounds).2)
    ↔ ((bounds.1 ≤ id ∨ rows.any (· ≤ id)) ∧ (id ≤ bounds.2 ∨ rows.any (id ≤ ·))) := by
  induction rows generalizing bounds with
  | nil => simp
  | cons row rest ih =>
    simp only [List.foldl_cons, ih, extend, List.any_cons, Bool.or_eq_true, decide_eq_true_eq]
    grind

example : [10, 3, 8].foldl extend (10, 10) = (3, 10) := rfl

end SessionClear

namespace IndexScan

inductive Root where
  | complete | missing (covers : Bool) | unreadable
  deriving DecidableEq

inductive Scan where
  | missing (covered : Bool) | read (covered : Bool) | incomplete
  deriving DecidableEq

def advance : Scan → Root → Scan
  | .incomplete, _ | _, .unreadable => .incomplete
  | .missing b, .complete | .read b, .complete => .read b
  | .missing b, .missing c => .missing (b || c)
  | .read b, .missing c => .read (b || c)

theorem reconciled (roots : List Root) (s : Scan) :
    roots.foldl advance s = .read false ↔
    (s = .read false ∨ (s = .missing false ∧ .complete ∈ roots)) ∧
    .unreadable ∉ roots ∧ .missing true ∉ roots := by
  induction roots generalizing s with
  | nil => simp
  | cons r rs ih =>
    rw [List.foldl_cons, ih]
    cases s <;> cases r <;> simp [advance] <;> grind

theorem deletion_guard (roots : List Root) (seen deferred owned : Bool) :
    (roots.foldl advance (.missing false) = .read false ∧ seen = false ∧
      deferred = false ∧ owned = true) ↔
    (.complete ∈ roots ∧ .unreadable ∉ roots ∧ .missing true ∉ roots ∧
      seen = false ∧ deferred = false ∧ owned = true) := by
  simp [reconciled, and_assoc]

example : [Root.complete, .missing true].foldl advance (.missing false) = .read true := rfl

inductive Read where
  | empty | failed | parsed (badLines : Nat)
  deriving DecidableEq

structure Diagnostic where
  lines : Nat
  readError : Bool
  deriving DecidableEq

def record (prior : Diagnostic) : Read → Diagnostic
  | .empty => prior
  | .failed => {prior with readError := true}
  | .parsed n => ⟨n, false⟩

theorem retained_until_parse (d : Diagnostic) (events : List Read)
    (noParse : ∀ n, Read.parsed n ∉ events) :
    events.foldl record d = ⟨d.lines, d.readError || events.contains .failed⟩ := by
  induction events generalizing d with
  | nil => simp
  | cons e rest ih =>
    rw [List.foldl_cons, ih _ (by simp_all)]
    cases e <;> simp_all [record]
    grind

theorem parsed_resets_history (d : Diagnostic) (events : List Read) (n : Nat) :
    (events ++ [Read.parsed n]).foldl record d = ⟨n, false⟩ := by simp [record]

def pending : Option Int → Bool
  | none => true
  | some n => decide (n < 0)

def finish (marker : Option Int) : Option Int :=
  if marker = some (-2) then some 2 else some 0

theorem committed (marker : Option Int) :
    pending (finish marker) = false ∧ (finish marker = some 2 ↔ marker = some (-2)) := by
  unfold finish
  split <;> simp_all [pending]

def settle (marker : Option Int) :=
  if pending marker then finish marker else marker

theorem guarded_idempotent (marker : Option Int) :
    settle (settle marker) = settle marker := by
  by_cases h : pending marker = true
  · simp [settle, h, (committed marker).1]
  · simp [settle, h]

example : finish (finish (some (-2))) ≠ finish (some (-2)) := by decide

end IndexScan

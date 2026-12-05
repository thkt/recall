namespace CacheInstall

structure Cache (α : Type) where
  weights : Option α
  tokenizer : Option α
  deriving DecidableEq

def install (old : Cache α) (weights tokenizer : Option α) : Cache α :=
  match weights, tokenizer with
  | none, _ => old
  | some w, none => { old with weights := some w }
  | some w, some t => ⟨some w, some t⟩

theorem failure_before_first_publish (old : Cache α) (tokenizer : Option α) :
    install old none tokenizer = old := rfl

theorem failed_second_publish (old : Cache α) (w : α) :
    install old (some w) none = ⟨some w, old.tokenizer⟩ := rfl

theorem successful_retry (old : Cache α) (first second : Option α) (w t : α) :
    install (install old first second) (some w) (some t) =
    install old (some w) (some t) := rfl

example : install (⟨none, none⟩ : Cache Nat) (some 1) none ≠ ⟨none, none⟩ := by decide

end CacheInstall

namespace ProbeRecords

structure Disk where
  passed : Bool
  forbidden : Bool
  deriving DecidableEq

inductive Write
  | success | clear | forbid
  deriving DecidableEq

def store (disk : Disk) (op : Write) : Disk :=
  match op with
  | .success => { disk with passed := true }
  | .clear => { disk with passed := false }
  | .forbid => { disk with forbidden := true }

theorem prohibition_persists (disk : Disk) (ops : List Write) (h : disk.forbidden = true) :
    (ops.foldl store disk).forbidden = true := by
  induction ops generalizing disk with
  | nil => exact h
  | cons op tail ih =>
    apply ih
    cases op <;> simp [store, h]

def eligible (disk : Disk) := disk.passed && !disk.forbidden

theorem later_success_cannot_restore_skipping (disk : Disk) (ops : List Write) :
    eligible (ops.foldl store (store disk .forbid)) = false := by
  simp [eligible, prohibition_persists _ _ (show (store disk .forbid).forbidden = true from rfl)]

example : eligible (([] : List Write).foldl store ⟨true, false⟩) = true := rfl

end ProbeRecords

namespace ArtifactRecords

inductive HashResult | missing | failed | verified
  deriving DecidableEq

def afterHash [DecidableEq α] (old before after : Option α) : HashResult → Option α
  | .failed => none
  | .missing => old
  | .verified => if before.isSome && before == after then before else old

theorem newly_published_requires_stable_snapshot [DecidableEq α]
    (old before after : Option α) (result : HashResult) (value : α)
    (newRecord : afterHash old before after result = some value)
    (newValue : old ≠ some value) :
    result = .verified ∧ before = some value ∧ after = some value := by
  cases result <;> simp_all [afterHash]
  split at newRecord <;> simp_all

example : afterHash (some 1) (some 1) (some 2) .verified = some 1 := rfl

end ArtifactRecords

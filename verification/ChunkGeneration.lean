namespace ChunkGeneration

structure Table where
  clock : Nat
  owner : Option Nat

inductive Event where
  | insertHere | insertElsewhere | deleteHere | keep

def step (t : Table) : Event → Table
  | .insertHere => ⟨t.clock + 1, some (t.clock + 1)⟩
  | .insertElsewhere => { t with clock := t.clock + 1 }
  | .deleteHere => { t with owner := none }
  | .keep => t

private theorem stays_stale (old : Nat) (events : List Event) (t : Table)
    (clock : old ≤ t.clock) (stale : t.owner ≠ some old) :
    (events.foldl step t).owner ≠ some old := by
  induction events generalizing t with
  | nil => exact stale
  | cons e rest ih =>
    apply ih (step t e)
    · cases e <;> simp [step] <;> omega
    · cases e <;> simp_all [step] <;> omega

theorem replacement_rejects_prior_inference (old : Nat) (t : Table)
    (clock : old ≤ t.clock) (later : List Event) :
    (later.foldl step (step t .insertHere)).owner ≠ some old := by
  apply stays_stale
  · simp [step]; omega
  · simp [step]; omega

end ChunkGeneration

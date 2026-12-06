theorem show_window_positions (first last pos radius : Nat) (valid : first ≤ last) :
    (∃ hit, first ≤ hit ∧ hit ≤ last ∧ pos ≤ hit + radius ∧ hit ≤ pos + radius) ↔
      first ≤ pos + radius ∧ pos ≤ last + radius := by
  constructor
  · rintro ⟨hit, h₁, h₂, h₃, h₄⟩
    omega
  · intro h
    exact ⟨max first (min pos last), by omega⟩

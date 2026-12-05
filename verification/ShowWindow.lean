theorem show_window_positions (first last pos radius : Nat) (valid : first ≤ last) :
    (∃ hit, first ≤ hit ∧ hit ≤ last ∧ pos ≤ hit + radius ∧ hit ≤ pos + radius) ↔
      first ≤ pos + radius ∧ pos ≤ last + radius := by
  constructor
  · rintro ⟨hit, h₁, h₂, h₃, h₄⟩
    omega
  · intro h
    exact ⟨max first (min pos last), by omega⟩

theorem show_chunk_contiguous (lo hi a b c : Int) (hab : a ≤ b) (hbc : b ≤ c)
    (ha : lo ≤ a) (hc : c ≤ hi) : lo ≤ b ∧ b ≤ hi := by omega

private def clipShowBody (limit : Nat) (body : List Char) : List Char :=
  if body.length ≤ limit then body else body.take limit ++ ['…']

theorem show_clipped_length (limit : Nat) (body : List Char) (h : limit < body.length) :
    (clipShowBody limit body).length = limit + 1 := by
  simp [clipShowBody, Nat.not_le_of_lt h, Nat.min_eq_left (Nat.le_of_lt h)]

theorem show_clip_idempotent (limit : Nat) (body : List Char) :
    clipShowBody limit (clipShowBody limit body) = clipShowBody limit body := by
  by_cases h : body.length ≤ limit
  · simp [clipShowBody, h]
  · have len : (body.take limit).length = limit := by simp [Nat.min_eq_left (by omega : limit ≤ body.length)]
    simp [clipShowBody, h, len]

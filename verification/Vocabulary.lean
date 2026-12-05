namespace Vocabulary

def bounded (budget count : Nat) : List Nat → Option Nat
  | [] => some count
  | n :: rest =>
    let next := count * max 1 n
    if next ≤ budget then bounded budget next rest else none

theorem final_product (budget count : Nat) (fits : count ≤ budget) (widths : List Nat) :
    bounded budget count widths =
      let total := count * (widths.map (max 1)).prod
      if total ≤ budget then some total else none := by
  induction widths generalizing count with
  | nil => simp [bounded, fits]
  | cons n rest ih =>
    simp only [bounded, List.map_cons, List.prod_cons, ← Nat.mul_assoc]
    split
    next h => exact ih _ h
    next h =>
      have pos : 0 < (rest.map (max 1)).prod := by
        simp [List.prod_pos_iff_forall_pos_nat]; omega
      have larger := Nat.le_mul_of_pos_right (count * max 1 n) pos
      simp [show ¬ count * max 1 n * (rest.map (max 1)).prod ≤ budget by omega]

theorem remaining_eq_quotient (budget : Nat) (widths : List Nat) :
    widths.foldl (fun left n => left / max 1 n) budget = budget / (widths.map (max 1)).prod := by
  induction widths generalizing budget with
  | nil => simp
  | cons n rest ih => simp [ih, Nat.div_div_eq_div_mul]

theorem quotient_accepts_iff_bounded (budget : Nat) (positive : 0 < budget) (widths : List Nat) :
    0 < widths.foldl (fun left n => left / max 1 n) budget ↔ (bounded budget 1 widths).isSome := by
  have widthsPos : 0 < (widths.map (max 1)).prod := by
    simp [List.prod_pos_iff_forall_pos_nat]; omega
  rw [remaining_eq_quotient, Nat.div_pos_iff, final_product budget 1 positive]
  simp [widthsPos]

end Vocabulary

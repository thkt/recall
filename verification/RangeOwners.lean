namespace RangeOwners

def reaches (row stop : Int) : Nat := if row ≤ stop then 1 else 0

def accumulate (row best second : Int) : List Int → Nat
  | [] => reaches row best + reaches row second
  | stop :: rest =>
    accumulate row (max best stop) (max second (min best stop)) rest

theorem capped_count (row best second : Int) (ordered : second ≤ best) (rest : List Int) :
    accumulate row best second rest =
      min 2 (reaches row best + reaches row second + (rest.map (reaches row)).sum) := by
  induction rest generalizing best second with
  | nil => simp [accumulate, reaches]; split <;> split <;> decide
  | cons stop rest ih =>
    simp only [accumulate, List.map_cons, List.sum_cons]
    rw [ih _ _ (by omega)]
    unfold reaches
    split <;> split <;> split <;> split <;> split <;> omega

theorem first_two (row floor a b : Int) (ha : floor ≤ a) (hb : floor ≤ b) (rest : List Int) :
    accumulate row floor floor (a :: b :: rest) = accumulate row (max a b) (min a b) rest := by
  simp [accumulate, Int.max_eq_right ha, Int.min_eq_left ha,
    Int.max_eq_right (show floor ≤ min a b by omega)]

end RangeOwners

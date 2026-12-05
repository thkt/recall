namespace PendingPage
theorem loaded_bytes_le_snapshot (page : List (Nat × Option Nat))
    (stable : ∀ entry ∈ page, entry.2.getD 0 ≤ entry.1) :
    (page.map (fun p => p.2.getD 0)).sum ≤ (page.map Prod.fst).sum := by
  induction page with
  | nil => simp
  | cons head tail ih =>
    have first := stable head (by simp)
    have rest := ih (fun entry h => stable entry (by simp [h]))
    simp only [List.map_cons, List.sum_cons]
    omega

example : let page : List (Nat × Option Nat) := [(9, some 4194305), (9, some 4194305)]
          (page.map Prod.fst).sum ≤ 8388608 ∧
          (page.map (fun p => p.2.getD 0)).sum > 8388608 := by decide
end PendingPage

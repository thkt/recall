inductive Retry : Nat → Nat → Nat → Nat → Prop where
  | single : Retry 1 0 1 0
  | bothPass (n : Nat) (h : 1 < n) : Retry n n 0 2
  | bothFail (n : Nat) (h : 1 < n) : Retry n 0 n 2
  | leftFails (n ok bad calls : Nat) (h : 1 < n) (rest : Retry (n / 2) ok bad calls) :
      Retry n (ok + (n - n / 2)) bad (2 + calls)
  | rightFails (n ok bad calls : Nat) (h : 1 < n) (rest : Retry (n - n / 2) ok bad calls) :
      Retry n (n / 2 + ok) bad (2 + calls)

theorem retry_accounts_for_batch {n ok bad calls : Nat} (run : Retry n ok bad calls) :
    ok + bad = n := by
  induction run <;> omega

theorem retry_halves_strictly_shrink (n : Nat) (h : 1 < n) :
    0 < n / 2 ∧ n / 2 < n ∧ 0 < n - n / 2 ∧ n - n / 2 < n := by
  omega

namespace SaveProgress

structure Step where
  saved : Nat
  unsaved : Nat

def notifications (done : Nat) : List Step → List Nat
  | [] => []
  | s :: rest =>
    let next := done + s.saved
    if s.saved = 0 then notifications done rest else next :: notifications next rest

theorem progress (done : Nat) (steps : List Step) :
    (notifications done steps).Pairwise (· < ·) ∧
    ∀ n ∈ notifications done steps, done < n ∧ n ≤ done + (steps.map (fun s => s.saved + s.unsaved)).sum := by
  induction steps generalizing done with
  | nil => simp [notifications]
  | cons s rest ih =>
    by_cases h : s.saved = 0
    · simp only [notifications, h, ite_eq_left, List.map_cons, List.sum_cons]
      exact ⟨(ih done).1, fun n mem => by
        have := (ih done).2 n mem
        omega⟩
    · simp only [notifications, ite_eq_right h, List.pairwise_cons, List.mem_cons,
        List.map_cons, List.sum_cons]
      have tail := ih (done + s.saved)
      exact ⟨⟨fun n mem => (tail.2 n mem).1, tail.1⟩, fun n mem => by
        rcases mem with rfl | mem
        · omega
        · have := tail.2 n mem
          omega⟩

end SaveProgress

theorem bounded_inference_calls {n ok bad calls : Nat} (run : Retry n ok bad calls)
    (levels : Nat) (fits : n ≤ 2 ^ levels) : calls ≤ 2 * levels := by
  induction levels generalizing n ok bad calls with
  | zero => cases run <;> simp_all <;> omega
  | succ k ih =>
    rw [Nat.pow_succ] at fits
    cases run with
    | single => omega
    | bothPass | bothFail => omega
    | leftFails n ok bad c h rest => have := ih rest (by omega); omega
    | rightFails n ok bad c h rest => have := ih rest (by omega); omega

example {n ok bad calls : Nat} (run : Retry n ok bad calls) (batch : n ≤ 128) :
    1 + calls ≤ 15 := by
  have := bounded_inference_calls run 7 batch
  omega

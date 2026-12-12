namespace Embedding

theorem row_range (vocab id column : Nat) (col : column < 512) :
    id * 512 + column < vocab * 512 ↔ id < vocab := by omega

theorem row_unique (i j x y : Nat) (hx : x < 512) (hy : y < 512)
    (eq : i * 512 + x = j * 512 + y) : i = j ∧ x = y := by omega

example : (2^54 * 512 * 2 : Nat) ≥ 2^64 := by decide

structure Counts where
  left : Nat
  saved : Nat
  stale : Nat
  failed : Nat
  rolledBack : Nat

def total (c : Counts) := c.left + c.saved + c.stale + c.failed + c.rolledBack

inductive Event where
  | saved (n stale : Nat) | stale (n : Nat) | failed (n : Nat) | rollback (n : Nat)

def size : Event → Nat
  | .saved n k => n + k
  | .stale n | .failed n | .rollback n => n

def update (c : Counts) (e : Event) : Counts :=
  let next := {c with left := c.left - size e}
  match e with
  | .saved n k => {next with saved := c.saved + n, stale := c.stale + k}
  | .stale n => {next with stale := c.stale + n}
  | .failed n => {next with failed := c.failed + n}
  | .rollback n => {next with rolledBack := c.rolledBack + n}

theorem partition (events : List Event) (c : Counts)
    (fits : (events.map size).sum ≤ c.left) :
    total (events.foldl update c) = total c ∧
    (events.foldl update c).left = c.left - (events.map size).sum ∧
    c.saved ≤ (events.foldl update c).saved := by
  induction events generalizing c with
  | nil => simp
  | cons e rest ih =>
    simp only [List.foldl_cons, List.map_cons, List.sum_cons] at *
    have left : (update c e).left = c.left - size e := by cases e <;> rfl
    have h := ih (update c e) (by omega)
    cases e <;> simp only [update, size, total] at * <;> omega

theorem remaining (c : Counts) :
    total c - c.saved = c.left + c.stale + c.failed + c.rolledBack := by
  unfold total
  omega

end Embedding

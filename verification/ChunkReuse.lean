def originalReuse (current : Bool) {α : Type} [DecidableEq α] (session : α) (owners : List α) : Bool :=
  current && owners.any (· == session)

def joinedReuse (current : Bool) {α : Type} [DecidableEq α] (session : α) (owners : List α) : Bool :=
  owners.any (fun owner => current && owner == session)

theorem reuse_preserved (current : Bool) {α : Type} [DecidableEq α] (session : α) (owners : List α) :
    originalReuse current session owners = joinedReuse current session owners := by
  cases current <;> simp [originalReuse, joinedReuse]

example {α : Type} [DecidableEq α] (session : α) : originalReuse true session [] = false := rfl

private def groupCopies (offline : Bool) (copies : List (Int × Bool)) :=
  let embedded := fun (copy : Int × Bool) => !offline && copy.2
  copies.filter (fun copy => !(embedded copy)) ++ copies.filter embedded

theorem offline_grouping_preserves_order (copies : List (Int × Bool)) :
    groupCopies true copies = copies := by
  induction copies with
  | nil => rfl
  | cons head tail ih => simp [groupCopies, List.filter] at ih ⊢ <;> exact ih

example : groupCopies false [(5, true), (2, false)] = [(2, false), (5, true)] := rfl

theorem reuse_priority (copies : List (Int × Bool)) :
    (groupCopies false copies).reverse =
      copies.reverse.filter (fun copy => copy.2) ++
      copies.reverse.filter (fun copy => !copy.2) := by
  simp [groupCopies, List.filter_reverse]

theorem reused_vectors_for_demand (copies : List (Int × Bool)) (n : Nat) :
    ((((groupCopies false copies).reverse.take n).filter (fun c => c.2)).length) =
      min n (copies.filter (fun c => c.2)).length := by
  rw [reuse_priority, List.take_append, List.filter_append]
  have kept (k : Nat) :
      ((copies.reverse.filter (fun c => c.2)).take k).filter (fun c => c.2) =
      (copies.reverse.filter (fun c => c.2)).take k :=
    List.filter_eq_self.mpr fun _ h => (List.mem_filter.mp (List.mem_of_mem_take h)).2
  have dropped (k : Nat) :
      ((copies.reverse.filter (fun c => !c.2)).take k).filter (fun c => c.2) = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro c h
    have := (List.mem_filter.mp (List.mem_of_mem_take h)).2
    simp_all
  rw [kept, dropped]
  simp

namespace RangeBackfill

def matchCount [DecidableEq α] (xs ys : List α) : Nat :=
  ((xs.zip ys).filter (fun (x, y) => x == y)).length

theorem can_update_iff_equal [DecidableEq α] (xs ys : List α) :
    (xs.length = ys.length ∧ matchCount xs ys = ys.length) ↔ xs = ys := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp [matchCount]
  | cons x xs ih =>
    cases ys with
    | nil => simp
    | cons y ys =>
      by_cases h : x = y
      · subst y; simpa [matchCount, Nat.one_add] using ih ys
      · have bound : matchCount xs ys ≤ ys.length := by
          exact Nat.le_trans (List.length_filter_le ..) (by simp [List.length_zip, Nat.min_le_right])
        simp [matchCount, h] at bound ⊢
        omega

end RangeBackfill

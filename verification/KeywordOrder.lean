import Std

theorem keyword_prefix_ignores_initial_order {α : Type}
    (raw final : α → α → Bool)
    (trans : ∀ a b c, final a b → final b c → final a c)
    (total : ∀ a b, final a b || final b a)
    (antisymm : ∀ a b, final a b → final b a → a = b)
    (hits : List α) (limit : Nat) :
    (((hits.mergeSort raw).mergeSort final).take limit) =
      (hits.mergeSort final).take limit := by
  apply congrArg (List.take limit)
  apply List.Perm.eq_of_pairwise (le := fun a b => final a b)
  · exact fun a b _ _ => antisymm a b
  · exact List.pairwise_mergeSort trans total _
  · exact List.pairwise_mergeSort trans total _
  · exact (List.mergeSort_perm _ final).trans
      ((List.mergeSort_perm hits raw).trans (List.mergeSort_perm hits final).symm)

def groupRankSum (start : Nat) : Nat → Nat
  | 0 => start
  | extra + 1 => groupRankSum start extra + (start + extra + 1)

theorem twice_group_rank_sum (start extra : Nat) :
    2 * groupRankSum start extra = (extra + 1) * (2 * start + extra) := by
  induction extra with
  | zero => simp [groupRankSum]
  | succ extra ih =>
    simp only [groupRankSum, Nat.mul_add] at *
    simp only [Nat.succ_mul, Nat.mul_succ] at *
    omega

namespace SkippedScores

def warn (cutoff : Option Int) (bound : Int) : Bool :=
  cutoff.all (· ≤ bound)

def greatest (prior : Option Int) (bound : Int) : Option Int :=
  some (prior.elim bound (max bound))

theorem summary (cutoff prior : Option Int) (bounds : List Int) :
    (bounds.foldl greatest prior).any (warn cutoff) =
      (prior.any (warn cutoff) || bounds.any (warn cutoff)) := by
  induction bounds generalizing prior with
  | nil => simp
  | cons bound tail ih =>
    simp only [List.foldl_cons, List.any_cons, ih]
    suffices (greatest prior bound).any (warn cutoff) =
        (prior.any (warn cutoff) || warn cutoff bound) by
      rw [this, Bool.or_assoc]
    cases prior <;> cases cutoff <;> simp [greatest, warn, Bool.or_comm]
    apply Bool.eq_iff_iff.mpr
    simp
    omega

theorem missing_timestamp_bound (score factor upper : Rat) (lo : 1 ≤ factor) (hi : factor ≤ upper)
    (round : Rat → Int) (monotone : ∀ a b, a ≤ b → round a ≤ round b) :
    round (score * factor) ≤ max (round score) (round (score * upper)) := by
  by_cases h : 0 ≤ score
  · have := monotone _ _ (Rat.mul_le_mul_of_nonneg_left hi h)
    omega
  · have bound : score * factor ≤ score := by
      have t := Rat.mul_le_mul_of_nonneg_left lo (show 0 ≤ -score by grind)
      simpa [Rat.neg_mul] using t
    have := monotone _ _ bound
    omega

example : (-1 : Int) * 10 > (-1 : Int) * 12 := by decide

theorem warning_persists (oldCut newCut : Option Int) (bound : Int)
    (lower : newCut.all (fun n => oldCut.any (n ≤ ·)))
    (warned : warn oldCut bound) : warn newCut bound := by
  cases newCut with
  | none => rfl
  | some n =>
    cases oldCut <;> simp_all [warn]
    omega

end SkippedScores

namespace FileListing

def skipped : Nat → List Bool → Nat
  | 0, _ | _, [] => 0
  | n + 1, true :: rows => skipped n rows
  | n + 1, false :: rows => 1 + skipped (n + 1) rows

theorem suffix_after_limit (n : Nat) (front more : List Bool)
    (filled : n ≤ front.count true) :
    skipped n (front ++ more) = skipped n front := by
  induction front generalizing n with
  | nil => simp at filled; subst n; cases more <;> rfl
  | cons row rows ih =>
    cases n with
    | zero => rfl
    | succ n =>
      cases row <;> simp_all [skipped]

end FileListing

def twiceMeanPosition (score : Nat) (leg : List Nat) : Nat :=
  2 * (leg.filter (· < score)).length + ((leg.filter (· == score)).length - 1)

theorem tie_position_ignores_input_order (score : Nat) {left right : List Nat}
    (permuted : left.Perm right) :
    twiceMeanPosition score left = twiceMeanPosition score right := by
  unfold twiceMeanPosition
  rw [(permuted.filter (· < score)).length_eq, (permuted.filter (· == score)).length_eq]

private theorem same_sort_on_ordered_pairs {α : Type} (r s : α → α → Bool)
    (xs : List α) (agree : xs.Pairwise (fun a b => r a b = s a b)) :
    xs.mergeSort r = xs.mergeSort s := by
  match xs with
  | [] => simp
  | [_] => simp
  | a :: b :: rest =>
    let xs := a :: b :: rest
    let n := (xs.length + 1) / 2
    have left := same_sort_on_ordered_pairs r s (xs.take n) agree.take
    have right := same_sort_on_ordered_pairs r s (xs.drop n) agree.drop
    have merged := List.map_merge (f := id) (r := r) (s := s)
      (l := (xs.take n).mergeSort s) (l' := (xs.drop n).mergeSort s)
      (fun _ hx _ hy => agree.rel_of_mem_take_of_mem_drop
        (List.mem_mergeSort.mp hx) (List.mem_mergeSort.mp hy))
    simp only [List.mergeSort, List.MergeSort.Internal.splitInTwo_fst,
      List.MergeSort.Internal.splitInTwo_snd]
    rw [left, right]
    simpa [xs, n] using merged
termination_by xs.length
decreasing_by all_goals simp_all +zetaDelta <;> omega

theorem fused_single_sort {α : Type} (raw adjusted final : α → α → Bool)
    (rawTrans : ∀ a b c, raw a b → raw b c → raw a c) (rawTotal : ∀ a b, raw a b || raw b a)
    (finalTrans : ∀ a b c, final a b → final b c → final a c)
    (finalTotal : ∀ a b, final a b || final b a)
    (unique : ∀ a b, final a b → final b a → a = b)
    (onOrdered : ∀ a b, raw a b → adjusted a b = final a b) (hits : List α) (limit : Nat) :
    (((hits.mergeSort raw).mergeSort adjusted).take limit) = (hits.mergeSort final).take limit := by
  rw [same_sort_on_ordered_pairs adjusted final _ ((List.pairwise_mergeSort rawTrans rawTotal hits).imp
    (fun h => onOrdered _ _ h))]
  exact keyword_prefix_ignores_initial_order raw final finalTrans finalTotal unique hits limit

namespace RankedPrefix

def insertBy (before : α → α → Bool) (x : α) : List α → List α
  | [] => [x]
  | y :: ys => if before x y then x :: y :: ys else y :: insertBy before x ys

theorem insert_after_truncation (before : α → α → Bool) (x : α)
    (k : Nat) (xs : List α) :
    (insertBy before x (xs.take k)).take k = (insertBy before x xs).take k := by
  induction k generalizing xs with
  | zero => simp
  | succ k ih =>
    cases xs with
    | nil => simp
    | cons y ys =>
      cases h : before x y <;> simp [insertBy, h, ih]
      change ((y :: ys).take (k + 1)).take k = (y :: ys).take k
      rw [List.take_take, Nat.min_eq_left (by omega)]

theorem bounded_fold (before : α → α → Bool) (k : Nat) (rows prior : List α) :
    rows.foldl (fun top x => (insertBy before x top).take k) (prior.take k) =
      (rows.foldl (fun all x => insertBy before x all) prior).take k := by
  induction rows generalizing prior with
  | nil => rfl
  | cons x xs ih => simpa only [List.foldl_cons, insert_after_truncation] using ih (insertBy before x prior)

end RankedPrefix

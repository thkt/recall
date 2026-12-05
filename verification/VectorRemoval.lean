namespace VectorRemoval

structure VectorRow where
  id : Int
  owner : Int

def remove (owner : Int) (rows : List VectorRow) : List Int → List VectorRow
  | [] => rows
  | id :: ids => remove owner (rows.filter fun r => !(r.id == id && r.owner == owner)) ids

theorem exact_survivors (owner : Int) (rows : List VectorRow) (ids : List Int) :
    remove owner rows ids =
      rows.filter (fun r => !(ids.contains r.id && r.owner == owner)) := by
  induction ids generalizing rows with
  | nil => exact (List.filter_eq_self.mpr (by simp)).symm
  | cons id ids ih =>
    rw [remove, ih, List.filter_filter]
    apply congrArg (fun f => rows.filter f)
    funext r
    by_cases h : r.id = id <;> by_cases o : r.owner = owner <;>
      simp_all

theorem group_bindings (owner : Int) (rows : List (Int × Int))
    (same : ∀ r ∈ rows, r.2 = owner) :
    rows.map (fun r => (r.1, owner)) = rows := by
  apply (List.map_congr_left (g := id) ?_).trans (List.map_id rows)
  intro r hr
  simp [← same r hr]

theorem deletion_order_irrelevant (owner : Int) (rows : List VectorRow)
    {before after : List Int} (reordered : before.Perm after) :
    remove owner rows before = remove owner rows after := by
  rw [exact_survivors, exact_survivors]
  apply congrArg (fun f => rows.filter f)
  funext r
  rw [reordered.contains_eq]

def consecutive (first : Int) : Nat → List Int
  | 0 => []
  | count + 1 => first :: consecutive (first + 1) count

theorem last_at_least_count (first : Int) (rest : List Int)
    (increasing : (first :: rest).Pairwise (· < ·)) :
    first + rest.length ≤ (first :: rest).getLast (by simp) := by
  induction rest generalizing first with
  | nil => simp
  | cons next rest ih =>
    have step : first < next := (List.pairwise_cons.mp increasing).1 next (by simp)
    have tail := ih next (List.pairwise_cons.mp increasing).2
    rw [List.getLast_cons (by simp)]
    simp only [List.length_cons, Int.natCast_add] at *
    omega

theorem sorted_endpoints_and_count_fix_every_rowid (first : Int) (rest : List Int)
    (increasing : (first :: rest).Pairwise (· < ·))
    (span : (first :: rest).getLast (by simp) = first + rest.length) :
    first :: rest = consecutive first (rest.length + 1) := by
  induction rest generalizing first with
  | nil => rfl
  | cons next rest ih =>
    have step : first < next := (List.pairwise_cons.mp increasing).1 next (by simp)
    have sorted := (List.pairwise_cons.mp increasing).2
    have bound := last_at_least_count next rest sorted
    rw [List.getLast_cons (by simp)] at span
    simp only [List.length_cons, Int.natCast_add] at span bound
    have adjacent : next = first + 1 := by omega
    subst adjacent
    exact congrArg (first :: ·) (ih (first + 1) sorted (by omega))

example : ¬ [10, 99, 12].Pairwise (fun (a b : Int) => a < b) := by decide

end VectorRemoval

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

end VectorRemoval

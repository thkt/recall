private def groupCopies (copies : List (Int × Bool)) :=
  copies.filter (fun copy => !copy.2) ++ copies.filter (fun copy => copy.2)

example : groupCopies [(5, true), (2, false)] = [(2, false), (5, true)] := rfl

theorem reuse_priority (copies : List (Int × Bool)) :
    (groupCopies copies).reverse =
      copies.reverse.filter (fun copy => copy.2) ++
      copies.reverse.filter (fun copy => !copy.2) := by
  simp [groupCopies, List.filter_reverse]

theorem reused_vectors_for_demand (copies : List (Int × Bool)) (n : Nat) :
    ((((groupCopies copies).reverse.take n).filter (fun c => c.2)).length) =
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

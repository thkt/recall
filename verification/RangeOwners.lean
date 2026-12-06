namespace RangeOwners

def covers (row : Int) (range : Int × Int) : Prop := range.1 ≤ row ∧ row ≤ range.2

def Chain : List (Int × Int) → Prop
  | a :: b :: rest => a.1 ≤ a.2 ∧ a.2 < b.1 ∧ Chain (b :: rest)
  | [a] => a.1 ≤ a.2
  | [] => True

theorem chain_tail {a : Int × Int} {rest : List (Int × Int)} (h : Chain (a :: rest)) :
    Chain rest := by
  cases rest with
  | nil => trivial
  | cons b rest => exact h.2.2

theorem chain_head_valid {a : Int × Int} {rest : List (Int × Int)} (h : Chain (a :: rest)) :
    a.1 ≤ a.2 := by
  cases rest with
  | nil => exact h
  | cons b rest => exact h.1

theorem chain_head_below {a : Int × Int} {rest : List (Int × Int)} (h : Chain (a :: rest)) :
    ∀ r ∈ rest, a.2 < r.1 := by
  induction rest generalizing a with
  | nil => simp
  | cons b rest ih =>
    intro r hr
    rcases List.mem_cons.mp hr with rfl | hr
    · exact h.2.1
    · have := ih h.2.2 r hr
      have := h.2.1
      have := chain_head_valid h.2.2
      omega

def lastStart (row : Int) : List (Int × Int) → Option (Int × Int)
  | [] => none
  | a :: rest => if a.1 ≤ row then (lastStart row rest).or (some a) else none

def owner (row : Int) (ranges : List (Int × Int)) : Option (Int × Int) :=
  (lastStart row ranges).filter (fun range => row ≤ range.2)

theorem lastStart_mem (row : Int) (ranges : List (Int × Int)) (range : Int × Int)
    (h : lastStart row ranges = some range) : range.1 ≤ row ∧ range ∈ ranges := by
  induction ranges with
  | nil => simp [lastStart] at h
  | cons a rest ih =>
    simp only [lastStart] at h
    split at h
    · cases hl : lastStart row rest with
      | none =>
        simp [hl] at h
        subst h
        exact ⟨by assumption, by simp⟩
      | some b =>
        simp [hl] at h
        subst h
        have := ih hl
        exact ⟨this.1, List.mem_cons_of_mem _ this.2⟩
    · simp at h

theorem owner_covers (row : Int) (ranges : List (Int × Int)) (range : Int × Int)
    (h : owner row ranges = some range) : covers row range ∧ range ∈ ranges := by
  unfold owner at h
  cases hl : lastStart row ranges with
  | none => simp [hl] at h
  | some b =>
    simp [hl, Option.filter] at h
    obtain ⟨le, rfl⟩ := h
    have := lastStart_mem row ranges b hl
    exact ⟨⟨this.1, le⟩, this.2⟩

theorem lastStart_of_covered (row : Int) (ranges : List (Int × Int)) (chain : Chain ranges)
    (range : Int × Int) (mem : range ∈ ranges) (cov : covers row range) :
    lastStart row ranges = some range := by
  induction ranges with
  | nil => simp at mem
  | cons a rest ih =>
    have below := chain_head_below chain
    rcases List.mem_cons.mp mem with rfl | mem
    · have none_after : lastStart row rest = none := by
        cases rest with
        | nil => rfl
        | cons b rest =>
          have := below b (by simp)
          have := cov.2
          simp [lastStart]
          omega
      simp [lastStart, cov.1, none_after]
    · have hrest := ih (chain_tail chain) mem
      have := below range mem
      have := cov.1
      have := cov.2
      have := chain_head_valid chain
      have start : a.1 ≤ row := by omega
      simp [lastStart, start, hrest]

theorem owner_of_covered (row : Int) (ranges : List (Int × Int)) (chain : Chain ranges)
    (range : Int × Int) (mem : range ∈ ranges) (cov : covers row range) :
    owner row ranges = some range := by
  simp [owner, lastStart_of_covered row ranges chain range mem cov, Option.filter, cov.2]

end RangeOwners

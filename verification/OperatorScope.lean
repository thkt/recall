namespace OperatorScope

inductive Scope where
  | required | alternative | excluded
  deriving DecidableEq

inductive Edge where
  | conjunction | disjunction | leftNot | rightNot
  deriving DecidableEq

def descend (s : Scope) : Edge → Scope
  | .conjunction | .leftNot => s
  | .disjunction => if s = .required then .alternative else s
  | .rightNot => .excluded

theorem render_path (s : Scope) (edges : List Edge) :
    (edges.foldl descend s = .required ↔
      s = .required ∧ .disjunction ∉ edges ∧ .rightNot ∉ edges) ∧
    (edges.foldl descend s = .excluded ↔ s = .excluded ∨ .rightNot ∈ edges) := by
  induction edges generalizing s with
  | nil => simp
  | cons e rest ih =>
    simp only [List.foldl_cons, List.mem_cons]
    rw [(ih (descend s e)).1, (ih (descend s e)).2]
    cases e <;> cases s <;> simp [descend]

theorem surviving_owner (keyword vector reject : Prop) :
    ((keyword ∨ vector) ∧ ¬(vector ∧ ¬keyword ∧ reject)) ↔
      keyword ∨ (vector ∧ ¬reject) := by
  by_cases k : keyword <;> by_cases v : vector <;> simp [k, v]

theorem new_vector_owner (id : α) (keywords earlier : List α) (unique : id ∉ earlier) :
    id ∉ keywords ++ earlier ↔ id ∉ keywords := by simp [unique]

end OperatorScope

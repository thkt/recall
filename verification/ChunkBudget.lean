namespace ChunkBudget

def room (q : Nat) := 16000 - (q + 1)
def repeats (q a : Nat) := 0 < a ∧ min a 4 ≤ room q

theorem repeat_iff (q a : Nat) :
    repeats q a ↔ 0 < a ∧ (q + 1 + a ≤ 16000 ∨ q + 5 ≤ 16000) := by
  unfold repeats room
  omega

theorem same_budget (q a : Nat) (h : repeats q a) :
    room q = 16000 - q - 1 ∧ q + 1 + room q = 16000 := by
  unfold repeats room at *
  omega

theorem progress (q a remaining width : Nat) (h : repeats q a)
    (rest : remaining ≤ a) (scalar : 1 ≤ width ∧ width ≤ 4 ∧ width ≤ remaining) :
    width ≤ room q ∧ remaining - width < remaining := by
  unfold repeats room at *
  omega

theorem body_fits (q a part : Nat) (h : repeats q a) (fits : part ≤ room q) :
    q + 1 + part ≤ 16000 := by
  have := same_budget q a h
  omega

example : 1 ≤ room 15998 ∧ ¬repeats 15998 4 := by unfold repeats room; omega

end ChunkBudget

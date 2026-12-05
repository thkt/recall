theorem prefix_threshold (available answer : Nat) :
    min answer 4 ≤ available ↔ answer ≤ available ∨ 4 ≤ available := by omega

theorem prefixed_part_can_advance (budget question answer first : Nat)
    (present : 0 < first) (inAnswer : first ≤ answer) (utf8 : first ≤ 4)
    (admitted : answer ≤ budget - (question + 1) ∨ 4 ≤ budget - (question + 1)) :
    0 < first ∧ question + 1 + first ≤ budget := by omega

theorem qa_remainder_shrinks (size emitted skipped : Nat)
    (positive : 0 < emitted) (fits : emitted ≤ size) :
    size - emitted - skipped < size := by omega

theorem folded_answer_bytes (sep first : List UInt8) (rest : List (List UInt8)) :
    rest.foldl (fun acc text => acc ++ sep ++ text) first = sep.intercalate (first :: rest) := by
  induction rest generalizing first with
  | nil => simp
  | cons text tail ih =>
    rw [List.foldl_cons, ih]
    cases tail <;> simp [List.append_assoc]

theorem joined_blocks (parts : List (List UInt8)) (acc : List UInt8) :
    parts.foldl (fun text part => if text.isEmpty then part else text ++ [10] ++ part) acc =
      [10].intercalate ((acc :: parts).dropWhile List.isEmpty) := by
  induction parts generalizing acc with
  | nil => cases acc <;> simp
  | cons block tail ih =>
    rw [List.foldl_cons, ih]
    cases acc with
    | nil => simp
    | cons c cs =>
      cases tail <;> simp [List.append_assoc]

theorem final_fragment (emitted : List (List UInt8)) (tail : List UInt8) :
    let original := emitted.flatten ++ tail
    (if tail.length < original.length then tail else original) = tail := by
  dsimp
  cases h : emitted.flatten with
  | nil => simp
  | cons byte bytes => simp; omega

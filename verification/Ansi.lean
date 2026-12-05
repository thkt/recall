inductive TerminalState | text | escape | csi | osc | oscEscape
  deriving DecidableEq

def emit (n : Nat) : Option Nat :=
  if n = 9 then some 32
  else if n = 10 || (32 ≤ n && !(127 ≤ n && n < 160)) then some n
  else none

def step (s : TerminalState) (n : Nat) : TerminalState × Option Nat :=
  if n = 27 then
    (if s == .osc || s == .oscEscape then .oscEscape else .escape, none)
  else match s with
    | .escape => if n = 91 then (.csi, none) else if n = 93 then (.osc, none) else (.text, emit n)
    | .csi => if 32 ≤ n && n ≤ 63 then (.csi, none)
      else if 64 ≤ n && n ≤ 126 then (.text, none) else (.text, emit n)
    | .osc | .oscEscape =>
      if n = 7 || (s == .oscEscape && n = 92) then (.text, none)
      else if n = 10 then (.text, some 10) else (.osc, none)
    | .text => (.text, emit n)

def clean (s : TerminalState) : List Nat → List Nat
  | [] => []
  | n :: ns =>
    let (next, out) := step s n
    out.toList ++ clean next ns

theorem emit_clean {n k : Nat} (h : emit n = some k) : step .text k = (.text, some k) := by
  simp only [emit] at h
  split at h <;> rename_i hx
  · cases h; decide
  · split at h
    · cases h; simp_all [step, emit]; omega
    · contradiction

theorem step_emits_clean {s n k} (h : (step s n).2 = some k) :
    step .text k = (.text, some k) := by
  cases s <;> simp only [step] at h <;> (repeat' split at h) <;> first | contradiction | exact emit_clean h | (cases h; decide)

theorem clean_fixed (ns : List Nat) (s : TerminalState) :
    clean .text (clean s ns) = clean s ns := by
  induction ns generalizing s with
  | nil => rfl
  | cons n ns ih =>
    generalize eq : step s n = result
    obtain ⟨next, out⟩ := result
    cases out with
    | none => simpa [clean, eq] using ih next
    | some k =>
      have hk := step_emits_clean (s := s) (n := n) (k := k) (by simp [eq])
      simp [clean, eq, hk, ih]

theorem unterminated_osc_hides_suffix (suffix : List Nat)
    (printable : ∀ n ∈ suffix, 32 ≤ n ∧ n ≤ 126) :
    clean .text ([27, 93] ++ suffix) = [] := by
  change clean .osc suffix = []
  induction suffix with
  | nil => rfl
  | cons n rest ih =>
    have hn := printable n (by simp)
    have more : ∀ k ∈ rest, 32 ≤ k ∧ k ≤ 126 :=
      fun k hk => printable k (List.mem_cons_of_mem n hk)
    simp [clean, step, show n ≠ 7 by omega, show n ≠ 27 by omega,
      show n ≠ 10 by omega, ih more]

example : clean .text ([27, 93] ++ [65]) ≠ clean .text [27, 93] ++ clean .text [65] := by
  decide

def displayScalar (c : Nat) : Bool := decide (32 ≤ c ∧ (c < 127 ∨ 160 ≤ c))

def diagnosticLabel (path : List Nat) : List Nat :=
  ((clean .text path).filter displayScalar).take 240

theorem diagnostic_label_bound (path : List Nat) : (diagnosticLabel path).length ≤ 240 := by
  exact List.length_take_le _ _

theorem diagnostic_label_no_controls (path : List Nat) (c : Nat) (h : c ∈ diagnosticLabel path) :
    32 ≤ c ∧ (c < 127 ∨ 160 ≤ c) := by
  have mem := List.mem_of_mem_take h
  simpa [displayScalar] using (List.mem_filter.mp mem).2

example : diagnosticLabel (List.replicate 240 65 ++ [66]) =
    diagnosticLabel (List.replicate 240 65 ++ [67]) := by decide

namespace RootCoverage

inductive Observation
  | missing | complete | unreadableDirectory | inspectionFailure
  deriving DecidableEq

def step (state : Bool × Bool) (root : Observation) : Bool × Bool :=
  (state.1 || decide (root = .complete) || decide (root = .unreadableDirectory),
   state.2 && decide (root ≠ .unreadableDirectory) && decide (root ≠ .inspectionFailure))

def flags (roots : List Observation) := roots.foldl step (false, true)

theorem scan_spec (roots : List Observation) (p r : Bool) :
    roots.foldl step (p,r) =
      (p || roots.contains .complete || roots.contains .unreadableDirectory,
       r && !roots.contains .unreadableDirectory && !roots.contains .inspectionFailure) := by
  induction roots generalizing p r with
  | nil => simp
  | cons root rest ih =>
    rw [List.foldl_cons]
    cases root <;> cases p <;> cases r <;> simp +decide [step, ih]

theorem flags_spec (roots : List Observation) :
    flags roots = (roots.contains .complete || roots.contains .unreadableDirectory,
                   !roots.contains .unreadableDirectory && !roots.contains .inspectionFailure) := by
  simp [flags, scan_spec]

theorem repeated_roots (roots : List Observation) : flags (roots ++ roots) = flags roots := by
  simp [flags_spec]

def canConfirmMissing (roots : List Observation) (seen underMissingRoot : Bool) : Bool :=
  let (present, readable) := flags roots
  !seen && present && readable && !underMissingRoot

theorem incomplete_preserves_unseen (roots : List Observation)
    (h : roots.contains .unreadableDirectory = true ∨ roots.contains .inspectionFailure = true) (underMissingRoot : Bool) :
    canConfirmMissing roots false underMissingRoot = false := by
  rcases h with h | h <;> simp only [canConfirmMissing, flags_spec, h] <;> simp

theorem seen_survives (roots : List Observation) (underMissingRoot : Bool) :
    canConfirmMissing roots true underMissingRoot = false := by
  simp [canConfirmMissing, flags_spec]

example : canConfirmMissing [.missing, .complete] false false = true := rfl
example : canConfirmMissing [.missing, .complete] false true = false := rfl

inductive Scan (α : Type) where
  | missing (paths : List α) | readExcept (paths : List α) | incomplete

def advance (state : Scan α) (root : α × Observation) : Scan α :=
  match root.2, state with
  | .complete, .missing ps | .complete, .readExcept ps => .readExcept ps
  | .missing, .missing ps => .missing (ps ++ [root.1])
  | .missing, .readExcept ps => .readExcept (ps ++ [root.1])
  | _, _ => .incomplete

def fromFlags (flags : Bool × Bool) (paths : List α) : Scan α :=
  if !flags.2 then .incomplete else if flags.1 then .readExcept paths else .missing paths

def missingPaths (roots : List (α × Observation)) : List α :=
  (roots.filter (fun r => r.2 == .missing)).map Prod.fst

theorem scan_equivalent (roots : List (α × Observation)) (flags : Bool × Bool) (paths : List α) :
    roots.foldl advance (fromFlags flags paths) =
      fromFlags ((roots.map Prod.snd).foldl step flags) (paths ++ missingPaths roots) := by
  induction roots generalizing flags paths with
  | nil => simp [missingPaths]
  | cons root rest ih =>
    have one : advance (fromFlags flags paths) root =
        fromFlags (step flags root.2) (paths ++ missingPaths [root]) := by
      rcases root with ⟨path, obs⟩
      rcases flags with ⟨present, readAll⟩
      cases obs <;> cases present <;> cases readAll <;>
        simp [advance, fromFlags, step, missingPaths]
    rw [List.foldl_cons, one, ih]
    rcases root with ⟨path, obs⟩
    cases obs <;> simp [missingPaths, List.append_assoc]

def confirmed (state : Scan α) (seen : Bool) (under : α → Bool) : Bool :=
  match state with
  | .readExcept ps => !seen && !ps.any under
  | _ => false

theorem same_deletion_decision (roots : List (α × Observation)) (seen : Bool) (under : α → Bool) :
    confirmed (roots.foldl advance (.missing [])) seen under =
      canConfirmMissing (roots.map Prod.snd) seen ((missingPaths roots).any under) := by
  rw [show Scan.missing ([] : List α) = fromFlags (false, true) [] from rfl, scan_equivalent]
  simp only [List.nil_append, canConfirmMissing, flags]
  generalize (roots.map Prod.snd).foldl step (false, true) = f
  rcases f with ⟨p, r⟩
  cases p <;> cases r <;> simp [fromFlags, confirmed]

theorem selected_path [DecidableEq α] (inputs : List α) (shadowed : α → Bool) (path : α) :
    path ∈ inputs.filter (fun p => !shadowed p) ↔ path ∈ inputs ∧ shadowed path = false := by
  simp

inductive FileOutcome
  | updated | unchanged | empty | failed | deferred
  deriving DecidableEq

theorem accounted_files (done remaining : List FileOutcome) :
    done.count .updated + done.count .unchanged + done.count .empty +
      done.count .failed + done.count .deferred + remaining.length =
      (done ++ remaining).length := by
  induction done with
  | nil => simp
  | cons outcome rest ih =>
    cases outcome <;> simp_all <;> omega

end RootCoverage

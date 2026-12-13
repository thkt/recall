namespace SearchRoute

inductive Model
  | incompatible | unavailable | ready
  deriving DecidableEq
inductive Vector
  | empty | noTokens | hits | failure
  deriving DecidableEq
inductive Route
  | files | text | hybrid | degraded
  deriving DecidableEq

inductive Query | files | literal | question | plain
  deriving DecidableEq

def route (query : Query) (model : Model) (vector : Vector) : Route :=
  if query = .files then .files else
  if query = .literal ∨ query = .question ∨ vector = .empty then .text else
  match model with
  | .incompatible | .unavailable => .degraded
  | .ready =>
    match vector with
    | .empty | .noTokens => .text
    | .hits => .hybrid
    | .failure => .degraded

theorem question_search_is_text_only (m : Model) (v : Vector) :
    route .question m v = .text := by simp [route]

theorem fusion_guard (q : Query) (m : Model) (v : Vector) :
    route q m v = .hybrid ↔ q = .plain ∧ m = .ready ∧ v = .hits := by
  cases q <;> cases m <;> cases v <;> decide

theorem model_warning (q : Query) (m : Model) (v : Vector) :
    route q m v = .degraded ↔ q = .plain ∧ v ≠ .empty ∧ (m ≠ .ready ∨ v = .failure) := by
  cases q <;> cases m <;> cases v <;> decide

inductive Note | warning | excluded
  deriving DecidableEq

def append (state : Bool × Nat) (note : Note) : Bool × Nat :=
  (state.1 || decide (note = .warning), state.2 + 1)

theorem warnings_only (notes : List Note) (d : Bool) (n : Nat) :
    notes.foldl append (d, n) = (d || notes.contains .warning, n + notes.length) := by
  induction notes generalizing d n with
  | nil => simp
  | cons note rest ih =>
    cases note <;> simp [append, ih] <;> omega

example : [Note.excluded].foldl append (false, 0) = (false, 1) := rfl

inductive Check | hashOnly | hashAndRecord | trustRecord
  deriving DecidableEq

def verify (mode : Check) (trusted stable : Bool) : Bool × Bool :=
  if mode = .trustRecord && trusted then (false, false)
  else (true, mode != .hashOnly && stable)

theorem hash_skip (mode : Check) (trusted stable : Bool) :
    (verify mode trusted stable).1 = false ↔ mode = .trustRecord ∧ trusted = true := by
  cases mode <;> cases trusted <;> cases stable <;> decide

theorem record_requires_hash (mode : Check) (trusted stable : Bool) :
    (verify mode trusted stable).2 = true →
    (verify mode trusted stable).1 = true ∧ stable = true ∧ mode ≠ .hashOnly := by
  cases mode <;> cases trusted <;> cases stable <;> decide

end SearchRoute

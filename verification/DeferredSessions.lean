namespace DeferredSessions

def clear (embedded : List String) (session : String) : List String :=
  embedded.filter (· != session)

theorem clearing_an_unembedded_session_keeps_the_set (embedded : List String) (session : String)
    (unembedded : session ∉ embedded) : clear embedded session = embedded := by
  apply List.filter_eq_self.mpr
  intro other mem
  simp only [bne_iff_ne, ne_eq]
  rintro rfl
  exact unembedded mem

theorem probe_during_scan_matches_snapshot (embedded cleared : List String)
    (only_unembedded : ∀ session ∈ cleared, session ∉ embedded) (probed : String) :
    (cleared.foldl clear embedded).contains probed = embedded.contains probed := by
  induction cleared with
  | nil => rfl
  | cons session rest ih =>
    rw [List.foldl_cons,
      clearing_an_unembedded_session_keeps_the_set _ _ (only_unembedded session (by simp))]
    exact ih fun other mem => only_unembedded other (by simp [mem])

end DeferredSessions

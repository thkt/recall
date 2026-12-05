namespace Calendar

theorem preceding_years (year : Int) :
    let era := year / 400
    let within := year % 400
    era * 146097 + within * 365 + within / 4 - within / 100 =
      year * 365 + year / 4 - year / 100 + year / 400 := by
  dsimp
  have decompose := Int.emod_add_mul_ediv year 400
  have four : year / 4 = year % 400 / 4 + 100 * (year / 400) := by omega
  have hundred : year / 100 = year % 400 / 100 + 4 * (year / 400) := by omega
  omega

example : 106751991167 * 86400000 ≤ (2^63 - 1 : Int) ∧
    2^63 - 1 < (106751991168 : Int) * 86400000 := by decide

theorem day_cutoff_lower_bound (timestamp now days : Int)
    (stored : -(2^63) ≤ timestamp) :
    max (-(2^63)) (now - days * 86400000) ≤ timestamp ↔
      now - days * 86400000 ≤ timestamp := by omega

theorem day_cutoff_range (now days : Int)
    (clockLo : -(2^63) ≤ now) (clockHi : now < 2^63)
    (positive : 0 < days) (accepted : days < 2^63) :
    -(2^127) ≤ now - days * 86400000 ∧ now - days * 86400000 < 2^63 := by omega

theorem day_window_monotone (now small large timestamp : Int)
    (wider : small ≤ large) (hit : now - small * 86400000 ≤ timestamp) :
    now - large * 86400000 ≤ timestamp := by omega

theorem covers_every_stored_timestamp (days : Int) :
    (∀ now timestamp : Int, now < 2^63 → -(2^63) ≤ timestamp →
      now - days * 86400000 ≤ timestamp) ↔ 213503982335 ≤ days := by
  constructor
  · intro all
    have oldest := all (2^63 - 1) (-(2^63)) (by decide) (by decide)
    omega
  · intro bound now timestamp clockHi storedLo
    omega

end Calendar

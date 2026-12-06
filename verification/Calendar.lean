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

end Calendar

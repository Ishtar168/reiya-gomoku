import Geometry
import Rules
import Evidence
namespace Reiya
/-- Black has a forced win within 22 new black moves from the four-stone start. -/
theorem reiya_black_wins : BlackWinsIn 22 black white :=
  fromCheck cert computation

/-- With the prescribed first move 52, at most 21 further black moves are needed. -/
theorem first_4_4 : free black white 52 = true ∧
    AgainstWhite 21 (put black 52) white :=
  ⟨start_ok.2.2, enough _ _ _ remaining (sound cert 21 0 _ _ computation)⟩

#print axioms fromCheck
#print axioms reiya_black_wins
#print axioms first_4_4
end Reiya

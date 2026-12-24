import Game
namespace Reiya

-- Each listed segment has five distinct cells, lies inside the board,
-- and consecutive cells move one step in a fixed geometric direction.
def straight (l : Line) : Bool :=
  match l with
  | [a,b,c,d,e] =>
    [0,1,2,3].any fun k =>
      [ (a,b), (b,c), (c,d), (d,e) ].all fun (i,j) =>
        match k with
        | 0 => i/12 == j/12 && i%12+1 == j%12
        | 1 => i/12+1 == j/12 && i%12 == j%12
        | 2 => i/12+1 == j/12 && i%12+1 == j%12
        | _ => i/12+1 == j/12 && i%12 == j%12+1
  | _ => false

set_option maxRecDepth 20000
set_option maxHeartbeats 8000000
theorem windowCount : windows.length = 320 := by decide +kernel
theorem allStraight : windows.all straight = true := by decide +kernel
theorem allOnBoard : windows.all (fun l => l.all (fun i => i < 144)) = true := by decide +kernel

def ray (i d : Nat) := (List.range 5).map fun k => i + k*d

-- Completeness in all four directions from every permissible start.
theorem windows_spec (l : Line) :
    l ∈ windows ↔ ∃ i, i < 144 ∧
      ((i%12 < 8 ∧ l = ray i 1) ∨
       (i/12 < 8 ∧ l = ray i 12) ∨
       (i/12 < 8 ∧ i%12 < 8 ∧ l = ray i 13) ∨
       (i/12 < 8 ∧ 4 ≤ i%12 ∧ l = ray i 11)) := by
  simp only [windows, cells, List.mem_flatMap, List.mem_range, List.mem_append, ray]
  apply exists_congr
  intro i
  by_cases a : i%12 < 8 <;> by_cases b : i/12 < 8 <;> by_cases c : 4 ≤ i%12 <;>
    simp [a,b,c, or_assoc]
#print axioms windows_spec
end Reiya

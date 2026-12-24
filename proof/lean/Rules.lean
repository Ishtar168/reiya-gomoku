import Sound
namespace Reiya

-- A win from White's turn requires that White has a move. A full board
-- does not count as a win. We stop at the first completed five.
def AgainstWhite : Nat → Board → Board → Prop
  | 0, _, _ => False
  | n+1, b, w =>
    (∃ q, free b w q = true) ∧
    ∀ q, free b w q = true → ¬ Five (put w q) ∧
      ∃ x, free b (put w q) x = true ∧
        (Five (put b x) ∨ AgainstWhite n (put b x) (put w q))

def BlackWinsIn (n b w : Nat) : Prop :=
  ¬ Five b ∧ ¬ Five w ∧ 0 < n ∧
  ∃ x, free b w x = true ∧
    (Five (put b x) ∨ AgainstWhite (n-1) (put b x) w)

theorem dropOne (p p' : Nat → Bool) (x : Nat)
    (same : ∀ i, i ≠ x → p i = p' i) (l : List Nat) (nd : l.Nodup) :
    l.countP p ≤ l.countP p' + (if x ∈ l then 1 else 0) := by
  induction l with
  | nil => simp
  | cons a l ih =>
    obtain ⟨ha,hl⟩ := List.nodup_cons.mp nd
    specialize ih hl
    rw [List.countP_cons,List.countP_cons]
    by_cases h : a=x
    · subst a
      simp only [if_neg ha] at ih
      simp only [List.mem_cons, true_or, if_true]
      split <;> split <;> omega
    · rw [same a h]
      simp only [List.mem_cons,Ne.symm h,false_or]
      omega

theorem enough (n b w : Nat) (room : 2*n ≤ cells.countP (free b w))
    (h : Force n b w) : AgainstWhite n b w := by
  induction n generalizing b w with
  | zero => exact h
  | succ n ih =>
    rw [AgainstWhite]
    rw [Force] at h
    constructor
    · rw [List.countP_eq_length_filter] at room
      obtain ⟨q,hq⟩ := List.exists_mem_of_ne_nil _ (List.length_pos_iff.mp (by omega : 0 < (cells.filter (free b w)).length))
      exact ⟨q,(List.mem_filter.mp hq).2⟩
    · intro q hq
      obtain ⟨noWhite,x,hx,res⟩ := h q hq
      refine ⟨noWhite,x,hx,?_⟩
      rcases res with won|sub
      · exact .inl won
      · apply Or.inr
        apply ih _ _ _ sub
        have l1 := dropOne (free b w) (free b (put w q)) q
          (by intro i hi; simp [free,put,Nat.testBit_or,Nat.testBit_two_pow,Ne.symm hi]) cells List.nodup_range
        have l2 := dropOne (free b (put w q)) (free (put b x) (put w q)) x
          (by intro i hi; simp [free,put,Nat.testBit_or,Nat.testBit_two_pow,Ne.symm hi]) cells List.nodup_range
        split at l1 <;> split at l2 <;> omega

def quiet (s : Board) : Bool := windows.all fun l => l.any fun i => !s.testBit i
theorem notFive {s : Board} (h : quiet s = true) : ¬ Five s := by
  rintro ⟨l,hl,hf⟩
  obtain ⟨p,hp,t⟩ := List.any_eq_true.mp (List.all_eq_true.mp h l hl)
  simp [hf p hp] at t

set_option maxRecDepth 8000
set_option maxHeartbeats 4000000

theorem start_ok : ¬ Five black ∧ ¬ Five white ∧ free black white 52 = true :=
  ⟨notFive (by decide +kernel),notFive (by decide +kernel),by decide⟩
theorem remaining : 2*21 ≤ cells.countP (free (put black 52) white) := by decide +kernel

theorem fromCheck (book : Book) (h : check book 21 0 (put black 52) white = true) :
    BlackWinsIn 22 black white := by
  exact ⟨start_ok.1,start_ok.2.1,by decide,52,start_ok.2.2,
    .inr (enough 21 _ _ remaining (sound book 21 0 _ _ h))⟩
#print axioms fromCheck
end Reiya

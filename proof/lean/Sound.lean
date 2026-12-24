import Game
namespace Reiya
set_option maxHeartbeats 1000000
@[simp] theorem bit_put (s i j : Nat) :
    (put s i).testBit j = true ↔ s.testBit j = true ∨ i=j := by
  simp [put, Nat.testBit_or, Nat.testBit_two_pow]

theorem avail {b w p : Nat} :
    free b w p = true ↔ p < 144 ∧ b.testBit p = false ∧ w.testBit p = false := by
  simp [free, and_assoc]

theorem extend {b w p q : Nat} (h : free b w p = true) (ne : p ≠ q) :
    free b (put w q) p = true := by
  simp [avail, put, Nat.testBit_or, Nat.testBit_two_pow] at *
  grind

theorem finish {s o : Nat} {m : Line} (hm : m ∈ threats s o)
    {t : Nat} (old : ∀ p, s.testBit p = true → t.testBit p = true)
    (add : ∀ p ∈ m, t.testBit p = true) : Five t := by
  obtain ⟨l,hl,h⟩ := List.mem_filterMap.mp hm
  dsimp only at h
  split at h <;> simp at h
  subst m
  refine ⟨l,hl,?_⟩
  intro p hp
  cases e : s.testBit p with
  | true => exact old p e
  | false => exact add p (by simp [gaps,hp,e])

theorem short_of {m : Line} {q y : Nat} (h : ∀ p ∈ m, q=p ∨ y=p) : short m = true := by
  match m with
  | [] | [_] | [_,_] => rfl
  | a::b::c::tl =>
    have ha := h a (by simp)
    have hb := h b (by simp)
    have hc := h c (by simp)
    simp [short]
    grind

theorem danger {s o q y : Nat} (hq : o.testBit q = false)
    (hy : o.testBit y = false) (h : Five (put (put s q) y)) :
    ∃ m ∈ threats s o, ∀ p ∈ m, q=p ∨ y=p := by
  obtain ⟨l,hl,full⟩ := h
  have sub : ∀ p ∈ gaps s l, q=p ∨ y=p := by
    intro p hp
    simp [gaps] at hp
    have g := full p hp.1
    simp [hp.2] at g
    exact g
  have clear : (gaps s l).any o.testBit = false := by
    apply Bool.eq_false_iff.mpr
    intro ex
    obtain ⟨p,hp,t⟩ := List.any_eq_true.mp ex
    rcases sub p hp with rfl|rfl <;> simp_all
  refine ⟨gaps s l,List.mem_filterMap.mpr ⟨l,hl,?_⟩,sub⟩
  simp [clear, short_of sub]

theorem safe_ok {b w q : Nat} (ok : safe (threats w b) = true)
    (leg : free b w q = true) : ¬ Five (put w q) := by
  intro win
  have hq := (avail.mp leg).2.1
  have win' : Five (put (put w q) q) := by
    obtain ⟨l,hl,h⟩ := win
    exact ⟨l,hl,fun p hp => (bit_put ..).mpr (.inl (h p hp))⟩
  obtain ⟨m,hm,sub⟩ := danger hq hq win'
  have t := List.all_eq_true.mp ok m hm
  simp only [List.any_eq_true, bne_iff_ne] at t
  obtain ⟨a,ha,c,hc,ne⟩ := t
  have := sub a ha
  have := sub c hc
  grind

theorem shield_ok {b w q x y : Nat} (ok : shield (threats w b) q x = true)
    (leg : free b w q = true) (neq : x ≠ q)
    (leg' : free (put b x) (put w q) y = true) : ¬ Five (put (put w q) y) := by
  intro win
  have hy := (avail.mp leg').2.1
  simp only [put, Nat.testBit_or, Nat.testBit_two_pow, Bool.or_eq_false_iff,
    decide_eq_false_iff_not] at hy
  obtain ⟨m,hm,sub⟩ := danger (avail.mp leg).2.1 hy.1 win
  have t := List.all_eq_true.mp ok m hm
  simp only [twoAway, Bool.or_eq_true, List.contains_iff_mem, List.any_eq_true,
    Bool.and_eq_true, bne_iff_ne] at t
  rcases t with hx|⟨a,ha,na,c,hc,nc,nd⟩
  · have := sub x hx
    grind
  · have := sub a ha
    have := sub c hc
    grind

theorem one_ok {b w x : Nat} (h : x ∈ singles (threats b w)) : Five (put b x) := by
  obtain ⟨l,hl,e⟩ := List.mem_filterMap.mp h
  split at e <;> simp at e
  subst x
  apply finish hl
  · intro p hp; simp [hp]
  · simp

theorem pair_ok {b w x y : Nat} (h : (x,y) ∈ pairs (threats b w)) :
    Five (put (put b x) y) := by
  obtain ⟨l,hl,e⟩ := List.mem_flatMap.mp h
  split at e <;> simp at e
  apply finish hl
  · intro p hp; simp [hp]
  · simp
    grind

theorem fork_ok {b w x y z : Nat} (h : (x,y,z) ∈ forks (threats b w)) :
    Five (put (put b x) y) ∧ Five (put (put b x) z) := by
  obtain ⟨⟨a,c⟩,hac,h⟩ := List.mem_flatMap.mp h
  obtain ⟨⟨d,e⟩,hde,u⟩ := List.mem_filterMap.mp h
  dsimp only at u
  split at u
  · rename_i cond
    simp at cond u
    exact ⟨pair_ok (w:=w) (by grind),pair_ok (w:=w) (by grind)⟩
  · contradiction

theorem nextfree {b w a q x r : Nat} (h : free b w a = true)
    (hq : a ≠ q) (hx : x ≠ a) (hr : a ≠ r) :
    free (put b x) (put (put w q) r) a = true := by
  simp [avail, put, Nat.testBit_or, Nat.testBit_two_pow] at *
  grind

theorem sound (book : Book) (n j b w : Nat) (h : check book n j b w = true) :
    Force n b w := by
  induction n generalizing j b w with
  | zero => simp [check] at h
  | succ n ih =>
    rw [check] at h
    obtain ⟨ok,branches⟩ := Bool.and_eq_true_iff.mp h
    rw [Force]
    intro q leg
    refine ⟨safe_ok ok leg,?_⟩
    have branch := List.all_eq_true.mp branches q (List.mem_range.mpr (avail.mp leg).1)
    simp only [leg, Bool.not_true, Bool.false_or, Bool.or_eq_true, List.any_eq_true,
      Bool.and_eq_true, bne_iff_ne, beq_iff_eq, decide_eq_true_eq, Prod.exists] at branch
    rcases branch with ((⟨x,hx,lx,nx⟩|⟨pos,x,y,z,hf,⟨⟨⟨⟨⟨⟨⟨⟨⟨lx,ly⟩,lz⟩,xq⟩,yq⟩,zq⟩,xy⟩,xz⟩,yz⟩,sh⟩⟩)|⟨a,x,k,_,⟨eq,lx⟩,sub⟩)
    · exact ⟨x,extend lx nx,.inl (one_ok hx)⟩
    · obtain ⟨fy,fz⟩ := fork_ok hf
      refine ⟨x,extend lx xq,.inr ?_⟩
      cases n with
      | zero => omega
      | succ k =>
        rw [Force]
        intro r lr
        refine ⟨shield_ok sh leg xq lr,?_⟩
        by_cases er : y=r
        · exact ⟨z,nextfree lz zq xz (by grind),.inl fz⟩
        · exact ⟨y,nextfree ly yq xy er,.inl fy⟩
    · exact ⟨x,lx,.inr (ih k _ _ sub)⟩
end Reiya

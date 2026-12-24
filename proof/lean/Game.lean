import Std
namespace Reiya

abbrev Board := Nat
abbrev Line := List Nat
def cells := List.range 144
def windows : List Line :=
  cells.flatMap fun i =>
    let r := i / 12
    let c := i % 12
    let ray := fun d => (List.range 5).map (fun k => i + k*d)
    (if c < 8 then [ray 1] else []) ++
    (if r < 8 then [ray 12] else []) ++
    (if r < 8 && c < 8 then [ray 13] else []) ++
    (if r < 8 && c ≥ 4 then [ray 11] else [])

def put (s : Board) (i : Nat) := s ||| 2^i
def free (b w : Board) (i : Nat) := i < 144 && !b.testBit i && !w.testBit i
def Five (s : Board) : Prop := ∃ l ∈ windows, ∀ p ∈ l, s.testBit p = true

-- White moves next. n counts remaining black moves.
def Force : Nat → Board → Board → Prop
  | 0, _, _ => False
  | n+1, b, w =>
    ∀ q, free b w q = true → ¬ Five (put w q) ∧
      ∃ x, free b (put w q) x = true ∧
        (Five (put b x) ∨ Force n (put b x) (put w q))

def black := put (put 0 66) 77
def white := put (put 0 65) 78
def Goal22 : Prop :=
  ¬ Five black ∧ ¬ Five white ∧ free black white 52 = true ∧
  Force 21 (put black 52) white

-- Keep all windows that could be completed in at most two moves.
def short : Line → Bool
  | a::b::c::_ => a == b || b == c || a == c
  | _ => true

def gaps (s : Board) (l : Line) := l.filter (fun p => !s.testBit p)
def threats (s opp : Board) : List Line :=
  windows.filterMap fun l =>
    let m := gaps s l
    if short m && !(m.any opp.testBit) then some m else none

def twoAway (l : Line) (q : Nat) : Bool :=
  l.any fun a => a != q && l.any fun b => b != a && b != q

def safe (ws : List Line) := ws.all fun l => l.any fun a => l.any fun b => b != a
def shield (ws : List Line) (q x : Nat) :=
  ws.all fun l => l.contains x || twoAway l q

-- Ready moves and oriented pairs of missing cells.
def singles (ls : List Line) := ls.filterMap fun l =>
  match l with
  | [x] => some x
  | _ => none

def pairs (ls : List Line) : List (Nat × Nat) := ls.flatMap fun l =>
  match l with
  | [x,y] => [(x,y),(y,x)]
  | _ => []

def forks (ls : List Line) : List (Nat × Nat × Nat) :=
  let ps := pairs ls
  ps.flatMap fun a => ps.filterMap fun b =>
    if a.1 == b.1 && a.2 != b.2 then some (a.1,a.2,b.2) else none

abbrev Book := Array (List (Nat × Nat × Nat))
def check (book : Book) : Nat → Nat → Board → Board → Bool
  | 0, _, _, _ => false
  | n+1, node, b, w =>
    let ws := threats w b
    let bs := threats b w
    let one := singles bs
    let fs := forks bs
    let branch := book[node]?.getD []
    safe ws && cells.all fun q =>
      !free b w q ||
      one.any (fun x => free b w x && x != q) ||
      (n > 0 && fs.any fun (x,y,z) =>
        free b w x && free b w y && free b w z &&
        x != q && y != q && z != q && x != y && x != z && y != z && shield ws q x) ||
      branch.any fun (a,x,j) =>
        a == q && free b (put w q) x && check book n j (put b x) (put w q)

-- Read triples from a compact sequence of Unicode scalars, 3 per edge.
-- The book is untrusted; even arbitrary data must pass check.
def decode (s : String) : Book := Id.run do
  let mut book : Book := #[]
  let mut row : List (Nat × Nat × Nat) := []
  let mut stage := 0
  let mut q := 0
  let mut x := 0
  for c in s.toList do
    let a := c.toNat - 65536
    if stage == 0 then
      if a == 255 then
        book := book.push row.reverse
        row := []
      else
        q := a
        stage := 1
    else if stage == 1 then
      x := a
      stage := 2
    else
      row := (q,x,a)::row
      stage := 0
  return book
end Reiya

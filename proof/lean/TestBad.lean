import Game
open Reiya
example : check #[] 21 0 (put black 52) white = false := by native_decide
example : check #[[(0,52,1)]] 21 0 (put black 52) white = false := by native_decide
example : check #[[(0,0,1)]] 21 0 (put black 52) white = false := by native_decide

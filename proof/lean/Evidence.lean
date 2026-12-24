import Game
namespace Reiya
def cert : Book := decode (include_str "book.txt")
set_option maxRecDepth 4096
theorem computation : check cert 21 0 (put black 52) white = true := by
  native_decide
#print axioms computation
end Reiya

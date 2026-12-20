"""Query vectors of the questions as typed, for the app's before/after answers (BookAnswersDump)."""
import sys
import numpy as np
import sweep as S
np.stack([S.vec[r["q"]] for r in S.rows]).astype("<f2").tofile(sys.argv[1])

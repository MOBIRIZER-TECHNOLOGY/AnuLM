"""Class 12 maths (English + Hindi) and Class 10 / 12 Hindi-medium science and maths study Q&A, written by the
LOCAL model qwen3:30b-a3b through Ollama (no paid API, nothing leaves the PC). Fills the biggest gaps the class
mapper found (data/edtech/open/class_coverage.md): Class 12 maths has 0-6 open passages per topic, and many
Class 10 / 12 science and maths topics have under 6 Hindi passages.

    python -X utf8 experiments/tutor/gen_class10_12_qa_v1.py plan            # the job list, no model call
    python -X utf8 experiments/tutor/gen_class10_12_qa_v1.py gen             # -> data/edtech/class10_12_qa_v1/raw.jsonl
    python -X utf8 experiments/tutor/gen_class10_12_qa_v1.py judge           # -> .../judge.jsonl
    python -X utf8 experiments/tutor/gen_class10_12_qa_v1.py finish          # -> .../{train,validation,dropped}.jsonl
gen and judge append and resume; both wait while logs/agent_multistep/TRAINING.lock exists (the GPU is training).
Seeds are fixed per job (SEED), temperature 0.5-0.7 for writing, 0 for judging.

Jobs (reuses gen_chunk_qa_v18.ask and its grounding test, and edtech/qa/check_qa.py's eval, copy and step checks):
  own     src anulm_written. A topic + one "focus" from our own sub-topic lists + a language; the model writes 3
          board-style questions with worked answers in its own wording (the prompt forbids textbook text; the copy
          guard checks it). Class 12 maths in English and Hindi; Class 10 maths and Class 10 / 12 physics and
          chemistry numericals in Hindi, for topics with < 6 Hindi passages. Each item carries a machine check that
          verify() recomputes with sympy: value, definite_integral, antiderivative, derivative, extremum_max/min,
          roots, tangent, normal, lp_max/min (corner points + unboundedness), ode, ode_implicit; a check that only
          restates the answer fails. Science rows without a numeric check are dropped (the pilot's own-written Hindi
          science facts were too often wrong); maths rows without one go to the judge.
  chunk   Hindi passages from chunks_by_class.jsonl (Hindi Wikipedia / Wikibooks CC BY-SA, DIKSHA CC BY) mapped to a
          Class 10 / 12 maths or science topic, <= 5 per topic; up to 3 Hindi questions answerable from the passage
          (>= 60% of the answer's content words in the passage, v18's test).
  xchunk  English CC passages (OpenStax CC BY, English / Simple Wikipedia CC BY-SA, DIKSHA) for the thin topics,
          <= 4 per topic; Hindi questions, each with the English sentence it rests on, which must be in the passage.
  judge   a second qwen3 pass (temperature 0): passage rows must be supported by the passage, on the mapped topic and
          clear; own-written maths rows without a sympy check must be correct and clear.
Every passage row keeps src, licence, attribution, url, share_alike and the chunk id; numbers in its answer must be
in the passage.

finish also requires: question 3-90 words, answer 3-220 words; the right script (hi: question >= 40% Devanagari
letters, answer >= 50%, or 25% in maths); no talk of "the passage" or a textbook; no self-correction ("wait ...");
calculator steps <<expr=value>> the phone's calculator reads (a rounded value is replaced by the calculator's; a
correct step it cannot read is written out; a wrong one drops the row) and plain "a op b = c" chains right to 0.5%;
the checked final value written in the answer; no exact / near (difflib >= 0.9) duplicate within a language and
topic; no exact, near (>= 0.85) or shared 8-word-run match with any eval / test text (check_qa.EVAL_GLOBS: data/omni
tests, multiquery evals, reasoning_set, data/edtech/eval_private, mobile/eval, golden); not in the private eval by
hash (anulm.data.licences); no 12-word run shared with non-CC text under data/edtech/open, nor (for anulm_written)
with any text there. validation = 1 id-hash bucket in 25 (selection only). REVIEW_class10_12_qa_v1.md has the numbers.
"""
from __future__ import annotations

import argparse
import collections
import difflib
import hashlib
import json
import random
import re
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=SyntaxWarning)    # sympy parse_expr on model text warns a lot
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "edtech" / "qa"))
from gen_chunk_qa_v18 import ask, META, STOP          # noqa: E402
from anulm.inference.calc_steps import evaluate, DEV as DEVDIG   # noqa: E402
from anulm.data.licences import check_rows            # noqa: E402
import check_qa as cq                                 # noqa: E402

SYL = ROOT / "edtech/syllabus/classes.json"
CHUNKS = ROOT / "data/edtech/open/chunks_by_class.jsonl"
OUT = ROOT / "data/edtech/class10_12_qa_v1"
LOCK = ROOT / "logs/agent_multistep/TRAINING.lock"
MODEL = "qwen3:30b-a3b"
SEED = 1012
CHUNK_SUBJECTS = {(10, "maths"), (10, "science"), (12, "maths"), (12, "physics"), (12, "chemistry"), (12, "biology")}

# ------------------------------------------------------------------ what to write (our own sub-topic lists)
FOCUS = {   # Class 12 maths: every topic (all have < 7 open passages, most 0-2)
    "mat.12.01.01": ["whether a relation on a small set is reflexive, symmetric, transitive or an equivalence relation",
                     "whether a function is one-one and/or onto", "composition f(g(x)) of two functions, with a value",
                     "the inverse of a one-one onto function such as f(x) = (ax + b)/c, and checking it"],
    "mat.12.01.02": ["principal value of an inverse trig expression such as sin⁻¹(-1/2) or cos⁻¹(-√3/2)",
                     "value of expressions like sin(cos⁻¹(3/5)) or tan(sin⁻¹(x)) using a right triangle",
                     "identities sin⁻¹x + cos⁻¹x = π/2 and tan⁻¹x + tan⁻¹y, used to evaluate a numeric expression",
                     "domain and range of inverse trig functions and principal value branches"],
    "mat.12.01.03": ["product of two 2x2 or 2x3 by 3x2 matrices", "finding unknowns from equality of matrices",
                     "transpose; writing a matrix as the sum of a symmetric and a skew-symmetric matrix",
                     "A² - kA + mI type expressions for a given 2x2 matrix"],
    "mat.12.01.04": ["value of a 3x3 determinant", "area of a triangle from its vertices using a determinant",
                     "adjoint and inverse of a 2x2 or 3x3 matrix", "solving 2 or 3 linear equations by the matrix method"],
    "mat.12.02.01": ["the value of k that makes a piecewise function continuous at a point",
                     "derivative by the chain rule", "derivative of an implicit function or of a parametric curve",
                     "logarithmic differentiation, e.g. x^x or (sin x)^x", "second derivative of a function"],
    "mat.12.02.02": ["rate of change word problem (area or volume changing as radius changes)",
                     "intervals where a function is increasing or decreasing (give the critical points)",
                     "equation of the tangent or normal to a curve at a given point",
                     "maxima and minima word problem (box from a sheet, fencing, sum and product of numbers)",
                     "absolute maximum and minimum of a polynomial on a closed interval"],
    "mat.12.02.03": ["integration by substitution", "integration by partial fractions", "integration by parts",
                     "integrals of the forms 1/(x² + a²), 1/(x² - a²), 1/√(a² - x²)", "integrals using trig identities"],
    "mat.12.02.04": ["definite integral of a polynomial by the fundamental theorem of calculus",
                     "definite integral with a substitution or of a trig function",
                     "the property ∫₀ᵃ f(x) dx = ∫₀ᵃ f(a - x) dx or odd/even functions on [-a, a]",
                     "area under a curve y = f(x) between two vertical lines",
                     "area of the region between a parabola and a line"],
    "mat.12.02.05": ["order and degree of a differential equation", "variable separable differential equation",
                     "homogeneous differential equation", "linear differential equation dy/dx + Py = Q with an integrating factor",
                     "particular solution with a given initial condition"],
    "mat.12.03.01": ["dot product and the angle between two vectors", "projection of one vector on another",
                     "cross product and the area of a parallelogram or triangle", "unit vector, magnitude, position vector of a point dividing a segment"],
    "mat.12.03.02": ["direction cosines and direction ratios of a line", "angle between two lines in space",
                     "equation of a line through two points (vector and cartesian form)", "shortest distance between two skew lines"],
    "mat.12.04.01": ["maximise Z = ax + by under 2-3 linear constraints by the corner point method",
                     "minimise a cost Z under 'at least' constraints (diet or mixture problem)",
                     "a word problem (factory, farmer, furniture) turned into a linear programme and solved"],
    "mat.12.04.02": ["conditional probability P(A|B) with cards, dice or coins", "multiplication rule and independent events",
                     "Bayes' theorem with two or three bags, machines or factories",
                     "probability distribution of a random variable and its mean"],
}
CHECKS = ["value", "definite_integral", "antiderivative", "derivative", "extremum_max", "extremum_min", "roots",
          "tangent", "normal", "lp_max", "lp_min", "ode", "ode_implicit", "none"]
CHECK_HELP = (
    "check_kind and check fields let a computer verify the final answer with sympy (write expressions in Python/sympy "
    "syntax: x**2, sqrt(3), pi, asin, acos, atan, exp, log, Matrix([[1,2],[3,4]]), Rational(3,5)):\n"
    "check_expr must RECOMPUTE the answer from the numbers given in the question (the computer checks your working); "
    "never just copy the answer into it.\n"
    "- value: check_expr computes the final number from the question's data (e.g. 'sin(acos(Rational(3,5)))', "
    "'Matrix([[1,2,3],[0,1,4],[1,2,0]]).inv()', 'asin(-Rational(1,2))', "
    "'Matrix([[2,1,3],[0,1,4],[1,2,0]]).det()', '(Rational(1,2)*Rational(3,10))/(Rational(1,2)*Rational(3,10)+Rational(1,2)*Rational(1,5))', "
    "'Matrix([1,2,2]).dot(Matrix([3,0,4]))'); final is that value ('-pi/6', '-7', '3/5'); a matrix or vector final as 'Matrix([...])'.\n"
    "- definite_integral: check_expr is the integrand in x, check_lower and check_upper the limits; final the value.\n"
    "- antiderivative: check_expr is the integrand in x; final the answer with + C.\n"
    "- derivative: check_expr is the function of x; final is dy/dx in x.\n"
    "- extremum_max / extremum_min: check_expr is the function of x to optimise, check_lower/check_upper the interval "
    "(empty if none); final is the maximum / minimum VALUE of the function.\n"
    "- roots: check_expr is an expression in x set equal to 0 (e.g. the derivative for critical points); final is the "
    "list of real roots, e.g. '[1, 3]'.\n"
    "- tangent / normal: check_expr is the curve y = f(x), check_lower is the x of the point; final is the line as y in x, "
    "e.g. '2*x - 1' (for a vertical line write 'x = 3').\n"
    "- lp_max / lp_min: check_expr is 'objective; constraint; constraint; ...' in x and y, e.g. "
    "'3*x + 2*y; x + y <= 4; x + 3*y <= 6; x >= 0; y >= 0'; final the optimal value of the objective.\n"
    "- ode: check_expr is the differential equation as an expression in x, y and yp (yp = dy/dx) that equals 0, e.g. "
    "'yp - 2*y/x'; final is the general or particular solution for y in x, with constant C if general, e.g. 'C*x**2'.\n"
    "- ode_implicit: as ode, but the solution is implicit: final is F(x, y) where the solution is F(x, y) = C, "
    "e.g. 'y**3/3 + y - x**2/2 - log(x)'.\n"
    "- several values (e.g. adj A and inverse of A): check_expr and final may be tuples, '(A.adjugate(), A.inv())'.\n"
    "- none: ONLY for a concept question, a proof, or a yes/no answer (e.g. whether a relation is an equivalence "
    "relation); then leave check fields and final empty.\n"
    "A rate-of-change or word problem with a numeric answer uses 'value' (e.g. check_expr '2*pi*10*5', final '100*pi'). "
    "A calculator step is ONLY digits and + - * / ( ) . on the left and one number on the right: <<2 * 2400 - 3 * 2000=-1200>>; "
    "never <<yes=1>>, never a letter or a second '=' inside << >>."
)

PROMPT_OWN = {
    "en": ("You write original board-exam practice questions for Class {cls} {subject} (CBSE and Bihar Board, India).\n"
           "Topic: {topic}.\nFocus: {focus}.\n"
           "Write 3 DIFFERENT questions on this focus with fully worked, correct answers. Use your own numbers and wording; "
           "never copy a textbook (NCERT or any other) question or exercise. Mix difficulty: one easy, one medium, one harder.\n"
           "Answer: solve step by step in 3-10 short lines as a good teacher would in an exam, and end with the final answer "
           "in a sentence like 'Answer: ...'. Plain text math only: write x^2, √3, 3/5, π, sin⁻¹x, ∫, ≤, î; NO LaTeX, no $ signs, "
           "no backslashes. Do not label a question Easy/Medium/Hard; each question must make sense on its own. When a line does "
           "non-trivial arithmetic on plain numbers, write it as a calculator step <<expression=result>> with only digits, "
           "+ - * / ( ) and decimal points inside, e.g. <<3 * 14 - 2=40>> or <<1 / 6 + 1 / 3=0.5>>; never put letters, "
           "π, sqrt or ^ inside << >>. Do not use << >> for trivial sums.\n"
           "kind: 'worked' for a multi-step problem, 'short' for a 1-2 step question, 'concept' for a why/what/explain question.\n"
           + CHECK_HELP + "{avoid}"),
    "hi": ("आप कक्षा {cls} {subject_hi} (CBSE और बिहार बोर्ड, हिंदी माध्यम) के लिए बोर्ड परीक्षा जैसे मौलिक अभ्यास प्रश्न लिखते हैं।\n"
           "विषय-वस्तु: {topic_hi} ({topic}).\nध्यान दें: {focus}.\n"
           "इस पर 3 अलग-अलग प्रश्न लिखिए, हर एक का पूरा हल किया हुआ, सही उत्तर। प्रश्न और उत्तर सरल, शुद्ध हिंदी (देवनागरी) में हों; "
           "गणित के चिह्न सादे पाठ में लिखिए (x^2, √3, 3/5, π, sin⁻¹x, ∫, î); LaTeX, $ चिह्न या backslash बिल्कुल नहीं। प्रश्न पर आसान/मध्यम/कठिन "
           "का लेबल मत लगाइए; हर प्रश्न अपने आप में पूरा हो। अपनी संख्याएँ और अपने शब्द प्रयोग कीजिए; "
           "किसी पाठ्यपुस्तक (NCERT या कोई अन्य) का प्रश्न या अभ्यास कभी न दोहराएँ। एक आसान, एक मध्यम, एक कठिन प्रश्न।\n"
           "उत्तर: 3-10 छोटी पंक्तियों में चरण-दर-चरण हल, जैसे अच्छा शिक्षक परीक्षा में लिखता है, और अंत में 'उत्तर: ...' वाक्य। "
           "जहाँ किसी पंक्ति में सादी संख्याओं पर कठिन गणना हो, उसे कैलकुलेटर चरण <<expression=result>> में लिखिए, जिसके अंदर केवल "
           "अंक, + - * / ( ) और दशमलव हों, जैसे <<3 * 14 - 2=40>>; << >> के अंदर अक्षर, π, sqrt या ^ कभी नहीं। आसान जोड़ के लिए << >> नहीं।\n"
           "kind: बहु-चरण प्रश्न के लिए 'worked', 1-2 चरण के लिए 'short', क्यों/क्या/समझाइए वाले प्रश्न के लिए 'concept'।\n"
           "(The check fields below are for a computer; write them in English/Python.)\n" + CHECK_HELP + "{avoid}"),
}
PROMPT_OWN_SCI_HI = (
    "आप कक्षा {cls} {subject_hi} (CBSE और बिहार बोर्ड, हिंदी माध्यम) के लिए बोर्ड परीक्षा जैसे मौलिक अभ्यास प्रश्न लिखते हैं।\n"
    "विषय-वस्तु: {topic_hi} ({topic}).\nध्यान दें: {focus}.\n"
    "3 अलग-अलग प्रश्न लिखिए, हर एक का सही उत्तर सरल, शुद्ध हिंदी (देवनागरी) में। अपने शब्द प्रयोग कीजिए; किसी पाठ्यपुस्तक "
    "(NCERT या कोई अन्य) का वाक्य या प्रश्न कभी न दोहराएँ। केवल वे तथ्य लिखिए जिनके बारे में आप पूरी तरह निश्चित हैं। "
    "एक प्रश्न 'क्यों' या 'समझाइए' वाला, एक छोटा तथ्यात्मक, और यदि विषय में सूत्र है तो एक आंकिक प्रश्न (संख्याओं वाला) जिसका हल "
    "चरण-दर-चरण हो और अंत में 'उत्तर: ...' इकाई सहित।\n"
    "LaTeX, $ चिह्न या backslash नहीं; सादे पाठ में लिखिए (10⁻⁶, ε₀, Ω)। प्रश्न पर आसान/कठिन का लेबल मत लगाइए। उत्तर 2-8 वाक्य। आंकिक हल में कठिन गणना कैलकुलेटर चरण <<expression=result>> में लिखिए (अंदर केवल अंक, + - * / ( ) और दशमलव, "
    "जैसे <<9 * 2 / 0.5=36>>)। 10 की घात के लिए सामान्य दशमलव या गुणा लिखिए, << >> के अंदर e या ^ नहीं।\n"
    "kind: 'worked' (आंकिक, बहु-चरण), 'short' (छोटा तथ्य), 'concept' (क्यों/समझाइए)।\n"
    "(The check fields below are for a computer; write them in English/Python.) For a numerical use check_kind 'value' "
    "with check_expr computing the final number from the question's data and final that number (no unit); otherwise 'none'.\n"
    "{avoid}")

PROMPT_CHUNK = (
    "आप भारत के कक्षा {cls} (CBSE और बिहार बोर्ड, हिंदी माध्यम) के विद्यार्थियों के लिए {subject_hi} के अध्ययन प्रश्न लिखते हैं।\n"
    "पाठ्यक्रम का विषय: {topic_hi}।\n"
    "नीचे दिया अंश पढ़िए। इस विषय से जुड़े इसके मुख्य विचारों पर अधिकतम 3 छोटे प्रश्न लिखिए, हर प्रश्न का सही उत्तर 1-3 सरल वाक्यों में। "
    "केवल अंश में दिए तथ्यों का प्रयोग कीजिए और उत्तर में अंश के शब्द प्रयोग कीजिए। 'अंश' या 'पाठ' शब्द का उल्लेख मत कीजिए। "
    "प्रश्न ऐसे हों कि विद्यार्थी अंश देखे बिना समझ सके कि क्या पूछा गया है। सरल हिंदी में लिखिए। "
    "यदि अंश इस कक्षा के लिए उपयोगी नहीं है (सूची, संदर्भ, अधूरा वाक्य, विषय से अलग), तो कोई प्रश्न मत लौटाइए।\n\nअंश:\n{text}")

PROMPT_XCHUNK = (
    "आप भारत के कक्षा {cls} (CBSE और बिहार बोर्ड, हिंदी माध्यम) के विद्यार्थियों के लिए {subject_hi} के अध्ययन प्रश्न लिखते हैं।\n"
    "पाठ्यक्रम का विषय: {topic_hi} ({topic}).\n"
    "नीचे एक अंग्रेज़ी अंश है। इस विषय से जुड़े इसके मुख्य विचारों पर अधिकतम 3 छोटे प्रश्न हिंदी (देवनागरी) में लिखिए, हर प्रश्न का सही "
    "उत्तर 1-3 सरल हिंदी वाक्यों में। केवल अंश में दिए तथ्यों का प्रयोग कीजिए; अपनी ओर से कोई तथ्य या संख्या मत जोड़िए। वैज्ञानिक "
    "शब्दों के लिए प्रचलित हिंदी शब्द लिखिए (आवश्यक हो तो कोष्ठक में अंग्रेज़ी शब्द)। 'अंश' या 'पाठ' शब्द का उल्लेख मत कीजिए; प्रश्न "
    "अंश देखे बिना समझ में आए। हर प्रश्न के लिए evidence में अंश का वह एक अंग्रेज़ी वाक्य ज्यों का त्यों (बिना बदले) लिखिए जिसमें उत्तर "
    "के सभी तथ्य सीधे लिखे हैं; यदि ऐसा वाक्य नहीं है तो वह प्रश्न मत लिखिए। यदि अंश इस कक्षा या विषय के लिए उपयोगी नहीं है, तो कोई प्रश्न मत लौटाइए। LaTeX या $ चिह्न नहीं।\n\nअंश (English):\n{text}")

SUBJ_HI = {"maths": "गणित", "science": "विज्ञान", "physics": "भौतिकी", "chemistry": "रसायन विज्ञान", "biology": "जीव विज्ञान",
           "social": "सामाजिक विज्ञान", "evs": "पर्यावरण अध्ययन"}
SUBJ_EN = {"maths": "mathematics", "science": "science", "physics": "physics", "chemistry": "chemistry", "biology": "biology",
           "social": "social science", "evs": "environmental studies (EVS)"}

# Hooks for builders that reuse this pipeline for other classes (experiments/tutor/gen_class1_9_qa_v1.py sets them);
# the defaults are this set's own behaviour.
ID_PREFIX = "c1012_"            # 6 characters: finish reads the id hash from position 6
OWN_FACTS_VIA_JUDGE = False     # own-written non-maths rows without a numeric check: drop (False) or judge (True);
                                # may be f(topic) -> bool
REQUIRE_CHECK = None            # f(topic) -> bool: own rows on these topics need a passing sympy check
PROMPT_HOOK = None              # f(job, topic, avoid) -> prompt or None, for own jobs
SCHEMA_HOOK = None              # f(job, topic) -> JSON schema or None, for own jobs
JUDGE_VERIFIED = None           # f(topic) -> bool: also judge (and require) sympy-verified own rows on these topics
CHUNK_FILTER = None             # f(chunk) -> bool, passages to leave out (teacher-facing DIKSHA items)
JUDGE_MEDIUM = "Hindi medium"
JUDGE_LANGUAGE = "Hindi"
PROMPT_CHUNK_EN = (
    "You write study questions for Class {cls} students in India (CBSE and Bihar Board), subject {subject}.\n"
    "Syllabus topic: {topic}.\n"
    "Read the passage. Write up to 3 short questions a teacher would ask about its main ideas that belong to this topic, "
    "each with a correct answer of 1-3 simple sentences. Use ONLY facts stated in the passage, in its own words where "
    "you can. Do not mention 'the passage' or 'the text'; each question must make sense without the passage. Write in "
    "simple English for a Class {cls} student. If the passage is not useful for this class and topic (a list, references, "
    "a broken sentence, another subject), return no items.\n\nPassage:\n{text}")

ITEM = {"type": "object", "properties": {
    "question": {"type": "string"}, "answer": {"type": "string"},
    "kind": {"type": "string", "enum": ["worked", "short", "concept"]},
    "check_kind": {"type": "string", "enum": CHECKS}, "check_expr": {"type": "string"},
    "check_lower": {"type": "string"}, "check_upper": {"type": "string"}, "final": {"type": "string"}},
    "required": ["question", "answer", "kind", "check_kind", "check_expr", "check_lower", "check_upper", "final"]}
SCHEMA_OWN = {"type": "object", "properties": {"items": {"type": "array", "maxItems": 3, "items": ITEM}},
              "required": ["items"]}
SCHEMA_XCHUNK = {"type": "object", "properties": {"items": {"type": "array", "maxItems": 3, "items": {
    "type": "object", "properties": {"question": {"type": "string"}, "answer": {"type": "string"},
                                     "evidence": {"type": "string"}},
    "required": ["question", "answer", "evidence"]}}}, "required": ["items"]}
SCHEMA_CHUNK = {"type": "object", "properties": {"items": {"type": "array", "maxItems": 3, "items": {
    "type": "object", "properties": {"question": {"type": "string"}, "answer": {"type": "string"}},
    "required": ["question", "answer"]}}}, "required": ["items"]}


# ------------------------------------------------------------------ syllabus and jobs
def topics() -> dict:
    """topic id -> {class, subject, en, hi, kw_en, kw_hi} for the Class 10 and 12 subjects above (cbse ids serve bseb)."""
    out = {}
    for c in json.loads(SYL.read_text(encoding="utf-8"))["classes"]:
        if c["board"] != "cbse":
            continue
        for s in c["subjects"]:
            if (c["class"], s["subject"]) not in CHUNK_SUBJECTS:
                continue
            for ch in s["chapters"]:
                for t in ch["topics"]:
                    out[t["id"]] = {"class": c["class"], "subject": s["subject"], **{k: t[k] for k in ("en", "hi")},
                                    "kw_en": t.get("kw_en", []), "kw_hi": t.get("kw_hi", [])}
    return out


def mapped_chunks(tops: dict, langs=("hi", "en")) -> dict:
    """chunk id -> (chunk, topic id) for chunks mapped to a target topic; the best-scoring topic wins."""
    out = {}
    for l in open(CHUNKS, encoding="utf-8"):
        r = json.loads(l)
        if r.get("lang") not in langs or (CHUNK_FILTER and not CHUNK_FILTER(r)):
            continue
        best = None
        for sv in r.get("serves", []):
            if sv["topic_id"] in tops and (best is None or sv["score"] > best["score"]):
                best = sv
        if best:
            out[r["id"]] = (r, best["topic_id"])
    return out


def hi_counts(chunks: dict) -> collections.Counter:
    return collections.Counter(t for r, t in chunks.values() if r["lang"] == "hi")


def jobs() -> list[dict]:
    tops = topics()
    chunks = mapped_chunks(tops)
    nhi = hi_counts(chunks)
    js = []
    # (1) Class 12 maths, own-written, English and Hindi: every focus x 2 rounds per language
    for tid, foci in FOCUS.items():
        for lang in ("en", "hi"):
            for rnd in range(2):
                for fi, f in enumerate(foci):
                    js.append({"job": f"own:{tid}:{lang}:{fi}:{rnd}", "type": "own", "topic": tid, "lang": lang,
                               "focus": f})
    # (2) Topics with < 6 Hindi passages (Class 10 maths and science, Class 12 physics, chemistry, biology).
    #     Own-written (anulm_written) only where an answer can be checked by code: maths, and numericals in
    #     physics / chemistry / Class 10 light and electricity. Facts come from passages instead (3): the pilot's
    #     own-written Hindi science "concept" answers had too many wrong facts to keep (REVIEW).
    thin = [tid for tid, t in tops.items() if nhi[tid] < 6 and not (t["class"] == 12 and t["subject"] == "maths")]
    for tid in thin:
        t = tops[tid]
        if t["subject"] == "maths":
            foci = [f"{t['en']} — a short question on the method or a definition",
                    f"{t['en']} — a numerical problem solved step by step",
                    f"{t['en']} — a word problem from daily life in Bihar (village, market, school, farm)"]
        elif t["subject"] in ("physics", "chemistry") or tid.startswith(("sci.10.03", "sci.10.04")):
            foci = [f"{t['en']} — numerical problems with a formula (every question has numbers to calculate)"]
        else:
            foci = []
        for rnd in range(1 if t["subject"] == "maths" else 2):
            for fi, f in enumerate(foci):
                js.append({"job": f"own:{tid}:hi:{fi}:{rnd}", "type": "own", "topic": tid, "lang": "hi", "focus": f})
    # (3) English CC passages for those thin topics -> Hindi questions, each with the English sentence it rests on
    #     (checked verbatim against the passage in finish); at most 4 passages per topic
    per = collections.Counter()
    for cid, (r, tid) in sorted(chunks.items(), key=lambda kv: hashlib.sha256(kv[0].encode()).hexdigest()):
        if r["lang"] != "en" or tid not in thin or per[tid] >= 4 or len(r["text"].split()) < 60:
            continue
        per[tid] += 1
        js.append({"job": f"xchunk:{cid}", "type": "xchunk", "topic": tid, "lang": "hi", "chunk": cid})
    # (4) Hindi passages mapped to Class 10 / 12 maths and science topics; at most 5 per topic so big topics
    #     (acids and bases: 88) do not swamp the set and the run fits a session; a fixed, mixed order
    per = collections.Counter()
    for cid, (r, tid) in sorted(chunks.items(), key=lambda kv: hashlib.sha256(kv[0].encode()).hexdigest()):
        if r["lang"] != "hi" or per[tid] >= 5 or len(r["text"].split()) < 40:
            continue
        per[tid] += 1
        js.append({"job": f"chunk:{cid}", "type": "chunk", "topic": tid, "lang": "hi", "chunk": cid})
    return js


# ------------------------------------------------------------------ gen
def wait_free():
    while LOCK.exists():
        print("TRAINING.lock exists: waiting for the GPU", flush=True)
        time.sleep(300)


def gen(a):
    tops = topics()
    chunks = mapped_chunks(tops)
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / a.raw
    done, avoid = set(), collections.defaultdict(list)
    if raw.exists():
        for l in open(raw, encoding="utf-8"):
            g = json.loads(l)
            done.add(g["job"])
            for it in g["items"]:
                avoid[(g["topic"], g["lang"])].append(it.get("question", ""))
    keep_cls = {int(c) for c in a.classes.split(",")} if a.classes else {t["class"] for t in tops.values()}
    todo = [j for j in jobs() if j["job"] not in done and (not a.only or j["type"] == a.only)
            and tops[j["topic"]]["class"] in keep_cls and (not a.lang or j["lang"] == a.lang)]
    if a.pilot:   # a spread: every few jobs of each type
        own = [j for j in todo if j["type"] == "own"]
        ch = [j for j in todo if j["type"] == "chunk"]
        xc = [j for j in todo if j["type"] == "xchunk"]
        todo = own[::max(1, len(own) // 14)][:14] + ch[::max(1, len(ch) // 8)][:8] + xc[::max(1, len(xc) // 8)][:8]
    todo = todo[:a.limit] if a.limit else todo
    print(f"jobs to do: {len(todo):,} (done before: {len(done):,})", flush=True)
    t0 = time.time()
    with open(raw, "a", encoding="utf-8", newline="\n") as f:
        for i, j in enumerate(todo, 1):
            wait_free()
            t = tops[j["topic"]]
            seed = int(hashlib.sha256((j["job"] + str(SEED)).encode()).hexdigest()[:8], 16)
            if j["type"] == "own":
                prev = avoid[(j["topic"], j["lang"])][-8:]
                av = ("\nDo not repeat these questions already written:\n- " + "\n- ".join(p[:160] for p in prev)) if prev else ""
                hooked = PROMPT_HOOK(j, t, av) if PROMPT_HOOK else None
                if hooked:
                    prompt = hooked
                elif j["lang"] == "hi" and t["subject"] != "maths":
                    prompt = PROMPT_OWN_SCI_HI.format(cls=t["class"], subject_hi=SUBJ_HI[t["subject"]], topic=t["en"],
                                                      topic_hi=t["hi"], focus=j["focus"], avoid=av)
                else:
                    prompt = PROMPT_OWN[j["lang"]].format(cls=t["class"], subject=SUBJ_EN[t["subject"]],
                                                          subject_hi=SUBJ_HI[t["subject"]], topic=t["en"], topic_hi=t["hi"],
                                                          focus=j["focus"], avoid=av)
                schema, temp, ctx = (SCHEMA_HOOK(j, t) if SCHEMA_HOOK else None) or SCHEMA_OWN, 0.7, 8192
            elif j["type"] == "xchunk":
                c = chunks[j["chunk"]][0]
                prompt = PROMPT_XCHUNK.format(cls=t["class"], subject_hi=SUBJ_HI[t["subject"]], topic_hi=t["hi"], topic=t["en"],
                                              text=c["text"])
                schema, temp, ctx = SCHEMA_XCHUNK, 0.5, 8192
            else:
                c = chunks[j["chunk"]][0]
                prompt = (PROMPT_CHUNK.format(cls=t["class"], subject_hi=SUBJ_HI[t["subject"]], topic_hi=t["hi"], text=c["text"])
                          if j["lang"] == "hi" else
                          PROMPT_CHUNK_EN.format(cls=t["class"], subject=SUBJ_EN[t["subject"]], topic=t["en"], text=c["text"]))
                schema, temp, ctx = SCHEMA_CHUNK, 0.6, 8192
            think = a.think and j["type"] == "own" and (t["subject"] == "maths" or j["focus"].endswith("formula"))
            t1 = time.time()
            try:
                items, err = ask(a.model, prompt, schema=schema, temperature=temp, num_ctx=ctx + (8192 if think else 0),
                                 seed=seed, think=think, num_predict=None if think else (2400 if j["type"] == "own" else 1200)), None
            except Exception as e:                       # one bad reply does not stop the run
                items, err = [], str(e)[:200]
            rec = {**j, "class": t["class"], "subject": t["subject"], "generator": a.model, "think": think, "seconds": round(time.time() - t1, 1),
                   "items": items, **({"error": err} if err else {})}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            for it in items:
                avoid[(j["topic"], j["lang"])].append(it.get("question", ""))
            if i % 10 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}  {(time.time() - t0) / i:.1f} s/job", flush=True)


# ------------------------------------------------------------------ plain text (the model sometimes writes LaTeX)
_TEX = [(r"\left", ""), (r"\right", ""), (r"\displaystyle", ""), (r"\cdot", "·"), (r"\times", "×"), (r"\div", "÷"),
        (r"\pm", "±"), (r"\leq", "≤"), (r"\geq", "≥"), (r"\le", "≤"), (r"\ge", "≥"), (r"\neq", "≠"), (r"\ne", "≠"),
        (r"\infty", "∞"), (r"\implies", "⇒"), (r"\Rightarrow", "⇒"), (r"\rightarrow", "→"), (r"\to", "→"),
        (r"\approx", "≈"), (r"\int", "∫"), (r"\pi", "π"), (r"\theta", "θ"), (r"\alpha", "α"), (r"\beta", "β"),
        (r"\gamma", "γ"), (r"\lambda", "λ"), (r"\mu", "μ"), (r"\sigma", "σ"), (r"\omega", "ω"), (r"\Omega", "Ω"),
        (r"\phi", "φ"), (r"\Delta", "Δ"), (r"\delta", "δ"), (r"\epsilon", "ε"), (r"\varepsilon", "ε"), (r"\rho", "ρ"),
        (r"\circ", "°"), (r"\quad", " "), (r"\qquad", " "), (r"\,", " "), (r"\;", " "), (r"\!", ""), (r"\%", "%"),
        (r"\{", "{"), (r"\}", "}"), (r"\in", "∈"), (r"\cup", "∪"), (r"\cap", "∩"), (r"\therefore", "∴"),
        (r"\because", "∵"), (r"\angle", "∠"), (r"\perp", "⊥"), (r"\parallel", "∥"), (r"\hat{i}", "î"), (r"\hat{j}", "ĵ"),
        (r"\hat{k}", "k̂"), (r"\hat i", "î"), (r"\hat j", "ĵ"), (r"\hat k", "k̂")]
_SUP = str.maketrans("0123456789-+()n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺⁽⁾ⁿ")
_UNSUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")


def _simple(t: str) -> str:
    t = t.strip()
    return t if re.fullmatch(r"[\w.√π⁰-⁹]+", t) else f"({t})"


def plain(t: str) -> str:
    """LaTeX bits -> plain text math, as the app shows it."""
    if "\\" not in t and "$" not in t:
        return t
    t = t.replace("\\n", "\n") if not re.search(r"\\n(?:eq|e\b|abla|ot)", t) else re.sub(r"\\n(?![a-z])", "\n", t)
    t = re.sub(r"\$+|\\\(|\\\)|\\\[|\\\]", "", t)
    for a, b in _TEX:
        t = re.sub(re.escape(a) + r"(?![A-Za-z])", lambda m, b=b: b, t)
    for _ in range(6):
        t0 = t
        t = re.sub(r"\\(?:text|mathrm|mathbf|operatorname|textbf)\{([^{}]*)\}", r"\1", t)
        t = re.sub(r"\\vec\{([^{}]*)\}|\\vec\s*(\w)", lambda m: (m.group(1) or m.group(2)) + "⃗", t)
        t = re.sub(r"\\hat\{([^{}]*)\}", lambda m: m.group(1) + "̂", t)
        t = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", lambda m: f"{_simple(m.group(1))}/{_simple(m.group(2))}", t)
        t = re.sub(r"\\sqrt\{([^{}]*)\}", lambda m: "√" + _simple(m.group(1)), t)
        t = re.sub(r"\^\{([-+]?\d+|-1|n)\}", lambda m: m.group(1).translate(_SUP), t)
        t = re.sub(r"\^(\d)", lambda m: m.group(1).translate(_SUP), t)
        t = re.sub(r"\^\{([^{}]*)\}", r"^(\1)", t)
        t = re.sub(r"_\{([^{}]*)\}", r"_\1", t)
        if t == t0:
            break
    t = re.sub(r"\\(sin|cos|tan|cot|sec|csc|cosec|log|ln|exp|lim|max|min|det)\b", r"\1", t)
    t = re.sub(r"\\([A-Za-z]+)", r"\1", t)
    t = t.replace("{", "").replace("}", "").replace("\\", "")
    t = re.sub(r"[ \t]+", " ", t)
    return re.sub(r" *\n *", "\n", t).strip()


# ------------------------------------------------------------------ judge (a second local qwen3 pass)
JUDGE_PASSAGE = (
    "You review study questions written for Class {cls} {subject} students in India ({medium}). "
    "Syllabus topic: {topic}.\n\nPassage:\n{text}\n\nQuestions and answers:\n{items}\n\n"
    "For each item give n and three booleans:\n"
    "- supported: true only if every fact and every number in the answer is stated in the passage (the answer may be "
    "in Hindi while the passage is in English); false if the answer adds anything the passage does not say.\n"
    "- topic_match: true if the question is about the syllabus topic '{topic}' (or a part of it); false if it is about "
    "something else (history of a discovery, trivia, another chapter or subject).\n"
    "- clear: true if the question is correct, well-formed {language} that a student understands without seeing the passage, "
    "and the answer answers it.")
JUDGE_OWN = (
    "You check practice questions and worked answers for Class {cls} {subject} ({topic}), India. Be strict.\n\n"
    "{items}\n\nFor each item give n and:\n"
    "- correct: true only if the final answer and every step are mathematically / scientifically correct;\n"
    "- clear: true if the question is well-formed and self-contained, and the answer answers it without "
    "contradicting itself.\n"
    "Set topic_match and supported to true (not used here).")
JUDGE_SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object", "properties": {
    "n": {"type": "integer"}, "supported": {"type": "boolean"}, "topic_match": {"type": "boolean"},
    "clear": {"type": "boolean"}, "correct": {"type": "boolean"}},
    "required": ["n", "supported", "topic_match", "clear", "correct"]}}}, "required": ["items"]}


def judge(a):
    """Second pass over raw items that code cannot check: passage rows (supported, on the mapped topic, clear) and
    own-written maths rows without a sympy check (correct, clear). Writes judge.jsonl, resumable."""
    tops = topics()
    chunks = mapped_chunks(tops)
    out = OUT / a.out
    asked = collections.defaultdict(set)     # (job, items hash) -> item numbers already judged (a regenerated job
    if out.exists():                          # has other items, so it is judged again)
        for l in open(out, encoding="utf-8"):
            r = json.loads(l)
            asked[(r["job"], r.get("items_hash"))] |= set(r.get("asked", []))
    done = {k[0] for k in asked}
    todo = []
    for name in a.raw:
        for l in open(OUT / name, encoding="utf-8"):
            g = json.loads(l)
            if not g["items"]:
                continue
            jall = g["type"] == "own" and JUDGE_VERIFIED and JUDGE_VERIFIED(tops[g["topic"]])
            idx = [n for n, it in enumerate(g["items"])
                   if jall or g["type"] != "own" or it.get("check_kind", "none") == "none" or restated(it)]
            idx = [n for n in idx if n not in asked[(g["job"], items_hash(g["items"]))]]
            if idx:
                todo.append((g, idx))
    todo = todo[:a.limit] if a.limit else todo
    print(f"judge jobs: {len(todo):,} (jobs judged before: {len(done):,})", flush=True)
    t0 = time.time()
    with open(out, "a", encoding="utf-8", newline="\n") as f:
        for i, (g, idx) in enumerate(todo, 1):
            wait_free()
            t = tops[g["topic"]]
            items = "\n".join(f"{n}. Q: {plain(g['items'][n].get('question', ''))}\n   A: {plain(g['items'][n].get('answer', ''))}"
                              for n in idx)
            if g["type"] == "own":
                prompt = JUDGE_OWN.format(cls=t["class"], subject=SUBJ_EN[t["subject"]], topic=t["en"], items=items)
            else:
                prompt = JUDGE_PASSAGE.format(cls=t["class"], subject=SUBJ_EN[t["subject"]], topic=t["en"],
                                              medium=JUDGE_MEDIUM if g["lang"] == "hi" or g["type"] == "xchunk" else "English medium",
                                              language=JUDGE_LANGUAGE if g["lang"] == "hi" else "English",
                                              text=chunks[g["chunk"]][0]["text"], items=items)
            try:
                v, err = ask(MODEL, prompt, schema=JUDGE_SCHEMA, temperature=0.0, num_ctx=8192, seed=SEED, num_predict=600), None
            except Exception as e:      # noqa: BLE001
                v, err = [], str(e)[:200]
            f.write(json.dumps({"job": g["job"], "items_hash": items_hash(g["items"]), "asked": idx, "verdicts": v, **({"error": err} if err else {})},
                               ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}  {(time.time() - t0) / i:.1f} s/job", flush=True)


def items_hash(items: list) -> str:
    return hashlib.sha256(json.dumps(items, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def verdicts(names) -> dict:
    """(job, items hash, item n) -> verdict dict, from the judge files (a verdict only counts for the exact items it saw)."""
    out = {}
    for name in names:
        f = OUT / name
        if not f.exists():
            continue
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            for v in r["verdicts"]:
                if isinstance(v.get("n"), int) and v["n"] in r["asked"]:
                    out[(r["job"], r["items_hash"], v["n"])] = v
    return out


# ------------------------------------------------------------------ verification (sympy)
SAFE = re.compile(r"__|import|lambda|open|exec|eval|globals|locals|getattr|setattr|os\.|sys\.|subprocess")


def _sym(s: str):
    """Parse a check expression or a final answer (tuples and lists allowed) with sympy."""
    import sympy as sp
    from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application, convert_xor
    s = (s or "").strip().rstrip(".")
    if not s or SAFE.search(s) or len(s) > 500:
        raise ValueError("empty or unsafe")
    s = re.sub(r"(sin|cos|tan|cot|sec|cosec)⁻¹\s*([a-zA-Z0-9.]+)", r"a\1(\2)", s)
    s = re.sub(r"√\s*(\d+(?:\.\d+)?|[a-zA-Z])", r"sqrt(\1)", s).replace("√(", "sqrt(")
    if not s.lstrip().startswith("["):
        s = s.replace("[", "(").replace("]", ")")
    s = re.sub(r"(log|ln)\s*\|([^|]+)\|", r"log(Abs(\2))", s)
    s = re.sub(r"\|([^|]+)\|", r"Abs(\1)", s)
    s = (s.replace("π", "pi").replace("√", "sqrt").replace("−", "-").replace("×", "*").replace("÷", "/").replace("·", "*")
         .replace("sin⁻¹", "asin").replace("cos⁻¹", "acos").replace("tan⁻¹", "atan")
         .replace("arcsin", "asin").replace("arccos", "acos").replace("arctan", "atan").replace("ln(", "log(")
         .replace("e^", "E**"))
    s = re.sub(r"\+\s*C\b", "+ C", s)
    s = re.sub(r"[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: "**(" + m.group(0).translate(_UNSUP) + ")", s)
    x, y, C, yp = sp.symbols("x y C yp")
    loc = {"x": x, "y": y, "C": C, "yp": yp, "e": sp.E, "E": sp.E, "pi": sp.pi, "Matrix": sp.Matrix,
           "Rational": sp.Rational, "sqrt": sp.sqrt, "S": sp.S}
    tr = standard_transformations + (implicit_multiplication_application, convert_xor)
    try:
        return parse_expr(s, local_dict=loc, transformations=tr, evaluate=True)
    except Exception:            # noqa: BLE001 - implicit multiplication can break method calls: try plain
        return parse_expr(s, local_dict=loc, transformations=standard_transformations + (convert_xor,), evaluate=True)


def _flat(v) -> list:
    """Scalars of a value: tuples, lists and matrices flattened in order."""
    if isinstance(v, (list, tuple)):
        return [s for p in v for s in _flat(p)]
    if getattr(v, "is_Matrix", False):
        return list(v)
    return [v]


def _same1(a, b, tol) -> bool:
    import sympy as sp
    try:
        a, b = sp.sympify(a), sp.sympify(b)
        if not isinstance(a, sp.Expr) or not isinstance(b, sp.Expr):
            return False
        d = a - b
    except (TypeError, ValueError, sp.SympifyError):
        return False
    fs = sorted(a.free_symbols | b.free_symbols, key=str)
    rnd = random.Random(7)
    for _ in range(6 if fs else 1):
        sub = {s: sp.Rational(rnd.randint(11, 89), 37) for s in fs}
        try:
            v = complex(sp.N(d.subs(sub), 30))
            ref = abs(complex(sp.N(a.subs(sub), 30)))
        except (TypeError, ValueError, ZeroDivisionError):
            return False
        if not abs(v) <= tol * max(1, ref):
            return False
    return True


def _same(a, b, tol=1e-6) -> bool:
    fa, fb = _flat(a), _flat(b)
    return len(fa) == len(fb) and all(_same1(p, q, tol) for p, q in zip(fa, fb))


LITERAL_WORDS = re.compile(r"Matrix|Rational|sqrt|S\b|pi|E\b")


def restates(check_expr: str) -> bool:
    """check_expr only writes a number (or a matrix of numbers) down: it recomputes nothing."""
    t = LITERAL_WORDS.sub(" ", check_expr or "")
    # each comma / bracket-separated element is one signed number or fraction ("30 - 10" computes: not a restatement)
    toks = [re.sub(r"\s+", "", k) for k in re.split(r"[\[\](),]", t)]
    return all(re.fullmatch(r"[-/]?\d+(\.\d+)?(/-?\d+(\.\d+)?)?", k) for k in toks if k)


def restated(it: dict) -> bool:
    """The item's check cannot verify anything: check_expr is the final answer written again, or only numbers."""
    k, ce, fin = it.get("check_kind", "none"), it.get("check_expr", ""), it.get("final", "")
    if k == "none":
        return False
    same = re.sub(r"\s+", "", ce).strip("()") == re.sub(r"\s+", "", fin).strip("()")
    return same or (k == "value" and restates(ce))


def _tol(fin: str) -> float:
    """A final written as a rounded decimal is checked to 1%; exact finals (integers, fractions, surds) to 1e-6."""
    return 1e-2 if re.search(r"\d\.\d|e-?\d|×\s*10", fin) else 1e-6


def verify(it: dict) -> tuple[bool | None, str]:
    """(True, '') verified, (False, why) failed, (None, '') nothing to check (check_kind none)."""
    import sympy as sp
    k = it.get("check_kind", "none")
    if k == "none":
        return None, ""
    x, y, C, yp = sp.symbols("x y C yp")
    try:
        fin = re.sub(r"^\s*(y|z|answer|उत्तर)\s*=\s*", "", plain(it.get("final", "")).strip(), flags=re.I)
        ce = it.get("check_expr", "")
        if k == "value":
            if restates(ce):
                return False, "check restates the answer"
            return (_same(_sym(ce), _sym(fin), _tol(fin)), f"value is {_sym(ce)}")
        if k == "definite_integral":
            v = sp.integrate(_sym(ce), (x, _sym(it["check_lower"]), _sym(it["check_upper"])))
            return (_same(v, _sym(fin), _tol(fin)), f"integral is {sp.nsimplify(v)}")
        if k == "antiderivative":
            F = _sym(fin).subs(C, 0).replace(sp.Abs, lambda u: u)     # log|x|: checked at x > 0
            return (_same(sp.diff(F, x), _sym(ce)), "d/dx(final) differs from the integrand")
        if k == "derivative":
            if "diff(" in ce:               # the check already differentiates: evaluate it
                return (_same(_sym(ce).doit(), _sym(fin)), "derivative differs")
            return (_same(sp.diff(_sym(ce), x), _sym(fin)), "derivative differs")
        if k in ("extremum_max", "extremum_min"):
            f = _sym(ce)
            lo, hi = it.get("check_lower", "").strip(), it.get("check_upper", "").strip()
            crit = [c for c in sp.solve(sp.diff(f, x), x) if c.is_real]
            pts = list(crit)
            if lo and hi:
                L, H = _sym(lo), _sym(hi)
                pts = [c for c in crit if L <= c <= H] + [L, H]
            if not pts:
                return False, "no critical point"
            vals = [sp.N(f.subs(x, p)) for p in pts]
            if not (lo and hi):          # open domain: the stated value must be a local max (min) value
                f2 = sp.diff(f, x, 2)
                want = [sp.N(f.subs(x, c)) for c in crit
                        if (f2.subs(x, c) < 0 if k == "extremum_max" else f2.subs(x, c) > 0)]
                return any(_same(v, _sym(fin), _tol(fin)) for v in want), f"local {k[9:]} values {want}"
            v = max(vals) if k == "extremum_max" else min(vals)
            return (_same(v, _sym(fin), _tol(fin)), f"{k[9:]} is {v}")
        if k == "roots":
            want = _flat(_sym(fin))
            got = [r for r in sp.solve(_sym(ce), x) if r.is_real]
            return (len(got) == len(want) and all(any(_same(g, w) for w in want) for g in got), f"roots are {got}")
        if k in ("tangent", "normal"):
            f, x0 = _sym(ce), _sym(it["check_lower"])
            m = sp.diff(f, x).subs(x, x0)
            y0 = f.subs(x, x0)
            if k == "tangent":
                line = y0 + m * (x - x0)
            else:
                if m == 0:
                    return (fin.replace(" ", "") == f"x={x0}", "normal is vertical")
                line = y0 - (x - x0) / m
            return (_same(line, _sym(fin)), f"line is y = {sp.simplify(line)}")
        if k in ("lp_max", "lp_min"):
            parts = [p.strip() for p in ce.split(";") if p.strip()]
            obj, cons = _sym(parts[0]), []
            for c in parts[1:]:
                m = re.match(r"(.+?)(<=|>=|≤|≥|<|>|=)(.+)", c)
                if not m:
                    return False, f"bad constraint {c}"
                op = {"≤": "<=", "≥": ">=", "<": "<=", ">": ">="}.get(m.group(2), m.group(2))
                cons.append((_sym(m.group(1)) - _sym(m.group(3)), op))

            def feas(p):
                return all((e.subs(p) <= 0) if op == "<=" else (e.subs(p) >= 0) if op == ">=" else e.subs(p) == 0
                           for e, op in cons)
            verts = []
            for i in range(len(cons)):
                for j in range(i + 1, len(cons)):
                    s = sp.solve([cons[i][0], cons[j][0]], [x, y], dict=True)
                    if len(s) == 1 and x in s[0] and y in s[0] and feas(s[0]):
                        verts.append(s[0])
            if not verts:
                return False, "empty region"
            vals = [obj.subs(p) for p in verts]
            v = max(vals) if k == "lp_max" else min(vals)
            M = 10 ** 6
            for p in ({x: M, y: 0}, {x: 0, y: M}, {x: M, y: M}):     # unbounded in the improving direction
                if feas(p) and ((k == "lp_max" and obj.subs(p) > v) or (k == "lp_min" and obj.subs(p) < v)):
                    return False, "unbounded"
            return (_same(v, _sym(fin), _tol(fin)), f"optimum is {v} at {verts[vals.index(v)]}")
        if k == "ode":
            ysol = _sym(fin)
            res = _sym(ce).subs({yp: sp.diff(ysol, x)}).subs({y: ysol})
            return (_same(sp.simplify(res), 0), "solution does not satisfy the equation")
        if k == "ode_implicit":
            F = _sym(fin)
            slope = sp.solve(_sym(ce), yp)
            if len(slope) != 1:
                return False, "equation not solvable for dy/dx"
            res = sp.diff(F, x) + sp.diff(F, y) * slope[0]
            return (_same(sp.simplify(res), 0), "implicit solution does not satisfy the equation")
    except Exception as e:      # noqa: BLE001 - an unparsable check is a failed check
        return False, f"check error: {type(e).__name__}: {str(e)[:80]}"
    return False, f"unknown check {k}"


NUMTOK = re.compile(r"-?\s*(?:\d+(?:\.\d+)?\s*(?:/\s*\d+(?:\.\d+)?)?|√\s*\d+|π)(?:\s*[/×*]\s*(?:10[⁻⁰-⁹¹²³]+|\d+|√\s*\d+|π))*")


def final_in_answer(it: dict) -> bool:
    """The checked final value(s) appear in the answer text (so the worked answer says what was verified)."""
    import sympy as sp
    k = it.get("check_kind")
    if k in (None, "none"):
        return True
    fin = re.sub(r"^\s*(y|z|answer|उत्तर)\s*=\s*", "", plain(it.get("final", "")).strip(), flags=re.I)
    try:
        want = _flat(_sym(fin))
    except Exception:          # noqa: BLE001
        return False
    if k == "antiderivative":
        want = [w.subs(sp.Symbol("C"), 0) for w in want]
    ans = cq.STEP.sub(lambda m: f" = {m.group(2)} ", it["answer"]).replace("÷", "/").replace("×", "*").replace("−", "-")
    frags = set()
    for piece in re.split(r"[=:;\n,।]|≈|⇒|→|\b(?:is|and|at|so|hence|therefore)\b|(?:^|\s)(?:है|हैं|होगा|होगी|तथा|और|पर|अतः|इसलिए)(?=\s|$|[।.,])", ans):
        p = piece.strip().rstrip(".").strip()
        p = re.sub(r"\s+(sq\.?|square|units?|इकाई|वर्ग|सेमी|मीटर|cm|m|kg|km|s|J|N|W|Ω|V|A|रुपये|₹)(?![A-Za-z\u0900-\u097F(^]).*$", "", p)
        p = re.sub(r"\s*[°%].*$", "", p).strip()
        p = re.sub(r"^(?:(?!sin|cos|tan|log|exp|sqrt)[A-Za-z\u0900-\u097F]{2,}\s+)+", "", p)
        if p and len(p) < 80:
            frags.add(p)
            frags.add(re.sub(r"\s*\+\s*C\s*$", "", p))
    frags.update(m.group(0).strip() for m in NUMTOK.finditer(ans))
    parsed = []
    for p in frags:
        try:
            v = _sym(p)
            parsed.append(v.subs(sp.Symbol("C"), 0) if k == "antiderivative" and hasattr(v, "subs") else v)
        except Exception:      # noqa: BLE001
            continue
    tol = max(1e-3, _tol(fin))
    for w in want:
        if not any(_same(v, w, tol) for v in parsed if len(_flat(v)) == 1):
            return False
    return True


def chain_wrong(text: str) -> list[str]:
    """check_qa.chain_errors on the text with √n written as its value, keeping only parts that differ by more
    than rounding (0.5%): '√16 = 4' and '10/3 = 3.33' are fine, '2 × 9 = 19' is not."""
    def root(m):
        v = cq._value(m.group(1))
        return m.group(0) if v is None or v < 0 else f"({v ** 0.5!r})"
    t = re.sub(r"(?<=\d)\s*√", "*√", text)                                 # 2√5 -> 2*√5
    t = re.sub(r"√\s*(\d+(?:\.\d+)?|\([\d\s.+\-*/]+\))", root, t)
    t = re.sub(r"√\s*\(", "sqrt(", t)                                       # a root we cannot value: not a sum
    t = re.sub(r"([A-Za-z\u0900-\u097F'])\(", r"\1_(", t)                 # f(11), g(x): function values, not sums
    bad = []
    for e in cq.chain_errors(t):
        vals = [float(v) for v in e.split("parts are ")[-1].split(", ")]
        if any(abs(v - vals[0]) > 0.005 * max(1e-9, abs(vals[0])) for v in vals):
            bad.append(e)
    return bad


def strip_prompt_echo(q: str) -> str:
    """'कक्षा 12 के लिए ... एक आसान प्रश्न लिखें। <question>' -> '<question>'."""
    parts = re.split(r"(?<=[।.?])\s+", q, maxsplit=1)
    if len(parts) == 2 and PROMPT_TALK.search(parts[0]):
        return parts[1].strip()
    return q


UNARY = re.compile(r"(^|[(*/+\-])\s*-")


def fix_steps(ans: str) -> tuple[str | None, int, str]:
    """Check every <<expr=value>> step against the calculator. A value off only by rounding (<= 0.5%) gets the
    calculator's value (as on the phone, where the calculator writes the result). A correct step the phone's
    calculator cannot take (unary minus, letters) is written out as plain 'expr = value'. A wrong step makes the
    row fail (None). Returns (text, steps rounded, why)."""
    fixed, bad = 0, []
    if ans.count("<<") != ans.count(">>") or len(cq.STEP.findall(ans)) != ans.count("<<"):
        return None, 0, "calculator step malformed"

    def sub(m):
        nonlocal fixed
        expr, got = m.group(1), m.group(2).strip()
        try:
            want = evaluate(expr) if not UNARY.search(expr) else None
        except Exception:          # noqa: BLE001
            want = None
        if want is None:           # not a phone step: check it with sympy, then write it out plainly
            try:
                if _same(_sym(expr), _sym(got), 5e-3):
                    return f"{expr} = {got}"
            except Exception:      # noqa: BLE001
                pass
            bad.append(m.group(0))
            return m.group(0)
        if want == got:
            return m.group(0)
        try:
            g = float(_sym(got.replace(",", "")))
        except Exception:          # noqa: BLE001
            g = None
        w = float(want)
        if g is not None and abs(g - w) <= 0.005 * max(1e-9, abs(w)):
            fixed += 1
            return f"<<{expr}={want}>>"
        bad.append(m.group(0))
        return m.group(0)
    out = cq.STEP.sub(sub, ans)
    if bad:
        return None, fixed, f"calculator step wrong: {bad[0][:80]}"
    return out, fixed, ""


SELF_FIX = re.compile(r"\bwait\b|\bactually,? no\b|\bi made a mistake\b|\bcorrection:|रुकिए|यह गलत है, |\(गलत\)", re.I)
LEAD_IN = re.compile(r"^(?:कक्षा\s*\d+\s*(?:के\s*)?(?:गणित|विज्ञान|भौतिकी|रसायन(?: विज्ञान)?|जीव विज्ञान)?\s*(?:में|के\s*(?:छात्रों|विद्यार्थियों)\s*के\s*लिए|के\s*लिए|की बोर्ड परीक्षा के लिए|के बोर्ड परीक्षा के लिए)\s*[,:]?\s*"
                     r"|for (?:a )?class\s*\d+\s*(?:students?|maths|mathematics)?\s*[,:]\s*)", re.I)
PROMPT_TALK = re.compile(r"प्रश्न लिख|प्रश्न:\s*$|write (a|one|three) question|^(easy|medium|hard|सरल|आसान|मध्यम|कठिन)( प्रश्न)?\s*[:：-]", re.I)

# ------------------------------------------------------------------ finish
REVIEWED_DROPS = Path(__file__).with_name("reviewed_drops_v1.json")


def content(t: str) -> list[str]:
    return [w for w in cq.words(t) if w not in STOP and len(w) > 2]


def finish(a):
    tops = topics()
    chunks = mapped_chunks(tops)
    rows, dropped, why = [], [], collections.Counter()
    jv = verdicts(a.judge)
    print(f"judge verdicts: {len(jv):,}")
    nver = collections.Counter()
    fixed_steps = 0

    def drop(rec, it, reason):
        why[reason.split(":")[0]] += 1
        dropped.append({"job": rec["job"], "reason": reason, **{k: it.get(k) for k in ("question", "answer", "check_kind", "check_expr", "final")}})

    for l in (l for name in a.raw for l in open(OUT / name, encoding="utf-8")):
        g = json.loads(l)
        t = tops[g["topic"]]
        for n, it in enumerate(g["items"]):
            q, ans = plain((it.get("question") or "").strip()), plain((it.get("answer") or "").strip())
            q = re.sub(r"^(easy|medium|hard|सरल|आसान|मध्यम|कठिन)(\s*प्रश्न)?\s*[:：-]\s*", "", q, flags=re.I).strip()
            nq, na = len(cq.words(q)), len(cq.words(cq.STEP.sub(" ", ans)))
            if not (3 <= nq <= 90 and 3 <= na <= 220):
                drop(g, it, f"length: q {nq} a {na}"); continue
            if META.search(q) or META.search(ans) or re.search(r"\b(NCERT|textbook|पाठ्यपुस्तक)\b", q + ans, re.I):
                drop(g, it, "talks about the passage or a book"); continue
            q = LEAD_IN.sub("", strip_prompt_echo(q)).strip()
            q = re.sub(r"^(?:प्रश्न|question|Q)\s*\d*\s*[:：.]\s*", "", q, flags=re.I).strip()
            if PROMPT_TALK.search(q):
                drop(g, it, "question repeats the prompt"); continue
            share = cq.dev_share(q + " " + ans)
            amin = 0.25 if t["subject"] == "maths" else 0.5      # a Hindi maths answer is partly formulas
            if (g["lang"] == "hi" and (cq.dev_share(q) < 0.4 or cq.dev_share(ans) < amin)) or (g["lang"] == "en" and share > 0.05):
                drop(g, it, "wrong script"); continue
            row = {"question": q, "lang": g["lang"], "class": t["class"], "class_id": f"cbse-{t['class']}",
                   "class_ids": [f"cbse-{t['class']}", f"bseb-{t['class']}"], "topic_id": g["topic"], "subject": t["subject"],
                   "generator": g["generator"], "job": g["job"]}
            if SELF_FIX.search(ans):
                drop(g, it, "answer corrects itself"); continue
            if g["type"] in ("chunk", "xchunk"):
                c = chunks[g["chunk"]][0]
                if g["type"] == "chunk":
                    cw = set(cq.words(c["text"]))
                    cc = content(ans)
                    if not cc or sum(w in cw for w in cc) / len(cc) < 0.6:
                        drop(g, it, "not grounded in the chunk"); continue
                    ev = None
                else:
                    ev = (it.get("evidence") or "").strip()
                    if len(cq.words(ev)) < 5 or cq.norm(ev) not in cq.norm(c["text"]):
                        drop(g, it, "evidence not in the passage"); continue
                if not set(re.findall(r"\d+(?:\.\d+)?", ans.translate(DEVDIG))) <= set(re.findall(r"\d+(?:\.\d+)?", c["text"].translate(DEVDIG))):
                    drop(g, it, "number not in the passage"); continue
                v = jv.get((g["job"], items_hash(g["items"]), n))
                if v is None:
                    drop(g, it, "judge: no verdict"); continue
                if not v["supported"]:
                    drop(g, it, "judge: not supported by the passage"); continue
                if not v["topic_match"]:
                    drop(g, it, "judge: off the mapped topic"); continue
                if not v["clear"]:
                    drop(g, it, "judge: unclear"); continue
                row.update({"answer": ans, "kind": "chunk_qa" if g["type"] == "chunk" else "chunk_qa_xlang",
                            "src": c["src"], "licence": c.get("licence"),
                            "attribution": c.get("attribution"), "url": c.get("url"), "share_alike": c.get("share_alike"),
                            "chunk": c["id"], "verified": None, **({"evidence_en": ev} if ev else {})})
            else:
                fixed, nf, msg = fix_steps(ans)
                if fixed is None:
                    drop(g, it, msg); continue
                if chain_wrong(fixed):
                    drop(g, it, "arithmetic chain wrong: " + "; ".join(chain_wrong(fixed))[:120]); continue
                kind = it.get("kind", "short")
                ck = it.get("check_kind", "none")
                if restated(it):                 # nothing for sympy to check: the judge decides, like an unchecked row
                    nver["check restates the answer"] += 1
                    it = {**it, "check_kind": "none"}
                    ck = "none"
                if ck == "none" and kind == "worked" and t["subject"] != "maths":
                    drop(g, it, "worked row without a check"); continue
                facts_ok = OWN_FACTS_VIA_JUDGE(t) if callable(OWN_FACTS_VIA_JUDGE) else OWN_FACTS_VIA_JUDGE
                if t["subject"] != "maths" and ck == "none" and not facts_ok:
                    drop(g, it, "own-written science row without a numeric check"); continue
                if kind == "worked" and len(cq.words(cq.STEP.sub(" ", fixed))) < 12:
                    drop(g, it, "worked answer has no working"); continue
                if ck == "none" and REQUIRE_CHECK and REQUIRE_CHECK(t):
                    drop(g, it, "no code check (required for this class)"); continue
                if ck == "none":
                    v = jv.get((g["job"], items_hash(g["items"]), n))
                    if v is None:
                        drop(g, it, "judge: no verdict"); continue
                    if not (v["correct"] and v["clear"]):
                        drop(g, it, "judge: wrong or unclear (unverified row)"); continue
                ok, msg = verify(it)
                if ok is not None:
                    nver["checked"] += 1
                    if not ok:
                        nver["failed"] += 1
                        drop(g, it, f"verify failed: {msg}"); continue
                    if not final_in_answer({**it, "answer": fixed}):
                        nver["final not in answer"] += 1
                        drop(g, it, "final not in answer"); continue
                    nver["passed"] += 1
                    if JUDGE_VERIFIED and JUDGE_VERIFIED(t):
                        v = jv.get((g["job"], items_hash(g["items"]), n))
                        if v is None:
                            drop(g, it, "judge: no verdict"); continue
                        if not (v["correct"] and v["clear"]):
                            drop(g, it, "judge: wrong or unclear (verified row)"); continue
                fixed_steps += nf
                row.update({"answer": fixed, "kind": kind, "src": "anulm_written", "verified": ok,
                            "check": {k: it.get(k) for k in ("check_kind", "check_expr", "check_lower", "check_upper", "final")}
                            if ok else None})
            rows.append(row)

    # duplicates (exact after folding, then near: difflib >= 0.9 within a language and topic)
    keep, seen = [], {}
    for r in rows:
        k = (r["lang"], cq.norm(r["question"]))
        if k in seen:
            why["duplicate"] += 1; dropped.append({"job": r["job"], "reason": "duplicate", "question": r["question"]}); continue
        seen[k] = 1
        keep.append(r)
    rows, keep = keep, []
    by = collections.defaultdict(list)       # near duplicates among questions with the same numbers (a maths
    for r in rows:                            # question with other numbers is another exercise, not a copy)
        nq = cq.norm(r["question"])
        k = (r["lang"], r["topic_id"], tuple(re.findall(r"\d+", r["question"].translate(DEVDIG))))
        if any(difflib.SequenceMatcher(None, nq, o).ratio() >= cq.NEAR_DUP for o in by[k]):
            why["near duplicate"] += 1; dropped.append({"job": r["job"], "reason": "near duplicate", "question": r["question"]}); continue
        by[k].append(nq)
        keep.append(r)
    rows = keep
    # the same numbers in another wording (radius 5, distance 13 -> 12, asked twice): one is enough
    keep, seen = [], set()
    for r in rows:
        nums = tuple(sorted(re.findall(r"\d+(?:\.\d+)?", r["question"].translate(DEVDIG))))
        k = (r["lang"], r["topic_id"], nums)
        if r["src"] == "anulm_written" and len(nums) >= 2 and k in seen:
            why["same numbers"] += 1; dropped.append({"job": r["job"], "reason": "same numbers", "question": r["question"]}); continue
        seen.add(k)
        keep.append(r)
    rows = keep

    for r in rows:
        r["id"] = ID_PREFIX + hashlib.sha256((r["job"] + r["question"]).encode()).hexdigest()[:12]

    # rows rejected when the set was read by hand: id -> reason (wrong, garbled, off level, ...)
    rejected = json.loads(REVIEWED_DROPS.read_text(encoding="utf-8")) if REVIEWED_DROPS.exists() else {}
    for r in rows:
        if r["id"] in rejected:
            why["hand review"] += 1
            dropped.append({"job": r["job"], "reason": f"hand review: {rejected[r['id']]}", "question": r["question"]})
    rows = [r for r in rows if r["id"] not in rejected]

    # eval / test sets: exact, near (>= 0.85 on candidates sharing a 4-word run), shared 8-word run; private hash
    ev, files = cq.eval_strings()
    evn = [cq.norm(e) for e in ev]
    evset = set(evn)
    idx4 = collections.defaultdict(set)
    for i, e in enumerate(evn):
        ws = e.split()
        for g in {tuple(ws[k:k + 4]) for k in range(len(ws) - 3)}:
            idx4[g].add(i)
    run_idx = cq.row_runs(rows, cq.EVAL_RUN)
    firsts = {g[0] for g in run_idx}
    run_hit = set()
    for e in evn:
        for g in cq.found_runs(e.split(), cq.EVAL_RUN, run_idx, firsts):
            run_hit.update(rid for rid, _ in run_idx[g])
    priv = {int(b.split(":")[0].split()[1]) for b in check_rows(rows) if "private eval" in b}
    keep = []
    ev_drop = collections.Counter()
    for i, r in enumerate(rows):
        nq = cq.norm(r["question"])
        ws = nq.split()
        cand = collections.Counter(j for g in {tuple(ws[k:k + 4]) for k in range(len(ws) - 3)} for j in idx4.get(g, ()))
        near = any(difflib.SequenceMatcher(None, nq, evn[j]).ratio() >= 0.85 for j, c in cand.items() if c >= 2)
        reason = ("eval exact" if nq in evset else "eval near duplicate" if near else
                  "eval 8-word run" if r["id"] in run_hit else "private eval hash" if i in priv else None)
        if reason:
            ev_drop[reason] += 1; why[reason] += 1
            dropped.append({"job": r["job"], "reason": reason, "question": r["question"]}); continue
        keep.append(r)
    rows = keep
    print(f"eval check: {len(ev):,} strings from {len(files)} files; dropped {dict(ev_drop) or 0}")

    # copy guard: 12-word runs shared with text under data/edtech/open (non-CC -> drop; CC own-written -> drop too,
    # since an anulm_written row must be our own words; CC chunk rows keep their credit)
    run_idx = cq.row_runs(rows, cq.COPY_RUN)
    firsts = {g[0] for g in run_idx}
    hit = {}
    for top, cc_ok, f in cq.open_files():
        try:
            txt = f.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for g in cq.found_runs(cq.words(txt), cq.COPY_RUN, run_idx, firsts):
            for rid, _ in run_idx[g]:
                if hit.get(rid) is not False:
                    hit[rid] = cc_ok
    keep = []
    for r in rows:
        h = hit.get(r["id"])
        if h is False or (h is True and r["src"] == "anulm_written"):
            why["copy guard"] += 1
            dropped.append({"job": r["job"], "reason": f"copy guard ({'CC' if h else 'non-CC'})", "question": r["question"]}); continue
        keep.append(r)
    rows = keep

    bad = check_rows(rows)
    assert not bad, bad[:5]
    for r in rows:
        r.pop("job")
    val = [r for r in rows if int(r["id"][6:], 16) % 25 == 0]
    tr = [r for r in rows if int(r["id"][6:], 16) % 25 != 0]
    for name, part in (("train", tr), ("validation", val), ("dropped", dropped)):
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for x in part:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    tot_items = sum(len(json.loads(l)["items"]) for name in a.raw for l in open(OUT / name, encoding="utf-8"))
    print(f"items {tot_items:,} -> kept {len(rows):,} (train {len(tr):,}, validation {len(val):,}); calculator steps "
          f"rounded to the calculator's value: {fixed_steps}")
    print("dropped:", dict(why.most_common()))
    print("verification (own-written rows with a check):", dict(nver),
          f"pass rate {nver['passed'] / max(1, nver['checked']):.1%}")
    cnt = collections.Counter((r["class"], r["subject"], r["lang"], r["src"]) for r in rows)
    for k in sorted(cnt):
        print("  ", *k, cnt[k])
    print("by kind:", dict(collections.Counter(r["kind"] for r in rows)))
    print("by source:", dict(collections.Counter(r["src"] for r in rows)))
    print("verified:", dict(collections.Counter(str(r["verified"]) for r in rows)))


def plan(_):
    js = jobs()
    c = collections.Counter((j["type"], j["lang"], j["topic"].split(".")[0] + "." + j["topic"].split(".")[1]) for j in js)
    for k in sorted(c):
        print(*k, c[k])
    print(len(js), "jobs")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--limit", type=int, default=0)
    g.add_argument("--only", choices=["own", "chunk", "xchunk"])
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--model", default=MODEL)
    g.add_argument("--think", action="store_true", help="let qwen3 think first on maths and numerical jobs")
    g.add_argument("--raw", default="raw.jsonl")
    g.add_argument("--lang", default="", help="only jobs in this language (en / hi)")
    g.add_argument("--classes", default="", help="only jobs for these classes (18 Dec: the owner moved Class 12 "
                   "behind Classes 1-10, so the run was finished with --classes 10)")
    fi = sub.add_parser("finish")
    fi.add_argument("--raw", nargs="+", default=["raw.jsonl"])
    fi.add_argument("--judge", nargs="+", default=["judge.jsonl"])
    sub.add_parser("plan")
    jd = sub.add_parser("judge")
    jd.add_argument("--raw", nargs="+", default=["raw.jsonl"])
    jd.add_argument("--limit", type=int, default=0)
    jd.add_argument("--out", default="judge.jsonl")
    a = ap.parse_args()
    if getattr(a, "model", MODEL) != MODEL:
        sys.exit(f"only {MODEL} is allowed here")
    {"gen": gen, "finish": finish, "plan": plan, "judge": judge}[a.cmd](a)


if __name__ == "__main__":
    main()

"""experiments/tutor/gen_class10_12_qa_v1.py: the sympy checks that decide which model-written answers are kept."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "tutor"))
import gen_class10_12_qa_v1 as G   # noqa: E402


def ok(**it):
    it.setdefault("check_lower", "")
    it.setdefault("check_upper", "")
    return G.verify(it)[0]


def test_values_and_calculus():
    assert ok(check_kind="value", check_expr="sin(acos(Rational(3,5)))", final="4/5")
    assert ok(check_kind="value", check_expr="asin(-Rational(1,2))", final="-π/6")
    assert not ok(check_kind="value", check_expr="sin(acos(Rational(3,5)))", final="3/5")
    assert ok(check_kind="definite_integral", check_expr="x**2", check_lower="0", check_upper="2", final="8/3")
    assert ok(check_kind="antiderivative", check_expr="x*exp(x)", final="x*exp(x) - exp(x) + C")
    assert ok(check_kind="antiderivative", check_expr="1/x", final="log(abs(x)) + C")
    assert ok(check_kind="derivative", check_expr="asin(x)**2", final="2*asin(x)/sqrt(1 - x**2)")
    assert ok(check_kind="tangent", check_expr="x**2", check_lower="1", final="2*x - 1")


def test_a_check_that_only_restates_the_answer_fails():
    assert not ok(check_kind="value", check_expr="Rational(4, 5)", final="4/5")
    assert not ok(check_kind="value", check_expr="Matrix([[1, 2], [3, 4]])", final="[[1, 2], [3, 4]]")
    assert ok(check_kind="value", check_expr="Matrix([[2, 3], [4, 5]]).inv()", final="[[-5/2, 3/2], [2, -1]]")


def test_extrema_lp_and_odes():
    # (x-2)^2/(x+1): x = 2 is a local minimum (value 0), x = -4 the local maximum (value -12)
    assert not ok(check_kind="extremum_max", check_expr="(x-2)**2/(x+1)", final="0")
    assert ok(check_kind="extremum_max", check_expr="(x-2)**2/(x+1)", final="-12")
    lp = "100*x + 80*y; 2*x + 4*y >= 20; 3*x + y >= 15; x >= 0; y >= 0"
    assert ok(check_kind="lp_min", check_expr=lp, final="640")
    assert not ok(check_kind="lp_min", check_expr=lp, final="900")          # the model's wrong corner
    assert not ok(check_kind="lp_max", check_expr="x + y; x + 2*y >= 4; x >= 0; y >= 0", final="4")   # unbounded
    assert ok(check_kind="ode", check_expr="yp - 2*y/x", final="C*x**2")
    assert ok(check_kind="ode_implicit", check_expr="yp - x/y", final="y**2/2 - x**2/2")
    assert not ok(check_kind="ode_implicit", check_expr="yp - y*(x**2 + 1)/(x*(y**2 + 1))",
                  final="y**3/3 + y - x**2/2 - log(abs(x))")                 # separated the wrong way


def test_rounded_finals_and_final_in_answer():
    it = dict(check_kind="value", check_expr="5 * 1e-6 / 8.85e-12", final="5.65e5", check_lower="", check_upper="",
              answer="फ्लक्स = 5 × 10⁻⁶ / 8.85 × 10⁻¹² = 5.65 × 10⁵ N m²/C")
    assert G.verify(it)[0] and G.final_in_answer(it)
    it = dict(check_kind="value", check_expr="sin(acos(Rational(3,5)))", final="4/5", answer="sin θ = 3/5. उत्तर: 3/5")
    assert not G.final_in_answer(it)


def test_steps_and_chains():
    assert G.fix_steps("<<8 / 3=2.67>>")[0] == "<<8 / 3=2.6667>>"         # rounding -> the calculator's value
    assert G.fix_steps("<<3 * 7=22>>")[0] is None                         # a wrong step drops the row
    assert G.fix_steps("<<yes=1>>")[0] is None
    assert G.fix_steps("<<1*(-8) + 2=-6>>")[0] == "1*(-8) + 2 = -6"       # unary minus: written out, not a step
    assert G.chain_wrong("√16 = 4 and 10/3 = 3.33") == []
    assert G.chain_wrong("2 × 9 = 19")


def test_plain_text_from_latex():
    assert G.plain(r"$\cos^{-1}(\frac{3}{5}) = \theta$") == "cos⁻¹(3/5) = θ"
    assert G.plain(r"$\vec{a} = 2\hat{i} - \hat{j}$, \sqrt{16} \neq 3") == "a⃗ = 2î - ĵ, √16 ≠ 3"


def test_diff_checks_and_restated_checks():
    assert ok(check_kind="derivative", check_expr="diff(sin(5*x**2 + 3), x)", final="10*x*cos(5*x**2 + 3)")
    assert G.restated({"check_kind": "value", "check_expr": "(3, 7)", "final": "(3, 7)"})
    assert G.restated({"check_kind": "derivative", "check_expr": "sin(x)**x", "final": "sin(x)**x"})
    assert not G.restated({"check_kind": "value", "check_expr": "Matrix([[2, 3], [4, 5]]).det()", "final": "-2"})

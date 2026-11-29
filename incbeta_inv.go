package special

import (
	"github.com/go-numerics/special/internal/libm"
	"math"

	"github.com/go-numerics/special/dd"
)

// Inverses of the regularised incomplete beta function.
//
// Algorithm. The root is first placed on one side of 1/2 by comparing the
// target with I_(1/2)(a, b); it is then found in the variable that is small
// there: u = x, or u = 1 - x with (a, b) exchanged (I_x(a,b) = 1 -
// I_(1-x)(b,a)), so that a root near 1 keeps the full relative accuracy of
// 1 - x and the result is a single rounding of 1 - u. On that side the
// smaller of the two tails is matched against its exact target (the input
// probability, or its complement when that is the smaller and hence exact),
// by Newton's method in log u on log T(u) - log t, kept inside a bracket.
// The starting value is the normal approximation for large a + b and the
// small-u power law u^a/(a B(a, b)) otherwise (as in the first steps of
// Boost.Math's ibeta_inv, boost/math/special_functions/detail/
// ibeta_inverse.hpp, after DiDonato & Morris and Temme, "Asymptotic
// inversion of the incomplete beta function", J. Comput. Appl. Math. 41,
// 1992); the iteration does the rest. Where d log T/d log u is small (a < 1,
// lower tail) the logarithm of the tail is taken in double-double from the
// power series (TOMS 708's BPSER), since the root then depends on log T to
// within a factor 1/a.
//
// For a or b in [1e-8, 1e-3] the root is within 5 ulp of the exact one
// (measured maximum 4.2 on a 25416-point grid against mpmath, internal/
// ibetasweep and tools/ibetaroot); log(a B(a, b)) is formed from
// log Γ(1+a) + log Γ(b) - log Γ(a+b) (ibetaLogABeta) so that the upper tail
// 1 - I, of order a or b there, keeps its relative accuracy.
//
// Limitation: when a parameter is far below 1e-8 (a or b ~ 1e-20 down to
// 1e-300), I_x(a, b) is flat to within 2^-100 over most of (0, 1) — it is
// b/(a+b) up to factors x^a and (1-x)^b — and the float64 root can depend
// on digits beyond double-double: the result may then be far from the
// exact root (SciPy's is too, usually returning 0.5 or the smallest normal).

// BetaIncInv returns the inverse of the regularised incomplete beta
// function: the x in [0, 1] with I_x(a, b) = p.
//
// Domain: a > 0, b > 0, 0 <= p <= 1. Special values: BetaIncInv(a, b, 0) =
// 0 and BetaIncInv(a, b, 1) = 1 for any a, b >= 0 that are not NaN, with
// a = 0 or b = 0 giving NaN (SciPy's conventions); NaN for p outside
// [0, 1], a or b negative, infinite (for 0 < p < 1) or NaN. A root closer
// to 0 than the smallest subnormal returns 0, one closer to 1 than half an
// ulp of 1 returns 1.
//
// Algorithm: safeguarded Newton iteration in log x or log(1-x) on the
// smaller tail; see the comment at the top of incbeta_inv.go.
func BetaIncInv(a, b, p float64) float64 {
	switch {
	case math.IsNaN(a) || math.IsNaN(b) || math.IsNaN(p) || a <= 0 || b <= 0 || p < 0 || p > 1:
		return math.NaN()
	case p == 0:
		return 0
	case p == 1:
		return 1
	case math.IsInf(a, 1) || math.IsInf(b, 1):
		return math.NaN()
	}
	return ibetaInv(a, b, p, 1-p)
}

// BetaIncCInv returns the inverse of the complement of the regularised
// incomplete beta function: the x in [0, 1] with 1 - I_x(a, b) = q.
//
// Domain and special values: as BetaIncInv, with BetaIncCInv(a, b, 0) = 1
// and BetaIncCInv(a, b, 1) = 0.
//
// Algorithm: as BetaIncInv, with q as the exact target of the upper tail
// (so a small q keeps full relative accuracy in 1 - x).
func BetaIncCInv(a, b, q float64) float64 {
	switch {
	case math.IsNaN(a) || math.IsNaN(b) || math.IsNaN(q) || a <= 0 || b <= 0 || q < 0 || q > 1:
		return math.NaN()
	case q == 0:
		return 1
	case q == 1:
		return 0
	case math.IsInf(a, 1) || math.IsInf(b, 1):
		return math.NaN()
	}
	return ibetaInv(a, b, 1-q, q)
}

// ibetaInv returns the x with I_x(a, b) = p, 1 - I_x(a, b) = q, where
// p + q = 1 and the smaller of the two is exact.
func ibetaInv(a, b, p, q float64) float64 {
	if a == b && p == q {
		return 0.5 // symmetry
	}
	lb := ibetaLogBeta(a, b)
	if a < 1e-3 || b < 1e-3 {
		// Which side of 1/2: the sign of the x-side residual at 1/2, from
		// the same (double-double where needed) evaluation as the
		// iteration, so a nearly flat I (tiny a and b) is not decided by
		// a rounded I_(1/2).
		ev := ibetaInvEval(a, b, p, q, lb)
		switch g0, _ := ev.at(0.5); {
		case g0 == 0:
			return 0.5
		case g0 > 0:
			u, _ := ibetaInvSide(a, b, p, q, lb, ibetaInvGuess(a, b, p, lb), true)
			return u
		}
		// I_x(a,b) = p  <=>  I_(1-x)(b,a) = q
		u, _ := ibetaInvSide(b, a, q, p, lb, ibetaInvGuess(b, a, q, lb), true)
		return 1 - u
	}
	// Elsewhere the side is taken from a starting value and confirmed by
	// the iteration's own evaluations (ibetaInvSide), which saves the
	// evaluation at 1/2 whenever the guess lies on the root's side of it.
	if x0 := ibetaInvGuessX(a, b, p, q, lb); x0 <= 0.5 {
		if u, ok := ibetaInvSide(a, b, p, q, lb, x0, false); ok {
			return u
		}
		u, _ := ibetaInvSide(b, a, q, p, lb, 0.5, true)
		return 1 - u
	} else {
		if u, ok := ibetaInvSide(b, a, q, p, lb, 1-x0, false); ok {
			return 1 - u
		}
		u, _ := ibetaInvSide(a, b, p, q, lb, 0.5, true)
		return u
	}
}

// ibetaInvTemme1 returns Temme's first approximation to the x with
// I_x(a, b) = p for a and b large and close (N. M. Temme, "Asymptotic
// inversion of the incomplete beta function", J. Comput. Appl. Math. 41,
// 1992, eqs. 2.9-2.17, as in Boost.Math's temme_method_1_ibeta_inverse,
// BSL-1.0): η from the inverse complementary error function and three
// correction terms in 1/a, then x = (1 + sign(η) sqrt(1 - e^(-η²/2)))/2.
func ibetaInvTemme1(a, b, p float64) float64 {
	const r2 = math.Sqrt2
	eta0 := erfcInvPrev(float64(2*p)) / -math.Sqrt(a/2)
	B := b - a
	B2 := float64(B * B)
	B3 := float64(B2 * B)
	t1 := ibetaPoly(eta0, float64(-B*r2/2), float64((1-float64(2*B))/8), -(B * r2 / 48), -1.0/192, -B*r2/3840)
	t2 := ibetaPoly(eta0, B*r2*(float64(3*B)-2)/12, float64((float64(20*B2)-float64(12*B)+1)/128), B*r2*(float64(20*B)-1)/960,
		(float64(16*B2)+float64(30*B)-15)/4608, B*r2*(float64(21*B)+32)/53760, (float64(-32*B2)+63)/368640, -B*r2*(float64(120*B)+17)/25804480)
	t3 := ibetaPoly(eta0, B*r2*(float64(-75*B2)+float64(80*B)-16)/480, (float64(-1080*B3)+float64(868*B2)-float64(90*B)-45)/9216,
		B*r2*(float64(-1190*B2)+float64(84*B)+373)/53760, (float64(-2240*B3)-float64(2508*B2)+float64(2100*B)-165)/368640)
	eta := ibetaPoly(1/a, eta0, t1, t2, t3)
	return float64((1 + math.Copysign(math.Sqrt(-libm.Expm1(float64(-eta*eta/2))), eta)) / 2)
}

// ibetaPoly returns c[0] + c[1] z + c[2] z² + ...
func ibetaPoly(z float64, c ...float64) float64 {
	s := 0.0
	for i := len(c) - 1; i >= 0; i-- {
		s = float64(s*z) + c[i]
	}
	return s
}

// ibetaInvGuessX returns a starting value for the x in (0, 1) with
// I_x(a, b) = p (1 - I = q), for a, b >= 1e-3: Temme's first method for
// a, b > 5 close together (sqrt(min) > max - min, Boost's criterion) and a
// tail above 1e-8 (beyond, x = (1 - sqrt(1 - e^(-η²/2)))/2 rounds to 0), the
// normal approximation for other a, b >= 1 with a + b >= 10, else the
// power law of whichever tail
// the root is nearer (u^a/(a B) = p from below, (1-x)^b/(b B) = q from
// above).
func ibetaInvGuessX(a, b, p, q float64, lb dd.DD) float64 {
	if mn, mx := min(a, b), max(a, b); mn > 5 && math.Sqrt(mn) > mx-mn && min(p, q) > 1e-8 {
		// a and b close: Temme's first method, accurate enough that one
		// Halley step lands within the forward function's own error
		if p <= q {
			return ibetaInvTemme1(a, b, p)
		}
		return 1 - ibetaInvTemme1(b, a, q)
	}
	if a >= 1 && b >= 1 && a+b >= 10 {
		s := a + b
		x := a/s + float64(ndtriSlow(p)*math.Sqrt(a*b/(s*s*(s+1))))
		if x > 0 && x < 1 {
			return x
		}
	}
	lu := (igamLog(p) + libm.Log(a) + lb.Hi) / a
	lv := (igamLog(q) + libm.Log(b) + lb.Hi) / b
	if lu <= lv {
		return libm.Exp(lu)
	}
	return -libm.Expm1(lv)
}

// ibetaInvEval returns g(u) = ±(log T(u) - log t), increasing in u, and
// r = dg/d log u > 0, where T is the smaller-target tail of I_u(a, b)
// (lower with target p, or upper with target q).
func ibetaInvEval(a, b, p, q float64, lb dd.DD) ibetaInvF {
	upper := q < p
	t := p
	if upper {
		t = q
	}
	// log t to 2^-104 where the series branch of ibetaInvTail (a < 1)
	// compares double-double logarithms; elsewhere only far from the root
	var lt dd.DD
	if a < 1 {
		lt = dd.LogAccurate(t)
	} else {
		lt = dd.Log(t)
	}
	return ibetaInvF{a: a, b: b, t: t, upper: upper, lt: lt, lb: lb, lbf: lb.Hi + lb.Lo}
}

// ibetaInvF is the evaluator of ibetaInvEval: a plain value with a method, not
// a closure, so that the inversion allocates nothing.
type ibetaInvF struct {
	a, b, t float64
	upper   bool
	lt, lb  dd.DD
	lbf     float64
	// lab = log(a B(a, b)) for the series branch of ibetaInvTail, computed
	// on its first use (hasLab) and the same at every u.
	lab    dd.DD
	hasLab bool
	// lbn: the log B(a0, b0 - n) of ibetaRatio's b < 40 branch, per
	// orientation, kept across the steps (ibetaRatioCached)
	lbn [2]ibetaLBN
}

func (e *ibetaInvF) at(u float64) (g, r float64) {
	g, r = ibetaInvTail(e, u)
	if e.upper {
		g = -g
	}
	return g, r
}

// ibetaInvSide returns the u (at most about 1/2) with I_u(a, b) = p and
// 1 - I_u(a, b) = q, matching the smaller of the two, from the starting
// value u0, and true. Unless sure, the root must be shown to lie below 1/2
// (u0 <= 1/2): by an iterate at or below 1/2 where g >= 0, or by the
// iteration converging below 1/2; the sign at 1/2 is taken only when an
// iterate would leave [0, 1/2), and a root above 1/2 returns false (the
// caller then takes the other side, where it is computed as 1 - (a root
// below 1/2)).
//
// Halley's method in log u: with r = d log T/d log u, the second
// derivative of g is r (a - (b-1) u/(1-u) ∓ r) (- for the lower tail),
// falling back to Newton's step far from the root. The iteration runs to
// the computed root (see stop below): the forward
// function carries errors of a few ulps here, which vary from one u to
// the next, so a step extrapolated from a nearby u lands up to that much
// further from the true root.
func ibetaInvSide(a, b, p, q float64, lb dd.DD, u0 float64, sure bool) (float64, bool) {
	eval := ibetaInvEval(a, b, p, q, lb)
	u := u0
	// A root below the float64 range altogether: the power-law guess says
	// so (it is then near or below the normal range), except for tiny
	// parameters, where I is too flat for the guess to be trusted.
	if u < 0x1p-1000 || a < 1e-3 || b < 1e-3 {
		if g, _ := eval.at(0x1p-1074); g >= 0 {
			return 0, true
		}
	}
	sg := -1.0
	if q < p {
		sg = 1
	}
	// The last step: below the resolution of u where the tail comes from
	// the double-double series (a < 1), so the root is found to its full
	// accuracy; below 2^-50 elsewhere, where a step that small is the
	// noise of the float64 forward function (a few ulps) and the next
	// evaluation could only move u within it.
	stop := 0x1p-52
	if a >= 1 {
		stop = 0x1p-50
	}
	lo, hi := 0.0, 0.75
	for i := 0; i < 400; i++ {
		g, r := eval.at(u)
		if g == 0 {
			return u, true
		}
		if g < 0 {
			lo = u
		} else {
			hi = u
		}
		if !sure && g >= 0 && u <= 0.5 {
			sure = true // the root is at most u
		}
		step := -g / r
		curv := a - (b-1)*u/(1-u) + float64(sg*r)
		if h := float64(step * curv / 2); math.Abs(h) < 0.5 {
			step /= 1 + h
		}
		nu := math.NaN()
		if !math.IsInf(step, 0) && !math.IsNaN(step) && step < 700 {
			nu = float64(u + float64(u*libm.Expm1(step)))
		}
		if !sure && !(nu < 0.5) {
			// the iteration heads above 1/2: is the root there?
			if gh, _ := eval.at(0.5); gh < 0 {
				return 0, false
			}
			sure, hi = true, 0.5
		}
		if nu == u || math.Abs(step) < stop {
			return nu, true
		}
		if !(nu > lo && nu < hi) {
			if lo == 0 {
				nu = float64(u / 16)
			} else {
				nu = float64(math.Sqrt(lo) * math.Sqrt(hi))
			}
		}
		u = nu
	}
	return u, true
}

// ibetaInvTail returns g = log T(u) - log t, T = 1 - I_u(a, b) if upper
// else I_u(a, b), and r = |d log T / d log u| = u^a (1-u)^(b-1) /
// (B(a, b) T); lt = log t, lb = log B(a, b) (lbf in float64), all from the
// evaluator e.
//
// Where TOMS 708's BPSER applies with a < 1, log T is a double-double from
// that series (the root depends on log T to within a factor 1/a there).
// Elsewhere T is the float64 value of ibetaRatio, which is what the root
// can be located to, and g = log1p((T - t)/t) once T is within a factor 2
// of t (T - t is then exact); r only steers the step and is formed in
// float64.
func ibetaInvTail(e *ibetaInvF, u float64) (g, r float64) {
	a, b, t, upper, lt, lb, lbf := e.a, e.b, e.t, e.upper, e.lt, e.lb, e.lbf
	bpser := a < 1 && (b <= 1 || b*u <= 0.7)
	if bpser {
		v := ibetaNewXY(u, math.Inf(1))
		ld := dd.Sub(dd.Add(dd.MulF(v.lx, a), dd.MulF(v.ly, b-1)), lb)
		if !e.hasLab {
			e.lab, e.hasLab = ibetaLogABeta(a, b), true
		}
		var l dd.DD
		switch {
		case !upper:
			l = ibetaLogBpser(a, b, v, e.lab)
		case ibetaUpperFromLog(ibetaLogBpser(a, b, v, e.lab), &l):
		default:
			bpser = false
		}
		if bpser {
			return dd.Sub(l, lt).Float(), libm.Exp(dd.Sub(ld, l).Hi)
		}
	}
	// log B(a, b) is the same at every u: hand ibetaRatio the one already
	// computed (ibetaLogBeta orders its arguments, so it is the same value
	// whichever way round ibetaRatio asks for it; the one branch that needs
	// another pair, b - n, overwrites it).
	xy := ibetaNewXY(u, a+b)
	xy.lb, xy.hasLB = lb, true
	w, w1 := ibetaRatioCached(a, b, xy, &e.lbn)
	v := w
	if upper {
		v = w1
	}
	if v <= 0 {
		return math.Inf(-1), math.Inf(1)
	}
	lv := logf(v)
	if v > 0.5*t && v < 2*t {
		g = libm.Log1p((v - t) / t)
	} else {
		g = lv - lt.Hi
	}
	ld := float64(a*logf(u)) + float64((b-1)*libm.Log1p(-u)) - lbf
	return g, libm.Exp(ld - lv)
}

// ibetaUpperFromLog sets *lt = log(1 - I) from log I in double-double and
// reports success, unless 1 - I is too small for the double-double
// difference to keep its relative accuracy (then the upper tail is well
// conditioned and its float64 evaluation is used instead).
func ibetaUpperFromLog(li dd.DD, lt *dd.DD) bool {
	q := dd.Neg(igamExpm1DD(li)) // 1 - exp(log I)
	// log I is good to about 2^-100 absolutely; below 2^-45 the float64
	// evaluation of the (then well conditioned) upper tail is better.
	if !(q.Hi > 0x1p-45) {
		return false
	}
	*lt = igamLogDD(q)
	return true
}

// ibetaLogBpser returns log I_x(a, b) as a double-double from the power
// series of ibetaBpser (b <= 1 or b·x <= 0.7):
// log(x^a / (a B(a, b))) + log1p(a Σ), with lab = ibetaLogABeta(a, b).
func ibetaLogBpser(a, b float64, v ibetaXY, lab dd.DD) dd.DD {
	l := dd.Sub(dd.MulF(v.lx, a), lab)
	sum := dd.F(0)
	c := dd.F(1)
	for n := 1.0; n < 100000; n++ {
		c = dd.Mul(c, v.xd)
		c = dd.Sub(c, igamDivF(dd.MulF(c, b), n))
		w := dd.Div(c, sumDD(a, n))
		sum = dd.Add(sum, w)
		if !(math.Abs(w.Hi) > 0x1p-110*math.Max(math.Abs(sum.Hi), 1/a)) {
			break
		}
	}
	return dd.Add(l, igamLog1pDD(dd.MulF(sum, a)))
}

// ibetaInvGuess returns a starting value for the u <= ~1/2 with
// I_u(a, b) = p where a or b is below 1e-3: the power law
// I_u ~ u^a/(a B(a, b)).
func ibetaInvGuess(a, b, p float64, lb dd.DD) float64 {
	lu := (igamLog(p) + libm.Log(a) + lb.Hi) / a
	if lu > libm.Log(0.5) {
		return 0.5
	}
	if lu < -744 {
		return 0x1p-1074
	}
	return libm.Exp(lu)
}

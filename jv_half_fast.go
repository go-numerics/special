package special

import (
	"math"

	"github.com/go-numerics/special/dd"
)

// J_v(x) at a half-integer v = ±(n + 1/2) is elementary (spherical Bessel
// functions, DLMF 10.49.6 and 10.16.1): Hankel's series of DLMF 10.17.3 stops
// by itself, because 4v^2 = (2n+1)^2 makes a_k(v) vanish for k > n, so
//
//	J_v(x) = a (P cos w - Q sin w),  a = sqrt(2/(pi x)),  w = x - (v/2 + 1/4) pi,
//
// with P, Q finite sums (the same formula for either sign of v, as in
// jv_hankel_fast.go). There is no truncation error at all; what the
// certified fast paths (hankelFast, jvMidFast) lack near a zero of J_v is
// precision in the trigonometric factors (2^-59) and in the tail terms, and
// they decline there, leaving the answer to Steed's method, whose error is
// about x eps of the amplitude a (measured 5155 ulp for J_{5/2}(24.978),
// where the value is 0.0055 and a = 0.16).
//
// Here every term is a double-double, sin w and cos w come from the Taylor
// series of the reduced angle in double-double (error below 2^-100), and the
// answer is certified: the bound of the error of F = P cos w - Q sin w, in
// units of a, is 2^-88 (1 + sum |u_k|) and must be at most 2^-56 |F|, which is
// at most 1/8 ulp, so the result is within 0.63 ulp until |F| is about
// 2^-30 (1e-9 of the amplitude). It also declines where the terms grow
// (sum |u_k| > 2^20: n large against x), leaving those to the old code. It is
// consulted only after the fast paths have declined.
const (
	jvHalfMinX   = 1.0
	jvHalfMaxSum = 0x1p20
	jvHalfErr    = 0x1p-88
)

// jvHalfSinCos returns sin z and cos z for a double-double |z| <= pi/4 + 2^-20
// from their Taylor series to z^31 (the omitted term is below 2^-110).
func jvHalfSinCos(z dd.DD) (s, c dd.DD) {
	z2 := dd.Mul(z, z)
	term := z // z^k / k!
	s = z
	c = dd.F(1)
	termC := dd.F(1)
	for k := 1; k <= 15; k++ {
		termC = dd.DivF(dd.Mul(termC, z2), float64((2*k-1)*(2*k)))
		termC = dd.Neg(termC)
		c = dd.Add(c, termC)
		term = dd.DivF(dd.Mul(term, z2), float64((2*k)*(2*k+1)))
		term = dd.Neg(term)
		s = dd.Add(s, term)
	}
	return s, c
}

// jvHalfFast returns J_v(x) for a half-integer |v| <= hankelMaxOrder + 1/2 and
// jvHalfMinX <= x < hankelMaxX; ok is false where it does not apply or cannot
// certify.
func jvHalfFast(v, x float64) (r float64, ok bool) {
	av := math.Abs(v)
	n := av - 0.5
	if n != math.Trunc(n) || n < 0 || av > hankelMaxOrder+0.5 || !(x >= jvHalfMinX && x < hankelMaxX) {
		return 0, false
	}
	two := float64(2 * av) // exact
	invx := dd.Div(dd.F(1), dd.F(x))
	u := dd.F(1)
	p, q := dd.F(1), dd.F(0)
	sum := 1.0
	for k := 1; k <= int(n); k++ {
		u = hankelNextDD(u, k, two, invx)
		sum += math.Abs(u.Hi)
		sg := 1.0
		if (k/2)&1 == 1 {
			sg = -1
		}
		if k&1 == 0 {
			p = dd.Add(p, dd.MulF(u, sg))
		} else {
			q = dd.Add(q, dd.MulF(u, sg))
		}
	}
	if sum > jvHalfMaxSum {
		return 0, false
	}
	// angle: w = (pi/2) (m + s), (2/pi) w = (2/pi) x - (v + 1/2) mod 4
	qq, f := besselReduce(x)
	gh, gl := dd.TwoSum(math.Mod(v, 4), 0.5)
	T := dd.Sub(dd.AddF(f, float64(qq)), dd.DD{Hi: gh, Lo: gl})
	m := math.Floor(T.Hi + 0.5)
	s := dd.AddF(T, -m)
	mi := int(math.Mod(m, 4))
	if mi < 0 {
		mi += 4
	}
	sz, cz := jvHalfSinCos(dd.Mul(s, besselPiOver2DD))
	var sw, cw dd.DD
	switch mi {
	case 0:
		sw, cw = sz, cz
	case 1:
		sw, cw = cz, dd.Neg(sz)
	case 2:
		sw, cw = dd.Neg(sz), dd.Neg(cz)
	default:
		sw, cw = dd.Neg(cz), sz
	}
	pc, qs := dd.Mul(p, cw), dd.Mul(q, sw)
	F := dd.Sub(pc, qs)
	eF := float64(jvHalfErr * (sum + math.Abs(pc.Hi) + math.Abs(qs.Hi)))
	if !(eF <= float64(hankelAccept*math.Abs(F.Hi))) {
		return 0, false
	}
	a := dd.Sqrt(dd.DivF(besselTwoOverPiDD, x))
	return dd.Mul(a, F).Float(), true
}

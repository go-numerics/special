package special

import (
	"github.com/go-numerics/special/dd"
)

// lbetaHPMax bounds b for the high-accuracy path: log Γ(b) - log Γ(a+b) is
// formed from two separate values, so their size (b log b) sets the absolute
// error, about 2^-100 b log b.
const lbetaHPMax = 1e6

// stirlingDDCoef holds B_2k / (2k (2k-1)), k = 1..12 (DLMF 5.11.1), as
// double-doubles from exact integer ratios.
var stirlingDDCoef = func() [12]dd.DD {
	num := [12]float64{1, -1, 1, -1, 1, -691, 1, -3617, 43867, -174611, 854513, -236364091}
	den := [12]float64{12, 360, 1260, 1680, 1188, 360360, 156, 122400, 244188, 125400, 63756, 1506960}
	var c [12]dd.DD
	for i := range c {
		c[i] = dd.Div(dd.F(num[i]), dd.F(den[i]))
	}
	return c
}()

// logGammaHP returns log Γ(x) for 0 < x < 2^30 as a double-double accurate
// to about 1e-23 absolute (measured against math/big; the limit is dd.Log):
// the argument is raised by the recurrence to
// y = x + n >= 32 (exact in double-double), where Stirling's series with 12
// terms is below 2^-105 (the first omitted term is B_26/(26*25 y^25)).
// logGammaPos is only about 2^-58 absolute near its Chebyshev core, which is
// enough everywhere except where log B(a, b) is itself near zero.
func logGammaHP(x float64) dd.DD {
	y := dd.F(x)
	p := dd.F(1)
	n := 0
	for y.Hi < 32 {
		p = dd.Mul(p, y)
		y = dd.AddF(y, 1)
		n++
	}
	ly := logDD(y)
	t := dd.Sub(dd.Mul(dd.AddF(y, -0.5), ly), y)
	t = dd.Add(t, lnSqrt2Pi)
	z := dd.Div(dd.F(1), y)
	z2 := dd.Mul(z, z)
	s := stirlingDDCoef[11]
	for k := 10; k >= 0; k-- {
		s = dd.Add(dd.Mul(s, z2), stirlingDDCoef[k])
	}
	t = dd.Add(t, dd.Mul(s, z))
	if n > 0 {
		t = dd.Sub(t, logDD(p))
	}
	return t
}

// logBetaSmall refines r, the fast value of log B(a, b) (0 < a <= b) when
// |r| < 1/2: the log-gamma cores carry about 2^-58 absolute error, which is
// many ulps once the result is near zero. B(1, b) = 1/b is exact.
func logBetaSmall(a, b, r float64) float64 {
	if b > lbetaHPMax {
		return r
	}
	if a == 1 {
		return -dd.Log(b).Float()
	}
	return logBetaHP(a, b).Float()
}

// logBetaHP returns log B(a, b), 0 < a <= b <= lbetaHPMax, as a
// double-double from logGammaHP. a + b is formed exactly in double-double
// and log Γ is evaluated there directly.
func logBetaHP(a, b float64) dd.DD {
	s := sumDD(a, b)
	// logGammaHP takes a float64; evaluate at s.Hi and add the first-order
	// term for s.Lo (|s.Lo| <= 2^-53 s.Hi, second order below 2^-100).
	ls := dd.AddF(logGammaHP(s.Hi), float64(Digamma(s.Hi)*s.Lo))
	return dd.Sub(dd.Add(logGammaHP(a), logGammaHP(b)), ls)
}

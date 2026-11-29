package special

import (
	"math"
	"testing"
)

// Roots of I_x(a, b) = p for a or b below 1e-3, from mpmath 1.4.1 (betainc
// at 1500 bits, tools/ibetaroot): log(a B(a, b)) was formed from log a and a
// log B good to 2^-62 absolutely, which for the upper tail 1 - I (of order
// 1e-4 here) is a relative error of 1e-15 and moved the root by up to 2971
// ulp. The stated bound is 5 ulp (measured maximum 4.2 on the 25416-point
// grid of internal/ibetasweep); these cases are within 0.54 ulp.
func TestBetaIncInvTinyShapes(t *testing.T) {
	cases := []struct {
		inv     func(a, b, p float64) float64
		a, b, p float64
		want    float64
	}{
		{BetaIncInv, 1e-7, 1e-3, 0.9998654754368856, 9.9999999951138e-151},
		{BetaIncCInv, 1e-7, 1e-3, 0.0001345245631143088, 1.0000000000001499e-150},
		{BetaIncInv, 3.1622776601683787e-07, 3.162277660168379e-05, 0.99, 4.540841547082099e-138},
		{BetaIncInv, 0.0001, 1e-8, 9.999000017770262e-05, 0.5000000000001645},
		{BetaIncCInv, 0.0003162277660168379, 1e-8, 0.9999683782259663, 0.5000000013834772},
		{BetaIncInv, 0.001, 1e-8, 9.999891787001465e-06, 0.5000000000000064},
	}
	for _, c := range cases {
		got := c.inv(c.a, c.b, c.p)
		n := math.Abs(got-c.want) / (math.Nextafter(c.want, 1) - c.want)
		if !(n <= 1.5) {
			t.Errorf("(a=%g, b=%g, p=%g) = %v, want %v (%.1f ulp apart)", c.a, c.b, c.p, got, c.want, n)
		}
	}
}

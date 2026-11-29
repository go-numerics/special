package special

import (
	"math"
	"testing"
)

// Jv at general orders for x from 1e6 to 1e15, against mpmath 1.4.1 (besselj
// at 600 bits, tools/jvroot on the 1572 points of internal/jvsweep: orders
// 0, 0.3, 1, 2.7, 10, 50, x log-spaced with jitter, and the floats around
// the zeros). Measured maximum 2.05 ulp; the Hankel path reduces
// x - (v/2 + 1/4)π in double-double, so the error does not grow with x. These
// are the correctly rounded values at the worst points and at round x.
func TestJvLargeX(t *testing.T) {
	cases := []struct{ v, x, want float64 }{
		{0, 1e6, 0.00033104301373987376},
		{0, 3.16227766016838e+11, -9.184070161694048e-07},
		{0.3, 1e9, 1.96312161325988e-05},
		{0.3, 9.999999774314557e+07, -2.455732941377658e-12},
		{1, 1e12, -7.913802683850441e-07},
		{1, 1.000000000000006e+14, -1.5415485666514494e-09},
		{2.7, 3.162277660172337e+11, 2.1265637906806663e-10},
		{2.7, 1e15, -2.4596795719475747e-08},
		{10, 1.0000000001373166e+11, -7.968805318171007e-11},
		{10, 3.162277660287005e+11, 1.895140979729866e-10},
		{10, 1e15, -6.156638646883798e-09},
		{50, 1e6, -0.0003319502157368114},
		{50, 3.16227766016838e+09, -1.2428013189527578e-05},
		{50, 1.0000000000007758e+14, -2.766240734142689e-09},
	}
	for _, c := range cases {
		got := Jv(c.v, c.x)
		n := math.Abs(got-c.want) / (math.Nextafter(math.Abs(c.want), 1) - math.Abs(c.want))
		if !(n <= 3) {
			t.Errorf("Jv(%g, %g) = %v, want %v (%.1f ulp apart; bound 3)", c.v, c.x, got, c.want, n)
		}
	}
}

package special

import (
	"math"
	"testing"
)

// For odd s and q = -(m - 1/2) the negative terms -(j + 1/2)^-s, j < m, cancel
// the first m positive ones exactly, so ζ(s, q) = ζ(s, 1-q). Only the public
// function is used, so that this file builds (and fails) on the commit before
// the fix: the explicit sum returned -3.4e-20 for ζ(21, -255.5) (true 3.4e-50),
// 0 for ζ(101, -0.5) (true 1.6e-18) and 0 for ζ(101, -1000.5) (true 9.0e-303).
func TestHurwitzZetaHalfIntegerOddS(t *testing.T) {
	for _, c := range []struct{ s, q float64 }{
		{21, -255.5}, {101, -0.5}, {101, -1000.5}, {3, -0.5}, {5, -299.5},
		{33, -2.5}, {7, -4096.5}, {9, -1e6 - 0.5}, {3, -1e9 - 0.5}, {21, -0x1p51 - 0.5},
	} {
		got, want := HurwitzZeta(c.s, c.q), HurwitzZeta(c.s, 1-c.q)
		if got != want {
			t.Errorf("HurwitzZeta(%g, %v) = %v, want ζ(s, 1-q) = %v", c.s, c.q, got, want)
		}
		if c.s < 100 && c.q > -1e6 && !(want > 0) {
			t.Errorf("HurwitzZeta(%g, 1-q) = %v, want > 0", c.s, want)
		}
	}
	// the three values quoted above, from a 400-bit oracle
	for _, c := range []struct{ s, q, want float64 }{
		{21, -255.5, 3.4e-50}, {101, -0.5, 1.6e-18}, {101, -1000.5, 9.0e-303},
	} {
		got := HurwitzZeta(c.s, c.q)
		if !(math.Abs(got-c.want) < 0.05*c.want) {
			t.Errorf("HurwitzZeta(%g, %v) = %v, want about %v", c.s, c.q, got, c.want)
		}
	}
}

// For even s the same terms add: no shortcut, the sum is positive.
func TestHurwitzZetaHalfIntegerEvenS(t *testing.T) {
	for _, q := range []float64{-0.5, -255.5, -1000.5, -1e6 - 0.5} {
		if got := HurwitzZeta(4, q); !(got > HurwitzZeta(4, 1-q)) {
			t.Errorf("HurwitzZeta(4, %v) = %v, want more than ζ(4, 1-q) = %v", q, got, HurwitzZeta(4, 1-q))
		}
	}
}

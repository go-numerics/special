package special

import (
	"math"
	"testing"
)

// TestPolygammaHugeAgainstScaled: polygammaHuge against the scaled path (an
// independent implementation) where both work: n < polygammaHugeN, x near n/e.
func TestPolygammaHugeAgainstScaled(t *testing.T) {
	for _, n := range []int{20000, 300000, 500000, polygammaHugeN - 1} {
		for _, delta := range []float64{-600, -50, 0, 50, 600} {
			x := bandX(n, delta)
			want := Polygamma(n, x) // n < polygammaHugeN: hurwitzAny
			got := polygammaHuge(n, x)
			if want == 0 || math.IsInf(want, 0) || math.Abs(got-want) > 1e-9*math.Abs(want) {
				t.Errorf("polygammaHuge(%d, %v) = %v, scaled path %v (delta %g)", n, x, got, want, delta)
			}
		}
	}
}

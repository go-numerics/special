package special

import (
	"math"
	"testing"
)

// TestPolygammaHugeTerms counts the terms of Z summed. Far above the band the
// result is 0 whatever Z is, and the early exit takes it without any term
// (without it the 1000-term cap runs, the terms staying near 1 for x >> s).
// In the band the 2^-90 exit stops after about thirty terms, not the cap.
func TestPolygammaHugeTerms(t *testing.T) {
	v, terms := polygammaHugeTerms(1000001, 1e20)
	if v != 0 || terms != 0 {
		t.Errorf("polygammaHugeTerms(1000001, 1e20) = %v, %d terms, want 0 with 0 terms", v, terms)
	}
	for _, n := range []int{850000, 3400000} {
		v, terms := polygammaHugeTerms(n, bandX(n, 0))
		if v == 0 || math.IsInf(v, 0) || terms < 5 || terms > 100 {
			t.Errorf("polygammaHugeTerms(%d, band) = %v, %d terms, want finite with 5..100 terms", n, v, terms)
		}
	}
}

// TestPolygammaHugeAgainstScaled: polygammaHuge against the scaled path (an
// independent implementation) where both work: n < polygammaHugeN, x near n/e.
func TestPolygammaHugeAgainstScaled(t *testing.T) {
	for _, n := range []int{20000, 300000, 500000, polygammaHugeN - 1} {
		for _, delta := range []float64{-600, -50, 0, 50, 600} {
			x := bandX(n, delta)
			want := Polygamma(n, x) // n < polygammaHugeN: hurwitzAny
			got := polygammaHuge(n, x)
			if want == 0 || math.IsInf(want, 0) || math.Abs(got-want) > float64(0x1p-50*math.Abs(want)) { // measured 0 ulp; 4 ulp allowed
				t.Errorf("polygammaHuge(%d, %v) = %v, scaled path %v (delta %g)", n, x, got, want, delta)
			}
		}
	}
}

package special

import (
	"math"
	"testing"
	"time"
)

// TestPolygammaHugeZeroIsFast: far above the band the result is 0 whatever
// Z is, and Z = 1 + Σ (x/(x+k))^s then runs the whole 1000-term cap (the
// terms stay near 1 for x >> s). The early exit returns without them; the
// best of many runs is compared, so a loaded host does not fail it.
func TestPolygammaHugeZeroIsFast(t *testing.T) {
	best := time.Hour
	for i := 0; i < 50; i++ {
		t0 := time.Now()
		got := polygammaHuge(1000001, 1e20)
		if d := time.Since(t0); d < best {
			best = d
		}
		if got != 0 {
			t.Fatalf("polygammaHuge(1000001, 1e20) = %v, want 0", got)
		}
	}
	t.Logf("best %v", best)
	if best > 10*time.Microsecond { // without the exit: 40 µs, with it: under 1 µs
		t.Errorf("best of 50 runs %v: the early zero exit is not taken", best)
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
			if want == 0 || math.IsInf(want, 0) || math.Abs(got-want) > 1e-9*math.Abs(want) {
				t.Errorf("polygammaHuge(%d, %v) = %v, scaled path %v (delta %g)", n, x, got, want, delta)
			}
		}
	}
}

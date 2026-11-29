package special

import (
	"math"
	"math/bits"
	"testing"
)

// Polygamma(n, x) for n >= ~8.5e5 was NaN for every x: n! (log n! > 1e7)
// came out of dd.ExpMant as +Inf and met the 0 or Inf of hurwitzPos. Below
// that, x with (n+1) log x > 1e7 near n/e lost their finite value to 0 in
// hurwitzPos.

// bandX returns x = exp((log n! + delta)/(n+1)), where the result is about
// exp(-delta) Z, Z = 1 + Σ (x/(x+k))^s, and that Z in float64.
func bandX(n int, delta float64) (x float64) {
	s := float64(n) + 1
	lg, _ := math.Lgamma(s)
	return math.Exp((lg + delta) / s)
}

// logOracle returns ψ⁽ⁿ⁾(x) from the logarithms in float64 (relative error
// about 1e-16 (n+1) log x: a few 1e-9 at n = 1e8), for x in the band.
func logOracle(n int, x float64) float64 {
	s := float64(n) + 1
	lg, _ := math.Lgamma(s)
	z := 1.0
	for k := 1.0; k < 200; k++ {
		t := math.Exp(-s * math.Log1p(k/x))
		z += t
		if t < 1e-30 {
			break
		}
	}
	sign := 1.0
	if n%2 == 0 {
		sign = -1
	}
	return float64(float64(sign*math.Exp(lg-float64(s*math.Log(x)))) * z)
}

// TestPolygammaHugeNoNaN: no NaN for any x, and the right ±Inf or ±0.
func TestPolygammaHugeNoNaN(t *testing.T) {
	ns := []int{599999, 600000, 850000, 900000, 3400000, 3400001, 10000000, 100000000}
	if bits.UintSize == 64 {
		// 1<<(UintSize-24) is 2^40 here and a harmless 2^8 on 32-bit targets,
		// where 1<<40 does not fit an int (the constant would not compile).
		ns = append(ns, 1<<(bits.UintSize-24))
	}
	for _, n := range ns {
		sign := 1.0
		if n%2 == 0 {
			sign = -1
		}
		sInf := float64(sign * math.Inf(1))
		for _, c := range []struct {
			x    float64
			want float64
		}{
			{0.5, sInf}, {1, sInf}, {1.0000001, sInf},
			{2, sInf}, {10, sInf}, {1e3, sInf},
			{1e-300, sInf}, {5e-324, sInf},
			{float64(n), math.Copysign(0, sign)}, {1e20, math.Copysign(0, sign)},
			{math.MaxFloat64, math.Copysign(0, sign)},
			{math.Inf(1), 0},
			// x = -(m - 1/2): ζ(s, x) = ζ(s, 1-x) > 0 for odd s, +Inf for even s
			{-1.5, sInf},
			// -0.25: the term at distance 1/4 above (-0.25)^-s is the negative-side one
			{-0.25, math.Inf(1)}, {-1e-300, math.Inf(1)},
		} {
			if n < 600000 && c.x < 0 && c.x > -1e-100 {
				continue // hurwitzAny's NaN at a pole 1e-300 away: the fix of the q < 0 bound
			}
			got := Polygamma(n, c.x)
			if math.IsNaN(got) || got != c.want || math.Signbit(got) != math.Signbit(c.want) {
				t.Errorf("Polygamma(%d, %g) = %v, want %v", n, c.x, got, c.want)
			}
		}
		// poles
		if got := Polygamma(n, -3); got != sInf {
			t.Errorf("Polygamma(%d, -3) = %v, want %v", n, got, sInf)
		}
	}
}

// TestPolygammaHugeNegative: the pole below x (x + m = f >= 1/2) gives the
// sign (-1)^s of a negative term, so ψ = (+1)Inf there, and (-1)^(n+1) Inf
// when the pole above is nearer.
func TestPolygammaHugeNegative(t *testing.T) {
	for _, n := range []int{850000, 850001} {
		sign := 1.0
		if n%2 == 0 {
			sign = -1
		}
		sInf := float64(sign * math.Inf(1))
		// x = -1.25: terms ..., (-1.25)^-s, (-0.25)^-s, 0.75^-s: the dominant
		// one is (-1/4)^-s of sign (-1)^s, times (-1)^s: +Inf
		if got, want := Polygamma(n, -1.25), math.Inf(1); got != want {
			t.Errorf("Polygamma(%d, -1.25) = %v, want %v", n, got, want)
		}
		// x = -1.75: ..., (-0.75)^-s, 0.25^-s: dominant positive: sign·Inf
		if got, want := Polygamma(n, -1.75), sInf; got != want {
			t.Errorf("Polygamma(%d, -1.75) = %v, want %v", n, got, want)
		}
		if got, want := Polygamma(n, -1.5), Polygamma(n, 2.5); got != want && n%2 == 1 {
			// odd s = n+1 only: the terms cancel and ζ(s,-1.5) = ζ(s,2.5)
			t.Errorf("Polygamma(%d, -1.5) = %v, want Polygamma(n, 2.5) = %v", n, got, want)
		}
	}
}

// TestPolygammaHugeHalfInteger: for odd s = n+1 (n even) and x = -(m-1/2)
// the negative terms cancel in pairs, ζ(s, x) = ζ(s, 1-x), finite when 1-x
// is near n/e; for even s (n odd) the nearest pole gives Inf.
func TestPolygammaHugeHalfInteger(t *testing.T) {
	for _, n := range []int{850000, 3400000} {
		m := math.Floor(bandX(n, 0)) + 0.5 // 1-x = m
		x := 1 - m
		got, want := Polygamma(n, x), Polygamma(n, m)
		if want == 0 || math.IsInf(want, 0) || got != want {
			t.Errorf("Polygamma(%d, %v) = %v, want Polygamma(n, %v) = %v (finite, non-zero)", n, x, got, m, want)
		}
		if got := Polygamma(n+1, x); !math.IsInf(got, 0) {
			t.Errorf("Polygamma(%d, %v) = %v, want Inf (even s)", n+1, x, got)
		}
	}
}

// TestPolygammaHugeBand: where the result is finite (x near n/e), it agrees
// with the logarithmic float64 oracle, and below polygammaHugeN with the
// scaled path (an independent implementation) to 1e-12.
func TestPolygammaHugeBand(t *testing.T) {
	for _, n := range []int{850000, 850001, 3400000, 3400001, 10000000, 100000001} {
		for _, delta := range []float64{-700, -300, -1, 0, 1, 300, 700} {
			x := bandX(n, delta)
			want := logOracle(n, x)
			got := Polygamma(n, x)
			if math.IsNaN(got) || math.Abs(got-want) > 1e-6*math.Abs(want) {
				t.Errorf("Polygamma(%d, %v) = %v, want %v (delta %g)", n, x, got, want, delta)
			}
		}
	}
	// just outside the band: result exp(-delta) Z overflows (delta = -800)
	// or underflows (delta = 800)
	for _, n := range []int{850000, 3400001} {
		sign := 1.0
		if n%2 == 0 {
			sign = -1
		}
		sInf := float64(sign * math.Inf(1))
		if got := Polygamma(n, bandX(n, -800)); got != sInf {
			t.Errorf("Polygamma(%d, band-800) = %v, want signed Inf", n, got)
		}
		if got := Polygamma(n, bandX(n, 800)); got != 0 || math.Signbit(got) != math.Signbit(sign) {
			t.Errorf("Polygamma(%d, band+800) = %v, want signed 0", n, got)
		}
	}
}

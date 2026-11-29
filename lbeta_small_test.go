package special

import (
	"math"
	"math/big"
	"math/rand"
	"testing"
)

// logBetaSmallBoundUlp is the stated bound for LogBeta where |log B| < 1/2
// (0 < a, b <= 1e4): 0.51 ulp against the math/big oracle (log Γ by the
// package's own independent bigLogGamma at 320+ bits). Before the
// high-accuracy path the same sweep measured 78 ulp (a = 2.3688, b = 0.5721,
// where log B = 1.9e-4 and the Chebyshev-core log Γ carries 2e-18 absolute
// error).
const logBetaSmallBoundUlp = 0.51

// bigLogBetaPos returns log B(a, b) for a, b > 0 at the oracle precision.
func bigLogBetaPos(a, b float64) *big.Float {
	ivOracleInit()
	s := bnew().Add(bf(a), bf(b))
	r := bnew().Add(bigLogGamma(bf(a)), bigLogGamma(bf(b)))
	return r.Sub(r, bigLogGamma(s))
}

func ulpOfBig(got float64, ref *big.Float) float64 {
	r, _ := ref.Float64()
	u := math.Abs(math.Nextafter(r, math.Inf(1)) - r)
	d := bnew().Sub(bf(got), ref)
	f, _ := d.Float64()
	return math.Abs(f) / u
}

func TestLogBetaSmallResult(t *testing.T) {
	n, draws := 600, 20000
	if testing.Short() {
		n = 150
	}
	rng := rand.New(rand.NewSource(7))
	worst, wa, wb := 0.0, 0.0, 0.0
	check := func(a, b float64) {
		g := LogBeta(a, b)
		if r, _ := bigLogBetaPos(a, b).Float64(); math.Abs(r) < 1e-5 {
			return
		}
		if u := ulpOfBig(g, bigLogBetaPos(a, b)); u > worst {
			worst, wa, wb = u, a, b
		}
	}
	got := 0
	for i := 0; i < draws && got < n; i++ {
		a := math.Exp(float64(rng.Float64()*10) - 5)
		b := math.Exp(float64(rng.Float64()*14) - 5)
		if math.Abs(LogBeta(a, b)) >= 0.5 {
			continue
		}
		got++
		check(a, b)
	}
	// Points on the curve log B = 0: bisect a for fixed b (log B changes
	// sign across the curve), then take the neighbouring floats.
	for _, b := range []float64{0.6, 1.5, 3, 7.5, 12, 40, 300, 5000} {
		lo, hi := 1e-3, 1.0
		if LogBeta(lo, b)*LogBeta(hi, b) > 0 {
			lo, hi = 1, 50
		}
		if LogBeta(lo, b)*LogBeta(hi, b) > 0 {
			continue
		}
		for i := 0; i < 200; i++ {
			mid := float64(0.5 * (lo + hi))
			if LogBeta(lo, b)*LogBeta(mid, b) > 0 {
				lo = mid
			} else {
				hi = mid
			}
		}
		for _, d := range []float64{3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, -1e-4, -3e-4, -1e-3, -3e-3, -1e-2, -3e-2} {
			check(float64(lo*(1+d)), b)
		}
		// Closer than that, the result's own absolute error (about 1e-23)
		// is above half an ulp: only the absolute bound is asserted.
		for k, a := 0, lo; k < 20; k++ {
			g := LogBeta(a, b)
			ref, _ := bigLogBetaPos(a, b).Float64()
			if math.Abs(g-ref) > 1e-21 {
				t.Errorf("LogBeta(%v, %v) = %v, oracle %v: abs err %g", a, b, g, ref, g-ref)
			}
			a = math.Nextafter(a, 0)
		}
	}
	t.Logf("worst %.3f ulp at (%v, %v)", worst, wa, wb)
	if worst > logBetaSmallBoundUlp {
		t.Fatalf("LogBeta(%v, %v): %.3f ulp, bound %v", wa, wb, worst, logBetaSmallBoundUlp)
	}
}

func TestLogBetaSmallEdges(t *testing.T) {
	if g := LogBeta(1, 1); g != 0 {
		t.Errorf("LogBeta(1, 1) = %g", g)
	}
	// b above lbetaHPMax keeps the fast value.
	want, _ := bigLogBetaPos(0.15, 2e6).Float64()
	if g := logBetaSmall(0.15, 2e6, 123); g != 123 {
		t.Errorf("logBetaSmall above lbetaHPMax = %g, want the fast value", g)
	}
	if g := LogBeta(0.15, 2e6); math.Abs(g-want) > 1e-14 {
		t.Errorf("LogBeta(0.15, 2e6) = %g, want about %g", g, want)
	}
	if g, want := LogBeta(1, 7.5), -math.Log(7.5); math.Abs(g-want) > 1e-15 {
		t.Errorf("LogBeta(1, 7.5) = %g, want %g", g, want)
	}
}

func TestLogBetaHPAgainstFast(t *testing.T) {
	// logGammaHP against the oracle at a spread of arguments.
	for _, x := range []float64{1e-8, 0.3, 0.5720663261280755, 1, 1.5, 2.3688, 9.99, 31.9, 32, 100} {
		g := logGammaHP(x)
		d := bnew().Sub(bnew().Add(bf(g.Hi), bf(g.Lo)), bigLogGamma(bf(x)))
		f, _ := d.Float64()
		if math.Abs(f) > 1e-21 {
			t.Errorf("logGammaHP(%v) abs err %g", x, f)
		}
	}
}

package special

import (
	"math"
	"math/big"
	"math/rand"
	"testing"
)

// bigJvHalf returns J_{m+1/2}(x), m an integer (negative allowed), x > 0:
// J_{-1/2} = sqrt(2/(pi x)) cos x and J_{1/2} = sqrt(2/(pi x)) sin x
// (DLMF 10.16.1), then the recurrence 2 v J_v / x = J_{v-1} + J_{v+1}
// (DLMF 10.6.1) in either direction at 320 bits (bigCos reduces x by whole
// turns of a 320-bit pi, so the phase is right to about 2^-290 for x < 2^30).
// It shares nothing with the package.
func bigJvHalf(m int, x float64) *big.Float {
	ivOracleInit()
	bx := bf(x)
	c := bnew().Quo(bf(2), bnew().Mul(bigPi, bx))
	c.Sqrt(c)
	cs := bigCos(bx)
	sn := bigCos(bnew().Sub(bx, bnew().Quo(bigPi, bf(2))))
	jm := bnew().Mul(c, cs) // J_{-1/2}
	jp := bnew().Mul(c, sn) // J_{+1/2}
	if m == 0 {
		return jp
	}
	if m == -1 {
		return jm
	}
	if m > 0 {
		lo, hi := jm, jp // J_{v-1}, J_v with v = 1/2
		for k := 0; k < m; k++ {
			v := bf(float64(k) + 0.5)
			nx := bnew().Mul(bnew().Quo(bnew().Mul(bf(2), v), bx), hi)
			nx.Sub(nx, lo)
			lo, hi = hi, nx
		}
		return hi
	}
	// downward: J_{v-1} = (2v/x) J_v - J_{v+1}
	hi, lo := jp, jm // J_{v+1}, J_v with v = -1/2
	for k := 0; k < -m-1; k++ {
		v := bf(-0.5 - float64(k))
		nx := bnew().Mul(bnew().Quo(bnew().Mul(bf(2), v), bx), lo)
		nx.Sub(nx, hi)
		hi, lo = lo, nx
	}
	return lo
}

// jvHalfBoundUlp is the stated bound of Jv at a half-integer order |v| <= 40.5
// against the math/big oracle, where |J| >= 1e-6 sqrt(2/(pi x)) (closer to a
// zero the absolute error stays below 2^-60 of the amplitude, asserted
// below). Before jvHalfFast the same sweep measured 14888 ulp (J_{-5/2}(20.18)),
// 5155 ulp (J_{5/2}(24.98)) and 1.5-2 ulp elsewhere above x = 20.
const jvHalfBoundUlp = 0.55

func TestJvHalfIntegerOrders(t *testing.T) {
	type reg struct {
		name   string
		lo, hi float64
		mmax   int
	}
	draws := 400
	if testing.Short() {
		draws = 100
	}
	rng := rand.New(rand.NewSource(11))
	for _, r := range []reg{{"x1-20", 1, 20, 40}, {"x20-80", 20, 80, 40}, {"x80-1e3", 80, 1e3, 40}, {"x1e3-1e6", 1e3, 1e6, 40}, {"x1e6-1e11", 1e6, 1e11, 10}} {
		worst, wm, wx := 0.0, 0, 0.0
		for i := 0; i < draws; i++ {
			m := rng.Intn(2*r.mmax) - r.mmax
			x := math.Exp(math.Log(r.lo) + float64(rng.Float64()*(math.Log(r.hi)-math.Log(r.lo))))
			ref := bigJvHalf(m, x)
			rf, _ := ref.Float64()
			g := Jv(float64(m)+0.5, x)
			amp := math.Sqrt(2 / (math.Pi * x))
			if math.Abs(rf) < 1e-6*amp {
				if math.Abs(g-rf) > 0x1p-60*amp {
					t.Errorf("Jv(%v, %v) = %v, oracle %v: abs err above 2^-60 amplitude", float64(m)+0.5, x, g, rf)
				}
				continue
			}
			if u := ivOracleUlps(g, ref); u > worst {
				worst, wm, wx = u, m, x
			}
		}
		t.Logf("%s: worst %.3f ulp at v=%v x=%v", r.name, worst, float64(wm)+0.5, wx)
		if worst > jvHalfBoundUlp {
			t.Errorf("%s: %.3f ulp at v=%v x=%v, bound %v", r.name, worst, float64(wm)+0.5, wx, jvHalfBoundUlp)
		}
	}
}

// The two points that were thousands of ulp off (Steed's method, after the
// Hankel and series paths declined next to a zero), and the guards of
// jvHalfFast.
func TestJvHalfFastGuards(t *testing.T) {
	for _, c := range []struct {
		m int
		x float64
	}{{2, 24.97811265485407}, {-3, 20.183109361319445}, {0, 3 * math.Pi}, {-1, 1.5 * math.Pi}} {
		ref := bigJvHalf(c.m, c.x)
		if u := ivOracleUlps(Jv(float64(c.m)+0.5, c.x), ref); u > jvHalfBoundUlp {
			t.Errorf("Jv(%v, %v): %.3f ulp", float64(c.m)+0.5, c.x, u)
		}
	}
	for _, c := range []struct {
		v, x float64
		why  string
	}{
		{0.25, 5, "not a half-integer"},
		{-0.75, 5, "not a half-integer"},
		{41.5, 30, "order above the Hankel table"},
		{40.5, 1.5, "the terms grow: the certificate fails"},
		{2.5, 0.5, "x below jvHalfMinX"},
		{0.5, 0x1p501, "x beyond hankelMaxX"},
		{0.5, 3 * math.Pi, "|F| about 1e-16: too small to certify"},
	} {
		if ok, panicked := jvHalfTry(c.v, c.x); panicked {
			t.Errorf("jvHalfFast(%v, %v) panicked; it must decline: %s", c.v, c.x, c.why)
		} else if ok {
			t.Errorf("jvHalfFast(%v, %v) answered; it must decline: %s", c.v, c.x, c.why)
		}
	}
	// The inclusive edges answer: |v| = hankelMaxOrder + 1/2 and x = jvHalfMinX
	// (the exclusive edge, x = hankelMaxX, declines above).
	for _, c := range []struct{ v, x float64 }{{40.5, 100}, {-40.5, 100}, {0.5, jvHalfMinX}, {2.5, jvHalfMinX}, {0.5, hankelMaxX / 2}} {
		if ok, panicked := jvHalfTry(c.v, c.x); panicked || !ok {
			t.Errorf("jvHalfFast(%v, %v): ok=%v panicked=%v; it must answer", c.v, c.x, ok, panicked)
		}
	}
	if ok, panicked := jvHalfTry(0.5, hankelMaxX); ok || panicked {
		t.Errorf("jvHalfFast(0.5, hankelMaxX): ok=%v panicked=%v; it must decline", ok, panicked)
	}
}

// jvHalfTry reports a panic as a value, so that a deleted guard is caught by an
// assertion and not by a crash that happens to stop the suite.
func jvHalfTry(v, x float64) (ok, panicked bool) {
	defer func() {
		if recover() != nil {
			panicked = true
		}
	}()
	_, ok = jvHalfFast(v, x)
	return ok, false
}

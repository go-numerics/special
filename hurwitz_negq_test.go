package special

import (
	"fmt"
	"math"
	"math/big"
	"os"
	"runtime"
	"sync"
	"testing"
	"time"
)

// Resource bound of HurwitzZeta for q < 0 and integer s (hurwitzAny): the
// m = ceil(-q) negative terms used to be summed one by one into a slice of m
// elements, O(|q|) in time and memory: q = -1e9 meant 1e9 iterations and a
// 40 GB allocation (reachable from nd.HurwitzZeta on untrusted data).

const hurwitzNegDeadline = 500 * time.Millisecond // O(1) is microseconds; O(|q|) is minutes

// withinDeadline runs f and fails if it has not returned in time. The
// abandoned call is still allocating tens of gigabytes (the defect), so the
// process ends here rather than let the rest of the suite crawl behind it.
func withinDeadline(t *testing.T, what string, f func()) {
	t.Helper()
	done := make(chan struct{})
	go func() {
		defer close(done)
		f()
	}()
	select {
	case <-done:
	case <-time.After(hurwitzNegDeadline):
		fmt.Fprintf(os.Stderr, "--- FAIL: %s: %s did not return within %v\nFAIL\n", t.Name(), what, hurwitzNegDeadline)
		os.Exit(1)
	}
}

var hurwitzNegFarCases = [][2]float64{
	{2, -1e9 - 0.5}, {3, -1e9 - 0.5}, {2, -1e9 + 0.25}, {5, -123456789.75},
	{2, -0x1p51 - 0.5}, {7, -0x1p52 + 0.5}, {2, -4503599627370495.5},
	{2, -3000.5}, {40, -1e7 - 0.3}, {1000, -1e12 + 0.125}, {2, -1e9 - 1e-9},
}

// TestHurwitzNegQBounded: time and memory do not grow with |q|.
func TestHurwitzNegQBounded(t *testing.T) {
	for _, c := range hurwitzNegFarCases {
		s, q := c[0], c[1]
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		withinDeadline(t, "HurwitzZeta", func() { HurwitzZeta(s, q) })
		dst := []float64{0}
		withinDeadline(t, "HurwitzZetaTo", func() { HurwitzZetaTo(dst, []float64{s}, []float64{q}, 0, 0) })
		runtime.ReadMemStats(&after)
		if got := after.TotalAlloc - before.TotalAlloc; got > 1<<20 {
			t.Errorf("HurwitzZeta(%g, %g) allocated %d bytes, want O(1)", s, q, got)
		}
		if want := HurwitzZeta(s, q); dst[0] != want && !(math.IsNaN(want) && math.IsNaN(dst[0])) {
			t.Errorf("HurwitzZetaTo(%g, %g) = %v, HurwitzZeta = %v", s, q, dst[0], want)
		}
	}
}

// ---- math/big oracle -------------------------------------------------------

const oraclePrec = 400

var (
	oracleOnce sync.Once
	oracleB    []*big.Float // B_2j/(2j)!, j = 1..40
)

func oracleInit() {
	// Bernoulli numbers by the recurrence Σ_{k<=n} C(n+1,k) B_k = 0.
	const nmax = 80
	b := make([]*big.Rat, nmax+1)
	b[0] = big.NewRat(1, 1)
	for n := 1; n <= nmax; n++ {
		sum := new(big.Rat)
		c := big.NewInt(1) // C(n+1, 0)
		for k := 0; k < n; k++ {
			sum.Add(sum, new(big.Rat).Mul(new(big.Rat).SetInt(c), b[k]))
			c.Mul(c, big.NewInt(int64(n+1-k)))
			c.Div(c, big.NewInt(int64(k+1)))
		}
		b[n] = sum.Quo(sum, big.NewRat(int64(n+1), 1)).Neg(sum)
	}
	fact := big.NewInt(1)
	for j := 1; 2*j <= nmax; j++ {
		fact.Mul(fact, big.NewInt(int64(2*j-1)))
		fact.Mul(fact, big.NewInt(int64(2*j)))
		r := new(big.Rat).Quo(b[2*j], new(big.Rat).SetInt(fact))
		oracleB = append(oracleB, new(big.Float).SetPrec(oraclePrec).SetRat(r))
	}
}

func bigf() *big.Float { return new(big.Float).SetPrec(oraclePrec) }

// bigPowNeg returns x^-s for integer s >= 1 and x != 0.
func bigPowNeg(x *big.Float, s int) *big.Float {
	p := bigf().SetInt64(1)
	for i := 0; i < s; i++ {
		p.Mul(p, x)
	}
	return bigf().Quo(bigf().SetInt64(1), p)
}

// bigHurwitzPos returns ζ(s, x) for integer s >= 2, x > 0: Euler–Maclaurin
// (DLMF 25.11.5 with 2.10.1) from w = x+N >= 200+s with 40 Bernoulli terms,
// a truncation below 2^-200 relative.
func bigHurwitzPos(s int, x *big.Float) *big.Float {
	oracleOnce.Do(oracleInit)
	n := 0
	if w0 := 200 + s; x.Cmp(bigf().SetInt64(int64(w0))) < 0 {
		xf, _ := x.Float64()
		n = int(math.Ceil(float64(w0) - xf))
	}
	sum := bigf()
	t := bigf()
	for k := 0; k < n; k++ {
		sum.Add(sum, bigPowNeg(t.Add(x, bigf().SetInt64(int64(k))), s))
	}
	w := bigf().Add(x, bigf().SetInt64(int64(n)))
	wm := bigPowNeg(w, s-1) // w^(1-s)
	// w^(1-s)/(s-1) + w^-s/2 + Σ_j B_2j/(2j)! (s)_{2j-1} w^(1-s-2j)
	sum.Add(sum, bigf().Quo(wm, bigf().SetInt64(int64(s-1))))
	sum.Add(sum, bigf().Quo(bigPowNeg(w, s), bigf().SetInt64(2)))
	iw2 := bigPowNeg(w, 2)
	wj := bigPowNeg(w, s+1)           // w^-(s+2j-1) at j = 1
	poch := bigf().SetInt64(int64(s)) // (s)_{2j-1} at j = 1
	for j := 1; j <= len(oracleB); j++ {
		term := bigf().Mul(oracleB[j-1], poch)
		term.Mul(term, wj)
		sum.Add(sum, term)
		poch.Mul(poch, bigf().SetInt64(int64(s+2*j-1)))
		poch.Mul(poch, bigf().SetInt64(int64(s+2*j)))
		wj.Mul(wj, iw2)
	}
	return sum
}

// bigHurwitzNeg returns ζ(s, q) for q < 0 not an integer, integer s >= 2, and
// the scale S = ζ(s,f) + ζ(s,1-f) the cancellation is measured against. Up
// to 4000 negative terms it sums them directly (independent of the identity
// under test); beyond, by the finite Euler–Maclaurin sum bigNegSumFinite
// (itself checked against the direct sum, TestHurwitzNegQOracle).
func bigHurwitzNeg(s int, q float64) (val, scale *big.Float) {
	m := math.Ceil(-q)
	bq := bigf().SetFloat64(q)
	f := bigf().Add(bq, bigf().SetFloat64(m))
	a := bigf().Sub(bigf().SetInt64(1), f)
	zf := bigHurwitzPos(s, f)
	za := bigHurwitzPos(s, a)
	scale = bigf().Add(zf, za)
	sign := 1
	if s%2 != 0 {
		sign = -1
	}
	if m <= 4000 {
		val = bigf().Set(zf)
		for k := 0; k < int(m); k++ {
			term := bigPowNeg(bigf().Add(bq, bigf().SetInt64(int64(k))), s)
			val.Add(val, term) // (q+k)^-s keeps the sign of q+k < 0
		}
		return val, scale
	}
	d := bigNegSumFinite(s, a, int64(m))
	if sign < 0 {
		d.Neg(d)
	}
	return bigf().Add(zf, d), scale
}

// bigNegSumFinite returns Σ_{i<m} (a+i)^-s by the Euler–Maclaurin formula for
// a FINITE sum, g(x) = (x+a)^-s,
//
//	Σ_{i=w}^{m-1} g(i) = ∫_w^m g - (g(m) - g(w))/2 + Σ_j B_2j/(2j)! (g^(2j-1)(m) - g^(2j-1)(w)),
//
// after w = 200+s explicit terms. It does not use the shift identity of
// hurwitzNegFar (it never evaluates a ζ(s, ·) at 1-q): the cross-check against
// the direct sum is TestHurwitzNegQOracle.
//
// m is an int64: it reaches 2^52, beyond int on 32-bit targets (386, arm),
// where int(m) wrapped and the oracle, not the library, was wrong.
func bigNegSumFinite(s int, a *big.Float, m int64) *big.Float {
	oracleOnce.Do(oracleInit)
	w := int64(200 + s)
	if m <= w {
		sum := bigf()
		for i := int64(0); i < m; i++ {
			sum.Add(sum, bigPowNeg(bigf().Add(a, bigf().SetInt64(i)), s))
		}
		return sum
	}
	sum := bigf()
	for i := int64(0); i < w; i++ {
		sum.Add(sum, bigPowNeg(bigf().Add(a, bigf().SetInt64(i)), s))
	}
	xw := bigf().Add(a, bigf().SetInt64(w))
	xm := bigf().Add(a, bigf().SetInt64(m))
	sm1 := bigf().SetInt64(int64(s - 1))
	sum.Add(sum, bigf().Quo(bigf().Sub(bigPowNeg(xw, s-1), bigPowNeg(xm, s-1)), sm1))
	sum.Add(sum, bigf().Quo(bigf().Sub(bigPowNeg(xw, s), bigPowNeg(xm, s)), bigf().SetInt64(2)))
	// g^(2j-1)(x) = -(s)_{2j-1} (x+a)^-(s+2j-1): the j-th term is
	// B_2j/(2j)! (s)_{2j-1} (xw^-(s+2j-1) - xm^-(s+2j-1)).
	iw2, im2 := bigPowNeg(xw, 2), bigPowNeg(xm, 2)
	wj, mj := bigPowNeg(xw, s+1), bigPowNeg(xm, s+1)
	poch := bigf().SetInt64(int64(s))
	for j := 1; j <= len(oracleB); j++ {
		term := bigf().Mul(oracleB[j-1], poch)
		term.Mul(term, bigf().Sub(wj, mj))
		sum.Add(sum, term)
		poch.Mul(poch, bigf().SetInt64(int64(s+2*j-1)))
		poch.Mul(poch, bigf().SetInt64(int64(s+2*j)))
		wj.Mul(wj, iw2)
		mj.Mul(mj, im2)
	}
	return sum
}

// TestHurwitzNegQOracle: the finite Euler–Maclaurin oracle used beyond 4000
// terms agrees with the direct sum (to 2^-150) where both can be computed.
func TestHurwitzNegQOracle(t *testing.T) {
	for _, s := range []int{2, 3, 6, 21, 33} {
		for _, f := range []float64{0.5, 0.01, 0.3, 0.99} {
			for _, m := range []int{300, 4000, 9000} {
				a := bigf().SetFloat64(1 - f)
				direct := bigf()
				for i := 0; i < m; i++ {
					direct.Add(direct, bigPowNeg(bigf().Add(a, bigf().SetInt64(int64(i))), s))
				}
				got := bigNegSumFinite(s, a, int64(m))
				diff := bigf().Sub(got, direct)
				if diff.Sign() != 0 && diff.MantExp(nil)-direct.MantExp(nil) > -150 {
					t.Errorf("s=%d f=%g m=%d: finite EM and direct sum differ by 2^%d relative", s, f, m, diff.MantExp(nil)-direct.MantExp(nil))
				}
			}
		}
	}
}

func ulpOf(x float64) float64 {
	x = math.Abs(x)
	return math.Nextafter(x, math.Inf(1)) - x
}

// TestHurwitzNegQAccuracy: the stated bound
//
//	|err| <= 2 ulp(ζ) + 2^-72 (ζ(s,f) + ζ(s,1-f))
//
// (the second term is the cancellation of ζ(s,f) - ζ(s,1-f) for odd s, see
// hurwitzNegFar), against the math/big oracle, on both sides of the switch
// between the direct sum and hurwitzNegFar, and in the far range.
func TestHurwitzNegQAccuracy(t *testing.T) {
	qs := []float64{}
	for _, m := range []float64{1, 2, 7, 100, 255, 256, 257, 258, 2048, 5000, 1e5, 1e7, 123456789, 0x1p40, 0x1p51, 0x1p52 - 1} {
		for _, f := range []float64{0.5, 0.25, 0.4999999, 0.5000001, 0.1, 0.9, 0.999, 0x1p-20, 1 - 0x1p-20} {
			if m > 0x1p40 && f != 0.5 && f != 0.25 && f != 0.1 {
				continue
			}
			q := -m + f
			if q != math.Trunc(q) && q == -m+f && math.Ceil(-q) == m {
				qs = append(qs, q)
			}
		}
	}
	// the floats next to a half-integer, where odd s cancels hardest
	for _, m := range []float64{1, 2, 7, 100, 256, 257, 299, 5000, 1e5, 123456789} {
		h := -m + 0.5
		qs = append(qs, math.Nextafter(h, 0), math.Nextafter(h, math.Inf(-1)),
			math.Nextafter(math.Nextafter(h, 0), 0))
	}
	worstRel, worstCancel, worstScale := 0.0, 0.0, 0.0
	for _, s := range []int{2, 3, 4, 5, 8, 9, 20, 33} {
		for _, q := range qs {
			got := HurwitzZeta(float64(s), q)
			val, scale := bigHurwitzNeg(s, q)
			want, _ := val.Float64()
			sc, _ := scale.Float64()
			err, _ := bigf().Sub(bigf().SetFloat64(got), val).Float64()
			err = math.Abs(err)
			bound := float64(2*ulpOf(want)) + float64(0x1p-72*sc)
			if !(err <= bound) {
				t.Errorf("HurwitzZeta(%d, %v) = %v, want %v: error %g > bound %g", s, q, got, want, err, bound)
			}
			// a wrong sign or a lost (0) result where the true value exceeds
			// 2*bound. It does NOT guard the half-integer case (true values
			// there sit far below the bound): TestHurwitzZetaHalfIntegerOddS
			// in hurwitz_half_test.go alone protects it.
			if math.Abs(want) > 2*bound && (got == 0 || math.Signbit(got) != math.Signbit(want)) {
				t.Errorf("HurwitzZeta(%d, %v) = %v, want %v: wrong sign or lost result", s, q, got, want)
			}
			if sc > 0 && sc < 4*math.Abs(want) && !(err <= 2*ulpOf(want)) {
				t.Errorf("HurwitzZeta(%d, %v) = %v, want %v: not within 2 ulp where nothing cancels", s, q, got, want)
			}
			if want != 0 {
				r := err / math.Abs(want)
				if sc < 4*math.Abs(want) { // no cancellation
					worstRel = math.Max(worstRel, r)
				}
				worstCancel = math.Max(worstCancel, err/bound)
				if m := math.Ceil(-q); m > hurwitzDirectMax && math.Abs(want) < float64(0x1p-20*sc) {
					worstScale = math.Max(worstScale, err/sc)
				}
			}
		}
	}
	t.Logf("worst error/scale beyond 2 ulp: %.3g (2^%.1f)", worstScale, math.Log2(worstScale))
	t.Logf("worst relative error without cancellation: %.3g (2^%.1f); worst error / bound unit: %.3g", worstRel, math.Log2(worstRel), worstCancel)
	if worstRel > 0x1p-51 {
		t.Errorf("relative error %g without cancellation exceeds 2^-51", worstRel)
	}
}

// TestHurwitzNegQOverflow: when min(f, 1-f)^-s overflows, the smaller of the
// two decides the value (zeta.go: hurwitzNegFar), and f = 1/2 with odd s
// cancels instead of giving Inf - Inf.
func TestHurwitzNegQOverflow(t *testing.T) {
	for _, c := range []struct {
		s, q, want float64
	}{
		{2e7, -1e6 - 0.5, math.Inf(1)},         // f = a, even: 2 ζ(s, 1/2)
		{20000001, -1e6 - 0.5, 0},              // f = a, odd: ζ(s, 1-q) underflows
		{20000001, -1e6 - 0.25, math.Inf(-1)},  // a = 1/4 < f: (-1)^s Inf
		{20000001, -1e6 - 0.75, math.Inf(1)},   // f = 1/4 < a
		{2e7, -1e6 - 0.25, math.Inf(1)},        // even: both signs +
		{2, -1e-300, math.Inf(1)},              // 1+q rounds to 1: near = 0
		{3, -1e-300, math.Inf(-1)},             // q^-3 = -1e900
		{2e7, -0x1p51 - 0.5, math.Inf(1)},      // far range
		{20000001, -0x1p51 - 0.5, 0},           // far range, f = a, odd
		{20000001, -1e12 - 0.25, math.Inf(-1)}, // far range
	} {
		if got := HurwitzZeta(c.s, c.q); got != c.want {
			t.Errorf("HurwitzZeta(%g, %v) = %v, want %v", c.s, c.q, got, c.want)
		}
	}
}

// TestHurwitzNegQSeam: the direct sum and the O(1) formula agree where they
// meet (m just below and above hurwitzDirectMax), for even s to a few ulp.
func TestHurwitzNegQSeam(t *testing.T) {
	for _, s := range []float64{2, 4, 6, 12, 30} {
		for _, f := range []float64{0.1, 0.3, 0.77} {
			for _, m := range []float64{hurwitzDirectMax - 1, hurwitzDirectMax, hurwitzDirectMax + 1} {
				q := -m + f
				direct := hurwitzDirect(s, q)
				far := hurwitzNegFar(s, q, math.Ceil(-q), false)
				d, fa := math.Ldexp(direct.m.Float(), direct.e), math.Ldexp(far.m.Float(), far.e)
				if math.Abs(d-fa) > 4*ulpOf(d) {
					t.Errorf("s=%g q=%v: direct %v, far %v", s, q, d, fa)
				}
			}
		}
	}
}

// FuzzHurwitzNegQ: any (s, q) returns promptly, without NaN for integer
// s >= 2 and non-integer q < 0, and HurwitzZetaTo agrees with HurwitzZeta.
func FuzzHurwitzNegQ(f *testing.F) {
	for _, c := range hurwitzNegFarCases {
		f.Add(c[0], c[1])
	}
	f.Add(2.0, -0.5)
	f.Add(3.0, -4097.5)
	f.Add(1e8, -1e9-0.5)
	f.Add(2.0, -0x1p52+0.5)
	f.Fuzz(func(t *testing.T, s, q float64) {
		var v float64
		dst := []float64{0}
		withinDeadline(t, "HurwitzZeta", func() {
			v = HurwitzZeta(s, q)
			HurwitzZetaTo(dst, []float64{s}, []float64{q}, 0, 0)
		})
		if !(math.IsNaN(v) && math.IsNaN(dst[0])) && v != dst[0] {
			t.Fatalf("HurwitzZetaTo(%v, %v) = %v, HurwitzZeta = %v", s, q, dst[0], v)
		}
		if s > 1 && s == math.Trunc(s) && q < 0 && q != math.Trunc(q) && !math.IsInf(s, 0) && math.IsNaN(v) {
			t.Fatalf("HurwitzZeta(%v, %v) = NaN", s, q)
		}
	})
}

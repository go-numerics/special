package main

import (
	"bytes"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"math/big"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/go-numerics/special/tools/internal/genout"
)

// toBig returns hi + lo exactly.
func toBig(p pair) *big.Float {
	v := newFloat().SetFloat64(p.hi)
	return v.Add(v, newFloat().SetFloat64(p.lo))
}

// relErr returns |a - b| / |b| as a float64.
func relErr(a, b *big.Float) float64 {
	d := newFloat().Sub(a, b)
	d.Quo(d, b)
	f, _ := d.Abs(d).Float64()
	return f
}

// expTaylor returns e^x for |x| < 1 by its Taylor series after 2^-8
// scaling, an algorithm the generator does not use.
func expTaylor(x *big.Float) *big.Float {
	y := newFloat().SetMantExp(x, -8)
	sum := newFloat().SetInt64(1)
	term := newFloat().SetInt64(1)
	eps := pow2(-prec - 8)
	for k := int64(1); ; k++ {
		term.Mul(term, y)
		term.Quo(term, newFloat().SetInt64(k))
		sum.Add(sum, term)
		if newFloat().Abs(term).Cmp(eps) < 0 {
			break
		}
	}
	for range 8 {
		sum.Mul(sum, sum)
	}
	return sum
}

// canonical fails unless |lo| <= ulp(hi)/2, which RN(v - hi) guarantees.
func canonical(t *testing.T, what string, p pair) {
	t.Helper()
	if p.hi == 0 {
		if p.lo != 0 {
			t.Errorf("%s: hi = 0 but lo = %g", what, p.lo)
		}
		return
	}
	ulp := math.Nextafter(math.Abs(p.hi), math.Inf(1)) - math.Abs(p.hi)
	if math.Abs(p.lo) > ulp/2 {
		t.Errorf("%s: |lo| = %g > ulp(hi)/2 = %g", what, math.Abs(p.lo), ulp/2)
	}
}

// newtonRoot64 returns 2^(j/64) by Newton's method on x^64 = 2^j, an
// algorithm the generator does not use. Each step doubles the correct bits
// from the float64 start (53): six steps reach far past prec.
func newtonRoot64(j int) *big.Float {
	x := newFloat().SetFloat64(math.Pow(2, float64(j)/64))
	target := pow2(j)
	for range 6 {
		x64 := newFloat().Set(x)
		for range 6 {
			x64.Mul(x64, x64)
		}
		// x -= x*(x^64 - 2^j) / (64*x^64)
		d := newFloat().Sub(x64, target)
		d.Mul(d, x)
		d.Quo(d, x64.SetMantExp(x64, 6))
		x.Sub(x, d)
	}
	return x
}

// newtonLog returns log(y) by Newton's method on expTaylor(x) = y, for
// log(y) in (-1, 1): neither the atanh series nor square roots.
func newtonLog(y *big.Float) *big.Float {
	f, _ := y.Float64()
	x := newFloat().SetFloat64(math.Log(f))
	for range 6 {
		e := expTaylor(x)
		d := newFloat().Sub(y, e)
		x.Add(x, d.Quo(d, e))
	}
	return x
}

// rn returns the canonical pair of v, written here rather than taken from
// split: hi = RN(v), lo = RN(v - hi), both by big.Float's own rounding.
func rn(v *big.Float) pair {
	hi, _ := new(big.Float).SetPrec(53).SetMode(big.ToNearestEven).Set(v).Float64()
	r := newFloat().Sub(v, newFloat().SetFloat64(hi))
	lo, _ := new(big.Float).SetPrec(53).SetMode(big.ToNearestEven).Set(r).Float64()
	return pair{hi, lo}
}

// TestTablesAreCorrectlyRounded checks every entry against a value from an
// independent algorithm: hi must be v rounded to nearest and lo the
// remainder rounded to nearest, bit for bit. canonical only bounds |lo|;
// this is what makes the tables correct without the mpmath values they
// first matched.
//
// The oracle shares prec with the generator: lowered far enough, both would
// degrade together and could still agree. Each Newton result's residual must
// be below 2^-residualBits, so a fixed iteration count that stopped
// converging fails instead of yielding a wrong reference; expTaylor's eight
// squarings leave a floor up to about 14 bits above 2^-prec, so prec needs
// that much room over residualBits, and a smaller prec is refused by name.
func TestTablesAreCorrectlyRounded(t *testing.T) {
	const residualBits = 300
	if prec < residualBits+20 {
		t.Fatalf("prec = %d: the 2^-%d residual check needs at least %d bits", prec, residualBits, residualBits+20)
	}
	residual := math.Ldexp(1, -residualBits)
	for j, p := range expTable() {
		x := newtonRoot64(j)
		x64 := newFloat().Set(x)
		for range 6 {
			x64.Mul(x64, x64)
		}
		if e := relErr(x64, pow2(j)); e > residual {
			t.Errorf("newtonRoot64(%d)^64 relative residual %g > %g", j, e, residual)
		}
		if want := rn(x); p != want {
			t.Errorf("expTable[%d] = %v, want %v", j, p, want)
		}
	}
	for i, p := range logTable() {
		j := int64(logLo + i)
		y := newFloat().Quo(newFloat().SetInt64(j), newFloat().SetInt64(logDen))
		x := newtonLog(y)
		if e := relErr(expTaylor(x), y); e > residual {
			t.Errorf("exp(newtonLog(%d/128)) relative residual %g > %g", j, e, residual)
		}
		if want := rn(x); p != want {
			t.Errorf("logTable[%d] = %v, want %v (j = %d)", i, p, want, j)
		}
	}
	two := newFloat().SetInt64(2)
	v := newtonLog(two)
	if e := relErr(expTaylor(v), two); e > residual {
		t.Errorf("exp(newtonLog(2)) relative residual %g > %g", e, residual)
	}
	v.SetMantExp(v, -6)
	hi, mid, lo := ln2o64()
	// This bracket fixes hi as the truncation at hiBits only together with
	// TestLn2o64Split, which checks hi has at most hiBits significant bits.
	ulpHi := math.Ldexp(1, -6-hiBits)
	h := newFloat().SetFloat64(hi)
	if h.Cmp(v) > 0 || newFloat().Add(h, newFloat().SetFloat64(ulpHi)).Cmp(v) <= 0 {
		t.Errorf("ln2o64 hi = %g is not ln(2)/64 truncated to %d bits", hi, hiBits)
	}
	r := newFloat().Sub(v, h)
	if want := rn(r); want.hi != mid || want.lo != lo {
		t.Errorf("ln2o64 mid, lo = %g, %g, want %g, %g", mid, lo, want.hi, want.lo)
	}
}

func TestPow2KeepsWorkingPrecision(t *testing.T) {
	for _, e := range []int{0, 5, 63, -408} {
		if p := pow2(e).Prec(); p != prec {
			t.Errorf("pow2(%d) has %d bits, want %d", e, p, prec)
		}
	}
}

// TestExpTable checks each entry against 2^j by raising it to the 64th
// power: a double-double holds about 2^-106 relative, the power multiplies
// that by 64, so 2^-98 leaves margin while a 53-bit entry (2^-53) fails.
func TestExpTable(t *testing.T) {
	tab := expTable()
	if len(tab) != expN {
		t.Fatalf("len = %d, want %d", len(tab), expN)
	}
	bound := math.Ldexp(1, -98)
	for j, p := range tab {
		canonical(t, "expTable", p)
		v := toBig(p)
		pow := newFloat().Set(v)
		for range 6 {
			pow.Mul(pow, pow)
		}
		if e := relErr(pow, pow2(j)); e > bound {
			t.Errorf("expTable[%d]^64 relative error %g > %g", j, e, bound)
		}
		if j > 0 && p.lo == 0 {
			t.Errorf("expTable[%d] has lo = 0: 2^(%d/64) is irrational", j, j)
		}
	}
}

// TestLogTable checks each entry by exponentiating it back to j/128.
func TestLogTable(t *testing.T) {
	tab := logTable()
	if len(tab) != logHi-logLo+1 {
		t.Fatalf("len = %d, want %d", len(tab), logHi-logLo+1)
	}
	bound := math.Ldexp(1, -103)
	for i, p := range tab {
		j := int64(logLo + i)
		canonical(t, "logTable", p)
		want := newFloat().Quo(newFloat().SetInt64(j), newFloat().SetInt64(logDen))
		if e := relErr(expTaylor(toBig(p)), want); e > bound {
			t.Errorf("exp(logTable[%d]) relative error %g > %g (j = %d)", i, e, bound, j)
		}
		if (j == logDen) != (p.hi == 0) {
			t.Errorf("logTable[%d] = %g for j = %d", i, p.hi, j)
		}
	}
}

// TestLn2o64Split checks what dd.ExpMant relies on: n*hi exact for
// |n| < 2^21, hi <= ln2/64 < hi + ulp, and the three parts summing to
// ln2/64 far below double-double precision.
func TestLn2o64Split(t *testing.T) {
	hi, mid, lo := ln2o64()
	if b := newFloat().SetFloat64(hi).MinPrec(); b > hiBits {
		t.Errorf("hi has %d significant bits, want <= %d", b, hiBits)
	}
	n := newFloat().SetFloat64(1<<21 - 1)
	if b := n.Mul(n, newFloat().SetFloat64(hi)).MinPrec(); b > 53 {
		t.Errorf("(2^21-1)*hi needs %d bits: not exact in a float64", b)
	}
	sum := newFloat().SetFloat64(hi)
	sum.Add(sum, newFloat().SetFloat64(mid))
	sum.Add(sum, newFloat().SetFloat64(lo))
	// exp(64*sum) = 2, by an algorithm other than the atanh series. The
	// three parts carry 32+53+53 = 138 bits, so the sum is good to about
	// 2^-139 relative; a dropped or zero lo would leave 2^-85.
	x := newFloat().SetMantExp(sum, 6)
	if e := relErr(expTaylor(x), newFloat().SetInt64(2)); e > math.Ldexp(1, -135) {
		t.Errorf("exp(64*(hi+mid+lo)) relative error %g from 2", e)
	}
	if mid <= 0 {
		t.Errorf("mid = %g: a truncated hi leaves a positive remainder", mid)
	}
	ulpHi := math.Ldexp(1, -6-hiBits) // ulp at hiBits bits in [2^-7, 2^-6)
	if mid >= ulpHi {
		t.Errorf("mid = %g >= ulp(hi) = %g: hi is not the truncation", mid, ulpHi)
	}
}

func TestLit(t *testing.T) {
	for x, want := range map[float64]string{
		0:          "0.0",
		1:          "1.0",
		-2:         "-2.0",
		0.5:        "0.5",
		1e-17:      "1e-17",
		-1.5e-17:   "-1.5e-17",
		1e22:       "1e+22",
		0.01083042: "0.01083042",
	} {
		if got := lit(x); got != want {
			t.Errorf("lit(%g) = %q, want %q", x, got, want)
		}
	}
}

// TestRunWritesBothTables writes both tables to a scratch directory and
// compares them with the rendered sources. The comparison with the
// committed dd files is tools/gendrift's (genddtable -check): this test
// stays inside the tools module, which is all an offload host receives.
func TestRunWritesBothTables(t *testing.T) {
	dir := t.TempDir()
	exp, log := filepath.Join(dir, "exp.go"), filepath.Join(dir, "log.go")
	if err := run(exp, log); err != nil {
		t.Fatal(err)
	}
	hi, mid, lo := ln2o64()
	wantExp, err := renderExp(expTable(), hi, mid, lo)
	if err != nil {
		t.Fatal(err)
	}
	wantLog, err := renderLog(logTable())
	if err != nil {
		t.Fatal(err)
	}
	for out, want := range map[string][]byte{exp: wantExp, log: wantLog} {
		got, err := os.ReadFile(out)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got, want) {
			t.Errorf("%s: %s", out, genout.FirstDiff(got, want))
		}
	}
}

// TestRunStopsAtFirstError gives run an exp path it cannot write: it must
// return that error and not go on to write the log table.
func TestRunStopsAtFirstError(t *testing.T) {
	dir := t.TempDir()
	log := filepath.Join(dir, "log.go")
	if err := run(filepath.Join(dir, "missing", "exp.go"), log); err == nil {
		t.Fatal("run returned nil for an unwritable exp path")
	}
	if _, err := os.Stat(log); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("log table written after the exp table failed (stat: %v)", err)
	}
}

// TestRunReportsALogError lets the exp table be written and the log table
// fail: run must return that second error, not nil.
func TestRunReportsALogError(t *testing.T) {
	dir := t.TempDir()
	if err := run(filepath.Join(dir, "exp.go"), filepath.Join(dir, "missing", "log.go")); err == nil {
		t.Fatal("run returned nil for an unwritable log path")
	}
}

func TestEmitRefusesAFailedRender(t *testing.T) {
	path := filepath.Join(t.TempDir(), "out.go")
	boom := errors.New("boom")
	err := emit(path, []byte("package dd\n"), boom)
	if !errors.Is(err, boom) || !strings.Contains(fmt.Sprint(err), path) {
		t.Errorf("emit = %v, want %v naming %s", err, boom, path)
	}
	if _, err := os.Stat(path); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("emit wrote %s after a failed render (stat: %v)", path, err)
	}
}

func TestRender(t *testing.T) {
	hi, mid, lo := ln2o64()
	src, err := renderExp(expTable(), hi, mid, lo)
	if err != nil {
		t.Fatal(err)
	}
	s := string(src)
	for _, want := range []string{
		"// Code generated by tools/genddtable; DO NOT EDIT.\n",
		"\t{1.0, 0.0},\n",
		"\tln2o64Hi  = 0.01083042469326756\n",
	} {
		if !strings.Contains(s, want) {
			t.Errorf("exp table lacks %q", want)
		}
	}
	if src, err = renderLog(logTable()); err != nil {
		t.Fatal(err)
	}
	s = string(src)
	for _, want := range []string{
		"const logTableLo = 90\n",
		"\t{0.0, 0.0}, // log(128/128)\n",
		"// log(182/128)\n}\n",
	} {
		if !strings.Contains(s, want) {
			t.Errorf("log table lacks %q", want)
		}
	}
}

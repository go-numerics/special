// Command gencomplex writes the accuracy fixtures of the cmplx package,
// ../cmplx/testdata/c_<name>.tsv.gz, from mpmath (docs/design-complex.md,
// "Validation"):
//
//	go -C tools run ./gencomplex [name ...]
//	go -C tools run ./gencomplex -check [name ...]   # compare the decompressed content, do not write (tools/gendrift)
//
// Each row holds the region, the float64 arguments, and the real and
// imaginary parts of the exact value, each split as a double-double
// (hi = the correctly rounded float64, lo = the rest). Every point is
// evaluated at 192 and at 320 bits; a point whose two evaluations differ by
// more than 2^-80 relative in either part is dropped and counted in the
// header, so that an mpmath evaluation that silently lost precision never
// becomes the truth the tests are held to.
//
// Signed zeros: mpmath has none, so a zero argument is bound as ±2^-4000
// with the sign of the zero. mpmath then evaluates the limit from that side,
// which is what C11 Annex G G.6 asks of a function on its branch cut ("taking
// into account the sign of zero"); away from a cut the shift is far below
// the last bit of any float64 result.
//
// Sampling is seeded by the fixture name, so a rerun with the same mpmath
// reproduces the files byte for byte.
package main

import (
	"bytes"
	"flag"
	"fmt"
	"hash/fnv"
	"log"
	"math"
	"math/big"
	"math/rand/v2"
	"os"
	"strings"
	"sync"

	"github.com/go-numerics/special/internal/libm"
	"github.com/go-numerics/special/tools/internal/genout"
	"github.com/go-numerics/special/tools/internal/mporacle"
)

const (
	prec1 = 192
	prec2 = 320
)

// region draws one point (2 or 4 float64 arguments).
type region struct {
	name string
	n    int
	gen  func(r *rand.Rand) []float64
}

type fixture struct {
	name  string
	vars  []string // argument names bound in expr
	expr  string   // mpmath expression of an mpc value
	doc   string
	regs  []region
	swapX bool // exchange the two arguments after drawing (cos/sin/tan: f(z) = g(iz))
	// precs overrides {prec1, prec2} for expressions that cancel at
	// 192 bits (mpmath's atanh is a difference of logarithms: a
	// subnormal argument needs about 3300 bits).
	precs [2]uint
}

// The samplers must draw the same float64 arguments on every GOARCH, or the
// committed fixtures do not reproduce in CI. The Go spec lets the compiler
// fuse x*y+z (arm64 does, amd64 does not), and package math's Exp, Log, Cos
// and Sin give different bits per architecture. So every x*y+z is spelled
// math.FMA or has its product rounded by float64(...), the transcendental
// calls go through internal/libm, and CI runs tools/fmalint on this package.

// lu draws a magnitude log-uniformly in [lo, hi] with a random sign.
func lu(r *rand.Rand, lo, hi float64) float64 {
	a, b := libm.Log(lo), libm.Log(hi)
	v := libm.Exp(math.FMA(b-a, r.Float64(), a))
	if r.IntN(2) == 0 {
		v = -v
	}
	return v
}

// lu2 is lu for magnitudes given as powers of two (reaches the subnormals).
func lu2(r *rand.Rand, elo, ehi float64) float64 {
	v := math.Ldexp(1+r.Float64(), int(math.Floor(math.FMA(ehi-elo, r.Float64(), elo))))
	if r.IntN(2) == 0 {
		v = -v
	}
	return v
}

func uni(r *rand.Rand, lo, hi float64) float64 { return math.FMA(hi-lo, r.Float64(), lo) }

// polar draws |z| log-uniformly in [2^elo, 2^ehi] and arg uniformly.
func polar(elo, ehi float64) func(r *rand.Rand) []float64 {
	return func(r *rand.Rand) []float64 {
		m := math.Abs(lu2(r, elo, ehi))
		t := uni(r, -math.Pi, math.Pi)
		return []float64{float64(m * libm.Cos(t)), float64(m * libm.Sin(t))}
	}
}

// axes puts one part at a signed zero.
func axes(r *rand.Rand) []float64 {
	z := math.Copysign(0, float64(r.IntN(2)*2-1))
	v := lu(r, 1e-3, 50)
	if r.IntN(2) == 0 {
		return []float64{z, v}
	}
	return []float64{v, z}
}

// The exponential family: e^x cis y and its hyperbolic forms.
func expRegions(signedX bool) []region {
	sx := func(r *rand.Rand, v float64) float64 {
		if signedX && r.IntN(2) == 0 {
			return -v
		}
		return v
	}
	return []region{
		{"tiny", 200, polar(-1074, -26)},
		{"moderate", 300, polar(-3, 3)},
		{"axes", 100, axes},
		{"wide", 300, func(r *rand.Rand) []float64 { return []float64{uni(r, -745, 709), lu(r, 1e-3, 1e4)} }},
		{"bigy", 150, func(r *rand.Rand) []float64 { return []float64{uni(r, -5, 5), lu(r, 1e4, 1e22)} }},
		{"overflow", 300, func(r *rand.Rand) []float64 {
			x := uni(r, 709, 711)
			if r.IntN(2) == 0 {
				x = uni(r, 1454, 1460)
			}
			return []float64{sx(r, x), lu(r, 1e-310, 3)}
		}},
	}
}

func tanhRegions() []region {
	return []region{
		{"tiny", 200, polar(-1074, -26)},
		{"moderate", 300, polar(-3, 3)},
		{"axes", 100, axes},
		{"wide", 300, func(r *rand.Rand) []float64 { return []float64{uni(r, -30, 30), lu(r, 1e-3, 1e4)} }},
		{"huge", 300, func(r *rand.Rand) []float64 {
			x := uni(r, 22, 800)
			if r.IntN(3) == 0 {
				x = uni(r, 354, 357)
			}
			return []float64{math.Copysign(x, float64(r.IntN(2)*2-1)), lu(r, 1e-300, 1e3)}
		}},
		{"pole", 200, func(r *rand.Rand) []float64 {
			k := float64(r.IntN(7) - 3)
			return []float64{lu(r, 1e-300, 0.1), math.FMA(k+0.5, math.Pi, lu(r, 1e-16, 1e-2))}
		}},
	}
}

// cutYs are the imaginary parts placed on and next to the negative real
// axis, the branch cut of the logarithm and the square root, on both sides.
var cutYs = []float64{0, math.Copysign(0, -1), 0x1p-1074, -0x1p-1074, 0x1p-50, -0x1p-50}

// The logarithm family and the square root.
func logRegions() []region {
	return []region{
		{"tiny", 200, polar(-1074, -26)},
		{"subnormal", 100, func(r *rand.Rand) []float64 {
			a := []float64{lu2(r, -1074, -1023), lu2(r, -1074, 10)}
			if r.IntN(2) == 0 {
				a[0], a[1] = a[1], a[0]
			}
			return a
		}},
		{"moderate", 300, polar(-3, 3)},
		{"band", 300, func(r *rand.Rand) []float64 {
			m, t := uni(r, 0.71, 1.73), uni(r, -math.Pi, math.Pi)
			return []float64{float64(m * libm.Cos(t)), float64(m * libm.Sin(t))}
		}},
		{"unit", 300, func(r *rand.Rand) []float64 {
			if r.IntN(3) == 0 {
				return []float64{math.Copysign(1, float64(r.IntN(2)*2-1)), lu(r, 1e-300, 1e-5)}
			}
			m, t := 1+lu2(r, -52, -20), uni(r, -math.Pi, math.Pi)
			return []float64{float64(m * libm.Cos(t)), float64(m * libm.Sin(t))}
		}},
		{"huge", 200, polar(500, 1023)},
		{"cut", 300, func(r *rand.Rand) []float64 {
			return []float64{-math.Abs(lu(r, 1e-300, 1e300)), cutYs[r.IntN(len(cutYs))]}
		}},
		{"axes", 100, axes},
	}
}

// log1p and expm1: small arguments, where the subtraction of 1 cancels.
func log1pRegions(expm1 bool) []region {
	regs := []region{
		{"tiny", 200, polar(-1074, -60)},
		{"small", 300, polar(-60, -3)},
		{"moderate", 300, polar(-3, 3)},
		{"axes", 100, axes},
	}
	if expm1 {
		return append(regs,
			// Re = expm1(x) cos y - 2 sin²(y/2) cancels where x ≈ y²/2.
			region{"cancel", 300, func(r *rand.Rand) []float64 {
				y := lu(r, 1e-8, 1)
				return []float64{float64(y * y / 2 * (1 + lu(r, 1e-12, 1e-2))), y}
			}},
			region{"wide", 200, func(r *rand.Rand) []float64 { return []float64{uni(r, -745, 709), lu(r, 1e-3, 1e4)} }})
	}
	return append(regs,
		// |1 + z|² = 2x + x² + y² cancels where x < 0 and y² ≈ -2x.
		region{"cancel", 300, func(r *rand.Rand) []float64 {
			x := -math.Abs(lu(r, 1e-16, 0.4))
			return []float64{x, math.Copysign(math.Sqrt(math.FMA(-x, x, -2*x))*(1+lu(r, 1e-12, 1e-2)), float64(r.IntN(2)*2-1))}
		}},
		region{"near-1", 200, func(r *rand.Rand) []float64 { return []float64{-1 + lu(r, 1e-16, 0.1), lu(r, 1e-300, 0.1)} }},
		region{"huge", 200, polar(30, 1023)},
		region{"cut", 200, func(r *rand.Rand) []float64 {
			return []float64{-1 - math.Abs(lu(r, 1e-15, 1e300)), cutYs[r.IntN(len(cutYs))]}
		}})
}

// The inverse functions: near 0, the branch points ±1 and ±i, both sides
// of the cuts on both axes, huge and subnormal arguments.
func catrigRegions() []region {
	return []region{
		{"tiny", 150, polar(-1074, -26)},
		{"moderate", 300, polar(-3, 3)},
		{"branch", 300, func(r *rand.Rand) []float64 {
			p := [][2]float64{{1, 0}, {-1, 0}, {0, 1}, {0, -1}}[r.IntN(4)]
			d, t := math.Abs(lu2(r, -52, -10)), uni(r, -math.Pi, math.Pi)
			return []float64{math.FMA(d, libm.Cos(t), p[0]), math.FMA(d, libm.Sin(t), p[1])}
		}},
		{"cut-real", 200, func(r *rand.Rand) []float64 {
			return []float64{math.Copysign(1+math.Abs(lu(r, 1e-15, 1e15)), float64(r.IntN(2)*2-1)), cutYs[r.IntN(len(cutYs))]}
		}},
		{"cut-imag", 200, func(r *rand.Rand) []float64 {
			return []float64{cutYs[r.IntN(len(cutYs))], math.Copysign(1+math.Abs(lu(r, 1e-15, 1e15)), float64(r.IntN(2)*2-1))}
		}},
		{"huge", 200, polar(500, 1023)},
		{"large", 150, polar(40, 500)},
		{"subnormal", 100, func(r *rand.Rand) []float64 {
			a := []float64{lu2(r, -1074, -1023), lu2(r, -1074, 3)}
			if r.IntN(2) == 0 {
				a[0], a[1] = a[1], a[0]
			}
			return a
		}},
		{"axes", 100, axes},
	}
}

// Powers a^b, four parts: a = a+ib, b = c+id.
func powRegions() []region {
	base := func(r *rand.Rand) (float64, float64) {
		p := polar(-3, 3)(r)
		return p[0], p[1]
	}
	return []region{
		{"int", 400, func(r *rand.Rand) []float64 {
			a, b := base(r)
			return []float64{a, b, float64(r.IntN(199) - 99), 0}
		}},
		{"real", 300, func(r *rand.Rand) []float64 {
			a, b := base(r)
			return []float64{a, b, uni(r, -20, 20), 0}
		}},
		{"complex", 300, func(r *rand.Rand) []float64 {
			a, b := base(r)
			return []float64{a, b, uni(r, -10, 10), uni(r, -10, 10)}
		}},
		{"unit", 200, func(r *rand.Rand) []float64 {
			m, t := 1+lu2(r, -52, -10), uni(r, -math.Pi, math.Pi)
			return []float64{float64(m * libm.Cos(t)), float64(m * libm.Sin(t)), lu(r, 1, 1e8), uni(r, -1, 1)}
		}},
		{"wide", 200, func(r *rand.Rand) []float64 {
			p := polar(-200, 200)(r)
			return []float64{p[0], p[1], uni(r, -5, 5), uni(r, -5, 5)}
		}},
		{"cut", 100, func(r *rand.Rand) []float64 {
			return []float64{-math.Abs(lu(r, 1e-3, 1e3)), cutYs[r.IntN(len(cutYs))], uni(r, -5, 5), uni(r, -2, 2)}
		}},
	}
}

// Products and quotients: four parts a, b, c, d.
func arithRegions(div bool) []region {
	four := func(f func(r *rand.Rand) float64) func(r *rand.Rand) []float64 {
		return func(r *rand.Rand) []float64 { return []float64{f(r), f(r), f(r), f(r)} }
	}
	return []region{
		{"moderate", 400, four(func(r *rand.Rand) float64 { return lu2(r, -10, 10) })},
		{"cancel", 400, func(r *rand.Rand) []float64 {
			a, b, c := lu2(r, -10, 10), lu2(r, -10, 10), lu2(r, -10, 10)
			// ac - bd (product) or ac + bd (quotient numerator) nearly cancels.
			d := float64(a * c / b * (1 + lu(r, 1e-16, 1e-3)))
			if div {
				d = -d
			}
			return []float64{a, b, c, d}
		}},
		{"wide", 400, four(func(r *rand.Rand) float64 { return lu2(r, -1000, 1000) })},
		{"subnormal", 200, four(func(r *rand.Rand) float64 {
			if r.IntN(2) == 0 {
				return lu2(r, -1074, -1000)
			}
			return lu2(r, -10, 10)
		})},
		{"huge", 200, four(func(r *rand.Rand) float64 { return lu2(r, 500, 1023) })},
	}
}

func fixtures() []fixture {
	xy := []string{"x", "y"}
	abcd := []string{"a", "b", "c", "d"}
	z := "mp.mpc(x, y)"
	return []fixture{
		{name: "mul", vars: abcd, expr: "mp.mpc(a, b) * mp.mpc(c, d)", doc: "(a+ib)(c+id)", regs: arithRegions(false)},
		{name: "div", vars: abcd, expr: "mp.mpc(a, b) / mp.mpc(c, d)", doc: "(a+ib)/(c+id)", regs: arithRegions(true)},
		{name: "exp", vars: xy, expr: "mp.exp(" + z + ")", doc: "exp(x+iy)", regs: expRegions(false)},
		{name: "cosh", vars: xy, expr: "mp.cosh(" + z + ")", doc: "cosh(x+iy)", regs: expRegions(true)},
		{name: "sinh", vars: xy, expr: "mp.sinh(" + z + ")", doc: "sinh(x+iy)", regs: expRegions(true)},
		{name: "cos", vars: xy, expr: "mp.cos(" + z + ")", doc: "cos(x+iy) (regions of cosh, arguments exchanged)", regs: expRegions(true), swapX: true},
		{name: "sin", vars: xy, expr: "mp.sin(" + z + ")", doc: "sin(x+iy) (regions of sinh, arguments exchanged)", regs: expRegions(true), swapX: true},
		{name: "log", vars: xy, expr: "mp.log(" + z + ")", doc: "log(x+iy), principal branch", regs: logRegions()},
		{name: "log10", vars: xy, expr: "mp.log(" + z + ")/mp.log(10)", doc: "log10(x+iy)", regs: logRegions()},
		{name: "log2", vars: xy, expr: "mp.log(" + z + ")/mp.log(2)", doc: "log2(x+iy)", regs: logRegions()},
		{name: "sqrt", vars: xy, expr: "mp.sqrt(" + z + ")", doc: "sqrt(x+iy), principal branch", regs: logRegions()},
		{name: "log1p", vars: xy, expr: "mp.log1p(" + z + ")", doc: "log(1+x+iy), principal branch", regs: log1pRegions(false)},
		{name: "expm1", vars: xy, expr: "mp.expm1(" + z + ")", doc: "exp(x+iy) - 1", regs: log1pRegions(true)},
		{name: "asinh", vars: xy, expr: "mp.asinh(" + z + ")", doc: "asinh(x+iy), principal branch", regs: catrigRegions()},
		{name: "asin", vars: xy, expr: "mp.asin(" + z + ")", doc: "asin(x+iy), principal branch", regs: catrigRegions()},
		{name: "acos", vars: xy, expr: "mp.acos(" + z + ")", doc: "acos(x+iy), principal branch", regs: catrigRegions()},
		{name: "acosh", vars: xy, expr: "mp.acosh(" + z + ")", doc: "acosh(x+iy), principal branch", regs: catrigRegions()},
		{name: "atanh", vars: xy, expr: "mp.atanh(" + z + ")", doc: "atanh(x+iy), principal branch", regs: catrigRegions(), precs: [2]uint{3700, 4000}},
		{name: "atan", vars: xy, expr: "mp.atan(" + z + ")", doc: "atan(x+iy), principal branch", regs: catrigRegions(), precs: [2]uint{3700, 4000}},
		{name: "pow", vars: abcd, expr: "mp.power(mp.mpc(a, b), mp.mpc(c, d))", doc: "(a+ib)^(c+id), principal branch", regs: powRegions()},
		{name: "tanh", vars: xy, expr: "mp.tanh(" + z + ")", doc: "tanh(x+iy)", regs: tanhRegions()},
		{name: "tan", vars: xy, expr: "mp.tan(" + z + ")", doc: "tan(x+iy) (regions of tanh, arguments exchanged)", regs: tanhRegions(), swapX: true},
		{name: "cot", vars: xy, expr: "mp.cot(" + z + ")", doc: "cot(x+iy) (regions of tanh, arguments exchanged)", regs: tanhRegions(), swapX: true},
	}
}

func (f fixture) prec() []uint {
	if f.precs[0] != 0 {
		return f.precs[:]
	}
	return []uint{prec1, prec2}
}

// bind returns x exactly as a big.Float, a signed zero as ±2^-4000.
func bind(x float64) *big.Float {
	if x == 0 {
		return new(big.Float).SetMantExp(big.NewFloat(math.Copysign(1, x)), -4000)
	}
	return new(big.Float).SetFloat64(x)
}

func split(v *big.Float) (float64, float64) {
	hi := mporacle.Float64(v)
	if math.IsInf(hi, 0) {
		return hi, 0
	}
	d := new(big.Float).SetPrec(prec2+64).Sub(v, new(big.Float).SetFloat64(hi))
	return hi, mporacle.Float64(d)
}

// agree reports whether two evaluations agree to 2^-80 relative.
func agree(a, b *big.Float) bool {
	if b.Sign() == 0 {
		return a.Sign() == 0
	}
	// Both far below the smallest subnormal with the same sign: both round
	// to the same signed zero, whatever their relative difference (a part
	// of the order of the ±2^-4000 that binds a signed zero).
	tiny := new(big.Float).SetMantExp(big.NewFloat(1), -1100)
	if a.Sign() == b.Sign() && new(big.Float).Abs(a).Cmp(tiny) < 0 && new(big.Float).Abs(b).Cmp(tiny) < 0 {
		return true
	}
	d := new(big.Float).SetPrec(prec2).Sub(a, b)
	d.Abs(d)
	t := new(big.Float).SetPrec(prec2).Abs(b)
	t.SetMantExp(t, -80)
	return d.Cmp(t) <= 0
}

type point struct {
	region string
	args   []float64
}

func (f fixture) points() []point {
	h := fnv.New64a()
	h.Write([]byte("go-numerics/special/cmplx:" + f.name))
	r := rand.New(rand.NewPCG(h.Sum64(), 0x5eed))
	seen := map[string]bool{}
	var pts []point
	for _, rg := range f.regs {
		for range rg.n {
			a := rg.gen(r)
			if f.swapX {
				a[0], a[1] = a[1], a[0]
			}
			key := rg.name + fmt.Sprint(a)
			if seen[key] {
				continue
			}
			seen[key] = true
			pts = append(pts, point{rg.name, a})
		}
	}
	return pts
}

func generate(f fixture) error {
	o, err := mporacle.Start()
	if err != nil {
		return err
	}
	defer o.Close()
	pts := f.points()
	var reqs []mporacle.Req
	for _, p := range pts {
		vars := map[string]*big.Float{}
		for i, n := range f.vars {
			vars[n] = bind(p.args[i])
		}
		for _, prec := range f.prec() {
			reqs = append(reqs,
				mporacle.Req{Expr: "mp.re(" + f.expr + ")", Prec: prec, Vars: vars},
				mporacle.Req{Expr: "mp.im(" + f.expr + ")", Prec: prec, Vars: vars})
		}
	}
	vals, _, err := o.Batch(reqs)
	if err != nil {
		return fmt.Errorf("%s: %w", f.name, err)
	}
	var body bytes.Buffer
	dropped := 0
	for i, p := range pts {
		v := vals[4*i : 4*i+4]
		if !agree(v[0], v[2]) || !agree(v[1], v[3]) {
			dropped++
			continue
		}
		reh, rel := split(v[2])
		imh, iml := split(v[3])
		cols := []string{p.region}
		for _, a := range p.args {
			cols = append(cols, mporacle.Repr(a))
		}
		for _, x := range []float64{reh, rel, imh, iml} {
			cols = append(cols, mporacle.Repr(x))
		}
		body.WriteString(strings.Join(cols, "\t") + "\n")
	}
	var plain bytes.Buffer
	fmt.Fprintf(&plain, "# c_%s: %s; %d argument(s); columns: region, args, re hi, re lo, im hi, im lo\n", f.name, f.doc, len(f.vars))
	fmt.Fprintf(&plain, "# oracle: mpmath %s at %d and %d bits (rows that disagree dropped: %d); signed zero arguments bound as +-2^-4000\n",
		mporacle.MpmathVersion, f.prec()[0], f.prec()[1], dropped)
	plain.Write(body.Bytes())
	log.Printf("c_%-6s %5d rows, dropped %d", f.name, len(pts)-dropped, dropped)
	return genout.WriteGzip("../cmplx/testdata/c_"+f.name+".tsv.gz", plain.Bytes())
}

// selectFixtures returns the fixtures named, in table order, or all of them
// when no name is given. A name that matches no fixture is an error: it would
// otherwise check nothing and exit 0.
func selectFixtures(all []fixture, names []string) ([]fixture, error) {
	if len(names) == 0 {
		return all, nil
	}
	want := map[string]bool{}
	for _, n := range names {
		want[n] = true
	}
	var run []fixture
	for _, f := range all {
		if want[f.name] {
			run = append(run, f)
			delete(want, f.name)
		}
	}
	for _, n := range names {
		if want[n] {
			return nil, fmt.Errorf("no fixture named %q", n)
		}
	}
	return run, nil
}

func main() {
	flag.Parse()
	run, err := selectFixtures(fixtures(), flag.Args())
	if err != nil {
		log.Fatal(err)
	}
	var wg sync.WaitGroup
	// One slot per fixture: no worker can block on a send before wg.Wait.
	errs := make(chan error, len(run))
	for _, f := range run {
		wg.Go(func() {
			if err := generate(f); err != nil {
				errs <- err
			}
		})
	}
	wg.Wait()
	close(errs)
	failed := false
	for err := range errs {
		log.Print(err)
		failed = true
	}
	if failed {
		os.Exit(1)
	}
}

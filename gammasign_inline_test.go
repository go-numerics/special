package special

import (
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

// gammaSignSwitch is GammaSign as it was before it was made inlinable: the
// oracle for the special values below.
func gammaSignSwitch(x float64) float64 {
	switch {
	case math.IsNaN(x) || math.IsInf(x, -1):
		return math.NaN()
	case x > 0:
		return 1
	case x == 0:
		return math.Copysign(1, x)
	case x == math.Trunc(x):
		return math.NaN()
	}
	return gammaSignNeg(x)
}

// sameSign reports whether a and b are both NaN or have the same bits.
func sameSign(a, b float64) bool {
	if math.IsNaN(a) || math.IsNaN(b) {
		return math.IsNaN(a) && math.IsNaN(b)
	}
	return math.Float64bits(a) == math.Float64bits(b)
}

// GammaSign and GammaSignTo agree with the previous switch on NaN, the
// infinities, both zeros, the poles, the neighbours of the poles, the largest
// and smallest magnitudes, and the most negative non-integers (every float64
// at or below -2^52 is an integer, so a pole).
func TestGammaSignSpecialValues(t *testing.T) {
	xs := []float64{
		math.NaN(), math.Inf(1), math.Inf(-1), 0, math.Copysign(0, -1),
		math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64,
		math.MaxFloat64, -math.MaxFloat64, 0.5, -0.5, 1, -1, -2, -3,
		-1e300, -(1 << 52), -(1 << 53), -(1 << 53) - 2,
	}
	// Spacing is 0.5 on [2^51, 2^52): only halves are representable there.
	nonIntegers := []float64{-(1 << 52) + 0.5, -(1 << 52) + 1.5, -(1 << 51) - 0.5, -(1 << 51) - 1.5}
	for _, x := range nonIntegers {
		if x == math.Trunc(x) {
			t.Fatalf("fixture %v rounded to an integer", x)
		}
	}
	xs = append(xs, nonIntegers...)
	for _, p := range []float64{-1, -2, -3, -170, -171, -1e6, -(1 << 51) - 1} {
		xs = append(xs, p, math.Nextafter(p, 0), math.Nextafter(p, math.Inf(-1)))
	}
	got := make([]float64, len(xs))
	GammaSignTo(got, xs)
	for i, x := range xs {
		want := gammaSignSwitch(x)
		if g := GammaSign(x); !sameSign(g, want) {
			t.Errorf("GammaSign(%v) = %v, want %v", x, g, want)
		}
		if !sameSign(got[i], want) {
			t.Errorf("GammaSignTo at %v = %v, want %v", x, got[i], want)
		}
	}
}

// GammaSign must stay inlinable: in a caller's loop the call costs as much as
// the work, and the scalar form was 1.24x SciPy's ufunc while it was not.
func TestGammaSignInlines(t *testing.T) {
	if testing.Short() {
		t.Skip("builds the package with -gcflags=-m")
	}
	// The budget holds only where math.Floor is a compiler intrinsic: on 386,
	// arm and riscv64 Floor inlines its whole body and GammaSign costs 200
	// (the switch it replaced cost 123 and did not inline anywhere either).
	if !floorIntrinsic[runtime.GOARCH] {
		t.Skipf("math.Floor is not an intrinsic on %s, so GammaSign cannot fit the inline budget", runtime.GOARCH)
	}
	// The toolchain under test, not whichever go comes first on PATH.
	goBin := filepath.Join(runtime.GOROOT(), "bin", "go")
	if _, err := os.Stat(goBin); err != nil {
		t.Skipf("no go command beside this test binary's GOROOT: %v", err)
	}
	out, err := exec.Command(goBin, "build", "-gcflags=-m", ".").CombinedOutput()
	if err != nil {
		t.Fatalf("go build -gcflags=-m: %v\n%s", err, out)
	}
	inlinable := false
	for _, l := range strings.Split(string(out), "\n") {
		if strings.HasSuffix(l, ": can inline GammaSign") || strings.Contains(l, ": can inline GammaSign with ") {
			inlinable = true
		}
	}
	if !inlinable {
		t.Fatalf("GammaSign is no longer inlinable; the compiler said:\n%s", grepLines(string(out), "GammaSign"))
	}
}

// floorIntrinsic lists the GOARCH values on which the compiler lowers
// math.Floor to an instruction, measured with -gcflags=-m=2 and CI.
var floorIntrinsic = map[string]bool{
	"amd64": true, "arm64": true, "ppc64": true, "ppc64le": true,
	"s390x": true, "loong64": true,
}

// grepLines returns the lines of s that contain sub.
func grepLines(s, sub string) string {
	var b strings.Builder
	for _, l := range strings.Split(s, "\n") {
		if strings.Contains(l, sub) {
			b.WriteString(l)
			b.WriteByte('\n')
		}
	}
	return b.String()
}

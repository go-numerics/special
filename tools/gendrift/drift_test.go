package gendrift

import (
	"bytes"
	"flag"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/go-numerics/special/tools/internal/genout"
)

var mpmath = flag.Bool("mpmath", false, "also run the generators that need mpmath (uv must be on PATH; its absence is a failure)")

const (
	root  = "../.." // the special module, from tools/gendrift
	tools = ".."    // the tools module
)

// stdoutGen is a generator that prints one file on its standard output.
type stdoutGen struct {
	cmd  []string // run in root
	file string   // relative to root
}

// Generators without mpmath: run in every lane that runs the tools tests.
var pureGo = []stdoutGen{
	{[]string{"go", "run", "./testdata/gen/kvdebye"}, "zz_kvDebye_coeffs.go"},
	{[]string{"go", "run", "./testdata/gen/kvtemme"}, "zz_kvTemme_coeffs.go"},
	{[]string{"go", "run", "./testdata/gen/fitgo", "temme-sum"}, "zz_igamTemmeSum_gen.go"},
}

// Generators of the tools module without mpmath that write into the
// repository; -check makes them compare instead (tools/internal/genout).
var pureGoCheck = [][]string{
	{"go", "run", "./genddtable", "-check"}, // dd/zz_exptable.go, dd/zz_logtable.go
}

func uvPython(script string, args ...string) []string {
	return append([]string{"uv", "run", "-q", "--with", "mpmath==1.4.1", "python", script}, args...)
}

// Generators that print their file and take function values from mpmath.
var mpmathStdout = func() []stdoutGen {
	g := []stdoutGen{
		{[]string{"go", "run", "./testdata/gen/fitgo", "ellip-oct"}, "zz_ellipOct_coeffs.go"},
		{[]string{"go", "run", "./testdata/gen/fitgo", "bessel-cells"}, "zz_besselCells_coeffs.go"},
		{[]string{"go", "run", "./testdata/gen/fitgo", "lgamma-oct"}, "zz_lgammaOct_coeffs.go"},
		{[]string{"go", "run", "./testdata/gen/fitgo", "gamma-rel"}, "zz_gammaRel_coeffs.go"},
		{uvPython("testdata/gen/fam_bessel.py", "tables"), "bessel_tables.go"},
	}
	for _, n := range []string{"besselI0eOct", "besselI1eOct", "besselK0eOct", "besselK1eOct"} {
		g = append(g, stdoutGen{[]string{"go", "run", "./testdata/gen/fitgo", "octaves", n}, "zz_" + n + "_coeffs.go"})
	}
	for _, n := range []string{
		"cosPiPieces", "digamma1pPieces", "ellipDPieces", "ellipELogPieces",
		"ellipEPieces", "ellipKLogPieces", "ellipKPieces", "erfSmallPieces",
		"erfcxTailPieces", "gamma1pPieces", "sinPiPieces", "zetaPieces",
		"zetaTailPieces",
	} {
		g = append(g, stdoutGen{uvPython("testdata/gen/fit.py", n), "zz_" + n + "_coeffs.go"})
	}
	return g
}()

// Generators of the tools module that write into the repository; -check
// makes them compare instead (tools/internal/genout).
var mpmathCheck = [][]string{
	{"go", "run", "./genkernel", "-check"},
	{"go", "run", "./gentrig", "-check"},
	{"go", "run", "./genfit", "-check"},
	{"go", "run", "./gencomplex", "-check"}, // cmplx/testdata/c_*.tsv.gz, compared decompressed
}

// run runs argv in dir with GOWORK=off and returns its standard output, or
// fails the test with its standard error.
func run(t *testing.T, dir string, argv []string) []byte {
	t.Helper()
	cmd := exec.Command(argv[0], argv[1:]...)
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "GOWORK=off")
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("%s: %v\n%s", strings.Join(argv, " "), err, stderr.Bytes())
	}
	return stdout.Bytes()
}

func checkStdout(t *testing.T, gens []stdoutGen) {
	for _, g := range gens {
		t.Run(g.file, func(t *testing.T) {
			t.Parallel()
			out := run(t, root, g.cmd)
			if err := genout.Compare(filepath.Join(root, g.file), out); err != nil {
				t.Fatalf("%v\nregenerate (from the module root): %s > %s", err, strings.Join(g.cmd, " "), g.file)
			}
		})
	}
}

// TestPureGoGeneratorsUpToDate fails when a file written by a generator that
// needs no mpmath differs from what that generator prints now.
func TestPureGoGeneratorsUpToDate(t *testing.T) {
	checkStdout(t, pureGo)
	checkInPlace(t, pureGoCheck)
}

// checkInPlace runs each -check generator in the tools module; a non-zero
// exit (a drifted or missing file) fails the subtest with its stderr.
func checkInPlace(t *testing.T, cmds [][]string) {
	for _, argv := range cmds {
		t.Run(argv[2], func(t *testing.T) {
			t.Parallel()
			run(t, tools, argv)
		})
	}
}

// TestMpmathGeneratorsUpToDate does the same for the generators that take
// their values from mpmath through uv. It runs only under -mpmath, and then
// a missing uv is a failure, not a skip: the CI job that sets the flag
// exists to run these.
func TestMpmathGeneratorsUpToDate(t *testing.T) {
	if !*mpmath {
		t.Skip("needs mpmath: go -C tools test -count=1 ./gendrift -args -mpmath")
	}
	if _, err := exec.LookPath("uv"); err != nil {
		t.Fatalf("-mpmath set but uv is not on PATH: %v", err)
	}
	checkStdout(t, mpmathStdout)
	checkInPlace(t, mpmathCheck)
}

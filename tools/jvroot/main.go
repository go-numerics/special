// Command jvroot judges Jv results against mpmath. It reads "v x y" lines and
// prints, per line, the error of y in ulps of the exact value and that value
// rounded to float64 (besselj at
// prec bits, 600 by default: x up to 1e15 needs about 50 bits for the
// reduction of x - (v/2 + 1/4)π alone). Summary on stderr: the maximum.
package main

import (
	"bufio"
	"fmt"
	"io"
	"math"
	"math/big"
	"os"
	"strconv"
	"strings"

	"github.com/go-numerics/special/tools/internal/mporacle"
)

func main() { os.Exit(run(os.Stdin, os.Stdout, os.Stderr, mporacle.Start, 600)) }

// ulpOf returns the spacing of float64 around r (r nonzero, finite).
func ulpOf(r float64) float64 {
	r = math.Abs(r)
	return math.Nextafter(r, math.Inf(1)) - r
}

func run(in io.Reader, out, errw io.Writer, start func() (*mporacle.Oracle, error), prec uint) int {
	o, err := start()
	if err != nil {
		fmt.Fprintln(errw, err)
		return 1
	}
	defer o.Close()
	sc := bufio.NewScanner(in)
	worst := 0.0
	for sc.Scan() {
		fs := strings.Fields(sc.Text())
		if len(fs) != 3 {
			continue
		}
		v, _ := strconv.ParseFloat(fs[0], 64)
		x, _ := strconv.ParseFloat(fs[1], 64)
		y, _ := strconv.ParseFloat(fs[2], 64)
		ref := o.Eval(prec, "mpmath.besselj(v, x)", map[string]*big.Float{
			"v": new(big.Float).SetFloat64(v), "x": new(big.Float).SetFloat64(x)})
		r64 := mporacle.Float64(ref)
		if r64 == 0 {
			fmt.Fprintln(out, sc.Text(), "zero")
			continue
		}
		d := new(big.Float).SetPrec(prec).Sub(new(big.Float).SetFloat64(y), ref)
		d.Quo(d, new(big.Float).SetFloat64(ulpOf(r64)))
		u, _ := d.Float64()
		fmt.Fprintln(out, sc.Text(), strconv.FormatFloat(u, 'g', 4, 64), strconv.FormatFloat(r64, 'g', -1, 64))
		if m := math.Abs(u); m > worst || math.IsNaN(m) {
			worst = m
		}
	}
	fmt.Fprintf(errw, "max: %g\n", worst)
	return 0
}

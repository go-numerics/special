// Command ibetasweep prints "fn a b p y" lines (shortest round-trip floats)
// for BetaIncInv / BetaIncCInv over a log grid of small shape parameters and
// of probabilities, for tools/ibetaroot to judge against mpmath.
package main

import (
	"bufio"
	"fmt"
	"math"
	"os"
	"strconv"

	"github.com/go-numerics/special"
)

func f(x float64) string { return strconv.FormatFloat(x, 'g', -1, 64) }

func main() {
	w := bufio.NewWriter(os.Stdout)
	defer w.Flush()
	var shapes []float64
	for e := -8.0; e <= -3; e += 0.5 {
		shapes = append(shapes, math.Pow(10, e))
	}
	var ps []float64
	for e := -300.0; e <= 0; e += 12.5 {
		if p := math.Pow(10, e); p < 1 {
			ps = append(ps, p)
		}
	}
	ps = append(ps, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1-1e-9, 1-1e-15)
	for _, a := range shapes {
		for _, b := range shapes {
			// Probabilities that have a root: images of log-spaced x.
			var xs []float64
			for e := -320.0; e < 0; e += 10 {
				xs = append(xs, math.Pow(10, e))
			}
			xs = append(xs, 0.1, 0.5, 0.9, 1-1e-6, 1-1e-12)
			ps2 := append([]float64(nil), ps...)
			for _, x := range xs {
				ps2 = append(ps2, special.BetaInc(a, b, x), special.BetaIncC(a, b, x))
			}
			for _, p := range ps2 {
				if !(p > 0 && p < 1) {
					continue
				}
				fmt.Fprintln(w, "p", f(a), f(b), f(p), f(special.BetaIncInv(a, b, p)))
				fmt.Fprintln(w, "q", f(a), f(b), f(p), f(special.BetaIncCInv(a, b, p)))
			}
		}
	}
}

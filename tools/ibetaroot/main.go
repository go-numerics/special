// Command ibetaroot judges BetaIncInv / BetaIncCInv results against mpmath.
// It reads "fn a b p y" lines (fn p: I_y(a,b) = p; fn q: 1 - I_y(a,b) = p)
// and prints, per line, the root's signed distance from y in ulps of y,
// measured by linearising the regularised incomplete beta between y and its
// float neighbours at 1500 bits (no root finder: the oracle only evaluates).
// A result outside [0, 1], NaN, or an underflowed 0 / overflowed 1 is
// reported as such. Summary on stderr: the maximum |ulps| per class.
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

const expr = `(lambda I: (lambda d: d/(I(yh)-I(y)) if d >= 0 else d/(I(y)-I(yl)))(%s))(lambda t: mpmath.betainc(a,b,0,t,regularized=True))`

func bf(x float64) *big.Float { return new(big.Float).SetPrec(64).SetFloat64(x) }

func main() { os.Exit(run(os.Stdin, os.Stdout, os.Stderr, mporacle.Start)) }

func run(in io.Reader, out, errw io.Writer, start func() (*mporacle.Oracle, error)) int {
	o, err := start()
	if err != nil {
		fmt.Fprintln(errw, err)
		return 1
	}
	defer o.Close()
	sc := bufio.NewScanner(in)
	worst := map[string]float64{}
	for sc.Scan() {
		fs := strings.Fields(sc.Text())
		if len(fs) != 5 {
			continue
		}
		v := make([]float64, 4)
		for i := range v {
			v[i], _ = strconv.ParseFloat(fs[i+1], 64)
		}
		a, b, p, y := v[0], v[1], v[2], v[3]
		class := ""
		switch {
		case math.IsNaN(y) || y < 0 || y > 1:
			class = "INVALID"
		case y == 0:
			class = "zero"
		case y == 1:
			class = "one"
		}
		if class == "INVALID" {
			fmt.Fprintln(out, sc.Text(), class)
			worst[class]++
			continue
		}
		target := "p-I(y)"
		if fs[0] == "q" {
			target = "(1-p)-I(y)"
		}
		if class == "zero" || class == "one" {
			// 0 is right iff the root is below half the smallest subnormal,
			// i.e. I(2^-1075) >= T; 1 iff it is above 1 - 2^-54, i.e.
			// I(1-2^-54) <= T.
			T := strings.TrimSuffix(strings.TrimPrefix(target, "("), "-I(y)")
			T = strings.TrimSuffix(T, ")")
			e := "mpmath.betainc(a,b,0,mpf(2)**-1075,regularized=True)-(" + T + ")"
			if class == "one" {
				e = "(" + T + ")-mpmath.betainc(a,b,0,1-mpf(2)**-54,regularized=True)"
			}
			d := mporacle.Float64(o.Eval(1500, e, map[string]*big.Float{"a": bf(a), "b": bf(b), "p": bf(p)}))
			verdict := "ok"
			if d < 0 {
				verdict = "WRONG"
				worst[class+" WRONG"]++
			}
			fmt.Fprintln(out, sc.Text(), class, verdict)
			worst[class]++
			continue
		}
		vars := map[string]*big.Float{
			"a": bf(a), "b": bf(b), "p": bf(p), "y": bf(y),
			"yl": bf(math.Nextafter(y, 0)), "yh": bf(math.Nextafter(y, 1)),
		}
		u := mporacle.Float64(o.Eval(1500, fmt.Sprintf(expr, target), vars))
		fmt.Fprintln(out, sc.Text(), strconv.FormatFloat(u, 'g', 4, 64))
		if m := math.Abs(u); m > worst["ulp"] || math.IsNaN(m) {
			worst["ulp"] = m
		}
	}
	for k, w := range worst {
		fmt.Fprintf(errw, "%s: %g\n", k, w)
	}
	return 0
}

// Command jvsweep prints "v x y" lines (shortest round-trip floats) for
// Jv(v, x) over a log grid of x in [1e6, 1e15] and a set of orders, with
// jitter so that x is not always a round number; tools/jvroot judges them.
package main

import (
	"bufio"
	"fmt"
	"math"
	"math/big"
	"math/rand/v2"
	"os"
	"strconv"

	"github.com/go-numerics/special"
)

var pi, _ = new(big.Float).SetPrec(300).SetString("3.14159265358979323846264338327950288419716939937510582097494459230781640628620899862803482534211706798214808651")

func f(x float64) string { return strconv.FormatFloat(x, 'g', -1, 64) }

func main() {
	w := bufio.NewWriter(os.Stdout)
	defer w.Flush()
	r := rand.New(rand.NewPCG(1, 2))
	for _, v := range []float64{0, 0.3, 1, 2.7, 10, 50} {
		for e := 6.0; e <= 15; e += 0.25 {
			for k := 0; k < 4; k++ {
				x := math.Floor(math.Pow(10, e+r.Float64()*0.25) * (1 + r.Float64()))
				if k == 0 {
					x = math.Pow(10, e)
				}
				fmt.Fprintln(w, f(v), f(x), f(special.Jv(v, x)))
			}
		}
		// next to zeros: McMahon's j ~ b - (4v²-1)/(8b), b = (k + v/2 - 1/4)π,
		// good to 1/b³, far below the spacing of x; the floats around it
		for e := 6.0; e <= 15; e += 0.5 {
			k := math.Floor(math.Pow(10, e) / math.Pi)
			bb := new(big.Float).SetPrec(300).Mul(big.NewFloat(k+v/2-0.25).SetPrec(300), pi)
			z := new(big.Float).SetPrec(300).Quo(big.NewFloat(4*v*v-1).SetPrec(300), new(big.Float).SetPrec(300).Mul(big.NewFloat(8).SetPrec(300), bb))
			x0, _ := z.Sub(bb, z).Float64()
			x := x0
			for i := 0; i < 3; i++ {
				fmt.Fprintln(w, f(v), f(x), f(special.Jv(v, x)))
				x = math.Nextafter(x, 0)
			}
			x = math.Nextafter(x0, math.Inf(1))
			for i := 0; i < 3; i++ {
				fmt.Fprintln(w, f(v), f(x), f(special.Jv(v, x)))
				x = math.Nextafter(x, math.Inf(1))
			}
		}
	}
}

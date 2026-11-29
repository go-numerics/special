package nd

import (
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/go-ndarray/ndarray"
	"github.com/go-numerics/special"
)

// TestHurwitzZetaNegQBounded: nd.HurwitzZeta on q = -1e9 - 0.5 and its
// neighbours returns promptly (it used to sum 1e9 terms into a 40 GB slice
// per element) with the scalar's values.
func TestHurwitzZetaNegQBounded(t *testing.T) {
	s := []float64{2, 3, 2, 5}
	q := []float64{-1e9 - 0.5, -1e9 - 0.5, -0x1p51 - 0.5, -123456789.75}
	a := arr(t, s, len(s))
	b := arr(t, q, len(q))
	var out *ndarray.Array
	var err error
	done := make(chan struct{})
	go func() {
		defer close(done)
		out, err = HurwitzZeta(a, b)
	}()
	select {
	case <-done:
	case <-time.After(500 * time.Millisecond):
		// the abandoned call keeps allocating (the defect): end the process
		fmt.Fprintln(os.Stderr, "--- FAIL: TestHurwitzZetaNegQBounded: nd.HurwitzZeta did not return within 500ms\nFAIL")
		os.Exit(1)
	}
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range data(t, out) {
		if want := special.HurwitzZeta(s[i], q[i]); !same(v, want) {
			t.Errorf("nd.HurwitzZeta(%g, %g) = %v, special.HurwitzZeta = %v", s[i], q[i], v, want)
		}
	}
}

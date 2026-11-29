package special

import "testing"

// The file name sorts before every other test file on purpose: go test runs
// the tests in file order, and when the guard line of jvHalfFast is deleted
// (mutsweep -mutate delete) an order-of-magnitude-wrong call panics in
// hankelNextDD inside whichever accuracy test runs first. A panic ends the
// process, so mutsweep would read the mutant as caught by luck. This test runs
// first and fails by an assertion (a panic is reported as a value by
// jvHalfTry), which is what holds the guard.
func TestJvHalfFastGuardFirst(t *testing.T) {
	for _, c := range []struct{ v, x float64 }{
		{0.25, 5}, {-0.75, 5}, {41.5, 30}, {-100.5, 1e8}, {2.5, 0.5}, {0.5, 0x1p501},
	} {
		if ok, panicked := jvHalfTry(c.v, c.x); ok || panicked {
			t.Errorf("jvHalfFast(%v, %v): ok=%v panicked=%v; it must decline", c.v, c.x, ok, panicked)
		}
	}
}

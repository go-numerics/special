package special

import "testing"

var hurwitzSink float64

// BenchmarkHurwitzNegQ times the two branches at the switch: the direct sum
// at m = hurwitzDirectMax and the O(1) formula, which sets the crossover.
func BenchmarkHurwitzNegQ(b *testing.B) {
	for _, c := range []struct {
		name string
		m    float64
		far  bool
	}{{"direct/m=256", 256, false}, {"direct/m=2048", 2048, false}, {"far/m=256", 256, true}, {"far/m=2048", 2048, true}, {"far/m=1e9", 1e9, true}} {
		q := -c.m + 0.3
		b.Run(c.name, func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				var h scaled
				if c.far {
					h = hurwitzNegFar(3, q, c.m, true)
				} else {
					h = hurwitzDirect(3, q)
				}
				hurwitzSink = h.m.Hi
			}
		})
	}
}

package special

import "testing"

var hurwitzABSink float64

// BenchmarkHurwitzZetaAB uses only the public function, so that the same file
// builds on the commit before the q < 0 bound (abbench main vs branch).
func BenchmarkHurwitzZetaAB(b *testing.B) {
	for _, c := range []struct {
		name string
		s, q float64
	}{
		{"pos/s=1.5,q=0.1", 1.5, 0.1}, {"pos/s=3,q=2.5", 3, 2.5}, {"pos/s=20,q=7.3", 20, 7.3},
		{"pos/s=64,q=0.5", 64, 0.5}, {"pos/s=200,q=1.5", 200, 1.5},
		{"neg/s=3,q=-0.5", 3, -0.5}, {"neg/s=2,q=-5.3", 2, -5.3}, {"neg/s=3,q=-50.3", 3, -50.3},
		{"neg/s=4,q=-255.3", 4, -255.3},
	} {
		b.Run(c.name, func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				hurwitzABSink = HurwitzZeta(c.s, c.q)
			}
		})
	}
}

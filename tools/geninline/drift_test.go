package main

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

// TestZZInlineUpToDate fails when the committed zz_inline.go differs from
// what this generator produces from the package's current sources, so a
// change to a scalar function (or to the generator) cannot be merged
// without regenerating.
func TestZZInlineUpToDate(t *testing.T) {
	const pkgDir = "../.." // the special package, from tools/geninline
	want := generate(pkgDir)
	got, err := os.ReadFile(filepath.Join(pkgDir, outName))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("zz_inline.go is stale: run go -C tools run ./geninline\n%s", firstDiff(got, want))
	}
}

// firstDiff names the first line where the committed file differs from the
// generated one.
func firstDiff(got, want []byte) string {
	g, w := bytes.Split(got, []byte("\n")), bytes.Split(want, []byte("\n"))
	for i := 0; i < len(g) || i < len(w); i++ {
		var a, b []byte
		if i < len(g) {
			a = g[i]
		}
		if i < len(w) {
			b = w[i]
		}
		if !bytes.Equal(a, b) {
			return fmt.Sprintf("first difference at line %d:\n  committed: %s\n  generated: %s", i+1, a, b)
		}
	}
	return "files differ"
}

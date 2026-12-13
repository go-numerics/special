// Package genout writes the output of the table generators under tools/, or,
// with -check, compares it with the committed file instead of writing it.
//
// The check mode is what tools/gendrift runs: a generator that writes into
// the repository cannot be run by a test without overwriting the working
// tree, so it is asked to compare instead, and exits 1 naming the first line
// that differs.
package genout

import (
	"bytes"
	"flag"
	"fmt"
	"os"
)

var check = flag.Bool("check", false, "compare the generated output with the committed file instead of writing it; exit 1 if they differ")

// Write writes src to path, or, under -check, returns an error naming the
// first line where the file at path differs from src. Its caller calls
// flag.Parse first.
func Write(path string, src []byte) error {
	if !*check {
		return os.WriteFile(path, src, 0o644)
	}
	return Compare(path, src)
}

// Compare returns nil if the file at path holds exactly src, and otherwise an
// error naming path and the first line that differs.
func Compare(path string, src []byte) error {
	got, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if bytes.Equal(got, src) {
		return nil
	}
	return fmt.Errorf("%s is stale: %s", path, FirstDiff(got, src))
}

// FirstDiff names the first line where committed differs from generated.
func FirstDiff(committed, generated []byte) string {
	c, g := bytes.Split(committed, []byte("\n")), bytes.Split(generated, []byte("\n"))
	for i := 0; i < len(c) || i < len(g); i++ {
		var a, b []byte
		if i < len(c) {
			a = c[i]
		}
		if i < len(g) {
			b = g[i]
		}
		if !bytes.Equal(a, b) {
			return fmt.Sprintf("first difference at line %d:\n  committed: %q\n  generated: %q", i+1, a, b)
		}
	}
	return "files differ"
}

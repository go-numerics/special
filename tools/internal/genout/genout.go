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
	"compress/gzip"
	"flag"
	"fmt"
	"io"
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

// maxGzip bounds what CompareGzip decompresses: the largest committed fixture
// is well under 10 MiB once decompressed, and a file that inflates past this
// is refused rather than read into memory.
const maxGzip = 64 << 20

// WriteGzip writes plain gzip-compressed (best compression) to path, or,
// under -check, compares plain with the DECOMPRESSED content of the file at
// path: the compressed bytes may change with the Go release that wrote them,
// the content may not.
func WriteGzip(path string, plain []byte) error {
	if *check {
		return CompareGzip(path, plain)
	}
	// No error to handle: BestCompression is a valid level, and a gzip.Writer
	// fails only when its destination does, which a bytes.Buffer never does.
	var out bytes.Buffer
	gz, _ := gzip.NewWriterLevel(&out, gzip.BestCompression)
	gz.Write(plain)
	gz.Close()
	return os.WriteFile(path, out.Bytes(), 0o644)
}

// CompareGzip is Compare for a gzip file: nil if the file at path
// decompresses to exactly plain, otherwise an error naming path and the first
// line that differs. A file that decompresses past maxGzip is refused.
func CompareGzip(path string, plain []byte) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	zr, err := gzip.NewReader(f)
	if err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	got, err := io.ReadAll(io.LimitReader(zr, maxGzip+1))
	if err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	if len(got) > maxGzip {
		return fmt.Errorf("%s decompresses past %d bytes; refused", path, maxGzip)
	}
	if bytes.Equal(got, plain) {
		return nil
	}
	return fmt.Errorf("%s is stale: %s", path, FirstDiff(got, plain))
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
			return fmt.Sprintf("first difference at line %d:\n  committed: %q\n  generated: %q", i+1, clip(a), clip(b))
		}
	}
	return "files differ"
}

// maxQuote bounds each line FirstDiff quotes: a line of a binary or
// runaway file can be megabytes long, and the message only has to point.
const maxQuote = 200

func clip(line []byte) string {
	n := min(len(line), maxQuote)
	if n == len(line) {
		return string(line)
	}
	return fmt.Sprintf("%s... (%d bytes)", line[:n], len(line))
}

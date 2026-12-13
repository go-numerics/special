package genout

import (
	"bytes"
	"compress/gzip"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func setCheck(t *testing.T, v bool) {
	t.Helper()
	old := *check
	*check = v
	t.Cleanup(func() { *check = old })
}

func TestWriteWritesWithoutCheck(t *testing.T) {
	setCheck(t, false)
	p := filepath.Join(t.TempDir(), "zz.go")
	if err := os.WriteFile(p, []byte("old\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := Write(p, []byte("new\n")); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != "new\n" {
		t.Fatalf("file holds %q, want %q", got, "new\n")
	}
}

// Under -check, Write must report the difference and leave the file alone.
func TestWriteComparesUnderCheck(t *testing.T) {
	setCheck(t, true)
	p := filepath.Join(t.TempDir(), "zz.go")
	if err := os.WriteFile(p, []byte("old\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	err := Write(p, []byte("new\n"))
	if err == nil || !strings.Contains(err.Error(), "is stale") {
		t.Fatalf("Write under -check = %v, want a stale error", err)
	}
	got, rerr := os.ReadFile(p)
	if rerr != nil {
		t.Fatal(rerr)
	}
	if string(got) != "old\n" {
		t.Fatalf("Write under -check changed the file to %q", got)
	}
	if err := Write(p, []byte("old\n")); err != nil {
		t.Fatalf("Write under -check of identical content = %v, want nil", err)
	}
}

func TestCompareMissingFile(t *testing.T) {
	err := Compare(filepath.Join(t.TempDir(), "absent.go"), []byte("x\n"))
	if !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("Compare of a missing file = %v, want fs.ErrNotExist", err)
	}
}

// An empty generated output against an empty file is equal; against a
// missing file it is still an error (the read refusal must not be skipped).
func TestCompareEmpty(t *testing.T) {
	p := filepath.Join(t.TempDir(), "empty.go")
	if err := os.WriteFile(p, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := Compare(p, nil); err != nil {
		t.Fatalf("Compare(empty, empty) = %v, want nil", err)
	}
	if err := Compare(p+".absent", nil); err == nil {
		t.Fatal("Compare(missing, empty) = nil, want an error")
	}
}

func TestCompareNamesPathAndLine(t *testing.T) {
	p := filepath.Join(t.TempDir(), "zz.go")
	if err := os.WriteFile(p, []byte("a\nb\nc\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	err := Compare(p, []byte("a\nB\nc\n"))
	if err == nil {
		t.Fatal("Compare of differing content = nil")
	}
	for _, want := range []string{p, "is stale", "line 2", `"b"`, `"B"`} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q lacks %q", err, want)
		}
	}
}

func TestWriteGzipRoundTrip(t *testing.T) {
	p := filepath.Join(t.TempDir(), "c.tsv.gz")
	setCheck(t, false)
	if err := WriteGzip(p, []byte("a\nb\n")); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	if len(raw) < 2 || raw[0] != 0x1f || raw[1] != 0x8b {
		t.Fatalf("WriteGzip wrote %q, not a gzip stream", raw)
	}
	setCheck(t, true)
	if err := WriteGzip(p, []byte("a\nb\n")); err != nil {
		t.Fatalf("WriteGzip under -check of the same content = %v, want nil", err)
	}
	err = WriteGzip(p, []byte("a\nB\n"))
	if err == nil || !strings.Contains(err.Error(), "is stale") || !strings.Contains(err.Error(), "line 2") {
		t.Fatalf("WriteGzip under -check of other content = %v, want stale at line 2", err)
	}
	after, rerr := os.ReadFile(p)
	if rerr != nil {
		t.Fatal(rerr)
	}
	if !bytes.Equal(after, raw) {
		t.Fatal("WriteGzip under -check changed the file")
	}
}

// compareGzipNoPanic calls CompareGzip and turns a panic into a failure that
// names it: a refusal that panics instead of returning an error is a defect,
// not a refusal.
func compareGzipNoPanic(t *testing.T, path string, plain []byte) (err error) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("CompareGzip(%s) panicked instead of returning an error: %v", path, r)
		}
	}()
	return CompareGzip(path, plain)
}

func TestCompareGzipRefusals(t *testing.T) {
	dir := t.TempDir()
	if err := CompareGzip(filepath.Join(dir, "absent.gz"), nil); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("missing file: %v, want fs.ErrNotExist", err)
	}
	plain := filepath.Join(dir, "plain.gz")
	// Longer than the 10-byte gzip header, so the magic is what is refused.
	text := []byte("a plain text file, not a gzip stream\n")
	if err := os.WriteFile(plain, text, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := compareGzipNoPanic(t, plain, text); !errors.Is(err, gzip.ErrHeader) {
		t.Fatalf("non-gzip file: %v, want gzip.ErrHeader", err)
	}
	// A truncated stream: the header reads, the body does not.
	var full bytes.Buffer
	zw := gzip.NewWriter(&full)
	zw.Write(bytes.Repeat([]byte("row\n"), 1000))
	zw.Close()
	trunc := filepath.Join(dir, "trunc.gz")
	if err := os.WriteFile(trunc, full.Bytes()[:full.Len()/2], 0o644); err != nil {
		t.Fatal(err)
	}
	if err := CompareGzip(trunc, bytes.Repeat([]byte("row\n"), 1000)); err == nil || strings.Contains(err.Error(), "is stale") {
		t.Fatalf("truncated stream: %v, want a read error", err)
	}
}

// A file that inflates past maxGzip is refused, and the refusal reads at most
// maxGzip+1 bytes of it (the content would otherwise be compared and called
// equal or stale).
func TestCompareGzipRefusesABomb(t *testing.T) {
	var bomb bytes.Buffer
	zw, _ := gzip.NewWriterLevel(&bomb, gzip.BestCompression)
	zeros := make([]byte, 1<<20)
	for range maxGzip/len(zeros) + 1 {
		zw.Write(zeros)
	}
	zw.Close()
	p := filepath.Join(t.TempDir(), "bomb.gz")
	if err := os.WriteFile(p, bomb.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	same := make([]byte, maxGzip+len(zeros))
	err := CompareGzip(p, same)
	if err == nil || !strings.Contains(err.Error(), "refused") {
		t.Fatalf("CompareGzip of a %d-byte inflation = %v, want a refusal", len(same), err)
	}
}

func TestFirstDiff(t *testing.T) {
	for _, tc := range []struct {
		name, committed, generated, want string
	}{
		{"first line", "x\ny\n", "z\ny\n", "line 1:"},
		{"later line", "x\ny\n", "x\nz\n", "line 2:"},
		{"generated longer", "x\n", "x\ny\n", "line 2:"},
		{"committed longer", "x\ny\n", "x\n", "line 2:"},
		{"equal", "x\n", "x\n", "files differ"},
		{"long line clipped", strings.Repeat("a", maxQuote+1), "b", `"` + strings.Repeat("a", maxQuote) + `... (201 bytes)"`},
		{"line at the bound kept", strings.Repeat("a", maxQuote), "b", `"` + strings.Repeat("a", maxQuote) + `"`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := FirstDiff([]byte(tc.committed), []byte(tc.generated))
			if !strings.Contains(got, tc.want) {
				t.Fatalf("FirstDiff = %q, want it to contain %q", got, tc.want)
			}
		})
	}
}

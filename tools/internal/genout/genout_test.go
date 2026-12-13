package genout

import (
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

func TestFirstDiff(t *testing.T) {
	for _, tc := range []struct {
		name, committed, generated, want string
	}{
		{"first line", "x\ny\n", "z\ny\n", "line 1:"},
		{"later line", "x\ny\n", "x\nz\n", "line 2:"},
		{"generated longer", "x\n", "x\ny\n", "line 2:"},
		{"committed longer", "x\ny\n", "x\n", "line 2:"},
		{"equal", "x\n", "x\n", "files differ"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := FirstDiff([]byte(tc.committed), []byte(tc.generated))
			if !strings.Contains(got, tc.want) {
				t.Fatalf("FirstDiff = %q, want it to contain %q", got, tc.want)
			}
		})
	}
}

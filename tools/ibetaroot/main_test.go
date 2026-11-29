package main

import (
	"bytes"
	"errors"
	"strings"
	"testing"

	"github.com/go-numerics/special/tools/internal/mporacle"
)

func TestStartFailure(t *testing.T) {
	var out, errw bytes.Buffer
	boom := func() (*mporacle.Oracle, error) { return nil, errors.New("no oracle") }
	if code := run(strings.NewReader(""), &out, &errw, boom); code != 1 || !strings.Contains(errw.String(), "no oracle") {
		t.Fatalf("code %d, stderr %q", code, errw.String())
	}
}

// I_x(1, 1) = x and I_x(1/2, 1) = sqrt(x): the root of 0.25 is 0.25 exactly
// (0 ulp); a result off it reads as a nonzero offset.
func TestJudgement(t *testing.T) {
	in := strings.Join([]string{
		"p 1 1 0.25 0.25",
		"q 1 1 0.75 0.25",
		"p 1 1 0.25 0.2500000000000001",
		"p 1 1 0.25 NaN",
		"p 1 1 0.25 2",
		"p 1 1 0.25 0",
		"q 1 1 0.25 1",
		"p 0.5 1 1e-162 0",
		"p 1 1 0.25 1",
		"junk",
	}, "\n")
	var out, errw bytes.Buffer
	if code := run(strings.NewReader(in), &out, &errw, mporacle.Start); code != 0 {
		t.Fatalf("code %d: %s", code, errw.String())
	}
	got := strings.Split(strings.TrimSpace(out.String()), "\n")
	want := []string{
		"p 1 1 0.25 0.25 0",
		"q 1 1 0.75 0.25 0",
		"p 1 1 0.25 0.2500000000000001 ",
		"p 1 1 0.25 NaN INVALID",
		"p 1 1 0.25 2 INVALID",
		"p 1 1 0.25 0 zero WRONG",
		"q 1 1 0.25 1 one WRONG",
		"p 0.5 1 1e-162 0 zero ok",
		"p 1 1 0.25 1 one WRONG",
	}
	if len(got) != len(want) {
		t.Fatalf("got %d lines: %q", len(got), got)
	}
	for i, w := range want {
		if !strings.HasPrefix(got[i], w) {
			t.Errorf("line %d: %q, want prefix %q", i, got[i], w)
		}
	}
	// 0.2500000000000001 is 1 ulp-ish above 0.25: a nonzero, finite offset
	if strings.HasSuffix(got[2], " 0") {
		t.Errorf("a result off the root reads as exact: %q", got[2])
	}
	if !strings.Contains(errw.String(), "zero: 2") || !strings.Contains(errw.String(), "ulp:") {
		t.Errorf("summary %q", errw.String())
	}
}

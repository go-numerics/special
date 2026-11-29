package main

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
	"testing"

	"github.com/go-numerics/special/tools/internal/mporacle"
)

func TestStartFailure(t *testing.T) {
	var out, errw bytes.Buffer
	boom := func() (*mporacle.Oracle, error) { return nil, errors.New("no oracle") }
	if code := run(strings.NewReader(""), &out, &errw, boom, 200); code != 1 || !strings.Contains(errw.String(), "no oracle") {
		t.Fatalf("code %d, stderr %q", code, errw.String())
	}
}

// The reference of J_(1/2)(1) is read from a first run; the same value then
// reads 0 ulp, and its neighbours -1 and +1.
func TestJudgement(t *testing.T) {
	judge := func(y float64) (float64, float64, string) {
		var out, errw bytes.Buffer
		line := fmt.Sprintf("0.5 1 %s\njunk\n", strconv.FormatFloat(y, 'g', -1, 64))
		if code := run(strings.NewReader(line), &out, &errw, mporacle.Start, 200); code != 0 {
			t.Fatalf("code %d: %s", code, errw.String())
		}
		fs := strings.Fields(out.String())
		if len(fs) != 5 {
			t.Fatalf("output %q", out.String())
		}
		u, _ := strconv.ParseFloat(fs[3], 64)
		ref, _ := strconv.ParseFloat(fs[4], 64)
		return u, ref, errw.String()
	}
	_, ref, _ := judge(1)
	if math.Abs(ref-0.6713967071418031) > 1e-15 {
		t.Fatalf("reference %v", ref)
	}
	// the exact value is within half an ulp of ref; each neighbour is one
	// ulp further on its own side
	u0, _, sum := judge(ref)
	if math.Abs(u0) > 0.5 || !strings.HasPrefix(sum, "max: ") {
		t.Errorf("the float nearest the exact value: %v ulp, summary %q", u0, sum)
	}
	if u, _, _ := judge(math.Nextafter(ref, 1)); math.Abs(u-u0-1) > 1e-9 {
		t.Errorf("one ulp above: %v ulp, want %v", u, u0+1)
	}
	if u, _, _ := judge(math.Nextafter(ref, 0)); math.Abs(u-u0+1) > 1e-9 {
		t.Errorf("one ulp below: %v ulp, want %v", u, u0-1)
	}
}

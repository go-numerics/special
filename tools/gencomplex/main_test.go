package main

import (
	"slices"
	"strings"
	"testing"
)

func names(fs []fixture) []string {
	var out []string
	for _, f := range fs {
		out = append(out, f.name)
	}
	return out
}

func TestSelectFixtures(t *testing.T) {
	all := []fixture{{name: "a"}, {name: "b"}, {name: "c"}}
	for _, tc := range []struct {
		name string
		args []string
		want []string
	}{
		{"no name selects all", nil, []string{"a", "b", "c"}},
		{"one name selects only it", []string{"b"}, []string{"b"}},
		{"table order, duplicates once", []string{"c", "a", "c"}, []string{"a", "c"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := selectFixtures(all, tc.args)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(names(got), tc.want) {
				t.Fatalf("selectFixtures(%q) = %q, want %q", tc.args, names(got), tc.want)
			}
		})
	}
}

func TestSelectFixturesRefusesAnUnknownName(t *testing.T) {
	all := []fixture{{name: "a"}, {name: "b"}}
	got, err := selectFixtures(all, []string{"a", "zz"})
	if err == nil || !strings.Contains(err.Error(), `"zz"`) {
		t.Fatalf("selectFixtures with an unknown name = %q, %v; want an error naming it", names(got), err)
	}
}

func regionNames(rs []region) []string {
	var out []string
	for _, r := range rs {
		out = append(out, r.name)
	}
	return out
}

// expm1 and log1p share their small-argument regions and differ after them:
// expm1 adds the x ≈ y²/2 cancellation and a wide strip, log1p the |1+z|
// cancellation, the neighbourhood of -1, huge arguments and the cut.
func TestLog1pRegionsByFunction(t *testing.T) {
	common := []string{"tiny", "small", "moderate", "axes"}
	for _, tc := range []struct {
		expm1 bool
		want  []string
	}{
		{true, append(slices.Clone(common), "cancel", "wide")},
		{false, append(slices.Clone(common), "cancel", "near-1", "huge", "cut")},
	} {
		if got := regionNames(log1pRegions(tc.expm1)); !slices.Equal(got, tc.want) {
			t.Errorf("log1pRegions(%v) = %q, want %q", tc.expm1, got, tc.want)
		}
	}
}

// The real table: every name is distinct, so selecting by name is exact.
func TestFixtureNamesDistinct(t *testing.T) {
	seen := map[string]bool{}
	for _, f := range fixtures() {
		if seen[f.name] {
			t.Fatalf("fixture %q listed twice", f.name)
		}
		seen[f.name] = true
	}
}

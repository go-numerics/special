// Package gendrift holds the tests that fail when a committed generated file
// of the special module differs from what its generator produces now.
//
//	go -C tools test -count=1 ./gendrift                 # pure-Go generators
//	go -C tools test -count=1 ./gendrift -args -mpmath   # and those that need mpmath (uv on PATH)
//
// -count=1: the generators run as child processes (go run, uv), and go
// test's result cache tracks only the files the test binary itself opens, not
// the generator sources and inputs those children read. zz_inline.go is
// checked by tools/geninline, internal/libm by tools/fmalint. The dd tables
// (dd/zz_exptable.go, dd/zz_logtable.go) come from tools/genddtable, pure Go
// on math/big, and are checked with the pure-Go generators.
//
// Not checked here: testdata/fixtures. testdata/gen/gen.py writes them from
// mpmath, and comparing them is a follow-up.
package gendrift

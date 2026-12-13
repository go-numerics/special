// Package gendrift holds the tests that fail when a committed generated file
// of the special module differs from what its generator produces now.
//
//	go -C tools test -count=1 ./gendrift                 # pure-Go generators
//	go -C tools test -count=1 ./gendrift -args -mpmath   # and those that need mpmath (uv on PATH)
//
// -count=1: the generated files live outside the tools module, so go test's
// result cache does not see them change. zz_inline.go is checked by
// tools/geninline, internal/libm by tools/fmalint.
package gendrift

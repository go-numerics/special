<p align="center"><img src="https://raw.githubusercontent.com/go-numerics/brand/main/social/go-numerics.png" alt="go-numerics/special" width="720"></p>

# special

[![Docs](https://img.shields.io/badge/docs-hugo%20%2B%20hextra-7445AD)](https://go-numerics.github.io/docs/latest/special/)
[![pkg.go.dev](https://img.shields.io/badge/pkg.go.dev-special-007d9c?logo=go&logoColor=white)](https://pkg.go.dev/github.com/go-numerics/special)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-7445AD)](LICENSE)

Special mathematical functions in pure Go (no cgo, no assembly): the gamma
family, error functions, incomplete gamma and beta functions and their
inverses, Bessel functions, zeta functions, combinatorics, logistic helpers
and complete elliptic integrals — with an element-wise layer over
[go-ndarray](https://github.com/go-ndarray/ndarray).

🌐 **[Website](https://go-numerics.github.io)** · 📚 **[Documentation](https://go-numerics.github.io/docs/latest/special/)**

It is the numerical foundation of the [go-statistics](https://github.com/go-statistics/stats) library: every
distribution's cdf and quantile function is computed with these functions,
so their accuracy is the product. Each function is measured in ULPs against
[mpmath](https://mpmath.org) at high precision, over its whole domain —
tails, zeros, poles, huge and tiny arguments, subnormals, NaN and ±Inf — and
SciPy is measured on exactly the same points.

```
go get github.com/go-numerics/special
```

```go
package main

import (
	"fmt"

	"github.com/go-numerics/special"
)

func main() {
	fmt.Println(special.Gamma(4.5))              // 11.631728396567448
	fmt.Println(special.Erfc(10))                // 2.088487583762545e-45
	fmt.Println(special.Ndtr(-30))               // 4.906713927148187e-198
	fmt.Println(special.Ndtri(1e-300))           // -37.0470962993612
	fmt.Println(special.GammaP(2.5, 1.5))        // regularised lower incomplete gamma
	fmt.Println(special.BetaIncInv(2, 3, 0.975)) // a beta quantile
	fmt.Println(special.Jv(2.5, 10))             // Bessel function of real order
}
```

Arrays (`github.com/go-numerics/special/nd`): any real dtype in, Float32 kept
as Float32, everything else Float64; NumPy broadcasting; a call is split across
cores once its estimated work (elements times a per-function cost class) passes
about 40 µs, so a cheap function such as `GammaSign` needs about 13 000
elements, `Binom` about 330 and `BetaInc` about 80 (classes come from the
measured cost of each function); a function you pass to `Map1` keeps a
threshold of 8000 elements; the goroutines claim blocks of
elements from a shared counter, so slow cores and uneven elements do not stall
the call. Results are bit-identical whatever the split
([docs/perf.md](docs/perf.md#multicore)).

```go
x, _ := ndarray.Linspace(-5, 5, 1_000_001)
p, _ := nd.Ndtr(x)
```

## Accuracy

Measured on about 250 000 points in 419 regions over 62 functions, this
package's maximum error is at or below SciPy's in 418 regions (the
exception, K1 at small x, is a tie at 1.05 ulp). Typical maxima:

| | this package | SciPy 1.18.1 |
|---|--:|--:|
| Gamma, LogGamma, Beta (all regions) | 0.5–1 ulp | 3–3e15 ulp |
| Digamma near its negative zeros | 31 ulp | 2.5e17 ulp |
| Erfc to the subnormal range | 0.5 ulp | 2e13 ulp |
| Ndtr lower tail, x in [-38.5, -10) | 0.5 ulp | 1.8e12 ulp |
| Ndtri, ErfInv, ErfcInv | 0.5–0.6 ulp | 1.4–4.4 ulp (wrong at subnormals) |
| GammaP / GammaQ, a in [1e4, 1e15] | 0.6 ulp | 8.9e15 ulp |
| BetaInc, a and b in [100, 1e4) | 9 ulp | 3487 ulp |
| J0 / Y0 next to their zeros | 0.5 ulp | 3e10 / 2e12 ulp |
| Jv at x in [1e4, 1e300] | 1.7 ulp | 5e18 ulp |
| Jv at x in [1e6, 1e15], v in {0, 0.3, 1, 2.7, 10, 50}, zeros included (1572 points, mpmath) | 2.05 ulp | not measured |
| Jv at half-integer orders next to a zero (v0.23.0) | 0.5 ulp (was 14888) | not measured |
| LogBeta where \|log B\| < 1/2 (v0.23.0) | 0.5 ulp (was 78) | 45 000 ulp |
| BetaIncInv / BetaIncCInv, a and b in [1e-8, 1e-3] (25416 points, mpmath) | 4.2 ulp (was 5764) | not measured |

Since v0.23.0 the fitted tables are built on first use, not at program start:
a program importing the package no longer pays 0.93 ms and 963 KB of
initialisation (now 0.09 ms, 0 B), and the WebAssembly binary of a program
calling `Gamma` alone is 27 % smaller; the first call of a function pays its
table once (Erfc 74 us, Jv's tables 289 us, one run on a loaded host).

The area not solved: inverses of the incomplete beta function with a or b
far below 1e-8 (both packages can be wrong there).

Full method, sources of every algorithm, negative control and limitations:
[docs/accuracy.md](docs/accuracy.md); every region:
[docs/accuracy-table.md](docs/accuracy-table.md).

## Accuracy contract

Bound: for every function and every region, the maximum error in ulps of the result is at most the region's budget (explicit budgets, e.g. `incbeta_test.go`: the measured maximum times 1.3, rounded up; cases without one, `budgets_test.go`: 1.5 times the measured maximum, at least 1 ulp; typically 0.5 to 1 ulp, 15 ulp for BetaInc and BetaIncC at a and b in [100, 1e4), 48 ulp for Digamma next to its negative roots), and NaN, ±Inf and ±0 are returned where the function has them. **Unbounded today** (budget +Inf, the root is not determined by double-double evaluation of the function): BetaIncInv and BetaIncCInv for a, b < 1e-3 and for exactly one of a, b below 1e-3 (four regions of the accuracy fixtures); for a and b in [1e-8, 1e-3] a dedicated sweep against mpmath (25416 points) measures 4.2 ulp (stated bound 5), and the fixtures' budgets are to be bounded from it; below 1e-8 it remains open work (Ref #11, and "Beta inverses with a or b far below 1e-3" in `docs/accuracy.md`).
Oracle: mpmath 1.4.1 at 192 and 320 bits (points where the two disagree by more than 2^-80 are dropped and counted), stored as a double-double `hi + lo` and compared exactly, so a correctly rounded result scores 0.5 ulp; SciPy is measured on the same points but is never the reference.
Exact: the bit-exact build stays and is tested: every product is rounded explicitly (`tools/fmalint`), `TestArchHash` pins the output bits of every public function on 8 architectures, and the vector forms (`nd`, `…To`) equal the scalar ones element by element. A faster kernel (FMA, a reordered sum, another algorithm) lands when it is faster and within Bound; the golden hashes are then regenerated as an explicit step, never as a reason to keep a slower kernel.

The bound is asserted by `TestAccuracyBound` in `accuracy_test.go` over the fixtures of every function of the root package, on every CI lane; the complex functions (`cmplx`) keep their own gate, `TestAccuracy` in `cmplx/harness_test.go`, with its own budgets. Bit identity is how a kernel is ported and checked, not what the package promises: the promise is the accuracy table.

## Speed

Accuracy has a price. Measured against SciPy 1.18.1 on one core (refbench
v0.4.0 with only the bench module bumped, tag v0.20.0 at d415e46, 2026-11-16,
darwin/arm64, 10 000-point calls, host load 4.0–8.0 (median 5.7), valid run (151
rows, 2 rounds retried above the gate); ratios are Go time over SciPy time).
SciPy is the only reference timed: the Julia worker (SpecialFunctions.jl,
Bessels.jl) and the worst-ulp columns were not run, because the bench of v0.20.0
has no wiring for them (the accuracy is in the tables above):

- faster than SciPy: Gamma 0.83 (8.4 vs 10.0 ns/element; `nd.Gamma` 0.84),
  LogGamma 0.76, LogBeta 0.59, ErfInv 0.49, ErfcInv 0.62, Ndtri 0.57, LogNdtr
  0.60, Ndtr 0.84, Erf 0.88, Digamma 0.80, Beta 0.83, Logit 0.89, Log1pExp 0.92,
  Zeta 0.65, Polygamma 0.05, Comb 0.86, Factorial2 0.03, LogSumExp 0.35, the
  order 0 and 1 Bessel functions (J0 0.75, I0 0.91, I0e 0.29, K0 0.93, K1 0.92,
  K1e 0.37), the elliptic integrals (0.37–0.46), the real orders `Jv` 0.47, `Yv`
  0.54, `Kv` 0.60, `Kve` 0.58, `Ive` 0.37, and the integer orders `Jn` 0.18 (128
  vs 722 ns/element), `Kn` 0.11 (40 vs 357 ns) and `In` 0.86;
- ties (verdict tie, or within 3 percent): Erfc 1.00, Erfcx 0.98, I1 0.97,
  LogExpit 1.08, `nd.K0` 0.98, `nd.Comb` 1.00;
- still slower, 1.05–1.54x: Softmax 1.05, LogSoftmax 1.09, Xlogy 1.07, GammaQ
  1.13, GammaP 1.17, Perm 1.20, Expit 1.23, Factorial of non-integers 1.23,
  GammaQInv 1.48, GammaPInv 1.54 (`nd.Softmax` 1.20, `nd.LogSoftmax` 1.26);
  GammaSign measured 1.24 before it became inlinable (scalar loop time down 52 %,
  about 2.1x faster, on linux/amd64 since; SciPy re-run pending);
- several times slower, where a double-double continued fraction or series
  produces the rounded result: BetaIncInv and BetaIncCInv 3.5, Binom 3.0, Yn 2.34
  (88 vs 38 ns), BetaInc and BetaIncC 2.1, Xlog1py 1.9, Iv 1.77 (open defects,
  #33).
- `Softmax`, `LogSoftmax`, `LogSumExp`: float64 kernels instead of a
  double-double exponential per element (`softmax_fast.go`; v0.13.0: 4.84, 4.13
  and 1.47, now 1.05, 1.09 and 0.35): relative error at most 8u, 5u and 4u
  (u = 2^-53; at most 3.9u, 2.1u and 1.87u measured, the last by the
  independent review's 320-bit oracle),
  no longer correctly rounded, and the bits depend on the architecture. Which to
  use: `Softmax`, `LogSoftmax`, `LogSumExp` by default (fast, a stated bound);
  `SoftmaxExact`, `LogSoftmaxExact`, `LogSumExpExact` (and `nd.*Exact`) where the
  last bit matters or the bits must be the same on every architecture (the
  v0.19.0 double-double code, about 4.5 times slower; the `*Exact` functions have
  no refbench row). Neither states a relative
  accuracy where the terms of the others are subnormal (their sum below about
  n·2^-1000) nor, for `LogSumExp`, where m + log Σ cancels: open, see the issue
  linked from the pull request.

Since v0.5.6, `I1`, `I1e`, `K1` and `K1e` use the same fitted octave
interpolants as `I0e` and `K0e` (and are more accurate: worst case against
mpmath 3.45 to 0.51 ulp for I1); `Comb`, `Factorial2`, `Factorial` and
`Xlog1py` have faster paths that return the same bits as before.

Method and full table: [docs/perf.md](docs/perf.md).

## Functions

Each row gives the Go function and, in brackets, the `scipy.special` function it
is **measured against** — the pairing comes from the harness
(`bench/perf_test.go` and `testdata/gen/fam_*.py`), not from transliterating
a name, which is why `Log1pExp` is scipy's `softplus` and `LogGamma` is
`gammaln`. 64 of the 67 carry such a pairing; `—` marks the three that do not,
and the notes under the table say what they are. `readme_scipy_test.go` reads
the harness and fails if this column drifts from it.

| family | functions (scipy equivalent) |
|---|---|
| gamma | `Gamma` (`gamma`), `LogGamma` (`gammaln`), `LogGammaSign` (—), `GammaSign` (`gammasgn`), `Digamma` (`digamma`), `Polygamma` (`polygamma`), `Beta` (`beta`), `LogBeta` (`betaln`) |
| incomplete gamma / beta | `GammaP` (`gammainc`), `GammaQ` (`gammaincc`), `GammaPInv` (`gammaincinv`), `GammaQInv` (`gammainccinv`), `BetaInc` (`betainc`), `BetaIncC` (`betaincc`), `BetaIncInv` (`betaincinv`), `BetaIncCInv` (`betainccinv`) |
| error function, normal | `Erf` (`erf`), `Erfc` (`erfc`), `Erfcx` (`erfcx`), `ErfInv` (`erfinv`), `ErfcInv` (`erfcinv`), `Ndtr` (`ndtr`), `Ndtri` (`ndtri`), `LogNdtr` (`log_ndtr`) |
| combinatorics | `Comb` (`comb`), `Perm` (`perm`), `Binom` (`binom`), `Factorial` (`factorial`), `Factorial2` (`factorial2`), `LogFactorial` (`gammaln(n+1)`) |
| logistic, log helpers | `Expit` (`expit`), `LogExpit` (`log_expit`), `Logit` (`logit`), `Log1pExp` (`softplus`), `Xlogy` (`xlogy`), `Xlog1py` (`xlog1py`), `LogSumExp` (`logsumexp`), `Softmax` (`softmax`), `LogSoftmax` (`log_softmax`), `LogSumExpExact` (—), `SoftmaxExact` (—), `LogSoftmaxExact` (—) |
| zeta | `Zeta` (`zeta`), `HurwitzZeta` (`zeta`) |
| Bessel | `J0` (`j0`), `J1` (`j1`), `Jn` (`jv`), `Jv` (`jv`), `Y0` (`y0`), `Y1` (`y1`), `Yn` (`yn`), `Yv` (`yv`), `I0` (`i0`), `I1` (`i1`), `In` (—), `Iv` (`iv`), `K0` (`k0`), `K1` (`k1`), `Kn` (`kn`), `Kv` (`kv`), `I0e` (`i0e`), `I1e` (`i1e`), `Ive` (`ive`), `K0e` (`k0e`), `K1e` (`k1e`), `Kve` (`kve`), `JnZeros` (`jn_zeros`) |
| elliptic | `EllipK` (`ellipk`), `EllipKm1` (`ellipkm1`), `EllipE` (`ellipe`) |

The three without a pairing, and why:

- **`Kn`** — scipy does have `kn`; this package simply does not measure it
  against it. The bracketed name is scipy's, not a measurement.
- **`In`** — scipy has no `in`, and cannot: it is a Python keyword. `Iv` at
  integer order is the equivalent, and `In(n, x)` is `Iv(float64(n), x)`.
  `Kn`/`Kv` and `Jn`/`Jv` stand in the same relation, which is why `Jn` is
  bracketed `jv`: scipy's `jn` is a deprecated alias of `jv`.
- **`LogGammaSign`** — no scipy counterpart in any spelling; scipy splits the
  two results across `gammaln` and `gammasgn`.

The 25 `…To` slice kernels — `GammaTo`, `ErfTo`, `XlogyTo` and the rest (since
the `nd` batch API runs on them, `GammaSignTo`, `Factorial2To`, `PermTo`,
`BinomTo` and `Xlog1pyTo` are among them) — are the
batch form of the function they are named after and compute the same thing, so
they share its scipy equivalent rather than earning rows here. Two exceptions are
worth knowing: **`TrigammaTo` is exported while `Trigamma` is not**, so that
kernel has no scalar form in the public API. It is psi'(x), which scipy spells
`polygamma(1, x)` — the same function `Polygamma` already provides. And
**`Factorial2To` and `PermTo` take float64 arguments**, like the `nd` functions
they serve: an argument that is not an integer of magnitude at most 2^31-1 gives
NaN, where `Factorial2` and `Perm` take integers.

`Zeta` and `HurwitzZeta` share one scipy name, `zeta(x, q=None)`, which takes
the second argument optionally. `LogFactorial` is bracketed as a call rather
than a name because the function is `gammaln` with its argument shifted, which
is what the harness measures it against.

## Complex functions

`github.com/go-numerics/special/cmplx` (new in v0.4.0) is a drop-in
superset of the standard library's `math/cmplx`. Changing the import path
is enough: the names and signatures are the same, with C11 Annex G
special values.

- **New functions:** `Mul` and `Div` (the Annex G product and quotient),
  `Proj`, `Log2`, `Log1p` and `Expm1`.
- **Unchanged from `math/cmplx`:** `Abs`, `Phase`, `Conj`, `Polar`,
  `Rect`, `Inf`, `NaN`, `IsInf` and `IsNaN` are one call to a correctly
  specified real function, and are re-exported as they are.
- **Rewritten:** every other function. The algorithms are FreeBSD msun's
  (as NumPy's npymath carries them), carried in double-double where
  float64 loses accuracy.
- **Underlying real functions:** `sin`, `cos` and `tan` use this
  package's Payne–Hanek reduction, and `atan2` is table-driven
  double-double.

```go
import "github.com/go-numerics/special/cmplx"

cmplx.Tanh(400 + 1i)   // (1+0i); math/cmplx: NaN
cmplx.Log(1 + 1e-10i)  // (5e-21+1e-10i); math/cmplx: real part 0
cmplx.Pow(1i, 2)       // (-1+0i), exactly; math/cmplx: (-1+1.2e-16i)
```

Each part is measured in ulps against mpmath at 192 and 320 bits.
The fixtures cover the tiny, subnormal, huge and near-overflow
regions, the branch points, and both sides of every branch cut.
Worst part per function:

| function | this package | math/cmplx (Go 1.27.3) |
|---|--:|--:|
| Mul, Div | 0.5 ulp | 1.2e16 ulp (builtin `*`, `/`) |
| Exp, Cosh, Sinh, Cos, Sin | 1.29 ulp | 439 ulp, Inf near Re z = 710 |
| Tanh, Tan, Cot | 2.55 ulp | NaN for \|Re z\| > 355 |
| Log, Log10, Log2, Sqrt | 1.03 ulp (0.5 outside subnormals) | 8.9e15 ulp near \|z\| = 1, wrong sign of π on the cut |
| Log1p, Expm1 | 0.53 ulp | 2.5e27 ulp (naive formula) |
| Atanh, Atan | 1.44 ulp | 1.4e16 ulp |
| Asinh, Asin, Acos, Acosh | 2.82 ulp ([#26](https://github.com/go-numerics/special/issues/26)) | 1e9 ulp, wrong quadrant above 1e154 |
| Pow | 0.51 ulp; up to 2937 ulp where \|y log x\| reaches 3e5 ([#27](https://github.com/go-numerics/special/issues/27)) | 3.4e20 ulp |

Each region has a CI budget of 1.5 times its measured maximum, and at
least the design's target. Two budgets sit above the target, and both
are open issues:

- **Asinh, Asin, Acos and Acosh:** 3 ulp (#26).
- **Pow, region `unit`:** 4500 ulp (#27), inside the design's
  (2 + |y log x|) ulp bound.

Every region is listed in
[docs/accuracy-complex.md](docs/accuracy-complex.md), and the design is
[docs/design-complex.md](docs/design-complex.md). Timing against NumPy's
complex ufuncs has not been measured yet.

## Double-double arithmetic

`github.com/go-numerics/special/dd` (public since v0.3.0) is the
double-double type the functions above are built on: `dd.DD{Hi, Lo}` with
`Add`, `Sub`, `Mul`, `Div`, `Sqrt`, `Exp`, `Log`, the exact accumulators
`Dot`, `DotDD`, `Sum`, `AddProd` (every product exact, accumulation in
double-double, so an ill-conditioned dot product keeps about 100 bits), and
conversions `FromInt64`, `FromBig`, `Parse` (a decimal string to the nearest
double-double), `(DD).Big`, `(DD).Float`. Relative errors, fuzzed against
`math/big`: Add 3u², Mul 5u², Div 15u²+56u³ (u = 2⁻⁵³); `Sqrt` is measured
(under 8u²). It is the arithmetic behind double-double QR with iterative
refinement (the NIST StRD Filip and Wampler problems to 15 digits).
`ExpMant` and `ExpReductionMargin` expose the exponential's argument
reduction, for callers that must know whether two nearby arguments take the
same table entry (go-statistics/stats uses it; it is the single copy of this
package).

## Testing

`go test ./...` runs the accuracy fixtures (mpmath rows, per-region ULP
budgets). CI adds the 100% statement-coverage gate, and a **mutation gate** over
the `*_fast.go` files: [mutsweep](https://github.com/go-fleettools/mutate) v0.8.0
moves each comparison of a refusal one step (`-mutate boundary`: `<` to `<=`,
`>` to `>=`) and deletes each refusal in turn, and `tools/mutgate` fails on any
survivor, hang, or mutation caught only by a runtime panic (a guard held by
luck, not by an assertion) that `mutation-allowlist.json` does not list with its
reason, and on a listed entry that nothing matches any more. A pull request that
changes only `*_fast.go` files (and documents) sweeps just those; one that
changes anything else (tests, other sources, `testdata/`, `dd/`, `internal/`,
`go.mod`, the allowlist, `tools/mutgate`, `.github/workflows`) sweeps every file,
and so does every push to main; one that changes only documents sweeps nothing.
Allowlist entries are keyed by file, function and mutation text.
The full sweep took about 40 minutes in one job (the limit is 45), so CI runs
it in five shards (`--shard k/n`: the sorted file list, after `--files` or
`--changed-since`, split by index mod n, so a new `*_fast.go` always lands in
exactly one shard). An allowlist entry is judged only in the shard that sweeps
its file, and a stale one fails in that shard alone. The shards are balanced by
mutant count (`mutsweep -tally`; the sorted index mod 5: `binom` 14,
`jv_hankel` 12 (7 comparisons and 5 refusals; the deletion of `if inDD` does
not compile) and `kv_temme` 16 (9 comparisons and 7 refusals) = 42; `factorial`
0 and `jv_mid` 13 (10 comparisons and 3 refusals; the deletion of the
`jvMidTailDone` test does not compile) = 13; `gamma` 7 and `kn` 9 = 16; `i` 33
and `kv_cf2` 6 = 39; `jn_yn` 43 and `kv` 24 = 67).

The gate does not cover every guard. mutsweep reaches refusals (an `if` whose
body returns, panics or breaks) and the comparisons of their conditions and of
`for` loops; it does not reach a guard in an `if` init statement, an `if` that
is not a refusal, or a comparison inside a `return`
([go-fleettools/mutate#21](https://github.com/go-fleettools/mutate/issues/21)).
A clean gate says nothing about those; they are held by tests written for them
and checked by running the mutation by hand (for example `ylow > 0` in
`ynRecurErr`, `TestYnCertificateBoundNeverNegative`, and the final
`return rel <= jyAcceptJ` of `jnMiller`, `TestJnMillerFinalComparison`).
Nine deletions are reported "not a mutant" because the mutated file does not
compile, so the gate never tests them: `kv_fast.go:166` (`if !done`), `:250`
(`if at > prev`), `:271` (`if !(ok0 && ok1)`) and `:129` (`if !ok` of
`kvCF2Chain`), `kv_temme_fast.go:312` (`if !ok` of `kvTemmeChain`, asserted by
`TestKvTemmeCaps` at x = 30, which was not run with the deletion),
`kv_cf2_fast.go:184` (`if !converged`; asserted by `TestKvCF2Caps`, likewise not
run with the deletion), `binom_fast.go:136`
(`if !ok`), `gamma_fast.go:158` (the `zivRound` refusal) and `:194` (`if ok`
in `gammaNeg`). Only the last is verified: `TestGammaNegTakesTheFastPath` holds
it (the fallback is stubbed to return NaN). For the other six nothing is known
to hold them; it is unverified.
Locally:

```sh
go install github.com/go-fleettools/mutate@v0.8.0
go install github.com/go-fleettools/mutate/mutsweep@v0.8.0
go -C tools run ./mutgate -C .. --allowlist ../mutation-allowlist.json --timeout 3m
# a pull request's view: only the files that differ from main
go -C tools run ./mutgate -C .. --allowlist ../mutation-allowlist.json --timeout 3m --changed-since origin/main
# one of CI's five shards
go -C tools run ./mutgate -C .. --allowlist ../mutation-allowlist.json --timeout 3m --shard 4/5
```

## Portability

Pure Go; CI runs the full accuracy suite on amd64, arm64, 386, arm (32-bit),
riscv64, loong64, ppc64le and s390x, compiles the tests for every
`go tool dist list` target, and holds a 100% statement-coverage gate.

One finding along the way: on amd64, Go's `math.Log` (assembly) returns
about -709.09 for every subnormal argument (it should go down to -744.44);
this package never calls it on a value that can be subnormal.

## Roadmap

[docs/roadmap.md](docs/roadmap.md) lists what Julia's SpecialFunctions and
LogExpFunctions, R's nmath and GSL's specfunc do better or have in addition,
ranked by gain for cost, with an implementation source and an mpmath oracle
for each item.

## License

BSD 3-Clause. Ported algorithms keep their attribution in place: Cephes
(Stephen L. Moshier, distributed under BSD by SciPy), Boost.Math (Boost
Software License 1.0), FreeBSD msun (BSD-2-Clause) as carried by NumPy's
npymath (BSD-3-Clause), and Go's `math` trigReduce (BSD-3-Clause).

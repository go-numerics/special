module github.com/go-numerics/special/tools

go 1.27.5

require (
	github.com/go-numerics/special v0.23.1
	github.com/spf13/cobra v1.10.2
	golang.org/x/tools v0.54.0
)

require (
	github.com/go-fleettools/fleettools v0.226.0 // indirect
	github.com/go-fleettools/mutate v0.24.2 // indirect
	github.com/go-simd/floats v0.44.3 // indirect
	github.com/inconshreveable/mousetrap v1.1.0 // indirect
	github.com/spf13/pflag v1.1.0 // indirect
	golang.org/x/mod v0.44.0 // indirect
	golang.org/x/sync v0.25.0 // indirect
	golang.org/x/sys v0.51.0 // indirect
	golang.org/x/telemetry v0.0.0-20261209163622-71384a4e5764 // indirect
	golang.org/x/vuln v1.11.0 // indirect
)

tool (
	github.com/go-fleettools/fleettools/cmd/covblocks
	github.com/go-fleettools/mutate
	github.com/go-fleettools/mutate/mutsweep
	golang.org/x/vuln/cmd/govulncheck
)

replace github.com/go-numerics/special => ../

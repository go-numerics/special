module github.com/go-numerics/special/tools

go 1.27.4

require (
	github.com/go-numerics/special v0.23.1
	github.com/spf13/cobra v1.10.2
	golang.org/x/tools v0.53.0
)

require (
	github.com/go-fleettools/fleettools v0.219.0 // indirect
	github.com/go-fleettools/mutate v0.21.3 // indirect
	github.com/go-simd/floats v0.44.0 // indirect
	github.com/inconshreveable/mousetrap v1.1.0 // indirect
	github.com/spf13/pflag v1.1.0 // indirect
	golang.org/x/mod v0.43.0 // indirect
	golang.org/x/sync v0.25.0 // indirect
	golang.org/x/sys v0.50.0 // indirect
	golang.org/x/telemetry v0.0.0-20261116191925-e77a43154acb // indirect
	golang.org/x/vuln v1.10.0 // indirect
)

tool (
	github.com/go-fleettools/fleettools/cmd/covblocks
	github.com/go-fleettools/mutate
	github.com/go-fleettools/mutate/mutsweep
	golang.org/x/vuln/cmd/govulncheck
)

replace github.com/go-numerics/special => ../

set shell := ["nu", "-c"]

default:
    just --list

check:
    nu tools/local_dev.nu forge check --locked --workspace --all-targets

build:
    nu tools/local_dev.nu forge build --locked --workspace

test:
    nu tools/local_dev.nu forge test --locked --workspace

test-fast:
    nu tools/local_dev.nu forge test --fast --locked --workspace

clippy:
    nu tools/local_dev.nu forge clippy --locked --workspace --all-targets -- -D warnings

fmt:
    cargo fmt --all

fmt-check:
    cargo fmt --all -- --check

hakari-check:
    cargo hakari generate --diff

hakari-generate:
    cargo hakari generate

spock-fmt-check:
    spock fmt --check spec/

spock-lint:
    spock lint spec/

spock-check:
    spock check

spock-trace:
    nu tools/local_dev.nu forge test --locked --workspace --test 'spock_*'

run *args:
    nu tools/local_dev.nu forge run --locked --bin mempalace-rs -- {{args}}

run-mcp:
    nu tools/local_dev.nu forge run --locked --bin mempalace-mcp

build-release:
    cargo build --locked --release --bin mempalace-rs --bin mempalace-mcp

verify: fmt-check hakari-check clippy test spock-fmt-check spock-lint spock-check

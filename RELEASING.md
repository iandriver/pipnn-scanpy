# Releasing `pipnn` to PyPI

Wheels and an sdist are built and
published by [`.github/workflows/release.yml`](.github/workflows/release.yml) on a
version tag, using **PyPI Trusted Publishing** (no API token in the repo).
Each platform gets three wheels:

| Wheel tag | Serves |
|---|---|
| `cp39-abi3` | GIL-enabled CPython 3.9+ |
| `cp314-cp314t` | free-threaded CPython 3.14 |
| `cp315-abi3.abi3t` | CPython 3.15+, free-threaded and GIL-enabled (PEP 803) |

A `smoke` job installs each one into its matching interpreter and runs the
transformer-contract and concurrency tests before anything is published.
macOS wheels for both arches are built on the Intel runner (arm64 is
cross-compiled), and macOS smoke tests run there too, so the arm64 wheels are not
exercised on CI; GitHub's arm64 runners were too often unavailable to gate a
release on. If any job is cancelled because no hosted runner picked it up, use
*Re-run failed jobs* on the tag's run; publish proceeds once everything is green.

## One-time setup

1. **Create the PyPI project + trusted publisher.** On PyPI → *Your projects* →
   *Publishing* (or add a "pending publisher" before the first upload):
   - PyPI project name: `pipnn`
   - Owner / repository: `iandriver` / `pipnn-scanpy`
   - Workflow filename: `release.yml`
   - Environment name: `pypi`
2. **Create the GitHub Environment** named `pypi` (Settings → Environments →
   New environment → `pypi`). No secrets needed — the workflow uses OIDC.

(Optional: repeat both for **TestPyPI** to rehearse, pointing the publish step at
`repository-url: https://test.pypi.org/legacy/`.)

## Cut a release

1. Bump the version in **`Cargo.toml`** (`[package].version`) — the single source
   of truth; `pyproject.toml` reads it via `dynamic = ["version"]`. Optionally
   bump `crates/pipnn-core/Cargo.toml` too for consistency.
2. Commit and merge to `main`.
3. Tag and push:
   ```bash
   git tag v0.1.0
   git push origin v0.1.0
   ```
   The workflow builds Linux (x86_64, aarch64) + macOS (arm64, x86_64) + Windows
   wheels and the sdist, then installs each one on its own platform under Python
   3.9 and 3.14 and runs [`tools/smoke_installed.py`](tools/smoke_installed.py)
   (extension loads, scanpy graph contract, recall vs brute force, query paths,
   version matches the tag), and runs the contract and free-threading tests
   against every wheel flavour. Publishing to PyPI waits for every smoke job to pass,
   except the macOS arm64 one: arm64 runners are often unavailable, so that job
   reports without gating (both macOS wheels are built on the Intel runner).

Installs with `uv pip install pipnn` (or `pip install pipnn`) once published.

## Dry run

Trigger the workflow manually (Actions → *Release to PyPI* → *Run workflow*) — it
builds and smoke-tests all artifacts but the publish step is gated on a tag, so
nothing uploads. To smoke-test a wheel locally, install it into a fresh
environment and run `python tools/smoke_installed.py` from outside the repo.

## Build locally

```bash
maturin build --release --out dist                 # wheel for the current platform
maturin build --release --out dist -i python3.14t  # free-threaded 3.14 wheel
maturin build --release --out dist -i python3.15   # abi3t wheel (3.15+)
maturin sdist  --out dist            # source distribution
```

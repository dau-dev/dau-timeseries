# Develop and contribute

Contributions are welcome under the
[Apache 2.0 license](https://github.com/dau-dev/dau-timeseries/blob/main/LICENSE).
Sign off every commit with a Developer Certificate of Origin line
(`git commit -s`).

## Set up

```bash
git clone https://github.com/dau-dev/dau-timeseries.git
cd dau-timeseries
make develop
```

`make develop` installs the package in editable mode with its development
dependencies, which include cocotb and `dau-sim` for the benches. `make` with
no arguments lists the targets.

The benches need `verilator` (or `verilator-cli`) on `PATH`, and skip without
it. Nothing in this repository needs Vivado. Resource points for a core are
measured with dau-build on a synthesis host, as described in dau-core's
[guide to measuring a resource envelope](https://github.com/dau-dev/dau-core/blob/main/docs/src/how-to/measure-a-resource-envelope.md).

CI tests a pull request against dau-core's `main` branch. To do the same
locally:

```bash
uv pip install "dau-core @ git+https://github.com/dau-dev/dau-core.git@main"
```

## Lint, type-check, test

```bash
make lint       # ruff, mdformat and codespell
make checks     # distribution check and ty
make coverage   # the suite, with coverage
```

`make coverage` includes the benches when `verilator` is installed. CI runs
them in a separate job, with `python -m pytest -v -rs dau_timeseries/tests/test_benches.py`.
See [how to test a core in simulation](test-a-core.md).

Run `make lint`, `make checks` and `make coverage` before opening a pull
request. `make fix` applies ruff's and mdformat's fixes.

## Documentation

The pages under `docs/src` and the README make up the documentation site. It
is built with [yardang](https://github.com/python-project-templates/yardang)
from `[tool.yardang]` in `pyproject.toml`, which lists the pages in order, and
the docs workflow publishes it to GitHub Pages after each green build on
`main`. To build it locally:

```bash
uv pip install "yardang[themes]"
yardang build
```

The site lands in `docs/html`.

## Pull requests

Work on a fork and open a pull request against `main`. A draft is fine while
the change is in progress. Squash into logical commits, all signed. Open an
issue first for anything larger than a fix.

# Why the cores are an opt-in group

The time-series cores in this package could have stayed in dau-core, which
holds the shared palette: filters, maps, aggregators, sorters and the stream
infrastructure every design uses. They live here instead, and they reach the
registry only when something selects the `dau-timeseries` config group. This
page explains why both choices were made and what they cost.

## Domain cores belong with their domain

An as-of join, a time bar and a rolling window only make sense for data with
a time axis and a partition key. Their goldens need time-series vocabulary
(merged quote and trade streams, bar statistics, polars' `min_samples` rule)
and their tests compare with polars' time-series operations. In dau-core,
all of that would grow the package every user installs, and changing a
rolling-window rule would mean a dau-core release.

Here, the cores sit beside the host-side forms of the same operations: the
NumPy and polars functions in `asof.py`, `bars.py`, `rolling.py` and
`scans.py`, which agree with the same goldens. A change to a time-series rule
is made, tested and released in one place.

dau-core makes this possible without a fork. A `CoreDefinition` names the
package its HDL is read from (`source_package: dau_timeseries.hdl`), and its
`golden` and `bench` are import paths, so they can point anywhere. The
registry treats a core from this package exactly like one of its own.

## Available is not the same as selected

Installing the package makes the group available: the `hydra.lernaplugins`
entry point puts `dau_timeseries.config` on the Hydra search path. It does not
add any cores to the registry. That happens when a defaults list or an
override such as `+dau-timeseries=cores` selects the group.

This keeps a composed registry to what a design asked for. A design that
places `rolling-window` selects the group in its defaults list, and a design
that does not place any time-series core never composes them. Installing the
package cannot change the composed registry of an application that does not
use it.

Selection also keeps core names unique. A core name means one definition, and
the registry refuses a name declared by more than one composed group with a
`DuplicateCoreError`, instead of letting the later one win. Selecting the same
group twice composes it once.

## Tiles can cross the line

A tile names its cores by registry name, so it can chain cores from different
groups. The `time-bars` tile runs this package's `time-bucket-key` into
dau-core's `grouped-field-aggregation`. Only the step that is specific to
time series, turning a timestamp into a window key, is in this package. The
aggregation is generic and is shared with every other grouped query.

## What it costs

- **A copied header.** `time-bucket-key` and `rolling-moments` include
  dau-core's `types.svh`. An include resolves beside the file that includes
  it, so this package keeps a copy, and a test fails when the copy and the
  installed dau-core's differ.
- **A sibling to test against.** The cores depend on dau-core's models and
  benches. CI installs dau-core from its `main` branch for pull requests, so a
  change in dau-core that breaks a core here shows up in this repository's CI
  instead of at release.
- **A step to remember.** Code that looks up these cores must select the
  group first. The test suite does it once per session in `conftest.py`, and
  each bench that reads the registry does it at import.

## See also

- [How to add a core](../how-to/add-a-core.md): the steps for a new core in
  this group.
- [Cores and tiles](../reference/cores-and-tiles.md): what the group declares.
- dau-core's
  [why cores are declared in config](https://github.com/dau-dev/dau-core/blob/main/docs/src/explanation/why-cores-are-declared-in-config.md):
  why the registry is a Hydra config tree at all.

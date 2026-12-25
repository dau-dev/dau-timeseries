"""Each core's cocotb bench against its golden, on Verilator."""

from __future__ import annotations

from pathlib import Path

import pytest
from dau_core.hdl import DAU_HDL_INCLUDE_DIR
from dau_core.registry import core
from dau_sim.integrations.verilator import find_verilator

pytestmark = pytest.mark.skipif(find_verilator() is None, reason="verilator not found")

_BENCHES = "dau_timeseries.tests"
_SV_TB_DIR = Path(__file__).parent / "sv"


def _run(tmp_path: Path, *, sources: tuple[Path, ...], hdl_toplevel: str, test_module: str, parameters=None) -> None:
    cocotb_integration = pytest.importorskip("dau_sim.integrations.cocotb", reason="dau-sim cocotb integration not installed")
    include_dirs = sorted({str(source.parent) for source in sources} | {str(DAU_HDL_INCLUDE_DIR)})
    cocotb_integration.run_cocotb_testbench(
        sources=sources,
        hdl_toplevel=hdl_toplevel,
        test_module=test_module,
        build_dir=tmp_path / hdl_toplevel,
        results_xml=tmp_path / f"{hdl_toplevel}-cocotb-results.xml",
        build_args=(
            "--timing",
            "-Wno-fatal",
            "-Werror-USERFATAL",
            "-Werror-SELRANGE",
            "-Werror-MULTIDRIVEN",
            "--output-split",
            "0",
            *(f"-I{directory}" for directory in include_dirs),
        ),
        parameters=parameters,
    )


def _core(tmp_path: Path, name: str, parameters=None) -> None:
    definition = core(name)
    assert definition.bench is not None, name
    _run(tmp_path, sources=(definition.source_path(),), hdl_toplevel=definition.module, test_module=definition.bench, parameters=parameters)


def test_asof_backward(tmp_path: Path) -> None:
    _core(tmp_path, "asof-backward")


@pytest.mark.parametrize("payload_words", [0, 2])
def test_time_bucket_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload_words: int) -> None:
    monkeypatch.setenv("DAU_PAYLOAD_WORDS", str(payload_words))
    _core(tmp_path, "time-bucket-key", {"PAYLOAD_WORDS": payload_words})


def test_rolling_moments(tmp_path: Path) -> None:
    _core(tmp_path, "rolling-moments")


def test_rolling_moments_window_two(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # WINDOW=2 is the minimum legal window (a size-1 sample variance is
    # undefined); the WINDOW-agnostic bench reads the env var to size its
    # expectations to the DUT.
    monkeypatch.setenv("DAU_ROLLING_WINDOW", "2")
    _core(tmp_path, "rolling-moments", {"WINDOW": 2})


@pytest.mark.parametrize("value_width", [32, 64])
@pytest.mark.parametrize("find_max", [1, 0])
def test_rolling_extremum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value_width: int, find_max: int) -> None:
    """Every build of the core against the same golden.

    The point of the parameter sweep is the core's claim: extremum does not
    depend on the width it is computed in, so ONE implementation serves every
    signed integer type. If that were wrong, a width would disagree with the
    golden here rather than on silicon.
    """
    monkeypatch.setenv("DAU_EXTREMUM_VALUE_WIDTH", str(value_width))
    monkeypatch.setenv("DAU_EXTREMUM_FIND_MAX", str(find_max))
    _core(tmp_path, "rolling-extremum", {"WINDOW": 4, "VALUE_WIDTH": value_width, "FIND_MAX": find_max})


def test_rolling_extremum_window_eight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A second window depth: the Hillis-Steele network gains a stage, and the
    per-symbol reset has to keep working across it."""
    monkeypatch.setenv("DAU_EXTREMUM_WINDOW", "8")
    _core(tmp_path, "rolling-extremum", {"WINDOW": 8})


@pytest.mark.parametrize("window", [2, 4, 16])
def test_rolling_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, window: int) -> None:
    """The declared minimum, the default and a deeper network: each window
    adds a stage, and the per-partition reset has to hold across all of them."""
    monkeypatch.setenv("DAU_ROLLING_WINDOW", str(window))
    _core(tmp_path, "rolling-window", {"WINDOW": window})


@pytest.mark.parametrize("depth", [2, 16])
def test_rolling_time_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, depth: int) -> None:
    """The declared minimum, where most windows overflow, and the default."""
    monkeypatch.setenv("DAU_TIME_WINDOW_DEPTH", str(depth))
    _core(tmp_path, "rolling-time-window", {"DEPTH": depth})


def test_partition_scan(tmp_path: Path) -> None:
    _core(tmp_path, "partition-scan")


def test_partition_skip(tmp_path: Path) -> None:
    _core(tmp_path, "partition-skip")


def test_local_peak(tmp_path: Path) -> None:
    _core(tmp_path, "local-peak")


@pytest.mark.parametrize("lag", [1, 2, 5, 256])
def test_partition_lag(tmp_path: Path, lag: int) -> None:
    """The declared minimum, the default, a ring whose length is not a
    power of two, and the declared maximum. The bench reads LAG from the
    DUT."""
    _core(tmp_path, "partition-lag", {"LAG": lag})


def test_grid_sampled_variance(tmp_path: Path) -> None:
    _core(tmp_path, "grid-sampled-variance")


def test_bucket_agg_chain(tmp_path: Path) -> None:
    # the fused bar stage behind the time-bars tile: this package's time-bucket
    # key streaming into dau-core's generic aggregator, selected into OHLCV bars
    # downstream
    _run(
        tmp_path,
        sources=(core("time-bucket-key").source_path(), core("grouped-field-aggregation").source_path(), _SV_TB_DIR / "dau_bucket_agg_chain.sv"),
        hdl_toplevel="dau_bucket_agg_chain",
        test_module=f"{_BENCHES}.dau_bucket_agg_chain_tb",
    )

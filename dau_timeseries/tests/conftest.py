import pytest
from dau_core.config import load_config


@pytest.fixture(autouse=True, scope="session")
def _composed() -> None:
    load_config(["+dau-timeseries=cores"])

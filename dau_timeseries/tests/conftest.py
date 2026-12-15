import pytest

from dau_timeseries.config import register


@pytest.fixture(autouse=True, scope="session")
def _registered() -> None:
    register()

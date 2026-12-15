"""dau-timeseries' hydra config: the ``dau-timeseries`` group, whose ``cores``
option declares this package's cores and tiles.

The ``hydra.lernaplugins`` entry point puts this directory on the search path
when the package is installed. Being on the search path makes the group
available; ``+dau-timeseries=cores`` (or a design's defaults list) selects it.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ("CONFIG_DIR", "register")

CONFIG_DIR = Path(__file__).parent


def register() -> None:
    """Compose this package's cores and tiles into dau-core's registry.

    The config directory goes on the search path here too, so this works
    from a source checkout that never installed the entry point. A group the
    registry already holds is kept, whoever composed it."""
    from ccflow import ModelRegistry
    from dau_core.config import load_config

    if "dau-timeseries" in ModelRegistry.root().models:
        return
    load_config(["+dau-timeseries=cores"], config_dir=str(CONFIG_DIR))

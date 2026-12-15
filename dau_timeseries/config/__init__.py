"""dau-timeseries' hydra config: the ``dau-timeseries`` group, whose ``cores``
option declares this package's cores and tiles.

The ``hydra.lernaplugins`` entry point puts this directory on the search path
when the package is installed. Being on the search path makes the group
available; ``+dau-timeseries=cores`` (or a design's defaults list) selects it.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ("CONFIG_DIR",)

CONFIG_DIR = Path(__file__).parent

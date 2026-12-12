"""MacroCurve Atlas: vintage-aware macro and yield-curve research."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("macrocurve-atlas")
except PackageNotFoundError:  # pragma: no cover - source-tree fallback
    __version__ = "0.1.0"

__all__ = ["__version__"]

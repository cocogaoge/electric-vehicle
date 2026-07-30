"""Heat-pump COP lookup and power-conversion utilities."""

from .cop_model import CopMap, HeatPumpResult

__all__ = ["CopMap", "HeatPumpResult"]
"""Public interfaces for the heat-pump COP module."""

from .cop_model import CopMap, HeatPumpCopMaps, HeatPumpResult

__all__ = ["CopMap", "HeatPumpCopMaps", "HeatPumpResult"]

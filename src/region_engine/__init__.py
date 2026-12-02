"""Real-time 2D region classification from shortest-distance-to-boundary readings."""
from .classifier import CrossingDetector, RegionClassifier
from .config import AppConfig, ConfigError, load_config
from .models import Region
from .simulation import Simulation, Tick, summarize

__all__ = ["AppConfig", "ConfigError", "CrossingDetector", "Region", "RegionClassifier",
           "Simulation", "Tick", "load_config", "summarize"]
__version__ = "0.1.0"

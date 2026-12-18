"""SCALE: training-only support calibration for frozen representations."""

from .api import ScaleResult, fit_predict_scale
from .search import DEFAULT_PARAMETERS, SEARCH_SPACE

__all__ = ["DEFAULT_PARAMETERS", "SEARCH_SPACE", "ScaleResult", "fit_predict_scale"]
__version__ = "0.2.0"

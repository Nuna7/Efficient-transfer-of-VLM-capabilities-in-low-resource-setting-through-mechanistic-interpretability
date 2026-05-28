"""data package — dataset loaders for all four tasks."""

from data.xm3600 import load_xm3600, load_xm3600_multilingual
from data.xgqa import load_xgqa
from data.marvl import load_marvl
from data.pope_ml import load_pope_multilingual

__all__ = [
    "load_xm3600",
    "load_xm3600_multilingual",
    "load_xgqa",
    "load_marvl",
    "load_pope_multilingual",
]

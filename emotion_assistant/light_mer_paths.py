"""Canonical local model paths for the desktop Light-MER worker."""

from .paths import RUNTIME


LIGHT_MER_ROOT = RUNTIME / "light-mer-stage2"
LIGHT_MER_ASSETS = LIGHT_MER_ROOT / "assets"
LIGHT_MER_HEAD_PROFILE = LIGHT_MER_ROOT / "frozen-head-study" / "head.json"
SHARED_MODEL_DEPS = RUNTIME / "model-deps"

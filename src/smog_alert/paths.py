import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("SMOG_DATA_DIR", ROOT / "data"))
RAW = DATA / "raw"
CLEAN = DATA / "clean"
MODELS = Path(os.environ.get("SMOG_MODELS_DIR", ROOT / "models"))

for _p in (RAW, CLEAN, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

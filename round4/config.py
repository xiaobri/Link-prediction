import os
from pathlib import Path

HOME = Path(os.getenv("LP_ROOT", "."))
DATA = HOME / "data"
ROOT = HOME / "runs" / "round4"
DTGB = ("Enron", "Amazon_movies", "Yelp", "Googlemap_CT", "Stack_elec",
        "Stack_ubuntu", "GDELT", "ICEWS1819")
EXTERNAL = ("wikipedia", "reddit", "lastfm")
NAMES = DTGB + EXTERNAL
PURE = ("uniform", "frequency", "recent")
TEST = ("hidden", "uniform", "neighbors", "sqrt")
SEEDS = tuple(range(5))
BASE = list(range(24)) + [34, 35]
ORDERED = BASE + list(range(36, 54))

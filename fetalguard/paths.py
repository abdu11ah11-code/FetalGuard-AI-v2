"""Filesystem layout. Raw data lives in data/external (git-ignored); derived tables in data/processed/v2."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXTERNAL = DATA / "external"
PROCESSED = DATA / "processed" / "v2"
SPLITS = DATA / "splits"
REPORTS = ROOT / "reports" / "v2"

UCI_RAW_DIR = DATA / "raw"
UCI_XLS = EXTERNAL / "uci_ctg" / "CTG.xls"
CTU_DIR = EXTERNAL / "ctu_uhb"
JNU_DIR = EXTERNAL / "jnu_ctg" / "JNU-CTG"

SEED = 42
FS = 4.0  # common sampling rate (Hz) for every raw-signal dataset after preprocessing

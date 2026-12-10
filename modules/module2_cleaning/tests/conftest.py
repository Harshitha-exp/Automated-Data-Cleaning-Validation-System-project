"""Puts src/ on the import path so tests can `import clean`, `import impute_ml`, etc."""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import sys
from pathlib import Path


def test_evals_dir_on_sys_path():
    evals_dir = Path(__file__).resolve().parents[1] / "evals"
    assert str(evals_dir) in [str(Path(p).resolve()) for p in sys.path]

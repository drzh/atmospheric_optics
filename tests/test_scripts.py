import importlib
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("name", ("controlled_model_comparison", "controlled_threshold_replay"))
def test_scripts_import_silently_and_offer_help(name, capsys):
    module = importlib.import_module(f"scripts.{name}")
    assert callable(module.main)
    assert capsys.readouterr().out == ""
    result = subprocess.run(
        [sys.executable, "-m", f"scripts.{name}", "--help"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, check=True,
    )
    assert "usage:" in result.stdout

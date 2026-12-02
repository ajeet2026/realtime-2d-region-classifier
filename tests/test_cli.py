from pathlib import Path

from region_engine.cli import main

CFG = str(Path(__file__).resolve().parent.parent / "configs" / "default.toml")


def test_cli_runs_and_prints_summary(capsys):
    assert main(["-c", CFG, "--duration", "30"]) == 0
    out = capsys.readouterr().out
    assert "accuracy" in out and "->" in out


def test_cli_bad_config_returns_error_code(capsys):
    assert main(["-c", "missing.toml"]) == 2
    assert "Config error" in capsys.readouterr().err

import subprocess
import sys


def test_protocol_cli_is_available():
    result = subprocess.run(
        [sys.executable, "-m", "flygcl.protocol_cli", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "generate" in result.stdout


def test_runner_cli_has_no_method_switch():
    result = subprocess.run(
        [sys.executable, "-m", "flygcl.runner", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "--method" not in result.stdout

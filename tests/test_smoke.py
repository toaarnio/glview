import os
import subprocess
import time
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "smoke.ppm"


def has_display():
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def run(cmd, cwd=None, timeout=120, env=None):
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def run_ok(cmd, cwd=None, timeout=120, env=None):
    result = run(cmd, cwd=cwd, timeout=timeout, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


@pytest.fixture(scope="session")
def installed_wheel(tmp_path_factory):
    tmpdir = tmp_path_factory.mktemp("glview-smoke")
    venv_dir = tmpdir / "venv"
    python = venv_dir / "bin" / "python"
    glview = venv_dir / "bin" / "glview"
    run_ok(["uv", "venv", str(venv_dir)], cwd=ROOT)
    run_ok(["uv", "build", "--wheel", "--out-dir", str(tmpdir)], cwd=ROOT)
    (wheel,) = tmpdir.glob("*.whl")
    run_ok(
        ["uv", "pip", "install", "--python", str(python), str(wheel)],
        cwd=ROOT,
        timeout=300,
    )

    return {
        "venv_dir": venv_dir,
        "python": python,
        "glview": glview,
    }


def test_installed_entry_point_prints_version(installed_wheel):
    result = run_ok([str(installed_wheel["glview"]), "--version"], cwd=ROOT)
    assert "glview version" in result.stdout


@pytest.mark.skipif(not has_display(), reason="A graphical display is required for the startup smoke test")
def test_installed_app_reaches_window_gl_and_first_frame(installed_wheel, tmp_path):
    # The second --verbose enables per-frame timings after the GL render passes.
    log = tmp_path / "glview.log"
    with log.open("w") as stream, subprocess.Popen(
        [str(installed_wheel["glview"]), "--verbose", "--verbose", str(DATA)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
        stdout=stream,
        stderr=subprocess.STDOUT,
    ) as proc:
        try:
            deadline = time.monotonic() + 60
            while proc.poll() is None and time.monotonic() < deadline:
                output = log.read_text()
                if "frame-to-frame interval" in output:
                    assert "Pyglet & native OpenGL initialized" in output
                    assert "starting Pyglet event loop" in output
                    return
                time.sleep(0.1)
            pytest.fail(f"No frame rendered (exit code: {proc.poll()})\n{log.read_text()}")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

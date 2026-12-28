"""Check entry points, then run the real main loop using SDL's headless drivers."""

import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


def run_script(script: str, *, audio_driver: str = "dummy") -> None:
    result = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": audio_driver},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("entry_point", ("script", "module"))
def test_entry_points_call_main(entry_point: str) -> None:
    with patch("shooter.app.main") as main:
        if entry_point == "script":
            runpy.run_path("shooter.py", run_name="__main__")
        else:
            runpy.run_module("shooter", run_name="__main__")
    main.assert_called_once_with()


def test_initialization_render_and_quit() -> None:
    run_script("""
import runpy
import pygame
from unittest.mock import patch
from shooter import game
from shooter.constants import SAMPLE_RATE

frames = 0
draw_frame = game.draw_frame

def draw(*args, **kwargs):
    global frames
    assert pygame.mixer.get_init() == (SAMPLE_RATE, -16, 1), pygame.mixer.get_init()
    assert pygame.mixer.get_num_channels() == 16
    draw_frame(*args, **kwargs)
    frames += 1
    if frames == 3:
        pygame.event.post(pygame.event.Event(pygame.QUIT))

try:
    with patch.object(game, 'draw_frame', draw):
        runpy.run_module('shooter', run_name='__main__')
except SystemExit as exc:
    assert exc.code in (None, 0), exc.code
assert frames == 3, frames
assert not pygame.get_init()
assert not pygame.display.get_init()
assert pygame.mixer.get_init() is None
""")


def test_unavailable_audio_allows_firing_pausing_and_resuming() -> None:
    run_script(
        """
import pygame
from unittest.mock import patch
from shooter import app, game
from shooter.constants import INITIAL_AMMO

fire = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1)
escape = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, scancode=pygame.KSCAN_ESCAPE)
events = [[fire], [escape], [escape], [pygame.event.Event(pygame.QUIT)]]

def draw(state, *args):
    assert pygame.mixer.get_init() is None
    assert state.ammo[0] == INITIAL_AMMO[0] - 1

with (
    patch.object(pygame.event, "get", side_effect=events),
    patch.object(game, "draw_frame", side_effect=draw) as frames,
    patch.object(game, "draw_pause_overlay", wraps=game.draw_pause_overlay) as pause,
):
    try:
        app.main()
    except SystemExit as exc:
        assert exc.code in (None, 0), exc.code
assert frames.call_count == 2
pause.assert_called_once()
assert not pygame.get_init()
""",
        audio_driver="unavailable",
    )


def test_startup_and_loop_failures_release_pygame_resources() -> None:
    run_script("""
import pygame
from unittest.mock import patch
from shooter import app
from shooter.types import Textures

def fail(*args):
    assert pygame.get_init()
    assert pygame.display.get_init()
    assert pygame.mixer.get_init() is not None
    raise RuntimeError('injected failure')

for operation in ('init_sounds', 'run_game'):
    # Keep real SDL resources and playback without regenerating procedural assets.
    with (
        patch.object(app, 'init_sounds', side_effect=lambda: {
            'music': pygame.mixer.Sound(buffer=bytes(2)),
        }),
        patch.object(app, 'generate_textures', return_value=Textures()),
        patch.object(app, operation, side_effect=fail),
    ):
        try:
            app.main()
        except RuntimeError as exc:
            assert str(exc) == 'injected failure', exc
        else:
            raise AssertionError('application swallowed the failure')
    assert not pygame.get_init(), operation
    assert not pygame.display.get_init(), operation
    assert pygame.mixer.get_init() is None, operation
""")


@pytest.mark.skipif(os.name == "nt", reason="run.sh needs a POSIX shell")
def test_run_script_finishes_failed_installs_and_applies_new_requirements(tmp_path: Path) -> None:
    # Stand-ins for python3, pip, and the venv's python record each step without a network.
    project, stubs = tmp_path / "project", tmp_path / "stubs"
    project.mkdir()
    stubs.mkdir()
    shutil.copy("run.sh", project)
    requirements = project / "requirements.txt"
    requirements.write_text("numpy\n")
    log, offline = tmp_path / "log", tmp_path / "offline"
    for name, body in (
        ("python3", f'mkdir -p "$3/bin" && cp "{stubs}/pip" "{stubs}/python" "$3/bin"'),
        ("pip", f'[ ! -e "{offline}" ]'),
        ("python", ""),
    ):
        stub = stubs / name
        stub.write_text(f'#!/bin/sh\necho {name} >> "{log}"\n{body}\n')
        stub.chmod(0o755)

    def run() -> tuple[bool, list[str]]:
        log.write_text("")
        env = {**os.environ, "PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}"}
        result = subprocess.run([project / "run.sh"], env=env, timeout=30, check=False)
        return result.returncode == 0, log.read_text().split()

    offline.touch()
    assert run() == (False, ["python3", "pip"])
    offline.unlink()
    assert run() == (True, ["pip", "python"])
    assert run() == (True, ["python"])
    requirements.write_text("numpy\npygame-ce\n")
    assert run() == (True, ["pip", "python"])

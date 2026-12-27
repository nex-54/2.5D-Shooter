# 2.5D Maze Shooter

A retro first-person shooter built in Python with Pygame CE, using a from-scratch raycasting engine. **Every asset is procedurally generated at runtime** — no images, no audio files, no external dependencies beyond Pygame and NumPy.

**This codebase is 100% AI-generated.**

## Screenshots

| | |
|---|---|
| ![Pistol vs. enemy](screenshots/enemy.jpg) | ![Gatling gun in a corridor](screenshots/gatling.jpg) |
| Pistol facing a regular enemy | Gatling gun cruising the maze |

![Boss fight with the shotgun](screenshots/boss.jpg)
*Shotgun showdown with the level boss — note the boss HP bar overhead.*

## Features

- **Raycasting 3D engine** — textured walls, floors, and ceilings rendered one column at a time
- **Procedural everything** — all wall textures, sprites, and sound effects synthesized in code at startup
- **5 weapons** — pistol, shotgun, gatling gun, rocket launcher, and a screen-clearing nuke
- **4 enemy types** — regular grunts, fast scouts, low-crawling spiders, and a level-end boss
- **Procedural level generation** — each level rewrites the maze, doors, and spawn points
- **Doors, jumping, sprinting, strafing**, and a live minimap
- **Fully typed** — passes `pyright` in strict mode

## Requirements

- Python 3.14+
- [Pygame CE](https://pyga.me/) and NumPy

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

```bash
./run.sh
```

Or, with the venv activated:

```bash
python shooter.py
# or, equivalently
python -m shooter
```

If Pygame cannot open an audio device, the game runs without music or sound effects.

## Controls

| Action | Keys |
|---|---|
| Move forward / back | `W` / `S` (or `↑` / `↓`) |
| Strafe left / right | `A` / `D` |
| Turn | Mouse, or `←` / `→` |
| Sprint | `Shift` |
| Jump | `Space` |
| Open door | `E` |
| Fire | Left mouse button, or `X` |
| Pistol / Shotgun / Gatling / Rockets | `1` / `2` / `3` / `4` |
| Nuke | `0` |
| Previous / next owned weapon | `Z` / `C` |
| Restart (on death) | `R` |
| Pause / resume | `Esc` (a click also resumes) |
| Quit | `Q` while paused, `Esc` on the game-over screen |

Type these cheat codes during gameplay (no Enter needed; case-insensitive):

- `IDDQD` — toggle god mode, preventing enemy and rocket self-damage. The HUD shows `[GOD]` while active.
- `IDKFA` — unlock all five weapons and refill every ammo pool to its maximum.

Each code plays a pickup sound when accepted. Cheats carry over between levels and reset on restart.
Codes are disabled while paused or on the game-over screen.

## Development Checks

With the virtual environment activated, install the development tools:

```bash
python -m pip install -r requirements-dev.txt
```

Run the same checks as CI:

```bash
ruff check .
ruff format --check .
pyright
python -m pytest -v
```

Use `ruff format .` to apply formatting. Ruff configuration lives in `pyproject.toml`. Pyright checks the package, entry point, and tests in strict mode without diagnostic suppressions; its configuration uses the project's `.venv`.

Run one test module or a single test with:

```bash
python -m pytest tests/test_cheats.py -v
python -m pytest tests/test_cheats.py::test_mistyped_codes_do_nothing_and_a_fresh_code_still_works -v
```

Pytest configuration lives in `pyproject.toml`. Shared fixtures are in `tests/conftest.py`, and reusable helpers are in `tests/support.py`.

## License

Released into the public domain under [The Unlicense](LICENSE). Do whatever you want with it.

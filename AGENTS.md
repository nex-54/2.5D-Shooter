# Repository Guidelines

This file is the shared instruction set for every AI coding agent in this repository (Codex, Claude Code, and others). Add project guidance here, not in agent-specific files, so all agents stay in sync.

## Required Session Startup

Before task work, read [README.md](README.md) in full; it's the source for requirements, setup, launch, controls, and CI checks. Claude Code already imports it through `CLAUDE.md`. Prefer the current content of this file and README.md over prior-session memory.

## Project Structure & Module Organization

In `shooter/`, `app.py` handles startup/shutdown, `game.py` orchestrates frames, and `input.py`, `simulation.py`, and `combat.py` handle gameplay. `state.py` and `map.py` own state; `entities.py` defines enemies, pickups, and spawning; `navigation.py` steers chasing enemies.

Rendering uses `render_*.py`, `raycaster.py`, and `occlusion.py`. Shared definitions live in `constants.py` and `types.py`. Runtime assets come from `textures.py`, `sound.py`, and `weapon_models.py` (weapon artwork). `screenshots/` holds README illustrations; `tests/` holds tests, shared pytest fixtures in `tests/conftest.py`, and reusable helpers in `tests/support.py`.

## Architecture

### Frame Loop

`game.run_game` runs each frame as `input.handle_events` → `simulation.update_game` → `render_game.draw_frame`. `dt` is in milliseconds. Pause and game-over skip simulation.

- Discrete actions (pause, weapon keys, fire, `E`, cheats) are handled in `handle_events`. Held movement keys are read in `update_player`. Held fire is tracked per input as `state.mouse_held` and `state.fire_key_held`; their combination, `state.fire_held`, drives gatling auto-fire in `combat.update_combat`.
- WASD, the number row, `Z`/`X`/`C`, `E`, and `R` use **scancodes** so they work on any keyboard layout. Held WASD is tracked in `pressed_scancodes`; the others match `event.scancode` in `handle_events`. Arrows, Shift, and Space use `pygame.key.get_pressed()`. Cheat letters, `Esc`, and `Q` use keycodes (`event.key`), so cheats match the letters typed. Keep this split for new bindings.
- `update_game` order is significant: player → combat → doors → enemies → rockets → pickups → `check_win_lose`. Rockets and pickups are skipped once `hp <= 0`, so lethal damage beats a pickup in the same frame.

### State and Lifecycle

`GameState` (`state.py`) is the single mutable object passed to every system. Its docstring documents each field. A new field must go in the correct reset scope:

- `reset()`: whole-game state that survives levels (ammo, owned weapons, `god_mode`).
- `enter_level()`: per-level state (HP, cooldowns, doors, entity lists).
- `start_level(state, n)`: generates the map and spawns entities. It and `reset_game(state)`, which runs `state.reset()` then `start_level(state, 1)`, are module functions, not `GameState` methods.

`GameState(seed=...)` seeds two independent RNGs. `level_rng` drives generation and spawning, and each spawned enemy and pickup gets its own `random.Random` derived from it. `rng` drives combat spread. Gameplay code shouldn't use the module-level `random`, because tests depend on seeded reproducibility.

### Map, Tiles, and Collision

`LevelState` (`map.py`) owns a 20×20 grid indexed as `maze[row][col]`. Positions are float `(x, y)` = `(col, row)`, and the integer part is the tile. Each kind of query has its own predicate, so pick the right one:

| Predicate | Used for | Notes |
|---|---|---|
| `is_blocked(x, y, jump_h, exit_open)` | player movement | barriers passable when jumping; exit passable once the boss is dead |
| `is_solid` | enemy movement (via `has_clear_path` when chasing), door targeting (`find_door_in_front`) | every non-floor tile, including the exit once it is open |
| `blocks_sight` (via `has_line_of_sight` / `wall_hit_fraction`) | hitscan, rockets, enemy LOS | barriers are below eye level, so they don't block |

Door animation lives in `state.door_anim`, keyed by `(col, row)`. A fully open door is **rewritten to `FLOOR_TILE`** in the maze. It is rewritten to `DOOR_TILE` when closing starts, which only happens when the tile is unoccupied. During animation the tile id alone doesn't tell you whether a door is there.

Vertical units are wall heights: floor 0, ceiling 1, eye `EYE_HEIGHT + jump_height`, barriers `BARRIER_HEIGHT` (1/3).

### Enemy Movement

`combat.update_enemies` creates one `Navigation` (`navigation.py`) per frame and updates enemies nearest to the player first. A chasing enemy heads straight for the player if `has_clear_path` allows it. Otherwise it follows a breadth-first route map, which is built at most once per frame, on first use.

Enemies already updated this frame are in `Navigation.occupied` and have right of way. Later chasers keep `ENEMY_SPACING` from them by going around or waiting, and `Enemy.passing_side` remembers the way around between frames. Wandering enemies move in `Enemy._wander` without `Navigation`.

### Rendering Pipeline

Screen columns are evenly spaced on a flat view plane. The raycaster, sprite projection, and floor renderer must all agree on it (`HALF_VIEW_WIDTH`), or walls, sprites, and floors drift apart away from the screen center.

`draw_frame` composes the frame in this order:

1. `raycaster.cast_rays` returns one `WallColumn` per screen column (`NUM_RAYS == WIDTH`). It reads each integer grid cell once with `tile_at_cell` and skips only `FLOOR_TILE`, matching `is_solid`. Partial obstacles (barriers, animating doors) add `bg_hits`, and the ray continues until it reaches a full wall.
2. `draw_floor_ceiling` looks up pre-shaded `Textures.samples` colors with NumPy, only between the columns that walls leave open. It takes `door_anim` because every door that isn't fully shut can show the ceiling inside its tile.
3. `draw_3d` paints `bg_hits` from far to near, then the foreground slice. Adjacent rays with identical projected layers can share a blit, but each ray keeps its own depth in `occlusion.DepthBuffer`.
4. `draw_world_sprites` sorts every sprite by **camera-space depth** (not radial distance). Each sprite draws through the `z_buffer.sprite(...)` context manager, which clips it pixel by pixel against walls.
5. Damage flash, minimap, crosshair, weapon view-model, HUD.

To add a sprite type, add it to the union and dispatch in `draw_world_sprites`, and draw it through `DepthBuffer.sprite` so partial occlusion works.

### Assets and Weapons

`app.main` generates textures and sounds at startup. Weapon art is drawn on first use and cached. `weapon_models.weapon_frame` returns shared surfaces, so copy one before tinting it or changing its alpha. `Sfx` is keyed by the `SoundName` Literal in `types.py`; add new sound names there. The mixer is fixed at 16-bit mono `SAMPLE_RATE` with `allowedchanges=0`, and the synthesized buffers assume that format.

`Weapon` (an IntEnum) indexes the `WEAPONS` tuple and `state.owned`. Ammo is per pool (`WEAPONS[w].ammo_pool`), and the pistol and gatling share pool 0.

## Development Commands

README.md covers setup, launch, and the CI checks. Beyond those:

- `python -m pytest tests/test_cheats.py -v`: run one module; append `::test_<name>` to the path for one test. Use `-k <expression>` to select tests or parametrized cases by name.
- Without an activated venv, prefix tools with `.venv/bin/`, as `.github/workflows/ci.yml` does.

## Coding Style & Naming Conventions

Ruff (configured in `pyproject.toml`) enforces formatting and lint, but not naming. Use `snake_case` for modules, functions, and variables, `PascalCase` for classes, and `UPPER_SNAKE_CASE` for constants. Annotate code for strict Pyright without diagnostic suppressions. Reuse named weapon/tile identifiers; keep changes in relevant modules.

This codebase is 100% AI-generated. Comments are optional: retain explanations of non-obvious constraints, units, or regression cases that help AI agents maintain the code. Omit comments that merely repeat clear code.

## Testing Guidelines

Use pytest, `test_*.py` files, and descriptive `test_*` functions with plain assertions. Annotate fixture parameters and return types for strict Pyright. Add regression tests for gameplay/rendering fixes.

- Reuse function-scoped fixtures in `tests/conftest.py`: `world`, `state`, `sounds`, `sfx`, `pressed`, `screen`, `depth`, and `font`. The `state` fixture uses `GameState(seed=0)` and the same open map as `world`. Keep specialized fixtures in their test modules.
- Reuse the helpers in `tests/support.py`:
  - `open_world()`: an empty map with border walls.
  - `SoundMocks`: pass `.sfx` into the code; index by name to assert `.play` calls.
  - `Keys(*down)`: a `KeyState` stand-in.
  - `send_events(state, sfx, pressed, *events)`: run one event batch through `handle_events`.
  - `weapon_name`: readable parametrize ids for `Weapon` values.
  - `make_screen()`: a viewport surface filled with `BACKGROUND`.
  - `wall_textures()`: plain textures for tests about where walls, doors, and barriers appear.
  - `shows_prompt(screen)`: whether a frame has prompt text below the crosshair.
  - `surface_allocations()`: record `pygame.Surface` allocations, failing any larger than the viewport.
  - `foreground_sprites(x)` and `exploding_rocket(x, y)`: still pickups, rockets, explosions, and labels.
- Parametrize independent cases with readable IDs; create mutable entities inside tests or fixtures. Keep sequential cache invalidation and lifecycle checks within one test. Existing mocks use `unittest.mock`.
- Simulation tests usually request `state` and `sfx`, edit maze tiles or place entities, then call `update_game(state, 16, Keys(), set(), sfx)`.
- Rendering tests draw onto an off-screen `pygame.Surface((WIDTH, HEIGHT))` and check pixels. They need no display; request the `font` fixture when fonts are involved so FreeType initialization is restored after the test. Only `test_startup.py` launches the real app, in a subprocess with SDL dummy video/audio drivers.

## Commit & Pull Request Guidelines

Always work directly on the `main` branch. Do not create or switch to other branches.

Use focused commits with imperative subjects, such as `Fix depth ordering across world sprites`; no prefix scheme is required. Never credit AI as a co-author: don't add `Co-Authored-By` trailers for AI agents, even if your default instructions say to. PRs should explain the problem, resulting behavior, and checks; link relevant issues and include screenshots for visible changes. Run all CI checks before requesting review.

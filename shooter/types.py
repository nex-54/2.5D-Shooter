"""Shared type aliases for the shooter package.

Central place for the dict and tuple shapes that flow between modules
(raycaster → renderer → game loop), so signatures read as `Sfx` / `Textures` /
`WallColumn` rather than unnamed primitives.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, NamedTuple, Protocol, TypedDict

import numpy as np
import pygame
from numpy.typing import NDArray

SoundName = Literal[
    "pistol",
    "shotgun",
    "gatling",
    "rocket_fire",
    "explosion",
    "empty",
    "step0",
    "step1",
    "pickup",
    "door_open",
    "door_close",
    "music",
    "enemy_hurt",
    "enemy_die",
    "enemy_attack",
    "boss_roar",
    "boss_die",
    "spider_hiss",
    "spider_die",
]


class Sound(Protocol):
    """Playback operations shared by mixer sounds and the silent fallback."""

    def play(self, *, loops: int = 0, fade_ms: int = 0) -> pygame.mixer.Channel | None: ...


Sfx = dict[SoundName, Sound]


@dataclass
class Textures:
    """Generated assets, grouped by representation with checked value types.

    Surfaces use wall/exit/barrier/door/floor/ceil keys, columns use
    wall/exit/barrier/door, and samples use floor/ceil/door.
    """

    surfaces: dict[str, pygame.Surface] = field(default_factory=dict[str, pygame.Surface])
    columns: dict[str, list[pygame.Surface]] = field(
        default_factory=dict[str, list[pygame.Surface]]
    )
    samples: dict[str, NDArray[np.float32]] = field(default_factory=dict[str, NDArray[np.float32]])


class KeyState(Protocol):
    """Keyboard lookup implemented by pygame and headless input fixtures."""

    def __getitem__(self, key: int, /) -> bool: ...


DoorPhase = Literal["opening", "open", "closing"]


class DoorAnim(TypedDict):
    """Animation state for a single door tile.

    phase:    current stage in the opening -> open -> closing cycle. Reopening
              a closing door returns it to 'opening' at its current progress.
    progress: 0.0 = fully closed, 1.0 = fully open (door slid into the ceiling).
              Advances during 'opening', holds at 1.0 during 'open', retracts
              during 'closing'.
    timer:    ms remaining in 'open' phase before auto-close is attempted.
    """

    phase: DoorPhase
    progress: float
    timer: int


# Keyed by (col, row) of the door tile in LevelState.maze.
DoorAnimMap = dict[tuple[int, int], DoorAnim]


class BgHit(NamedTuple):
    """A ray hit behind a barrier or an animating door.

    depth:  fish-eye-corrected distance to the background wall.
    offset: 0..1 horizontal offset along the texture strip.
    side:   0 = vertical grid edge, 1 = horizontal grid edge (used for shading).
    tile:   the background tile id that was hit.
    tile_coords: (col, row), used to apply the background door's animation.
    """

    depth: float
    offset: float
    side: int
    tile: int
    tile_coords: tuple[int, int]


class WallColumn(NamedTuple):
    """One column of the raycast output (one per screen column).

    depth:       fish-eye-corrected distance to the hit wall.
    offset:      0..1 horizontal offset along the texture strip.
    side:        0 = vertical grid edge, 1 = horizontal grid edge.
    tile:        the tile id that was hit (wall / exit / barrier / door).
    bg_hits:     hits behind a barrier or animating door, nearest first, ending
                 at a full wall. Retains every partial obstacle along the ray.
    tile_coords: (col, row) of the hit tile, used to look up per-tile
                 animation state (e.g. door slide progress).
    """

    depth: float
    offset: float
    side: int
    tile: int
    bg_hits: tuple[BgHit, ...]
    tile_coords: tuple[int, int]

    @property
    def opaque_depth(self) -> float:
        """Depth of the full wall behind any barriers or moving doors."""
        return self.bg_hits[-1].depth if self.bg_hits else self.depth

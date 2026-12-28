"""Volume settings must change what the player hears by the amount they say."""

from collections.abc import Iterator

import numpy as np
import pygame
import pytest

from shooter.constants import SAMPLE_RATE
from shooter.sound import init_sounds
from shooter.types import SoundName


@pytest.fixture
def mixer(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    pygame.mixer.init(SAMPLE_RATE, -16, 1, allowedchanges=0)
    try:
        yield
    finally:
        pygame.mixer.quit()


def no_noise(_low: float, _high: float) -> float:
    return 0.0


@pytest.mark.usefixtures("mixer")
@pytest.mark.parametrize("setting, sound", (("MUSIC_VOLUME", "music"), ("MASTER_VOLUME", "pistol")))
def test_small_volume_changes_scale_the_loudness(
    setting: str, sound: SoundName, monkeypatch: pytest.MonkeyPatch
) -> None:
    def loudness(volume: float) -> float:
        monkeypatch.setattr(f"shooter.sound.{setting}", volume)
        effect = init_sounds()[sound]
        assert isinstance(effect, pygame.mixer.Sound)
        samples = np.frombuffer(effect.get_raw(), np.int16)
        return float(np.abs(samples).max()) * effect.get_volume()

    # Leave out the random noise so both renditions play the same notes.
    monkeypatch.setattr("shooter.sound.random.uniform", no_noise)
    # SDL keeps only 128 volume steps, which used to round these to the same level.
    assert loudness(0.13) / loudness(0.12) == pytest.approx(13 / 12, rel=0.01)

"""Volumes and pitches must match what the settings and synthesis code ask for."""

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


def synthesize(sound: SoundName) -> pygame.mixer.Sound:
    effect = init_sounds()[sound]
    assert isinstance(effect, pygame.mixer.Sound)
    return effect


@pytest.mark.usefixtures("mixer")
@pytest.mark.parametrize("setting, sound", (("MUSIC_VOLUME", "music"), ("MASTER_VOLUME", "pistol")))
def test_small_volume_changes_scale_the_loudness(
    setting: str, sound: SoundName, monkeypatch: pytest.MonkeyPatch
) -> None:
    def loudness(volume: float) -> float:
        monkeypatch.setattr(f"shooter.sound.{setting}", volume)
        effect = synthesize(sound)
        samples = np.frombuffer(effect.get_raw(), np.int16)
        return float(np.abs(samples).max()) * effect.get_volume()

    # Leave out the random noise so both renditions play the same notes.
    monkeypatch.setattr("shooter.sound.random.uniform", no_noise)
    # SDL keeps only 128 volume steps, which used to round these to the same level.
    assert loudness(0.13) / loudness(0.12) == pytest.approx(13 / 12, rel=0.01)


@pytest.mark.usefixtures("mixer")
@pytest.mark.parametrize(
    "sound, start, end",
    (("rocket_fire", 900, 200), ("spider_die", 800, 590), ("door_close", 120, 102)),
)
def test_effects_glide_steadily_between_their_pitches(
    sound: SoundName, start: float, end: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("shooter.sound.random.uniform", no_noise)
    samples = np.frombuffer(synthesize(sound).get_raw(), np.int16)
    # Without noise, each rising zero crossing completes one cycle of the tone.
    cycles = np.flatnonzero((samples[:-1] < 0) & (samples[1:] >= 0))
    pitches = SAMPLE_RATE / np.diff(cycles)
    assert pitches[0] == pytest.approx(start, rel=0.1)
    assert pitches[-1] == pytest.approx(end, rel=0.1)
    # Whole samples round each cycle, but the pitch must never turn around.
    assert (np.diff(pitches) < 0.05 * pitches[:-1]).all()

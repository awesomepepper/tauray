from __future__ import annotations

from collections import Counter
from pathlib import Path
import runpy


GENERATOR = (
    Path(__file__).resolve().parents[3]
    / "tools"
    / "make_quest3_d1_small_dataset.py"
)


def test_quest3_d1_small_corpus_contract() -> None:
    module = runpy.run_path(str(GENERATOR))
    scenes = module["SCENES"]
    names = [str(scene["name"]) for scene in scenes]

    assert len(names) == 10
    assert len(set(names)) == 10
    assert "classroom" not in names
    assert Counter(scene["split"] for scene in scenes) == {
        "train": 5,
        "validation": 2,
        "test": 3,
    }
    assert module["CAPTURE_ALGORITHMS"] == {"B": "off", "C": "on"}
    assert module["NOISY_SEEDS"] == (330001, 330002)
    assert module["CAPACITY_PILOT_SCENE"] == "bathroom"
    assert module["CAPACITY_PILOT_POSE_IDS"] == ("p00", "p01")
    assert module["VULKAN_DEVICE_INDICES"] == (0, 2)
    assert len(module["POSES"]) == 16

    samples_per_state = len(module["CAPTURE_ALGORITHMS"]) * len(
        module["NOISY_SEEDS"]
    )
    assert len(scenes) * len(module["POSES"]) == 160
    assert len(scenes) * len(module["POSES"]) * samples_per_state == 640

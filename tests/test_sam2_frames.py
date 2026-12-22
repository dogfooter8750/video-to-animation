# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Video frames reach SAM 2 one at a time. SAM 2 and torch are stand-ins here, so no model or GPU is needed."""
import re
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from motion import paths
from motion.backends import sam2_frames

MEAN, STD = (0.5, 0.25, 0.125), (0.5, 0.5, 0.25)


class Tensor(np.ndarray):
    def to(self, dtype, memory_format=None):
        return np.asarray(self, dtype=dtype, order="C").view(Tensor)


def pixels(value):
    return np.full((3, 2, 2), float(value)).view(Tensor)


@pytest.fixture
def stubs(monkeypatch):
    """Modules with exactly what the frame reader asks of torch and SAM 2."""
    torch = ModuleType("torch")
    torch.float32, torch.contiguous_format = np.float32, "contiguous"
    torch.tensor = lambda data, dtype: np.array(data, dtype)
    loaded = []

    def load(path, size):
        loaded.append(Path(path).name)
        return pixels(int(Path(path).stem)), 90, 160

    sam2, utils = ModuleType("sam2"), ModuleType("sam2.utils")
    misc, video = ModuleType("sam2.utils.misc"), ModuleType("sam2.sam2_video_predictor")
    misc._load_img_as_tensor = load
    video.load_video_frames = original = object()
    sam2.sam2_video_predictor, sam2.utils, utils.misc = video, utils, misc
    for name, module in (("torch", torch), ("sam2", sam2), ("sam2.utils", utils), ("sam2.utils.misc", misc),
                         ("sam2.sam2_video_predictor", video)):
        monkeypatch.setitem(sys.modules, name, module)
    return video, original, loaded


class Predictor:
    """Calls the loader the way SAM 2's `init_state` does."""

    def __init__(self, video, error=None):
        self.video, self.error = video, error

    def init_state(self, video_path, offload_video_to_cpu=False, **options):
        images, height, width = self.video.load_video_frames(
            video_path=video_path, image_size=2, offload_video_to_cpu=offload_video_to_cpu, img_mean=MEAN,
            img_std=STD, async_loading_frames=False, compute_device="cpu")
        if self.error:
            raise self.error
        return {"images": images, "size": (height, width), "offload": offload_video_to_cpu, "options": options}


def frames(folder, count):
    folder.mkdir(exist_ok=True)
    for i in range(count):
        (folder / f"{i}.jpg").write_bytes(b"jpeg")          # unpadded: by name, 10 would come before 2
    (folder / "notes.txt").write_bytes(b"not a frame")
    return folder


def test_frames_are_read_in_number_order_and_normalized_like_the_original(stubs, tmp_path):
    video, original, loaded = stubs
    state = sam2_frames.init_state(Predictor(video), frames(tmp_path / "f", 12), offload_state_to_cpu=True)
    assert state["offload"] is True and state["options"] == {"offload_state_to_cpu": True}
    assert len(state["images"]) == 12 and state["size"] == (90, 160)
    del loaded[:]                                            # the last file was read once for its size
    for i in range(12):
        image = state["images"][i]
        expected = (np.float32(i) - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
        assert image.dtype == np.float32 and image.flags.c_contiguous
        assert np.array_equal(image[:, 0, 0], expected), i
    assert loaded == [f"{i}.jpg" for i in range(12)]
    assert video.load_video_frames is original


def test_only_the_last_few_frames_stay_in_memory(stubs, tmp_path):
    video, _, loaded = stubs
    images = sam2_frames.init_state(Predictor(video), frames(tmp_path / "f", 10))["images"]
    for i in range(10):
        images[i]
    assert sam2_frames.KEEP == 3 and sorted(images.kept) == [7, 8, 9]
    del loaded[:]
    assert images[9] is images[9] and images[-1] is images[9] and loaded == []
    images[0]
    assert loaded == ["0.jpg"] and len(images.kept) == sam2_frames.KEEP
    with pytest.raises(IndexError):
        images[10]


@pytest.mark.parametrize("error", [None, RuntimeError("out of memory")])
def test_the_original_loader_is_put_back(stubs, tmp_path, error):
    video, original, _ = stubs
    folder = frames(tmp_path / "f", 1)
    if error:
        with pytest.raises(RuntimeError, match="out of memory"):
            sam2_frames.init_state(Predictor(video, error), folder)
    else:
        sam2_frames.init_state(Predictor(video), folder)
    assert video.load_video_frames is original


def test_an_empty_folder_fails_like_the_original(stubs, tmp_path):
    video, original, _ = stubs
    folder = frames(tmp_path / "empty", 0)
    with pytest.raises(RuntimeError, match=re.escape(f"no images found in {folder}")):
        sam2_frames.init_state(Predictor(video), folder)
    assert video.load_video_frames is original


def test_every_tracking_state_is_made_this_way():
    direct = [path.relative_to(paths.ROOT).as_posix() for path in (paths.ROOT / "motion").rglob("*.py")
              if path.name != "sam2_frames.py" and re.search(r"predictor\.init_state\(", path.read_text(encoding="utf-8"))]
    assert direct == []

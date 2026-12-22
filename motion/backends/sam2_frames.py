# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Hand SAM 2 its video frames one at a time.

SAM 2's own loader turns every frame into a 1024x1024 float32 tensor before tracking starts
(11.7 MiB a frame, 7 GiB for 600 frames) although the tracker looks at one frame at a time.
`init_state` swaps that loader while the state is being made, so the pinned SAM 2 source stays
untouched. A frame goes through the same steps in the same order as the original: `_load_img_as_tensor`,
float32, minus the mean, divided by the deviation. The numbers are bit for bit the same.

The frame folder must stay on disk until tracking ends.
"""
import os
from collections import OrderedDict

KEEP = 3


class Frames:
    """`len()` and `[i]`, which is all the predictor asks of the frames. Remembers the last few only."""

    def __init__(self, paths, size, mean, std, load):
        self.paths, self.size, self.mean, self.std, self.load = paths, size, mean, std, load
        self.kept = OrderedDict()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        import torch

        index = range(len(self.paths))[index]
        if index in self.kept:
            self.kept.move_to_end(index)
            return self.kept[index]
        # Plain C order like a row of the original stack: another layout can pick another convolution on the GPU.
        image = self.load(self.paths[index], self.size)[0].to(torch.float32, memory_format=torch.contiguous_format)
        image -= self.mean
        image /= self.std
        self.kept[index] = image
        while len(self.kept) > KEEP:
            self.kept.popitem(last=False)
        return image


def open_folder(video_path, image_size, img_mean, img_std):
    """The same answer as SAM 2's `load_video_frames` for a JPEG folder: frames, height, width."""
    import torch
    from sam2.utils.misc import _load_img_as_tensor

    names = [p for p in os.listdir(video_path) if os.path.splitext(p)[-1] in (".jpg", ".jpeg", ".JPG", ".JPEG")]
    names.sort(key=lambda p: int(os.path.splitext(p)[0]))
    if not names:
        raise RuntimeError(f"no images found in {video_path}")
    paths = [os.path.join(video_path, name) for name in names]
    mean = torch.tensor(img_mean, dtype=torch.float32)[:, None, None]
    std = torch.tensor(img_std, dtype=torch.float32)[:, None, None]
    _, height, width = _load_img_as_tensor(paths[-1], image_size)
    return Frames(paths, image_size, mean, std, _load_img_as_tensor), height, width


def init_state(predictor, folder, **options):
    """`predictor.init_state` on a JPEG folder, without holding every frame in memory."""
    from sam2 import sam2_video_predictor as module

    original = module.load_video_frames

    def load(video_path, image_size, offload_video_to_cpu, img_mean=(0.485, 0.456, 0.406),
             img_std=(0.229, 0.224, 0.225), async_loading_frames=False, compute_device=None):
        return open_folder(video_path, image_size, img_mean, img_std)

    try:
        module.load_video_frames = load
        return predictor.init_state(video_path=str(folder), offload_video_to_cpu=True, **options)
    finally:
        module.load_video_frames = original

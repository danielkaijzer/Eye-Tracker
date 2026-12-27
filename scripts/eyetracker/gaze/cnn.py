"""The gaze CNN: eye image in, gaze point in the scene image out.

Needs no calibration. Trained by scripts/extras/train_gaze_cnn.py. Needs torch, so
the App imports this only when there's a trained model to run.
"""
import math
from typing import Tuple

import cv2
import numpy as np
import torch
from torch import nn


class GazeNet(nn.Module):
    """(n, 1, height, width) images, 0-1 -> (n, 2) gaze, as a fraction of the
    scene image. No global pooling: where the eye is in the image matters.

    Each layer halves the image; larger images get more layers, down to ~10 px wide.
    Otherwise the last features would each see less than a whole pupil."""

    def __init__(self, height: int, width: int):
        super().__init__()
        layers, channels = [], 1
        for i in range(max(1, round(math.log2(width / 10)))):
            out = min(16 * 2 ** i, 64)
            layers += [nn.Conv2d(channels, out, 3, stride=2, padding=1),
                       nn.BatchNorm2d(out), nn.ReLU()]
            channels = out
        self.features = nn.Sequential(*layers, nn.Flatten())
        with torch.no_grad():
            self.features.eval()
            n = self.features(torch.zeros(1, 1, height, width)).shape[1]
            self.features.train()
        self.head = nn.Sequential(nn.Linear(n, 128), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(128, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 + self.head(self.features(x - 0.5))


class CnnGaze:
    """A trained model file, ready to run on live eye frames."""

    def __init__(self, path: str):
        torch.set_num_threads(1)    # ~5 ms at 160x120; more would compete with the cameras
        saved = torch.load(path, weights_only=True, map_location="cpu")
        self.size = tuple(saved["image_size"])      # width, height
        self.held_out_median_px = saved["held_out_median_px"]
        self._model = GazeNet(self.size[1], self.size[0])
        self._model.load_state_dict(saved["model"])
        self._model.eval()
        self.offset = np.zeros(2)       # one-point recenter; not saved

    def predict(self, gray_frame: np.ndarray) -> Tuple[float, float]:
        """Gaze as a fraction of the scene image, from the App's whole (640x480)
        gray eye frame, resized the way GazeDataset does. An answer comes back
        even if the eye is closed: check the pupil first."""
        small = cv2.resize(gray_frame, self.size, interpolation=cv2.INTER_AREA)
        with torch.inference_mode():
            x = torch.from_numpy(small)[None, None].float() / 255
            u, v = self._model(x)[0].numpy() + self.offset
        return float(u), float(v)

    def recenter(self, error: np.ndarray) -> None:
        """Remove an error (predicted - true, in predict()'s units) from every
        later prediction, on top of any earlier recenter."""
        self.offset = self.offset - error

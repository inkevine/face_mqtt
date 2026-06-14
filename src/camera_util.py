"""Shared camera helpers for the face-mqtt-servo project."""
from __future__ import annotations

import sys
from typing import Iterable, Optional, Sequence

import cv2

DEFAULT_CAMERA_INDEX = 1
_DEFAULT_FALLBACK: tuple[int, ...] = (1, 0, 2, 3)


def _capture_backend() -> int:
    """Use DirectShow on Windows for more reliable USB camera access."""
    if sys.platform == "win32":
        return cv2.CAP_DSHOW
    return cv2.CAP_ANY


def open_camera(
    index: Optional[int] = None,
    *,
    fallback_indices: Sequence[int] = _DEFAULT_FALLBACK,
) -> cv2.VideoCapture:
    """
    Open a camera by index, or try fallback_indices in order when index is None.
    Defaults to external USB camera at index 1.
    """
    backend = _capture_backend()
    indices: Iterable[int] = (index,) if index is not None else fallback_indices

    for idx in indices:
        cap = cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            print(f"Camera opened at index {idx}")
            return cap
        cap.release()

    raise RuntimeError(f"Failed to open camera. Tried indices: {list(indices)}")

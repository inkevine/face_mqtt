"""
Assessment-spec motor command vocabulary for MQTT and logging.

Published statuses (vision/dragonfly/movement):
  SCAN         — speaker not found; ESP8266 sweeps to re-acquire
  MOVED_LEFT   — enrolled speaker is left of frame center
  MOVED_RIGHT  — enrolled speaker is right of frame center
  CENTERED     — speaker in deadband; hold servo position
  STOPPED      — brief occlusion / re-acquisition; hold last position
  OUT_OF_FRAME — speaker left the frame; triggers search mode
"""

SCAN = "SCAN"
MOVED_LEFT = "MOVED_LEFT"
MOVED_RIGHT = "MOVED_RIGHT"
CENTERED = "CENTERED"
STOPPED = "STOPPED"
OUT_OF_FRAME = "OUT_OF_FRAME"

ALL_COMMANDS = (SCAN, MOVED_LEFT, MOVED_RIGHT, CENTERED, STOPPED, OUT_OF_FRAME)

# Tracking deadband: normalized horizontal face center (0 = left edge, 1 = right edge)
DEADBAND_LEFT = 0.40
DEADBAND_RIGHT = 0.60

# Hysteresis edges — prevents left/right command flicker near boundaries
HYST_LEFT_ENTER = 0.38
HYST_LEFT_EXIT = 0.43
HYST_RIGHT_EXIT = 0.57
HYST_RIGHT_ENTER = 0.62


def command_from_face_position(cx_norm: float) -> str:
    """Convert normalized face center x to a tracking command."""
    if cx_norm < DEADBAND_LEFT:
        return MOVED_LEFT
    if cx_norm > DEADBAND_RIGHT:
        return MOVED_RIGHT
    return CENTERED


class CommandSmoother:
    """Hysteresis + short confirmation to avoid motor command flicker."""

    def __init__(self, confirm_frames: int = 2):
        self._current = CENTERED
        self._pending: str | None = None
        self._pending_count = 0
        self._confirm_frames = confirm_frames

    @property
    def current(self) -> str:
        return self._current

    def reset(self) -> None:
        self._current = CENTERED
        self._pending = None
        self._pending_count = 0

    def _raw_command(self, cx_norm: float) -> str:
        if self._current == MOVED_LEFT:
            if cx_norm >= HYST_LEFT_EXIT:
                return MOVED_RIGHT if cx_norm > HYST_RIGHT_ENTER else CENTERED
            return MOVED_LEFT
        if self._current == MOVED_RIGHT:
            if cx_norm <= HYST_RIGHT_EXIT:
                return MOVED_LEFT if cx_norm < HYST_LEFT_ENTER else CENTERED
            return MOVED_RIGHT
        if cx_norm < HYST_LEFT_ENTER:
            return MOVED_LEFT
        if cx_norm > HYST_RIGHT_ENTER:
            return MOVED_RIGHT
        return CENTERED

    def update(self, cx_norm: float) -> str:
        raw = self._raw_command(cx_norm)
        if raw == self._current:
            self._pending = None
            self._pending_count = 0
            return self._current
        if raw == self._pending:
            self._pending_count += 1
            if self._pending_count >= self._confirm_frames:
                self._current = raw
                self._pending = None
                self._pending_count = 0
        else:
            self._pending = raw
            self._pending_count = 1
        return self._current


def is_tracking_command(status: str) -> bool:
    return status in (MOVED_LEFT, MOVED_RIGHT, CENTERED, STOPPED)

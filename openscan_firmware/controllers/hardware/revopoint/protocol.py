"""Wire protocol for the Revopoint Dual Axis Turntable (A230 / A230-II).

Everything in this module is pure (no I/O, no sleeps) so it is unit-testable
without hardware. The protocol facts encoded here are hardware-validated; see
``~/.hermes/skills/software-development/revopoint-turntable-ble/SKILL.md`` and
``docs/REVOPOINT_TURNTABLE.md`` for the measured behaviour that motivates each
rule.

Frames are ASCII, uppercase, no spaces, ``+`` ... ``;`` framed::

    +CT,TURNANGLE=<signed deg>;   incremental rotation
    +CT,TURNSPEED=<s/rev>;        rotation speed as a DURATION (bigger = slower)
    +CT,STOP;  +CT,TOZERO;
    +CR,TILTVALUE=<abs deg>;      absolute tilt, clamped to +/-30 by the firmware
    +CR,TILTSPEED=<s per 60deg>;  accepted and IGNORED by the firmware
    +CR,STOP;  +CR,TOZERO;

    +QT,CHANGEANGLE;              rotation readback
    +QR,TILTANGLE;                tilt readback (static / stuck on real hardware)

    replies:  +OK;   +DATA=<v>[,<v>...];   +FAIL,ERR=nnn;
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple

#: Physical travel limits of the tilt mechanism (degrees).
TILT_MIN_DEG = -30.0
TILT_MAX_DEG = 30.0

#: Fastest rotation setting accepted by the firmware (seconds per revolution).
ROTATION_SPEED_FLOOR_S_PER_REV = 17.5
#: Fastest tilt setting the firmware does not reject (seconds per 60 deg sweep).
TILT_SPEED_FLOOR_S_PER_SWEEP = 6.62

#: BLE local name advertised by the table.
ADVERTISED_NAME = "REVO_DUAL_AXIS_TABLE"


# ---------------------------------------------------------------------------
# Number / frame builders
# ---------------------------------------------------------------------------


def format_number(value: float) -> str:
    """Render a float the way the firmware expects it.

    Fixed-point (no exponent), no trailing zeros, no ``-0`` and never empty.
    """
    if value != value or value in (float("inf"), float("-inf")):  # NaN/inf guard
        raise ValueError(f"Cannot format non-finite value: {value!r}")
    s = f"{float(value):.4f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    if s in ("-0", "", "-"):
        s = "0"
    return s


def clamp_tilt(value: float) -> float:
    """Clamp a tilt target into the mechanism's hard +/-30 degree range."""
    return min(max(float(value), TILT_MIN_DEG), TILT_MAX_DEG)


def rotate(degrees: float) -> str:
    """Incremental rotation command (signed degrees)."""
    return f"+CT,TURNANGLE={format_number(degrees)};"


def set_rotation_speed(seconds_per_rev: float) -> str:
    """Set rotation speed in seconds per revolution (larger = slower)."""
    return f"+CT,TURNSPEED={format_number(seconds_per_rev)};"


STOP_ROTATION = "+CT,STOP;"
ZERO_ROTATION = "+CT,TOZERO;"
QUERY_ROTATION_ANGLE = "+QT,CHANGEANGLE;"
QUERY_ROTATION_SPEED = "+QT,TURNSPEED;"


def set_tilt(degrees: float) -> str:
    """Absolute tilt command; clamped to the hardware +/-30 degree range."""
    return f"+CR,TILTVALUE={format_number(clamp_tilt(degrees))};"


def set_tilt_speed(seconds_per_sweep: float) -> str:
    """Set tilt speed (accepted and ignored by the firmware)."""
    return f"+CR,TILTSPEED={format_number(seconds_per_sweep)};"


STOP_TILT = "+CR,STOP;"
ZERO_TILT = "+CR,TOZERO;"
QUERY_TILT_ANGLE = "+QR,TILTANGLE;"
QUERY_TILT_SPEED = "+QR,TILTSPEED;"


# ---------------------------------------------------------------------------
# Replies
# ---------------------------------------------------------------------------


class ReplyKind(Enum):
    """Kind of reply a command waits for."""

    OK = "ok"
    DATA = "data"
    ANY = "any"
    RAW = "raw"

    def matches(self, reply: "Reply") -> bool:
        """True when ``reply`` satisfies a waiter expecting this kind.

        A ``+FAIL`` reply always satisfies a waiter so firmware rejections are
        surfaced immediately instead of timing out.
        """
        if reply.is_fail:
            return True
        if self is ReplyKind.ANY:
            return True
        return reply.kind is self


@dataclass(frozen=True)
class Reply:
    """One decoded firmware reply frame (everything between ``+`` and ``;``)."""

    kind: ReplyKind
    values: Tuple[float, ...] = ()
    code: str = ""
    raw: str = ""

    @property
    def is_fail(self) -> bool:
        return (
            self.kind is ReplyKind.RAW
            and self.raw.upper().lstrip("+").startswith("FAIL")
        )

    @property
    def first(self) -> Optional[float]:
        return self.values[0] if self.values else None

    @property
    def last(self) -> Optional[float]:
        """Last numeric payload; the live value in multi-field replies."""
        return self.values[-1] if self.values else None

    @property
    def wire(self) -> str:
        """Best-effort reconstruction of the wire form (for logging)."""
        if self.kind is ReplyKind.OK:
            return "+OK;"
        if self.kind is ReplyKind.DATA:
            return "+DATA=" + ",".join(format_number(v) for v in self.values) + ";"
        if self.is_fail:
            return f"+FAIL,ERR={self.code};"
        return f"+{self.raw};"


def _parse_fail(body: str) -> Reply:
    """Parse a ``FAIL,ERR=nnn`` body into a RAW reply flagged as fail."""
    upper = body.upper()
    code = ""
    idx = upper.find("ERR=")
    if idx >= 0:
        code = body[idx + 4:].strip()
    return Reply(kind=ReplyKind.RAW, code=code, raw=body)


def parse_body(body: str) -> Reply:
    """Parse one complete reply body (between ``+`` and ``;``)."""
    text = body.strip()
    upper = text.upper()
    if upper in ("OK", "+OK"):
        return Reply(kind=ReplyKind.OK)
    if upper.startswith("+FAIL") or upper.startswith("FAIL"):
        return _parse_fail(text)
    payload: Optional[str] = None
    for prefix in ("+DATA=", "DATA=", "+DATA", "DATA"):
        if upper.startswith(prefix):
            payload = text[len(prefix):]
            break
    if payload is not None:
        values: List[float] = []
        for part in payload.split(","):
            part = part.strip()
            if not part:
                continue
            try:
                values.append(float(part))
            except ValueError:
                # Drop malformed fields, mirroring the hardware-validated
                # reference parser (compactMap over Double).
                continue
        return Reply(kind=ReplyKind.DATA, values=tuple(values))
    return Reply(kind=ReplyKind.RAW, raw=text)


class FrameDecoder:
    """Incremental ``+...;`` frame splitter for BLE notification chunks.

    Notifications may split a frame anywhere, and one notification may carry
    several complete frames. Feed chunks in, get complete :class:`Reply`
    objects out; the trailing partial frame is retained for the next chunk.
    """

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, chunk: str) -> List[Reply]:
        self._buffer += chunk
        replies: List[Reply] = []
        while ";" in self._buffer:
            segment, self._buffer = self._buffer.split(";", 1)
            segment = segment.strip()
            if segment:
                replies.append(parse_body(segment))
        # Guard against a broken peer growing the buffer without bound.
        if len(self._buffer) > 4096:
            self._buffer = self._buffer[-1024:]
        return replies

    def reset(self) -> None:
        """Drop any partial frame (e.g. when the link is torn down)."""
        self._buffer = ""


def split_frames(buffer: str) -> Tuple[List[Reply], str]:
    """Functional form of :class:`FrameDecoder` for tests / one-shot parsing."""
    decoder = FrameDecoder()
    replies = decoder.feed(buffer)
    return replies, decoder._buffer  # noqa: SLF001 - intentional for pure helper


# ---------------------------------------------------------------------------
# Reply correlation
# ---------------------------------------------------------------------------


def is_tilt_shaped(reply: Reply) -> bool:
    """True for a ``+DATA=min,max,current;`` tilt answer.

    Replies carry no query name, so the ``[min, max, current]`` shape with the
    mechanism's +/-30 limits is how a tilt answer is told apart from a rotation
    answer. A tilt answer landing on a rotation waiter (the 1 Hz UI poller
    crosstalk) must be discarded; otherwise the stuck tilt readback (0.3 deg)
    silently masquerades as a stable rotation heading.
    """
    if reply.kind is not ReplyKind.DATA or len(reply.values) < 3:
        return False
    return (
        abs(reply.values[0] - TILT_MIN_DEG) < 0.5
        and abs(reply.values[1] - TILT_MAX_DEG) < 0.5
    )


# ---------------------------------------------------------------------------
# Angle math
# ---------------------------------------------------------------------------


def normalize_angle(angle: float) -> float:
    """Wrap an angle into ``(-180, 180]``.

    The table reports the same physical heading inconsistently (``-156.5`` in
    one run, ``203.5`` in another). Every readback / comparison goes through
    this function so error metrics never see a phantom 360 degree jump.
    """
    v = math.fmod(float(angle), 360.0)
    if v > 180.0:
        v -= 360.0
    if v <= -180.0:
        v += 360.0
    return v


def angular_difference(start: float, end: float) -> float:
    """Shortest signed rotation taking ``start`` to ``end`` (wrap-safe)."""
    return normalize_angle(end - start)


# ---------------------------------------------------------------------------
# Software micro-stepped tilt
# ---------------------------------------------------------------------------


def _round2(value: float) -> float:
    return round(value * 100.0) / 100.0


def tilt_sequence(start: float, end: float, step_deg: float) -> List[float]:
    """Absolute tilt waypoints walking ``start`` -> ``end`` in <= ``step_deg`` steps.

    Always lands exactly on ``end`` (a short final step absorbs a non-multiple
    remainder); empty when already there. Values are rounded to 0.01 degrees so
    float accumulation never leaks wire garbage like ``19.999999999999996``.
    """
    delta = end - start
    if abs(delta) <= 1e-9:
        return []
    if step_deg <= 0:
        return [_round2(end)]
    direction = 1.0 if delta > 0 else -1.0
    waypoints: List[float] = []
    current = float(start)
    while True:
        remaining = abs(end - current)
        if remaining <= 1e-9:
            break
        nxt = end if remaining <= step_deg else current + direction * step_deg
        waypoints.append(_round2(nxt))
        current = nxt
    return waypoints


def tilt_increment_wait(
    step_deg: float,
    rate_deg_per_s: float,
    safety: float,
    margin_s: float,
) -> float:
    """Timed wait for one tilt increment at the measured hardware rate.

    The tilt readback is static and ``TILTSPEED`` is ignored by the firmware,
    so completion of each increment is a blind timed wait:
    ``step / rate * safety + margin``.
    """
    return max(0.0, step_deg) / max(rate_deg_per_s, 0.001) * safety + margin_s


def tilt_total_wait(
    start: float,
    end: float,
    step_deg: float,
    rate_deg_per_s: float,
    safety: float,
    margin_s: float,
    pause_s: float,
) -> float:
    """Total travel time of a micro-stepped tilt move."""
    total = 0.0
    previous = float(start)
    for waypoint in tilt_sequence(start, end, step_deg):
        total += tilt_increment_wait(
            abs(waypoint - previous), rate_deg_per_s, safety, margin_s
        ) + max(0.0, pause_s)
        previous = waypoint
    return total

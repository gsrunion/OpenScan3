"""Revopoint Dual Axis Turntable BLE backend.

This package provides a config-selectable alternative motion backend for
OpenScan3. Instead of driving GPIO stepper motors, the ``rotor`` (tilt) and
``turntable`` (rotation) axes can be mapped onto a Revopoint Dual Axis
Turntable (A230 / A230-II) connected over Bluetooth Low Energy.

See ``docs/REVOPOINT_TURNTABLE.md`` for architecture, mapping, configuration
and limitations.
"""

from openscan_firmware.controllers.hardware.revopoint.protocol import (
    TILT_MAX_DEG,
    TILT_MIN_DEG,
    Reply,
    ReplyKind,
    FrameDecoder,
    format_number,
    clamp_tilt,
    normalize_angle,
    angular_difference,
    is_tilt_shaped,
    tilt_sequence,
    tilt_increment_wait,
)
from openscan_firmware.controllers.hardware.revopoint.transport import (
    BleakTransport,
    RevopointBusyError,
    RevopointError,
    RevopointFirmwareError,
    RevopointNotConnectedError,
    RevopointTimeoutError,
    RevopointTransport,
    RevopointTransportError,
)

__all__ = [
    "TILT_MAX_DEG",
    "TILT_MIN_DEG",
    "Reply",
    "ReplyKind",
    "FrameDecoder",
    "format_number",
    "clamp_tilt",
    "normalize_angle",
    "angular_difference",
    "is_tilt_shaped",
    "tilt_sequence",
    "tilt_increment_wait",
    "BleakTransport",
    "RevopointBusyError",
    "RevopointError",
    "RevopointFirmwareError",
    "RevopointNotConnectedError",
    "RevopointTimeoutError",
    "RevopointTransport",
    "RevopointTransportError",
]

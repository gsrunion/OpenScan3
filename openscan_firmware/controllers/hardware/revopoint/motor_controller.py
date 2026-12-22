"""OpenScan3 motor controller backed by a Revopoint Dual Axis Turntable.

Implements the same controller interface as the GPIO stepper
:class:`~openscan_firmware.controllers.hardware.motors.MotorController`
(blocking ``move_to`` / ``move_degrees``, ``busy`` / ``angle`` status, limits,
speed, homing/zeroing, idle callbacks) so the scan task, the ``/motors`` API
and the websocket status broadcast work unchanged.

Axis mapping (configured per motor via ``MotorConfig.driver == "revopoint"``):

* ``turntable`` -> Revopoint **rotation** (continuous, 0..360 wrap, by default)
* ``rotor``     -> Revopoint **tilt** (absolute +/-30 deg hardware, recommended
  safe window +/-20 deg). Absolute tilt = OpenScan3 motor angle -
  ``revopoint.tilt_zero_angle`` (default 90 deg = level).

Both axis controllers share one BLE connection / :class:`RevopointTurntable`
client per device (one connection at a time is a hardware constraint).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Awaitable, Callable, Dict, Optional

from openscan_firmware.config.motor import MotorConfig, RevopointMotorConfig
from openscan_firmware.controllers.hardware.interfaces import (
    HardwareEvent,
    SleepCapableHardware,
    StatefulHardware,
)
from openscan_firmware.controllers.hardware.revopoint.client import (
    RevopointMotionConfig,
    RevopointTurntable,
)
from openscan_firmware.controllers.hardware.revopoint.protocol import (
    TILT_MAX_DEG,
    TILT_MIN_DEG,
    angular_difference,
    clamp_tilt,
    tilt_total_wait,
)
from openscan_firmware.controllers.hardware.revopoint.transport import (
    BleakTransport,
    RevopointError,
    RevopointTransport,
)
from openscan_firmware.controllers.services.device_events import (
    notify_busy_change,
    schedule_device_status_broadcast,
)
from openscan_firmware.controllers.settings import Settings
from openscan_firmware.models.motor import Motor
from openscan_firmware.utils.inactivity_timer import (
    inactivity_timer,
    inactivity_timer_paused,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared connection registry (one BLE link per physical table)
# ---------------------------------------------------------------------------

_shared_turnables: Dict[str, RevopointTurntable] = {}
_transport_factory: Optional[Callable[[RevopointMotorConfig], RevopointTransport]] = None


def set_revopoint_transport_factory(
    factory: Optional[Callable[[RevopointMotorConfig], RevopointTransport]],
) -> None:
    """Override transport creation (used by tests / custom setups).

    Pass ``None`` to restore the default :class:`BleakTransport` factory.
    """
    global _transport_factory
    _transport_factory = factory


def _default_transport(config: RevopointMotorConfig) -> RevopointTransport:
    return BleakTransport(device_name=config.device_name, address=config.address)


def get_shared_turntable(config: RevopointMotorConfig) -> RevopointTurntable:
    """Return (and acquire a reference to) the shared client for this device."""
    key = config.device_key
    client = _shared_turnables.get(key)
    if client is None:
        transport = (
            _transport_factory(config)
            if _transport_factory is not None
            else _default_transport(config)
        )
        client = RevopointTurntable(
            transport=transport,
            config=config.to_motion_config(),
            key=key,
        )
        _shared_turnables[key] = client
        logger.info(
            "Created shared Revopoint client for %s (%s)", key, type(transport).__name__
        )
    client.acquire()
    return client


async def _safe_disconnect(client: RevopointTurntable) -> None:
    try:
        await client.disconnect()
    except Exception as exc:  # noqa: BLE001 - best effort cleanup
        logger.debug("Revopoint disconnect during release failed: %s", exc)


def release_shared_turnable(client: RevopointTurntable) -> None:
    """Release one reference; disconnect and forget the client at zero refs."""
    refs = client.release()
    if refs > 0:
        return
    if client.key and _shared_turnables.get(client.key) is client:
        _shared_turnables.pop(client.key, None)
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        logger.debug("Revopoint client released with no running loop; not disconnecting")
        return
    loop.create_task(_safe_disconnect(client))


def reset_shared_turnables() -> None:
    """Drop every shared client (e.g. on device re-initialisation or tests)."""
    clients = list(_shared_turnables.values())
    _shared_turnables.clear()
    for client in clients:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            continue
        loop.create_task(_safe_disconnect(client))


def get_shared_turnable_count() -> int:
    """Number of live shared clients (diagnostics / tests)."""
    return len(_shared_turnables)


# ---------------------------------------------------------------------------
# Motor controller
# ---------------------------------------------------------------------------


class RevopointMotorController(StatefulHardware, SleepCapableHardware):
    """Motor controller implementing OpenScan3's motor interface over BLE."""

    def __init__(
        self,
        motor: Motor,
        turntable: Optional[RevopointTurntable] = None,
    ) -> None:
        if motor.settings is None:
            raise ValueError(f"Motor '{motor.name}' has no settings")
        self.model = motor
        self._config: RevopointMotorConfig = (
            motor.settings.revopoint or RevopointMotorConfig()
        )
        self.axis = self._config.resolve_axis(motor.name)
        self._tilt_zero_angle = self._config.tilt_zero_angle
        self.settings = Settings(motor.settings, on_change=self._on_settings_change)

        self._active = 0
        self._target_angle: Optional[float] = None
        self._stop_requested = False
        self.endstop = None
        self._calibrated = False
        self._aligned_generation = -1

        self.is_idle = lambda: True
        self.send_event = None

        self._shares_client = turntable is None
        self._client = turntable if turntable is not None else get_shared_turntable(
            self._config
        )
        logger.debug(
            "Revopoint motor controller for '%s' initialized (axis=%s, client=%s)",
            self.model.name,
            self.axis,
            type(self._client).__name__,
        )

    # -- settings --------------------------------------------------------

    def _on_settings_change(self, settings: MotorConfig) -> None:
        self._apply_settings_to_hardware(settings)
        schedule_device_status_broadcast([f"motors.{self.model.name}.settings"])

    def _apply_settings_to_hardware(self, settings: MotorConfig) -> None:
        self.model.settings = settings
        if settings.revopoint is not None:
            self._config = settings.revopoint
        self.axis = self._config.resolve_axis(self.model.name)
        self._tilt_zero_angle = self._config.tilt_zero_angle
        if self._client.key and self._config.device_key != self._client.key:
            logger.warning(
                "Revopoint device change (%s -> %s) requires re-initialising the "
                "device configuration; keeping the existing link for now",
                self._client.key,
                self._config.device_key,
            )
        motion = self._config.to_motion_config()
        self._client.apply_motion_config(motion)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._client.is_connected:
            loop.create_task(self._client.apply_motion_config_async(motion))
        logger.info("Revopoint motor '%s' settings updated.", self.model.name)

    # -- status / interface ---------------------------------------------

    def is_busy(self) -> bool:
        return self._active > 0

    def get_status(self) -> dict:
        status = {
            "name": self.model.name,
            "angle": self.model.angle,
            "busy": self.is_busy(),
            "target_angle": self._target_angle,
            "settings": self.get_config(),
            "calibrated": self.is_calibrated(),
            "endstop": None,
        }
        if self.endstop is not None:
            status["endstop"] = self.endstop.get_status()
        return status

    def get_config(self) -> MotorConfig:
        return self.settings.model

    def is_calibrated(self) -> bool:
        return self._calibrated

    def refresh(self) -> None:
        if self.is_idle():
            logger.info("Revopoint motor '%s' idle.", self.model.name)
        else:
            logger.info("Revopoint motor '%s' active.", self.model.name)

    def set_idle_callbacks(
        self,
        is_idle: Callable[[], bool],
        send_event: Callable[[HardwareEvent], Awaitable[None]],
    ) -> None:
        self.is_idle = is_idle
        self.send_event = send_event

    def stop(self) -> None:
        """Request the current move to halt at the next safe point."""
        self._stop_requested = True
        logger.info("Revopoint motor '%s' stop requested.", self.model.name)

    # -- angle normalisation (mirrors MotorController) -------------------

    def _normalize_target_angle(self, desired_angle: float) -> float:
        min_limit = self.settings.min_angle
        max_limit = self.settings.max_angle
        if min_limit == 0.0 and max_limit == 360.0:
            return desired_angle % 360
        final_angle = desired_angle
        if final_angle < min_limit:
            logger.warning(
                "Revopoint motor '%s': desired angle %.2f below min %.2f; clamping.",
                self.model.name,
                desired_angle,
                min_limit,
            )
            final_angle = min_limit
        elif final_angle > max_limit:
            logger.warning(
                "Revopoint motor '%s': desired angle %.2f above max %.2f; clamping.",
                self.model.name,
                desired_angle,
                max_limit,
            )
            final_angle = max_limit
        return final_angle

    def _shortest_path_delta(self, target_angle: float) -> float:
        delta = target_angle - self.model.angle
        if self.settings.min_angle == 0.0 and self.settings.max_angle == 360.0:
            if delta > 180:
                delta -= 360
            elif delta < -180:
                delta += 360
        return delta

    # -- moves -----------------------------------------------------------

    async def move_to(self, degrees: float) -> None:
        """Move the axis to an absolute OpenScan3 motor angle."""
        if self.is_busy():
            raise RuntimeError("Motor is busy")
        self._stop_requested = False
        target_angle = self._normalize_target_angle(degrees % 360)
        await self._move_to_target_angle(target_angle)

    async def move_degrees(self, degrees: float) -> None:
        """Move the axis by a relative number of degrees."""
        if self.is_busy():
            raise RuntimeError("Motor is busy")
        self._stop_requested = False
        target_angle = self._normalize_target_angle(self.model.angle + degrees)
        await self._move_to_target_angle(target_angle)

    async def _move_to_target_angle(self, target_angle: float) -> None:
        logger.debug(
            "Will move Revopoint motor %s (%s) to target angle: %.2f",
            self.model.name,
            self.axis,
            target_angle,
        )
        await self._execute_movement(target_angle)

    def _sync_with_connection(self) -> None:
        """Align the angle model with a freshly completed connect sequence."""
        generation = self._client.connect_generation
        if generation == self._aligned_generation:
            return
        self._aligned_generation = generation
        if self.axis == "rotation":
            readback = self._client.last_readings.rotation
            if readback is not None:
                self.model.angle = readback % 360
                self._calibrated = True
            logger.debug(
                "Revopoint rotation model aligned to readback: %.2f", self.model.angle
            )
        else:
            # The connect sequence issues +CR,TOZERO: tilt is now 0 deg (level).
            self.model.angle = min(
                max(self._tilt_zero_angle, self.settings.min_angle),
                self.settings.max_angle,
            )
            self._calibrated = True
            logger.debug(
                "Revopoint tilt model aligned to zero: %.2f", self.model.angle
            )

    async def _execute_movement(self, target_angle: float) -> None:
        if self.is_idle() and self.send_event is not None:
            # Exit idle mode before motion starts, mirroring the GPIO controller.
            await self.send_event(HardwareEvent.MOVE_EVENT)

        async with inactivity_timer_paused:
            self._active += 1
            self._target_angle = target_angle
            notify_busy_change("motors", self.model.name)
            try:
                await self._client.ensure_connected()
                self._sync_with_connection()
                if self.axis == "rotation":
                    delta = self._shortest_path_delta(target_angle)
                    await self._execute_rotation(delta)
                else:
                    await self._execute_tilt(target_angle)
            finally:
                self._active = max(0, self._active - 1)
                self._target_angle = None
                notify_busy_change("motors", self.model.name)

    async def _execute_rotation(self, delta: float) -> None:
        result = await self._client.rotate_by(
            delta,
            wait=True,
            should_stop=lambda: self._stop_requested,
        )
        expected = (self.model.angle + delta) % 360
        if result.angle is not None:
            readback = result.angle % 360
            deviation = abs(angular_difference(expected, readback))
            if result.settled:
                if deviation > 2.0:
                    logger.warning(
                        "Revopoint rotation readback %.2f differs from expected %.2f "
                        "by %.2f deg; trusting readback",
                        readback,
                        expected,
                        deviation,
                    )
                self.model.angle = readback
            elif self._stop_requested:
                self.model.angle = readback
            else:
                # Settle timed out/cancelled without a stop request: trust the
                # readback only when plausible.
                self.model.angle = readback if deviation <= 5.0 else expected
                logger.warning(
                    "Revopoint rotation did not settle within %.1fs; using angle %.2f",
                    self._client.config.settle_timeout_s,
                    self.model.angle,
                )
        else:
            self.model.angle = expected
        logger.debug(
            "Revopoint rotation moved %+.2f deg -> model angle %.2f",
            delta,
            self.model.angle,
        )

    async def _execute_tilt(self, target_angle: float) -> None:
        target_tilt = target_angle - self._tilt_zero_angle
        lower = max(self._config.tilt_min_deg, TILT_MIN_DEG)
        upper = min(self._config.tilt_max_deg, TILT_MAX_DEG)
        if target_tilt < lower or target_tilt > upper:
            clamped_tilt = min(max(target_tilt, lower), upper)
            logger.warning(
                "Revopoint tilt %.2f deg (motor angle %.2f) outside safe window "
                "[%.1f, %.1f] (hardware +/-%.0f); clamping to %.2f",
                target_tilt,
                target_angle,
                lower,
                upper,
                TILT_MAX_DEG,
                clamped_tilt,
            )
            target_tilt = clamped_tilt
        target_tilt = clamp_tilt(target_tilt)
        result = await self._client.tilt_to(
            target_tilt, should_stop=lambda: self._stop_requested
        )
        reached_tilt = result.angle if result.angle is not None else target_tilt
        final_angle = self._tilt_zero_angle + reached_tilt
        self.model.angle = min(
            max(final_angle, self.settings.min_angle), self.settings.max_angle
        )
        if not result.settled:
            logger.info(
                "Revopoint tilt move to %.2f deg interrupted at %.2f deg",
                target_tilt,
                reached_tilt,
            )
        logger.debug(
            "Revopoint tilt target %.2f -> reached %.2f (model angle %.2f)",
            target_tilt,
            reached_tilt,
            self.model.angle,
        )

    async def move_to_endstop(self) -> None:
        if self.endstop is None:
            return
        logger.warning(
            "Revopoint motor '%s' has an endstop configured, but the turntable "
            "does not expose one; ignoring endstop move",
            self.model.name,
        )

    async def move_to_home(self) -> None:
        inactivity_timer.reset()
        if self.send_event is not None:
            await self.send_event(HardwareEvent.HOME_EVENT)
        await self.move_to(self.settings.home_angle)

    async def calibrate(self, *, force: bool = False) -> None:
        if self._calibrated and not force:
            inactivity_timer.reset()
            return
        self._calibrated = False
        await self._client.ensure_connected()
        if self.axis == "tilt":
            # Hardware zero reference for tilt (+CR,TOZERO + timed wait).
            await self._client.zero_tilt()
            self.model.angle = min(
                max(self._tilt_zero_angle, self.settings.min_angle),
                self.settings.max_angle,
            )
        else:
            # The table does not home rotation and a stepped scan needs no
            # absolute platter zero; align the model with the live readback.
            try:
                readback = await self._client.read_rotation_angle()
            except RevopointError as exc:
                logger.warning(
                    "Revopoint rotation calibrate readback failed: %s", exc
                )
                readback = None
            if readback is not None:
                self.model.angle = readback % 360
        self._aligned_generation = self._client.connect_generation
        self._calibrated = True

    # -- timing estimates ------------------------------------------------

    def _motion_config(self) -> RevopointMotionConfig:
        return self._client.config

    def _tilt_travel_wait(self, abs_delta_deg: float) -> float:
        cfg = self._motion_config()
        if abs_delta_deg <= 0:
            return 0.0
        # Any tilt move is bounded by the hardware travel range (60 deg).
        abs_delta_deg = min(abs(abs_delta_deg), TILT_MAX_DEG - TILT_MIN_DEG)
        return tilt_total_wait(
            0.0,
            abs_delta_deg,
            cfg.tilt_micro_step_deg,
            cfg.tilt_rate_deg_per_s,
            cfg.tilt_step_safety,
            cfg.tilt_step_margin_s,
            cfg.tilt_micro_pause_s,
        ) + max(0.0, cfg.tilt_settle_dwell_s)

    def estimate_movement_time(self, steps: int) -> float:
        steps = abs(int(steps))
        if steps == 0:
            return 0.0
        # Generic fallback for callers working in steps; axis-aware callers use
        # estimate_movement_time_for_degrees / estimate_move_to_time.
        return steps / max(1, self.settings.max_speed)

    def estimate_movement_time_for_degrees(self, degrees: float) -> float:
        cfg = self._motion_config()
        if self.axis == "rotation":
            travel = abs(degrees) / 360.0 * cfg.rotation_speed_s_per_rev
            return travel + cfg.settle_stable_s + cfg.settle_poll_s
        return self._tilt_travel_wait(abs(degrees))

    def estimate_move_to_time(self, target_degrees: float) -> float:
        target_angle = self._normalize_target_angle(target_degrees % 360)
        if self.axis == "rotation":
            delta = self._shortest_path_delta(target_angle)
            return self.estimate_movement_time_for_degrees(abs(delta))
        delta_tilt = (target_angle - self._tilt_zero_angle) - self._client.tilt_position_deg
        return self._tilt_travel_wait(abs(delta_tilt))

    # -- cleanup ---------------------------------------------------------

    def cleanup(self) -> None:
        """Release this controller's reference to the shared BLE client."""
        if self._shares_client:
            self._shares_client = False
            release_shared_turnable(self._client)

"""High-level motion layer for the Revopoint Dual Axis Turntable.

One BLE connection is shared by both axes (rotation + tilt); this class owns
that link, the reply correlation, the connect handshake and the hardware
quirks that were validated on a real table:

* rotation has no completion notification -> settle by polling
  ``+QT,CHANGEANGLE;`` until the normalised heading is stable
* rotation readback wraps inconsistently -> every comparison uses wrap-safe
  angle math
* tilt readback is static and ``+CR,TILTSPEED=`` is ignored -> tilt moves are
  software micro-steps with timed waits at the measured ~8.8 deg/s rate
* no pause/resume -> ``STOP`` halts in place and discards the remainder
* connect is flaky -> STOP handshake with retry/backoff + bounded reconnect
  cycles, and speed is only set while stopped

The class talks only to a :class:`~.transport.RevopointTransport`, so tests
drive it through an in-memory fake without any BLE dependency.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, List, Optional, Tuple

from openscan_firmware.controllers.hardware.revopoint import protocol as proto
from openscan_firmware.controllers.hardware.revopoint.protocol import (
    Reply,
    ReplyKind,
)
from openscan_firmware.controllers.hardware.revopoint.transport import (
    RevopointBusyError,
    RevopointError,
    RevopointFirmwareError,
    RevopointNotConnectedError,
    RevopointTimeoutError,
    RevopointTransport,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration / result types
# ---------------------------------------------------------------------------


@dataclass
class RevopointMotionConfig:
    """Tunables for the motion layer. All times in seconds."""

    #: Rotation speed in s/rev (larger = slower); 17.5 is the measured floor.
    rotation_speed_s_per_rev: float = 17.5
    #: Tilt speed: seconds per full +/-30 deg sweep. Accepted but IGNORED by
    #: the firmware; kept only because it is a valid accepted value.
    tilt_speed_s_per_sweep: float = 45.0
    #: Software micro-step size (deg) for tilt moves (the real "slow tilt").
    tilt_micro_step_deg: float = 2.0
    #: Pause after each micro-step's timed wait so object wobble settles.
    tilt_micro_pause_s: float = 0.8
    #: Measured hardware tilt rate (deg/s) the per-increment wait is based on.
    tilt_rate_deg_per_s: float = 8.8
    #: Safety factor on one increment's travel-time estimate.
    tilt_step_safety: float = 1.3
    #: Fixed margin added to every increment's wait.
    tilt_step_margin_s: float = 0.3
    #: Extra dwell after the tilt move so wobble dies before the shutter.
    tilt_settle_dwell_s: float = 1.0
    #: Grace after power-up before positions are trusted.
    power_up_grace_s: float = 5.0
    #: Rotation settle: poll interval.
    settle_poll_s: float = 0.25
    #: Rotation settle: readback must be unchanged this long to be "stopped".
    settle_stable_s: float = 0.5
    #: Rotation settle: two readbacks within this (deg) count as unchanged.
    settle_tolerance_deg: float = 0.3
    #: Rotation settle: give up after this long.
    settle_timeout_s: float = 60.0
    #: How long to wait for the reply a command/query should produce.
    ack_timeout_s: float = 10.0
    #: Per-query reply timeout while settle-polling.
    poll_timeout_s: float = 2.0
    #: Reply timeout for the connect handshake (a silent first command should
    #: trigger a retry quickly).
    first_command_timeout_s: float = 3.0
    #: STOP sends per link before a full reconnect cycle.
    first_command_attempts: int = 3
    #: Base backoff between handshake retries (doubles each retry).
    first_command_backoff_s: float = 1.0
    #: Full disconnect + rescan + reconnect cycles before giving up.
    reconnect_cycles: int = 2


@dataclass
class SettleResult:
    """Outcome of waiting on an axis."""

    #: Final normalised angle readback (None if the device never answered).
    angle: Optional[float]
    #: Motion actually stopped within the window (False if timed out/stopped).
    settled: bool
    #: Wall time spent waiting.
    elapsed: float
    #: True when the wait was blind/timed (tilt), not readback-verified.
    timed: bool
    #: The computed blind-wait duration used (tilt only; 0 for rotation).
    wait_seconds: float = 0.0


@dataclass
class AxisReadings:
    rotation: Optional[float]
    tilt: Optional[float]


# ---------------------------------------------------------------------------
# Shared-link motion client
# ---------------------------------------------------------------------------


class RevopointTurntable:
    """Motion layer over one shared BLE transport for both axes."""

    def __init__(
        self,
        transport: RevopointTransport,
        config: Optional[RevopointMotionConfig] = None,
        key: Optional[str] = None,
    ) -> None:
        self._transport = transport
        self.config = config or RevopointMotionConfig()
        self.key = key
        self._connected = False
        self._connect_sequence_done = False
        self._connect_lock = asyncio.Lock()
        self._cmd_lock = asyncio.Lock()
        self._cond: asyncio.Condition = asyncio.Condition()
        self._pending: List[Tuple[int, Reply]] = []
        self._reply_seq = 0
        self._reader_task: Optional[asyncio.Task] = None
        self._rotation_in_flight = False
        #: Last commanded absolute tilt (deg, within +/-30). Tilt readback is
        #: static on this hardware, so the software tracks the command state.
        self.tilt_position_deg: float = 0.0
        self._refs = 0
        #: Incremented each time the connect sequence completes; lets the two
        #: axis controllers detect a fresh link and resynchronise their models.
        self.connect_generation: int = 0
        self.last_readings: AxisReadings = AxisReadings(rotation=None, tilt=0.0)

    # -- shared ownership bookkeeping -----------------------------------

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def refs(self) -> int:
        return self._refs

    def acquire(self) -> int:
        self._refs += 1
        return self._refs

    def release(self) -> int:
        self._refs = max(0, self._refs - 1)
        return self._refs

    def apply_motion_config(self, config: RevopointMotionConfig) -> None:
        """Replace tunables (e.g. after a settings update)."""
        self.config = config

    async def apply_motion_config_async(self, config: RevopointMotionConfig) -> None:
        """Replace tunables and push speed settings if the link is idle."""
        self.config = config
        if self._connected and not self._rotation_in_flight:
            try:
                await self.set_rotation_speed(config.rotation_speed_s_per_rev)
                await self.set_tilt_speed(config.tilt_speed_s_per_sweep)
            except RevopointError as exc:
                logger.warning("Revopoint: could not apply speed settings: %s", exc)

    # -- lifecycle ------------------------------------------------------

    async def connect(self) -> None:
        """Establish the transport link and start the reply reader."""
        if self._connected:
            if self._reader_task is None or self._reader_task.done():
                self._start_reader()
            return
        await self._transport.connect()
        self._pending.clear()
        self._connected = True
        self._start_reader()

    def _start_reader(self) -> None:
        if self._reader_task is not None and not self._reader_task.done():
            return
        self._reader_task = asyncio.create_task(
            self._read_loop(), name=f"revopoint-reader-{self.key or id(self)}"
        )

    async def _read_loop(self) -> None:
        while True:
            try:
                reply = await self._transport.read()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - link failures wake waiters
                logger.warning("Revopoint reader stopped: %s", exc)
                await self._mark_link_lost()
                return
            if reply is None:
                await self._mark_link_lost()
                return
            async with self._cond:
                self._reply_seq += 1
                self._pending.append((self._reply_seq, reply))
                self._cond.notify_all()

    async def _mark_link_lost(self) -> None:
        if self._connected:
            logger.warning("Revopoint link lost")
        self._connected = False
        async with self._cond:
            self._cond.notify_all()

    async def disconnect(self) -> None:
        self._connected = False
        self._connect_sequence_done = False
        self._rotation_in_flight = False
        task, self._reader_task = self._reader_task, None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        try:
            await self._transport.disconnect()
        except Exception as exc:  # noqa: BLE001 - best effort
            logger.debug("Revopoint disconnect: %s", exc)
        self._pending.clear()

    async def _hard_reconnect(self) -> None:
        """Tear the link down and bring it back (bounded by transport.connect)."""
        self._connected = False
        self._rotation_in_flight = False
        task, self._reader_task = self._reader_task, None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        self._pending.clear()
        try:
            await self._transport.disconnect()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Revopoint reconnect teardown: %s", exc)
        await self._transport.connect()
        self._connected = True
        self._start_reader()

    async def ensure_connected(self) -> AxisReadings:
        """Connect and run the connect sequence once (idempotent, locked)."""
        if self._connected and self._connect_sequence_done:
            return self.last_readings
        async with self._connect_lock:
            if self._connected and self._connect_sequence_done:
                return self.last_readings
            return await self.connect_sequence()

    async def connect_sequence(self) -> AxisReadings:
        """Validated connect sequence.

        connect -> grace -> STOP rotation/tilt (retry + relink hardening) ->
        set rotation and tilt speed (only safe while stopped) -> tilt TOZERO +
        worst-case timed wait -> read back both axes. Rotation is deliberately
        NOT zeroed: stepped scans start from wherever the platter is, and the
        table does not home (a power bounce resets its counter anyway).
        """
        try:
            await self.connect()
            if self.config.power_up_grace_s > 0:
                await asyncio.sleep(self.config.power_up_grace_s)
            await self._handshake_stops()
            await self.send(
                proto.set_rotation_speed(self.config.rotation_speed_s_per_rev)
            )
            await self.send(
                proto.set_tilt_speed(self.config.tilt_speed_s_per_sweep)
            )
            await self._zero_tilt_hardware()
            rotation = await self._try_read(self.read_rotation_angle)
            tilt = await self._try_read(self.read_tilt)
            self._connect_sequence_done = True
            self.last_readings = AxisReadings(rotation=rotation, tilt=tilt)
            self.connect_generation += 1
            logger.info(
                "Revopoint connect sequence done: rotation=%s tilt=%s",
                rotation,
                tilt,
            )
            return AxisReadings(rotation=rotation, tilt=tilt)
        except Exception:
            # Leave the client in a clean disconnected state so the next move
            # retries the whole sequence instead of trusting half a handshake.
            try:
                await self.disconnect()
            except Exception:  # noqa: BLE001
                pass
            raise

    async def _handshake_stops(self) -> None:
        cycle = 0
        while True:
            try:
                await self._send_with_retry(proto.STOP_ROTATION)
                await self._send_with_retry(proto.STOP_TILT)
                return
            except RevopointFirmwareError:
                # A +FAIL answer proves the link is alive - propagate.
                raise
            except RevopointError as exc:
                cycle += 1
                if cycle > self.config.reconnect_cycles:
                    raise
                logger.warning(
                    "Revopoint handshake silent (%s); relink cycle %d/%d",
                    exc,
                    cycle,
                    self.config.reconnect_cycles,
                )
                await self._hard_reconnect()
                if self.config.power_up_grace_s > 0:
                    await asyncio.sleep(min(self.config.power_up_grace_s, 2.0))

    async def _send_with_retry(self, frame: str) -> Reply:
        attempt = 1
        attempts = max(1, self.config.first_command_attempts)
        while True:
            try:
                reply = await self.send(
                    frame, timeout=self.config.first_command_timeout_s
                )
                if attempt > 1:
                    logger.info("Revopoint first-command retry ok: %s", frame)
                return reply
            except RevopointTimeoutError:
                if attempt >= attempts:
                    raise
                backoff = self.config.first_command_backoff_s * (2 ** (attempt - 1))
                logger.warning(
                    "Revopoint command silent: %s (attempt %d/%d, retry in %.1fs)",
                    frame,
                    attempt,
                    attempts,
                    backoff,
                )
                attempt += 1
                await asyncio.sleep(backoff)

    # -- core command/reply exchange ------------------------------------

    async def send(
        self,
        frame: str,
        expecting: ReplyKind = ReplyKind.OK,
        correlate: Optional[Callable[[Reply], bool]] = None,
        timeout: Optional[float] = None,
    ) -> Reply:
        """Write one frame and wait for the reply it should produce.

        The exchange is serialised by ``_cmd_lock`` (one outstanding command on
        the shared link). Replies are matched by sequence mark and kind; a
        ``+FAIL`` surfaces immediately as :class:`RevopointFirmwareError`; a
        reply of the right kind but failing ``correlate`` (e.g. a tilt-shaped
        answer landing on a rotation waiter) is discarded and the waiter keeps
        waiting.
        """
        if not self._connected:
            raise RevopointNotConnectedError("Revopoint link is not connected")
        async with self._cmd_lock:
            if not self._connected:
                raise RevopointNotConnectedError("Revopoint link is not connected")
            mark = self._reply_seq
            try:
                await self._transport.write(frame)
            except Exception:
                # A failed write means the link is unusable; force the next
                # move through the full connect sequence again.
                await self._mark_link_lost()
                raise
            deadline = time.monotonic() + (
                self.config.ack_timeout_s if timeout is None else timeout
            )
            while True:
                async with self._cond:
                    self._pending = [
                        (seq, reply)
                        for (seq, reply) in self._pending
                        if seq > mark
                    ]
                    fail_index = next(
                        (
                            i
                            for i, (_seq, reply) in enumerate(self._pending)
                            if reply.is_fail
                        ),
                        None,
                    )
                    if fail_index is not None:
                        _seq, bad = self._pending.pop(fail_index)
                        logger.warning(
                            "Revopoint firmware reject: cmd=%s err=%s",
                            frame,
                            bad.code,
                        )
                        raise RevopointFirmwareError(bad.code, frame)
                    match_index = next(
                        (
                            i
                            for i, (_seq, reply) in enumerate(self._pending)
                            if expecting.matches(reply)
                        ),
                        None,
                    )
                    if match_index is not None:
                        _seq, reply = self._pending.pop(match_index)
                        if correlate is None or correlate(reply):
                            return reply
                        logger.debug(
                            "Revopoint: discarding mismatched reply for %s: %s",
                            frame,
                            reply.wire,
                        )
                    else:
                        if not self._connected:
                            raise RevopointNotConnectedError(
                                "Revopoint link lost while waiting for reply"
                            )
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise RevopointTimeoutError(frame)
                        try:
                            await asyncio.wait_for(
                                self._cond.wait(), timeout=remaining
                            )
                        except asyncio.TimeoutError:
                            # Re-check deadline / pending state on the next loop.
                            pass

    # -- connect sequence helpers ---------------------------------------

    async def _zero_tilt_hardware(self) -> float:
        """Hardware ``+CR,TOZERO;`` plus a worst-case timed wait."""
        await self.send(proto.ZERO_TILT)
        # Max distance to zero from anywhere in the hardware range is 30 deg.
        wait = proto.tilt_increment_wait(
            proto.TILT_MAX_DEG,
            self.config.tilt_rate_deg_per_s,
            self.config.tilt_step_safety,
            self.config.tilt_step_margin_s,
        )
        total = wait + max(0.0, self.config.tilt_settle_dwell_s)
        t0 = time.monotonic()
        await asyncio.sleep(total)
        self.tilt_position_deg = 0.0
        logger.debug(
            "Revopoint tilt hardware zero complete (waited %.2fs)", total
        )
        return total

    async def _try_read(self, reader: Callable[[], Awaitable[Optional[float]]]):
        try:
            return await reader()
        except RevopointError as exc:
            logger.debug("Revopoint readback failed during connect: %s", exc)
            return None

    # -- rotation --------------------------------------------------------

    async def rotate_by(
        self,
        degrees: float,
        wait: bool = True,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> SettleResult:
        """Rotate incrementally by ``degrees`` then settle by readback."""
        self._rotation_in_flight = True
        try:
            await self.send(proto.rotate(degrees))
        except Exception:
            self._rotation_in_flight = False
            raise
        if not wait:
            return SettleResult(angle=None, settled=False, elapsed=0.0, timed=False)
        try:
            return await self.settle_rotation(should_stop=should_stop)
        finally:
            self._rotation_in_flight = False

    async def settle_rotation(
        self, should_stop: Optional[Callable[[], bool]] = None
    ) -> SettleResult:
        """Poll ``+QT,CHANGEANGLE;`` until the heading is stable."""
        t0 = time.monotonic()
        last: Optional[float] = None
        stable_since: Optional[float] = None
        stop_sent = False
        while time.monotonic() - t0 < self.config.settle_timeout_s:
            if (
                should_stop is not None
                and should_stop()
                and not stop_sent
            ):
                stop_sent = True
                try:
                    await self.send(proto.STOP_ROTATION)
                except RevopointError as exc:
                    logger.warning("Revopoint rotation STOP failed: %s", exc)
            await asyncio.sleep(self.config.settle_poll_s)
            try:
                value = await self.read_rotation_angle(
                    timeout=self.config.poll_timeout_s, attempts=1
                )
            except RevopointError:
                # One lost poll tick must not end the settle.
                continue
            if value is None:
                continue
            if (
                last is not None
                and abs(proto.angular_difference(last, value))
                <= self.config.settle_tolerance_deg
            ):
                if stable_since is None:
                    stable_since = time.monotonic()
                if time.monotonic() - stable_since >= self.config.settle_stable_s:
                    return SettleResult(
                        angle=value,
                        settled=True,
                        elapsed=time.monotonic() - t0,
                        timed=False,
                    )
            else:
                stable_since = None
            last = value
        return SettleResult(
            angle=last,
            settled=False,
            elapsed=time.monotonic() - t0,
            timed=False,
        )

    async def read_rotation_angle(
        self, timeout: Optional[float] = None, attempts: int = 3
    ) -> Optional[float]:
        """Live rotation angle, normalised into ``(-180, 180]``.

        Correlated against the tilt-answer shape so a stray
        ``+DATA=-30,30,0.3;`` from the tilt poller can never satisfy a
        rotation query. Genuine multi-field rotation answers still take the
        last field (same rule as tilt).
        """
        last_error: Optional[RevopointError] = None
        for attempt in range(1, max(1, attempts) + 1):
            try:
                reply = await self.send(
                    proto.QUERY_ROTATION_ANGLE,
                    expecting=ReplyKind.DATA,
                    correlate=lambda r: not proto.is_tilt_shaped(r),
                    timeout=timeout,
                )
                if len(reply.values) > 1:
                    logger.debug(
                        "Revopoint multi-field rotation reply: %s", reply.wire
                    )
                if attempt > 1:
                    logger.debug(
                        "Revopoint rotation re-query ok on attempt %d: %s",
                        attempt,
                        reply.wire,
                    )
                return (
                    proto.normalize_angle(reply.last)
                    if reply.last is not None
                    else None
                )
            except RevopointFirmwareError:
                raise
            except RevopointError as exc:
                last_error = exc
        if last_error is not None:
            raise last_error
        return None

    async def read_tilt(self) -> Optional[float]:
        """Tilt readback (static/stuck on real hardware; last field wins)."""
        reply = await self.send(
            proto.QUERY_TILT_ANGLE, expecting=ReplyKind.DATA
        )
        return reply.last

    # -- speed -----------------------------------------------------------

    async def set_rotation_speed(self, seconds_per_rev: float) -> None:
        """Set rotation speed (s/rev, larger = slower).

        Refused locally while a rotation is in flight: the firmware answers
        ``+FAIL,ERR=004`` for mid-motion speed changes. Note the speed query
        does not echo new settings; verify by timing, not by querying.
        """
        if self._rotation_in_flight:
            raise RevopointBusyError("Cannot change rotation speed while rotating")
        value = max(float(seconds_per_rev), proto.ROTATION_SPEED_FLOOR_S_PER_REV)
        if value != seconds_per_rev:
            logger.warning(
                "Revopoint rotation speed %.2f s/rev below floor; clamped to %.1f",
                seconds_per_rev,
                value,
            )
        await self.send(proto.set_rotation_speed(value))
        self.config.rotation_speed_s_per_rev = value

    async def set_tilt_speed(self, seconds_per_sweep: float) -> None:
        """Set tilt speed (accepted and ignored by the firmware)."""
        await self.send(proto.set_tilt_speed(seconds_per_sweep))

    # -- tilt ------------------------------------------------------------

    async def tilt_to(
        self,
        target_deg: float,
        from_deg: Optional[float] = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> SettleResult:
        """Absolute tilt via software micro-steps with timed waits.

        ``target_deg`` is clamped to the hard +/-30 degree range. Tilt readback
        is static and ``TILTSPEED`` is ignored, so each absolute increment is
        followed by ``step / rate * safety + margin`` and a pause; a short
        final increment lands exactly on the target.
        """
        clamped = proto.clamp_tilt(target_deg)
        if abs(clamped - target_deg) > 1e-9:
            logger.warning(
                "Revopoint tilt target %.2f clamped to hardware range %.1f",
                target_deg,
                clamped,
            )
        start = self.tilt_position_deg if from_deg is None else float(from_deg)
        waypoints = proto.tilt_sequence(
            start, clamped, self.config.tilt_micro_step_deg
        )
        t0 = time.monotonic()
        total_wait = 0.0
        previous = start
        stopped = False
        for waypoint in waypoints:
            if should_stop is not None and should_stop():
                stopped = True
                try:
                    await self.send(proto.STOP_TILT)
                except RevopointError as exc:
                    logger.warning("Revopoint tilt STOP failed: %s", exc)
                break
            step = abs(waypoint - previous)
            wait = proto.tilt_increment_wait(
                step,
                self.config.tilt_rate_deg_per_s,
                self.config.tilt_step_safety,
                self.config.tilt_step_margin_s,
            )
            await self.send(proto.set_tilt(waypoint))
            await asyncio.sleep(wait)
            if self.config.tilt_micro_pause_s > 0:
                await asyncio.sleep(self.config.tilt_micro_pause_s)
            logger.debug(
                "Revopoint tilt increment: cmd=%s from=%.2f to=%.2f wait=%.2fs pause=%.2fs",
                proto.set_tilt(waypoint),
                previous,
                clamped,
                wait,
                self.config.tilt_micro_pause_s,
            )
            total_wait += wait + max(0.0, self.config.tilt_micro_pause_s)
            previous = waypoint
        if not stopped and self.config.tilt_settle_dwell_s > 0:
            await asyncio.sleep(self.config.tilt_settle_dwell_s)
        self.tilt_position_deg = previous
        return SettleResult(
            angle=previous,
            settled=not stopped,
            elapsed=time.monotonic() - t0,
            timed=True,
            wait_seconds=total_wait,
        )

    async def zero_tilt(self, from_deg: Optional[float] = None) -> SettleResult:
        """Return tilt to zero.

        With a known position this is a gentle micro-stepped walk (never one
        big jump). With an unknown position it uses the firmware hardware zero
        ``+CR,TOZERO;`` plus a worst-case timed wait.
        """
        if from_deg is not None:
            return await self.tilt_to(0.0, from_deg=from_deg)
        t0 = time.monotonic()
        wait = await self._zero_tilt_hardware()
        return SettleResult(
            angle=0.0,
            settled=True,
            elapsed=time.monotonic() - t0,
            timed=True,
            wait_seconds=wait,
        )

    # -- emergency stop --------------------------------------------------

    async def stop(self) -> None:
        """Halt both axes in place (STOP discards the remaining angle)."""
        self._rotation_in_flight = False
        if not self._connected:
            logger.warning("Revopoint stop requested while not connected")
            return
        for frame in (proto.STOP_ROTATION, proto.STOP_TILT):
            try:
                await self.send(frame)
            except RevopointError as exc:
                logger.warning("Revopoint STOP %s failed: %s", frame, exc)

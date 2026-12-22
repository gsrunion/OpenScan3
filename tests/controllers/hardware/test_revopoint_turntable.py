"""Unit tests for the Revopoint Dual Axis Turntable BLE backend.

Everything is driven through an in-memory fake transport that reproduces the
hardware-validated firmware behaviour (``+OK`` / ``+DATA`` / ``+FAIL`` replies,
inconsistent rotation readback wrapping, static tilt readback, speed floor,
silent first commands, ...). No BLE hardware or ``bleak`` is needed.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from openscan_firmware.config.motor import MotorConfig, RevopointMotorConfig
from openscan_firmware.controllers.hardware.revopoint import protocol as proto
from openscan_firmware.controllers.hardware.revopoint.client import (
    RevopointMotionConfig,
    RevopointTurntable,
)
from openscan_firmware.controllers.hardware.revopoint.motor_controller import (
    RevopointMotorController,
    get_shared_turnable_count,
    get_shared_turntable,
    release_shared_turnable,
    reset_shared_turnables,
    set_revopoint_transport_factory,
)
from openscan_firmware.controllers.hardware.revopoint.protocol import (
    Reply,
    ReplyKind,
    FrameDecoder,
)
from openscan_firmware.controllers.hardware.revopoint.transport import (
    RevopointBusyError,
    RevopointError,
    RevopointFirmwareError,
    RevopointNotConnectedError,
    RevopointTimeoutError,
)
from openscan_firmware.models.motor import Motor
from openscan_firmware.models.paths import PolarPoint3D


# ---------------------------------------------------------------------------
# Fast test tunables
# ---------------------------------------------------------------------------

FAST_SETTINGS = dict(
    rotation_speed_s_per_rev=17.5,
    tilt_speed_s_per_sweep=45.0,
    tilt_micro_step_deg=2.0,
    tilt_micro_pause_s=0.0,
    tilt_rate_deg_per_s=8800.0,
    tilt_step_safety=1.0,
    tilt_step_margin_s=0.0,
    tilt_settle_dwell_s=0.0,
    power_up_grace_s=0.0,
    settle_poll_s=0.005,
    settle_stable_s=0.02,
    settle_tolerance_deg=0.3,
    settle_timeout_s=1.0,
    ack_timeout_s=0.5,
    poll_timeout_s=0.2,
    first_command_timeout_s=0.08,
    first_command_attempts=2,
    first_command_backoff_s=0.001,
    reconnect_cycles=1,
)


def fast_motion_config(**overrides) -> RevopointMotionConfig:
    values = dict(FAST_SETTINGS)
    values.update(overrides)
    return RevopointMotionConfig(**values)


def fast_revopoint_config(axis: str | None = "tilt", **overrides) -> RevopointMotorConfig:
    values = dict(FAST_SETTINGS)
    if axis is not None:
        values["axis"] = axis
    values.update(overrides)
    return RevopointMotorConfig(**values)


# ---------------------------------------------------------------------------
# Fake transport (simulated firmware)
# ---------------------------------------------------------------------------


class FakeRevopointTransport:
    """In-memory serial-over-BLE peer with the table's measured behaviour."""

    def __init__(self) -> None:
        self.connected = False
        self.connect_count = 0
        self.disconnect_count = 0
        self.log: list[str] = []
        self._queue: asyncio.Queue = asyncio.Queue()

        # Motion simulation (lazy integration on every command/query).
        self._true_angle = 0.0
        self._rot_target = 0.0
        self.rotation_rate_dps = 36000.0  # fast by default
        self.rotation_moving = False
        self.rotation_speed_s_per_rev = 17.5
        self._last_tick = time.monotonic()

        self.tilt_position = 0.0
        self.tilt_readback = 0.3  # static/stuck on real hardware
        self.tilt_commands: list[float] = []

        # Readback wrapping: "signed" | "positive" | "normalized" | "cycle"
        self.wrap_mode = "signed"
        self._wrap_styles = ["signed", "positive", "normalized"]
        self._query_count = 0

        # Link failure scenario knobs.
        self.drop_first_writes = 0
        self.writes_since_connect = 0
        self.silent_until_reconnect = False
        self.fail_prefix: tuple[str, str] | None = None
        self.tilt_crosstalk_once = False
        self._crosstalk_consumed = False
        self.multi_field_rotation = False

    # -- Transport protocol ---------------------------------------------

    async def connect(self) -> None:
        self.connected = True
        self.connect_count += 1
        self.writes_since_connect = 0
        self._queue = asyncio.Queue()
        self._last_tick = time.monotonic()

    async def disconnect(self) -> None:
        self.connected = False
        self.disconnect_count += 1
        self._queue.put_nowait(None)

    async def read(self):
        return await self._queue.get()

    async def write(self, frame: str) -> None:
        if not self.connected:
            raise RevopointNotConnectedError("fake transport not connected")
        self.log.append(frame)
        self.writes_since_connect += 1
        replies = self._handle(frame)
        if self.writes_since_connect <= self.drop_first_writes:
            return
        if self.silent_until_reconnect and self.connect_count < 2:
            return
        for reply in replies:
            self._queue.put_nowait(reply)

    # -- firmware simulation --------------------------------------------

    @staticmethod
    def _ok() -> Reply:
        return Reply(kind=ReplyKind.OK)

    @staticmethod
    def _data(*values: float) -> Reply:
        return Reply(kind=ReplyKind.DATA, values=tuple(values))

    @staticmethod
    def _fail(code: str) -> Reply:
        return Reply(kind=ReplyKind.RAW, code=code, raw=f"+FAIL,ERR={code}")

    def _advance(self) -> None:
        now = time.monotonic()
        dt = max(0.0, now - self._last_tick)
        self._last_tick = now
        if not self.rotation_moving:
            return
        max_step = self.rotation_rate_dps * dt
        diff = self._rot_target - self._true_angle
        if abs(diff) <= max_step:
            self._true_angle = self._rot_target
            self.rotation_moving = False
        else:
            self._true_angle += max_step * (1.0 if diff > 0 else -1.0)

    def _reported_angle(self) -> float:
        self._advance()
        self._query_count += 1
        style = self.wrap_mode
        if style == "cycle":
            style = self._wrap_styles[(self._query_count - 1) % len(self._wrap_styles)]
        if style == "signed":
            value = math.fmod(self._true_angle, 360.0)
        elif style == "positive":
            value = self._true_angle % 360.0
        else:
            value = proto.normalize_angle(self._true_angle)
        return round(value, 1)

    def _handle(self, frame: str) -> list[Reply]:
        if self.fail_prefix is not None and frame.startswith(self.fail_prefix[0]):
            return [self._fail(self.fail_prefix[1])]

        if frame.startswith("+CT,TURNANGLE="):
            self._advance()
            degrees = float(frame[len("+CT,TURNANGLE="):-1])
            if abs(degrees) > 1e-9:
                self._rot_target = self._true_angle + degrees
                self.rotation_moving = True
            return [self._ok()]

        if frame.startswith("+CT,TURNSPEED="):
            if self.rotation_moving:
                return [self._fail("004")]
            self.rotation_speed_s_per_rev = float(
                frame[len("+CT,TURNSPEED="):-1]
            )
            return [self._ok()]

        if frame == "+CT,STOP;":
            self._advance()
            self._rot_target = self._true_angle
            self.rotation_moving = False
            return [self._ok()]

        if frame == "+CT,TOZERO;":
            return [self._ok()]

        if frame.startswith("+CR,TILTVALUE="):
            value = proto.clamp_tilt(float(frame[len("+CR,TILTVALUE="):-1]))
            self.tilt_commands.append(value)
            self.tilt_position = value
            return [self._ok()]

        if frame.startswith("+CR,TILTSPEED="):
            value = float(frame[len("+CR,TILTSPEED="):-1])
            if value < 40.0:
                return [self._fail("007")]
            return [self._ok()]

        if frame == "+CR,STOP;":
            return [self._ok()]

        if frame == "+CR,TOZERO;":
            self.tilt_position = 0.0
            return [self._ok()]

        if frame == "+QT,CHANGEANGLE;":
            replies: list[Reply] = []
            if self.tilt_crosstalk_once and not self._crosstalk_consumed:
                self._crosstalk_consumed = True
                replies.append(self._data(-30.0, 30.0, self.tilt_readback))
            angle = self._reported_angle()
            if self.multi_field_rotation:
                replies.append(self._data(0.0, angle))
            else:
                replies.append(self._data(angle))
            return replies

        if frame == "+QT,TURNSPEED;":
            # Hardware quirk: does not echo a newly accepted speed.
            return [self._data(17.5)]

        if frame == "+QR,TILTANGLE;":
            return [self._data(-30.0, 30.0, self.tilt_readback)]

        if frame == "+QR,TILTSPEED;":
            return [self._data(45.0)]

        return [self._ok()]


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _reset_revopoint_registry():
    yield
    reset_shared_turnables()
    set_revopoint_transport_factory(None)


@pytest.fixture
def fake_transport() -> FakeRevopointTransport:
    return FakeRevopointTransport()


def make_client(fake: FakeRevopointTransport, **overrides) -> RevopointTurntable:
    return RevopointTurntable(
        transport=fake, config=fast_motion_config(**overrides), key="test"
    )


def make_motor(
    name: str,
    axis: str,
    *,
    min_angle: float | None = None,
    max_angle: float | None = None,
    home_angle: float = 90.0,
    **rev_overrides,
) -> Motor:
    if axis == "tilt":
        min_angle = 70.0 if min_angle is None else min_angle
        max_angle = 110.0 if max_angle is None else max_angle
    else:
        min_angle = 0.0 if min_angle is None else min_angle
        max_angle = 360.0 if max_angle is None else max_angle
    settings = MotorConfig(
        driver="revopoint",
        steps_per_rotation=3200,
        min_angle=min_angle,
        max_angle=max_angle,
        home_angle=home_angle,
        revopoint=fast_revopoint_config(axis, **rev_overrides),
    )
    return Motor(name=name, settings=settings, angle=90.0 if axis == "tilt" else 0.0)


# ===========================================================================
# Protocol (pure)
# ===========================================================================


class TestProtocol:
    def test_frame_builders(self):
        assert proto.rotate(30) == "+CT,TURNANGLE=30;"
        assert proto.rotate(-12.5) == "+CT,TURNANGLE=-12.5;"
        assert proto.set_rotation_speed(17.5) == "+CT,TURNSPEED=17.5;"
        assert proto.set_tilt(10) == "+CR,TILTVALUE=10;"
        assert proto.set_tilt(99) == "+CR,TILTVALUE=30;"
        assert proto.set_tilt(-99) == "+CR,TILTVALUE=-30;"
        assert proto.set_tilt_speed(45) == "+CR,TILTSPEED=45;"
        assert proto.set_tilt(0.00001) == "+CR,TILTVALUE=0;"
        assert proto.format_number(-0.0) == "0"
        assert proto.format_number(19.999999999) == "20"
        assert proto.format_number(2.50) == "2.5"
        assert proto.STOP_ROTATION == "+CT,STOP;"
        assert proto.STOP_TILT == "+CR,STOP;"
        assert proto.ZERO_TILT == "+CR,TOZERO;"
        assert proto.QUERY_ROTATION_ANGLE == "+QT,CHANGEANGLE;"
        assert proto.QUERY_TILT_ANGLE == "+QR,TILTANGLE;"

    def test_parse_replies(self):
        ok = proto.parse_body("+OK")
        assert ok.kind is ReplyKind.OK and ok.wire == "+OK;"

        data = proto.parse_body("+DATA=-30.0,30.0,0.3")
        assert data.kind is ReplyKind.DATA
        assert data.values == (-30.0, 30.0, 0.3)
        assert data.first == -30.0 and data.last == 0.3
        assert data.wire == "+DATA=-30,30,0.3;"

        fail = proto.parse_body("+FAIL,ERR=004")
        assert fail.is_fail and fail.code == "004"
        assert fail.wire == "+FAIL,ERR=004;"

        raw = proto.parse_body("WHATEVER")
        assert raw.kind is ReplyKind.RAW and not raw.is_fail

    def test_frame_decoder_handles_chunk_splits(self):
        decoder = FrameDecoder()
        assert decoder.feed("+O") == []
        assert decoder.feed("K;+DATA=12") == [Reply(kind=ReplyKind.OK)]
        replies = decoder.feed(".5;+FAIL,ERR=004;")
        assert [r.kind for r in replies] == [ReplyKind.DATA, ReplyKind.RAW]
        assert replies[0].values == (12.5,)
        assert replies[1].is_fail and replies[1].code == "004"

        frames, rest = proto.split_frames("+OK;+DATA=1.0")
        assert len(frames) == 1 and rest == "+DATA=1.0"

    def test_normalize_angle_and_wrap_safe_difference(self):
        # Same physical heading reported two ways.
        assert proto.angular_difference(-156.5, 203.5) == pytest.approx(0.0)
        assert proto.normalize_angle(203.5) == -156.5
        assert proto.normalize_angle(-156.5) == -156.5
        assert proto.normalize_angle(180.0) == 180.0
        assert proto.normalize_angle(-180.0) == 180.0
        assert proto.normalize_angle(540.0) == 180.0
        assert proto.normalize_angle(-540.0) == 180.0
        assert proto.angular_difference(10.0, 350.0) == -20.0
        assert proto.angular_difference(350.0, 10.0) == 20.0

    def test_tilt_shaped_reply_correlation(self):
        tilt_reply = proto.parse_body("+DATA=-30.0,30.0,0.3")
        rot_reply = proto.parse_body("+DATA=12.5")
        multi_rot = proto.parse_body("+DATA=0.0,12.5")
        assert proto.is_tilt_shaped(tilt_reply)
        assert not proto.is_tilt_shaped(rot_reply)
        assert not proto.is_tilt_shaped(multi_rot)
        assert proto.is_tilt_shaped(
            proto.parse_body("+DATA=-29.8,30.2,10.0")
        )
        assert not proto.is_tilt_shaped(proto.parse_body("+OK"))

    def test_reply_kind_matching_surfaces_fail(self):
        fail = proto.parse_body("+FAIL,ERR=004")
        ok = proto.parse_body("+OK")
        data = proto.parse_body("+DATA=1.0")
        assert ReplyKind.OK.matches(ok)
        assert not ReplyKind.OK.matches(data)
        assert ReplyKind.DATA.matches(data)
        assert not ReplyKind.DATA.matches(ok)
        assert ReplyKind.ANY.matches(ok)
        assert ReplyKind.OK.matches(fail)

    def test_tilt_microstep_sequence(self):
        assert proto.tilt_sequence(0, 5, 2) == [2.0, 4.0, 5.0]
        assert proto.tilt_sequence(5, 0, 2) == [3.0, 1.0, 0.0]
        assert proto.tilt_sequence(0, 0, 2) == []
        assert proto.tilt_sequence(0, 19.9999, 100) == [20.0]
        seq = proto.tilt_sequence(0, 20, 2)
        assert len(seq) == 10 and seq[-1] == 20.0
        # No wire garbage from float accumulation.
        assert all(len(str(wp).split(".")[-1]) <= 2 for wp in seq)

    def test_tilt_increment_wait_formula(self):
        wait = proto.tilt_increment_wait(
            step_deg=2.0, rate_deg_per_s=8.8, safety=1.3, margin_s=0.3
        )
        assert wait == pytest.approx(2 / 8.8 * 1.3 + 0.3)
        assert proto.tilt_increment_wait(0, 8.8, 1.3, 0.3) == pytest.approx(0.3)
        total = proto.tilt_total_wait(0, 4, 2, 8.8, 1.3, 0.3, 0.8)
        expected_one = (2 / 8.8 * 1.3 + 0.3) + 0.8
        assert total == pytest.approx(2 * expected_one)



# ===========================================================================
# Client / motion layer
# ===========================================================================


class TestRevopointClient:
    @pytest.mark.asyncio
    async def test_connect_sequence(self, fake_transport):
        client = make_client(fake_transport)
        readings = await client.connect_sequence()
        assert client.is_connected
        assert readings.rotation == 0.0
        assert readings.tilt == 0.3  # static readback, last field
        assert client.connect_generation == 1
        assert client.tilt_position_deg == 0.0

        log = fake_transport.log
        assert log[:2] == ["+CT,STOP;", "+CR,STOP;"]
        assert "+CT,TURNSPEED=17.5;" in log
        assert "+CR,TILTSPEED=45;" in log
        assert "+CR,TOZERO;" in log
        assert "+QT,CHANGEANGLE;" in log
        assert "+QR,TILTANGLE;" in log
        # Rotation is deliberately not zeroed.
        assert "+CT,TOZERO;" not in log

        await client.disconnect()
        assert not client.is_connected

    @pytest.mark.asyncio
    async def test_ensure_connected_is_idempotent(self, fake_transport):
        client = make_client(fake_transport)
        await client.ensure_connected()
        await client.ensure_connected()
        assert fake_transport.connect_count == 1
        assert fake_transport.log.count("+CT,TURNSPEED=17.5;") == 1
        await client.disconnect()

    @pytest.mark.asyncio
    async def test_rotation_move_and_settle_by_polling(self, fake_transport):
        client = make_client(fake_transport)
        await client.connect_sequence()

        result = await client.rotate_by(90)
        assert result.settled is True and result.timed is False
        assert result.angle == pytest.approx(90.0)
        assert fake_transport.log.count("+CT,TURNANGLE=90;") == 1
        assert fake_transport.log.count("+QT,CHANGEANGLE;") >= 2
        await client.disconnect()

    @pytest.mark.asyncio
    async def test_rotation_readback_normalised_after_inconsistent_wrap(
        self, fake_transport
    ):
        # Same physical heading reported as 203.5 or -156.5 depending on run.
        fake_transport._true_angle = 203.5
        fake_transport.wrap_mode = "cycle"
        client = make_client(fake_transport)
        await client.connect_sequence()
        for _ in range(3):
            angle = await client.read_rotation_angle()
            assert angle == pytest.approx(-156.5)
            assert -180.0 < angle <= 180.0
        await client.disconnect()

    @pytest.mark.asyncio
    async def test_rotation_settle_timeout_when_never_still(self, fake_transport):
        fake_transport.rotation_rate_dps = 180.0
        client = make_client(fake_transport, settle_timeout_s=0.12)
        await client.connect_sequence()
        result = await client.rotate_by(300)
        assert result.settled is False
        assert result.elapsed >= 0.12
        assert result.angle is not None
        await client.disconnect()

    @pytest.mark.asyncio
    async def test_rotation_stop_request_halts_and_settles(self, fake_transport):
        fake_transport.rotation_rate_dps = 180.0
        client = make_client(fake_transport, settle_timeout_s=2.0)
        await client.connect_sequence()
        flag = {"stop": False}

        async def trigger_stop():
            await asyncio.sleep(0.05)
            flag["stop"] = True

        stopper = asyncio.create_task(trigger_stop())
        result = await client.rotate_by(
            90, should_stop=lambda: flag["stop"]
        )
        await stopper
        assert "+CT,STOP;" in fake_transport.log
        assert result.settled is True
        assert 0.0 < abs(result.angle) < 90.0
        await client.disconnect()

    @pytest.mark.asyncio
    async def test_rotation_crosstalk_tilt_reply_is_discarded(self, fake_transport):
        fake_transport.tilt_crosstalk_once = True
        client = make_client(fake_transport)
        await client.connect_sequence()

        angle = await client.read_rotation_angle()
        assert angle == pytest.approx(0.0)
        assert angle != pytest.approx(0.3)
        await client.disconnect()

    @pytest.mark.asyncio
    async def test_multi_field_rotation_reply_uses_last_field(self, fake_transport):
        fake_transport.multi_field_rotation = True
        client = make_client(fake_transport)
        await client.connect_sequence()
        angle = await client.read_rotation_angle()
        assert angle == pytest.approx(0.0)
        await client.disconnect()

    @pytest.mark.asyncio
    async def test_tilt_microsteps_clamp_and_track_position(self, fake_transport):
        client = make_client(fake_transport)
        await client.connect_sequence()

        result = await client.tilt_to(5.0)
        assert result.settled is True and result.timed is True
        assert result.angle == pytest.approx(5.0)
        assert fake_transport.tilt_commands == [2.0, 4.0, 5.0]
        assert client.tilt_position_deg == pytest.approx(5.0)

        fake_transport.tilt_commands.clear()
        result = await client.tilt_to(-3.0)
        assert fake_transport.tilt_commands == [3.0, 1.0, -1.0, -3.0]
        assert result.angle == pytest.approx(-3.0)

        fake_transport.tilt_commands.clear()
        await client.tilt_to(99.0)
        assert fake_transport.tilt_commands == [
            float(v) for v in proto.tilt_sequence(-3.0, 30.0, 2.0)
        ]
        assert client.tilt_position_deg == pytest.approx(30.0)
        await client.disconnect()

    @pytest.mark.asyncio
    async def test_tilt_stop_discards_remaining_increments(self, fake_transport):
        client = make_client(fake_transport)
        await client.connect_sequence()

        def should_stop() -> bool:
            # Allow the first micro-step, then request stop.
            return len(fake_transport.tilt_commands) >= 1

        result = await client.tilt_to(10.0, should_stop=should_stop)
        assert result.settled is False
        assert fake_transport.tilt_commands == [2.0]
        assert "+CR,STOP;" in fake_transport.log
        assert client.tilt_position_deg == pytest.approx(2.0)
        await client.disconnect()

    @pytest.mark.asyncio
    async def test_tilt_speed_below_floor_is_rejected_by_firmware_but_accepted_value_ignored(
        self, fake_transport
    ):
        client = make_client(fake_transport)
        await client.connect_sequence()
        # 45 was sent at connect; fixture rejects < 40 with ERR=007.
        with pytest.raises(RevopointFirmwareError) as excinfo:
            await client.set_tilt_speed(20.0)
        assert excinfo.value.code == "007"
        await client.disconnect()

    @pytest.mark.asyncio
    async def test_speed_change_refused_while_rotating(self, fake_transport):
        fake_transport.rotation_rate_dps = 10.0
        client = make_client(fake_transport)
        await client.connect_sequence()
        client._rotation_in_flight = True
        with pytest.raises(RevopointBusyError):
            await client.set_rotation_speed(30.0)
        client._rotation_in_flight = False

        # And directly on the wire the firmware answers +FAIL,ERR=004.
        fake_transport.rotation_moving = True
        with pytest.raises(RevopointFirmwareError) as excinfo:
            await client.set_rotation_speed(30.0)
        assert excinfo.value.code == "004"
        await client.disconnect()

    @pytest.mark.asyncio
    async def test_rotation_speed_floor_clamped(self, fake_transport):
        client = make_client(fake_transport)
        await client.connect_sequence()
        await client.set_rotation_speed(5.0)
        assert "+CT,TURNSPEED=17.5;" in fake_transport.log
        await client.disconnect()

    @pytest.mark.asyncio
    async def test_first_command_retry_on_silent_link(self, fake_transport):
        fake_transport.drop_first_writes = 1
        client = make_client(fake_transport)
        await client.connect_sequence()
        # First +CT,STOP was dropped; retried and succeeded.
        assert fake_transport.log.count("+CT,STOP;") >= 2
        assert client.is_connected
        await client.disconnect()

    @pytest.mark.asyncio
    async def test_reconnect_cycle_when_link_stays_silent(self, fake_transport):
        fake_transport.silent_until_reconnect = True
        client = make_client(
            fake_transport, first_command_attempts=1, reconnect_cycles=1
        )
        await client.connect_sequence()
        assert fake_transport.connect_count == 2
        assert fake_transport.disconnect_count >= 1
        assert client.is_connected
        await client.disconnect()

    @pytest.mark.asyncio
    async def test_dead_link_raises_after_bounded_retries(self, fake_transport):
        fake_transport.silent_until_reconnect = True
        client = make_client(
            fake_transport,
            first_command_attempts=1,
            reconnect_cycles=0,
            first_command_timeout_s=0.05,
        )
        with pytest.raises(RevopointTimeoutError):
            await client.connect_sequence()
        assert client.is_connected is False
        assert fake_transport.connect_count == 1

    @pytest.mark.asyncio
    async def test_send_on_disconnected_link_raises(self, fake_transport):
        client = make_client(fake_transport)
        with pytest.raises(RevopointNotConnectedError):
            await client.send("+CT,STOP;")


# ===========================================================================
# Motor controller + factory
# ===========================================================================


class TestRevopointMotorController:
    @pytest.mark.asyncio
    async def test_factory_dispatches_and_shares_one_connection(
        self, fake_transport, monkeypatch
    ):
        import openscan_firmware.controllers.hardware.motors as motors_module

        monkeypatch.setattr(motors_module, "gpio", MagicMock())
        set_revopoint_transport_factory(lambda _config: fake_transport)

        rotor_motor = make_motor("rotor", "tilt")
        turntable_motor = make_motor("turntable", "rotation")
        gpio_motor = Motor(
            name="gpio_axis",
            settings=MotorConfig(
                direction_pin=1,
                enable_pin=2,
                step_pin=3,
                steps_per_rotation=3200,
            ),
        )

        rotor = motors_module.create_motor_controller(rotor_motor)
        turntable = motors_module.create_motor_controller(turntable_motor)
        gpio_ctrl = motors_module.create_motor_controller(gpio_motor)

        assert isinstance(rotor, RevopointMotorController)
        assert isinstance(turntable, RevopointMotorController)
        assert rotor.axis == "tilt" and turntable.axis == "rotation"
        assert rotor._client is turntable._client
        assert get_shared_turnable_count() == 1
        assert not isinstance(gpio_ctrl, RevopointMotorController)
        assert motors_module.get_motor_controller("rotor") is rotor

        # Same motor name returns the existing controller.
        assert motors_module.create_motor_controller(rotor_motor) is rotor

        for name in ("rotor", "turntable", "gpio_axis"):
            motors_module.remove_motor_controller(name)
        assert get_shared_turnable_count() == 0
        await asyncio.sleep(0)

    @pytest.mark.asyncio
    async def test_axis_inference_from_motor_names(self, fake_transport):
        set_revopoint_transport_factory(lambda _config: fake_transport)
        inferred = fast_revopoint_config(None)
        assert inferred.axis is None
        assert inferred.resolve_axis("rotor") == "tilt"
        assert inferred.resolve_axis("turntable") == "rotation"
        with pytest.raises(ValueError):
            inferred.resolve_axis("other_motor")

    @pytest.mark.asyncio
    async def test_rotation_controller_move_to_and_busy_notifications(
        self, fake_transport, monkeypatch
    ):
        import openscan_firmware.controllers.hardware.revopoint.motor_controller as mc

        busy_calls: list[str] = []
        monkeypatch.setattr(
            mc, "notify_busy_change", lambda component, name: busy_calls.append(name)
        )
        import openscan_firmware.controllers.hardware.motors as motors_module

        monkeypatch.setattr(motors_module, "gpio", MagicMock())
        set_revopoint_transport_factory(lambda _config: fake_transport)

        motor = make_motor("turntable", "rotation")
        controller = motors_module.create_motor_controller(motor)

        assert controller.is_busy() is False
        assert controller.get_status()["busy"] is False
        await controller.move_to(90)
        assert controller.model.angle == pytest.approx(90.0)
        assert controller.is_busy() is False
        assert controller.get_status()["target_angle"] is None
        assert busy_calls.count("turntable") == 2
        assert "+CT,TURNANGLE=90;" in fake_transport.log
        assert controller.is_calibrated() is True
        motors_module.remove_motor_controller("turntable")
        await asyncio.sleep(0)

    @pytest.mark.asyncio
    async def test_rotation_shortest_path_and_wrap(self, fake_transport, monkeypatch):
        import openscan_firmware.controllers.hardware.motors as motors_module

        monkeypatch.setattr(motors_module, "gpio", MagicMock())
        set_revopoint_transport_factory(lambda _config: fake_transport)
        controller = motors_module.create_motor_controller(
            make_motor("turntable", "rotation")
        )

        await controller.move_to(350)
        # From aligned 0 deg, shortest path to 350 is -10, not +350.
        assert "+CT,TURNANGLE=-10;" in fake_transport.log
        assert controller.model.angle == pytest.approx(350.0, abs=1.0)

        await controller.move_degrees(20)
        assert controller.model.angle == pytest.approx(10.0, abs=1.0)

        await controller.move_to(370)
        assert controller.model.angle == pytest.approx(10.0, abs=1.0)
        motors_module.remove_motor_controller("turntable")
        await asyncio.sleep(0)

    @pytest.mark.asyncio
    async def test_tilt_controller_mapping_and_clamping(
        self, fake_transport, monkeypatch
    ):
        import openscan_firmware.controllers.hardware.motors as motors_module

        monkeypatch.setattr(motors_module, "gpio", MagicMock())
        set_revopoint_transport_factory(lambda _config: fake_transport)
        controller = motors_module.create_motor_controller(
            make_motor("rotor", "tilt", min_angle=70.0, max_angle=110.0)
        )
        # Connect zeroes tilt; model aligns to 0 deg tilt = 90 deg OpenScan angle.
        await controller.move_to(100)
        assert controller.model.angle == pytest.approx(100.0)
        assert fake_transport.tilt_commands == [2.0, 4.0, 6.0, 8.0, 10.0]

        # Requested angle beyond configured limits is clamped to max (110 -> +20).
        fake_transport.tilt_commands.clear()
        await controller.move_to(140)
        assert controller.model.angle == pytest.approx(110.0, abs=0.1)
        assert fake_transport.tilt_commands == [12.0, 14.0, 16.0, 18.0, 20.0]

        # Move by a relative delta, then below the min limit (70 -> -20).
        fake_transport.tilt_commands.clear()
        await controller.move_degrees(-5)
        assert controller.model.angle == pytest.approx(105.0, abs=0.1)
        assert fake_transport.tilt_commands == [18.0, 16.0, 15.0]

        fake_transport.tilt_commands.clear()
        await controller.move_to(50)
        assert controller.model.angle == pytest.approx(70.0, abs=0.1)
        assert fake_transport.tilt_commands[-1] == pytest.approx(-20.0)
        motors_module.remove_motor_controller("rotor")
        await asyncio.sleep(0)

    @pytest.mark.asyncio
    async def test_tilt_hardware_limit_is_enforced_even_if_config_allows_more(
        self, fake_transport, monkeypatch
    ):
        import openscan_firmware.controllers.hardware.motors as motors_module

        monkeypatch.setattr(motors_module, "gpio", MagicMock())
        set_revopoint_transport_factory(lambda _config: fake_transport)
        controller = motors_module.create_motor_controller(
            make_motor(
                "rotor",
                "tilt",
                min_angle=0.0,
                max_angle=180.0,
                tilt_min_deg=-30.0,
                tilt_max_deg=30.0,
            )
        )
        await controller.move_to(150)
        # 150 - 90 = +60 requested -> hardware clamps to +30.
        assert fake_transport.tilt_commands[-1] == pytest.approx(30.0)
        assert controller.model.angle == pytest.approx(120.0, abs=0.1)

        await controller.move_to(0)
        assert fake_transport.tilt_commands[-1] == pytest.approx(-30.0)
        assert controller.model.angle == pytest.approx(60.0, abs=0.1)
        motors_module.remove_motor_controller("rotor")
        await asyncio.sleep(0)

    @pytest.mark.asyncio
    async def test_tilt_default_safety_window_is_20_even_with_wide_motor_limits(
        self, fake_transport, monkeypatch
    ):
        import openscan_firmware.controllers.hardware.motors as motors_module

        monkeypatch.setattr(motors_module, "gpio", MagicMock())
        set_revopoint_transport_factory(lambda _config: fake_transport)
        # Motor limits allow 0..180, but revopoint tilt bounds default to +/-20.
        controller = motors_module.create_motor_controller(
            make_motor("rotor", "tilt", min_angle=0.0, max_angle=180.0)
        )
        await controller.move_to(150)
        assert fake_transport.tilt_commands[-1] == pytest.approx(20.0)
        assert controller.model.angle == pytest.approx(110.0, abs=0.1)
        await controller.move_to(0)
        assert fake_transport.tilt_commands[-1] == pytest.approx(-20.0)
        assert controller.model.angle == pytest.approx(70.0, abs=0.1)
        motors_module.remove_motor_controller("rotor")
        await asyncio.sleep(0)

    @pytest.mark.asyncio
    async def test_move_to_point_drives_both_axes_over_shared_link(
        self, fake_transport, monkeypatch
    ):
        import openscan_firmware.controllers.hardware.motors as motors_module

        monkeypatch.setattr(motors_module, "gpio", MagicMock())
        set_revopoint_transport_factory(lambda _config: fake_transport)
        rotor = motors_module.create_motor_controller(make_motor("rotor", "tilt"))
        turntable = motors_module.create_motor_controller(
            make_motor("turntable", "rotation")
        )

        await motors_module.move_to_point(PolarPoint3D(theta=100.0, fi=45.0))
        assert rotor.model.angle == pytest.approx(100.0, abs=0.2)
        assert turntable.model.angle == pytest.approx(45.0, abs=1.0)
        assert fake_transport.connect_count == 1
        # Both axes were commanded over the single shared link.
        assert any(f.startswith("+CR,TILTVALUE=") for f in fake_transport.log)
        assert "+CT,TURNANGLE=45;" in fake_transport.log

        motors_module.remove_motor_controller("rotor")
        motors_module.remove_motor_controller("turntable")
        await asyncio.sleep(0)

    @pytest.mark.asyncio
    async def test_move_to_home_and_calibrate(self, fake_transport, monkeypatch):
        import openscan_firmware.controllers.hardware.motors as motors_module

        monkeypatch.setattr(motors_module, "gpio", MagicMock())
        set_revopoint_transport_factory(lambda _config: fake_transport)
        rotor = motors_module.create_motor_controller(
            make_motor("rotor", "tilt", home_angle=90.0)
        )
        await rotor.move_to(105)
        assert rotor.model.angle == pytest.approx(105.0)
        await rotor.move_to_home()
        assert rotor.model.angle == pytest.approx(90.0)
        assert fake_transport.tilt_commands[-1] == pytest.approx(0.0)

        await rotor.calibrate(force=True)
        assert rotor.is_calibrated()
        assert rotor.model.angle == pytest.approx(90.0)

        turntable = motors_module.create_motor_controller(
            make_motor("turntable", "rotation", home_angle=0.0)
        )
        await turntable.calibrate(force=True)
        assert turntable.is_calibrated()
        assert turntable.model.angle == pytest.approx(0.0, abs=0.5)
        motors_module.remove_motor_controller("rotor")
        motors_module.remove_motor_controller("turntable")
        await asyncio.sleep(0)

    @pytest.mark.asyncio
    async def test_controller_stop_while_rotating(self, fake_transport, monkeypatch):
        import openscan_firmware.controllers.hardware.motors as motors_module

        monkeypatch.setattr(motors_module, "gpio", MagicMock())
        set_revopoint_transport_factory(lambda _config: fake_transport)
        fake_transport.rotation_rate_dps = 120.0
        controller = motors_module.create_motor_controller(
            make_motor("turntable", "rotation", settle_timeout_s=2.0)
        )

        async def trigger_stop():
            await asyncio.sleep(0.05)
            controller.stop()

        stopper = asyncio.create_task(trigger_stop())
        await controller.move_to(180)
        await stopper
        assert "+CT,STOP;" in fake_transport.log
        assert controller.is_busy() is False
        assert 0.0 < controller.model.angle < 180.0
        motors_module.remove_motor_controller("turntable")
        await asyncio.sleep(0)

    @pytest.mark.asyncio
    async def test_estimate_times_are_positive(self, fake_transport):
        client = RevopointTurntable(fake_transport, fast_motion_config(), key="t")
        rotor = RevopointMotorController(make_motor("rotor", "tilt"), turntable=client)
        turntable = RevopointMotorController(
            make_motor("turntable", "rotation"), turntable=client
        )
        assert turntable.estimate_movement_time_for_degrees(180) > 0
        assert turntable.estimate_move_to_time(90) > 0
        assert rotor.estimate_movement_time_for_degrees(10) > 0
        assert rotor.estimate_move_to_time(100) > 0

    @pytest.mark.asyncio
    async def test_status_dict_shape_matches_gpio_controller(
        self, fake_transport
    ):
        client = RevopointTurntable(fake_transport, fast_motion_config(), key="t")
        controller = RevopointMotorController(
            make_motor("turntable", "rotation"), turntable=client
        )
        status = controller.get_status()
        assert set(status) == {
            "name",
            "angle",
            "busy",
            "target_angle",
            "settings",
            "calibrated",
            "endstop",
        }
        assert status["settings"].driver == "revopoint"
        assert controller.get_config() is controller.settings.model
        controller.refresh()


# ===========================================================================
# Configuration
# ===========================================================================


class TestRevopointConfig:
    def test_gpio_config_still_requires_pins(self):
        with pytest.raises(ValueError):
            MotorConfig(steps_per_rotation=3200)
        cfg = MotorConfig(
            direction_pin=1,
            enable_pin=2,
            step_pin=3,
            steps_per_rotation=3200,
        )
        assert cfg.driver == "gpio"
        assert cfg.revopoint is None

    def test_revopoint_config_validates_without_pins(self):
        cfg = MotorConfig(
            driver="revopoint",
            steps_per_rotation=3200,
            min_angle=70,
            max_angle=110,
            home_angle=90,
        )
        assert cfg.revopoint is not None
        assert cfg.revopoint.axis is None
        assert cfg.revopoint.device_name == "REVO_DUAL_AXIS_TABLE"
        assert cfg.revopoint.tilt_zero_angle == 90.0
        assert cfg.revopoint.rotation_speed_s_per_rev == 17.5

    def test_revopoint_config_rejects_speed_below_floor(self):
        with pytest.raises(ValueError):
            RevopointMotorConfig(axis="rotation", rotation_speed_s_per_rev=10.0)

    def test_tilt_bounds_validation(self):
        assert RevopointMotorConfig().tilt_min_deg == -20.0
        assert RevopointMotorConfig().tilt_max_deg == 20.0
        with pytest.raises(ValueError):
            RevopointMotorConfig(tilt_min_deg=10.0, tilt_max_deg=5.0)
        with pytest.raises(ValueError):
            RevopointMotorConfig(tilt_max_deg=40.0)
        with pytest.raises(ValueError):
            RevopointMotorConfig(tilt_speed_s_per_sweep=20.0)
        asymmetric = RevopointMotorConfig(tilt_min_deg=-5.0, tilt_max_deg=25.0)
        assert asymmetric.tilt_max_deg == 25.0

    def test_sample_device_config_loads(self):
        from openscan_firmware.models.scanner import ScannerDeviceConfig

        sample = (
            Path(__file__).resolve().parents[3]
            / "settings"
            / "device"
            / "revopoint_turntable_custom.json"
        )
        data = json.loads(sample.read_text())
        parsed = ScannerDeviceConfig.model_validate(data)
        assert parsed.motors["rotor"].driver == "revopoint"
        assert parsed.motors["rotor"].revopoint.axis == "tilt"
        assert parsed.motors["rotor"].min_angle == 70
        assert parsed.motors["rotor"].max_angle == 110
        assert parsed.motors["rotor"].revopoint.tilt_min_deg == -20.0
        assert parsed.motors["rotor"].revopoint.tilt_max_deg == 20.0
        assert parsed.motors["turntable"].driver == "revopoint"
        assert parsed.motors["turntable"].revopoint.axis == "rotation"
        assert parsed.motors["turntable"].revopoint.rotation_speed_s_per_rev == 17.5
        # Round-trip through dict (device.py does model_dump -> _load_motor_config).
        dumped = parsed.model_dump(mode="json")
        reloaded = MotorConfig(**dumped["motors"]["turntable"])
        assert reloaded.driver == "revopoint"
        assert reloaded.revopoint.axis == "rotation"

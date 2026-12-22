from pydantic import BaseModel, Field, model_validator
from typing import Literal, Optional, Self


class RevopointMotorConfig(BaseModel):
    """Revopoint Dual Axis Turntable backend settings for one motor axis.

    Relevant when ``MotorConfig.driver == "revopoint"``. The table exposes two
    axes over one BLE connection: continuous rotation and tilt (+/-30 deg
    hardware, +/-20 deg recommended safety window). See
    ``docs/REVOPOINT_TURNTABLE.md`` for the mapping to OpenScan3 motor names.
    """

    axis: Optional[Literal["rotation", "tilt"]] = Field(
        default=None,
        description=(
            "Turntable axis driven by this motor entry. Leave unset to infer "
            "from the motor name: 'turntable' -> rotation, 'rotor' -> tilt."
        ),
    )
    device_name: str = Field(
        default="REVO_DUAL_AXIS_TABLE",
        description="BLE local name advertised by the Revopoint turntable.",
    )
    address: Optional[str] = Field(
        default=None,
        description="Optional BLE address to pin the device when several are nearby.",
    )
    tilt_zero_angle: float = Field(
        default=90.0,
        ge=0.0,
        le=360.0,
        description=(
            "OpenScan3 motor angle that corresponds to 0 deg tilt (level). "
            "Absolute tilt = motor angle - tilt_zero_angle."
        ),
    )
    tilt_min_deg: float = Field(
        default=-20.0,
        ge=-30.0,
        le=30.0,
        description=(
            "Lower safety bound for commanded tilt in degrees (hardware range "
            "is +/-30; -20 is the safe default so objects do not slide off)."
        ),
    )
    tilt_max_deg: float = Field(
        default=20.0,
        ge=-30.0,
        le=30.0,
        description=(
            "Upper safety bound for commanded tilt in degrees (hardware range "
            "is +/-30; +20 is the safe default so objects do not slide off)."
        ),
    )

    # Rotation (seconds per revolution; larger = slower).
    rotation_speed_s_per_rev: float = Field(
        default=17.5,
        ge=17.5,
        le=600.0,
        description="Rotation speed in seconds per revolution (17.5 is the hardware floor).",
    )
    # Tilt: accepted by firmware but ignored; tilt is software micro-stepped.
    tilt_speed_s_per_sweep: float = Field(
        default=45.0,
        ge=40.0,
        le=600.0,
        description=(
            "Tilt speed command (seconds per 60 deg sweep); values below ~40 "
            "are rejected by firmware with ERR=007 and accepted values are ignored."
        ),
    )
    tilt_micro_step_deg: float = Field(
        default=2.0,
        gt=0.0,
        le=30.0,
        description="Absolute tilt increment used for software micro-stepping.",
    )
    tilt_micro_pause_s: float = Field(
        default=0.8,
        ge=0.0,
        le=60.0,
        description="Pause after each micro-step's timed wait so the object settles.",
    )
    tilt_rate_deg_per_s: float = Field(
        default=8.8,
        gt=0.0,
        description="Measured hardware tilt rate (deg/s) used to time micro-step waits.",
    )
    tilt_step_safety: float = Field(
        default=1.3,
        ge=1.0,
        le=10.0,
        description="Safety factor applied to each micro-step's travel-time estimate.",
    )
    tilt_step_margin_s: float = Field(
        default=0.3,
        ge=0.0,
        le=60.0,
        description="Fixed margin added to each micro-step's timed wait.",
    )
    tilt_settle_dwell_s: float = Field(
        default=1.0,
        ge=0.0,
        le=60.0,
        description="Dwell after a tilt move so wobble dies before the shutter.",
    )
    power_up_grace_s: float = Field(
        default=5.0,
        ge=0.0,
        le=60.0,
        description="Grace period after connecting before trusting the table.",
    )
    settle_poll_s: float = Field(
        default=0.25,
        gt=0.0,
        le=10.0,
        description="Rotation settle poll interval.",
    )
    settle_stable_s: float = Field(
        default=0.5,
        ge=0.0,
        le=60.0,
        description="How long the rotation readback must stay unchanged to count as settled.",
    )
    settle_tolerance_deg: float = Field(
        default=0.3,
        gt=0.0,
        le=30.0,
        description="Two rotation readbacks within this angle count as unchanged.",
    )
    settle_timeout_s: float = Field(
        default=60.0,
        gt=0.0,
        le=600.0,
        description="Give up waiting for rotation to settle after this long.",
    )
    ack_timeout_s: float = Field(
        default=10.0,
        gt=0.0,
        le=120.0,
        description="Reply timeout for a command/query.",
    )
    poll_timeout_s: float = Field(
        default=2.0,
        gt=0.0,
        le=60.0,
        description="Per-query reply timeout while settle-polling.",
    )
    first_command_timeout_s: float = Field(
        default=3.0,
        gt=0.0,
        le=60.0,
        description="Reply timeout for the connect handshake STOP commands.",
    )
    first_command_attempts: int = Field(
        default=3,
        ge=1,
        le=10,
        description="STOP sends per link before a full reconnect cycle.",
    )
    first_command_backoff_s: float = Field(
        default=1.0,
        ge=0.0,
        le=30.0,
        description="Base backoff between handshake retries (doubles each retry).",
    )
    reconnect_cycles: int = Field(
        default=2,
        ge=0,
        le=10,
        description="Full disconnect+reconnect cycles when the link stays silent.",
    )

    @model_validator(mode="after")
    def check_tilt_bounds(self) -> Self:
        if self.tilt_min_deg >= self.tilt_max_deg:
            raise ValueError("tilt_min_deg must be less than tilt_max_deg.")
        return self

    @property
    def device_key(self) -> str:
        """Stable key used to share one BLE connection between both axes."""
        if self.address:
            return f"addr:{self.address.strip().upper()}"
        return f"name:{(self.device_name or '').strip().upper()}"

    def resolve_axis(self, motor_name: str) -> Literal["rotation", "tilt"]:
        """Explicit axis, else infer from OpenScan3's motor names."""
        if self.axis is not None:
            return self.axis
        name = (motor_name or "").strip().lower()
        if name == "rotor":
            return "tilt"
        if name == "turntable":
            return "rotation"
        raise ValueError(
            f"Cannot infer Revopoint axis for motor '{motor_name}'; "
            "set revopoint.axis to 'rotation' or 'tilt'."
        )

    def to_motion_config(self):
        """Build the client-side motion config dataclass."""
        from openscan_firmware.controllers.hardware.revopoint.client import (
            RevopointMotionConfig,
        )

        return RevopointMotionConfig(
            rotation_speed_s_per_rev=self.rotation_speed_s_per_rev,
            tilt_speed_s_per_sweep=self.tilt_speed_s_per_sweep,
            tilt_micro_step_deg=self.tilt_micro_step_deg,
            tilt_micro_pause_s=self.tilt_micro_pause_s,
            tilt_rate_deg_per_s=self.tilt_rate_deg_per_s,
            tilt_step_safety=self.tilt_step_safety,
            tilt_step_margin_s=self.tilt_step_margin_s,
            tilt_settle_dwell_s=self.tilt_settle_dwell_s,
            power_up_grace_s=self.power_up_grace_s,
            settle_poll_s=self.settle_poll_s,
            settle_stable_s=self.settle_stable_s,
            settle_tolerance_deg=self.settle_tolerance_deg,
            settle_timeout_s=self.settle_timeout_s,
            ack_timeout_s=self.ack_timeout_s,
            poll_timeout_s=self.poll_timeout_s,
            first_command_timeout_s=self.first_command_timeout_s,
            first_command_attempts=self.first_command_attempts,
            first_command_backoff_s=self.first_command_backoff_s,
            reconnect_cycles=self.reconnect_cycles,
        )


class MotorConfig(BaseModel):
    driver: Literal["gpio", "revopoint"] = Field(
        default="gpio",
        description=(
            "Motion backend: 'gpio' drives a stepper through direction/enable/"
            "step pins; 'revopoint' drives the axis over BLE on a Revopoint "
            "Dual Axis Turntable."
        ),
    )

    direction_pin: Optional[int] = Field(
        default=None, description="GPIO pin controlling the motor direction signal."
    )
    enable_pin: Optional[int] = Field(
        default=None, description="GPIO pin toggling the motor driver enable line."
    )
    step_pin: Optional[int] = Field(
        default=None, description="GPIO pin used to emit step pulses."
    )

    acceleration: int = Field(20000, ge=1000, le=80000, description="Acceleration in steps/s², Limits tested on Rpi 4 2GB under full load --> time estimation within 0.5%")
    max_speed: int = Field(5000, ge=1, le=7500, description="Steps per second, Limits tested on RPi 4 2GB under full load --> time estimation within 0.5%")

    direction: Literal[1, -1] = Field(1, description="Motor direction (1 or -1).")
    steps_per_rotation: int = Field(description="Number of steps for a full motor rotation.")

    min_angle: float = Field(0, ge=0, le=360, description="Minimum allowed angle for the motor in degrees.")
    max_angle: float = Field(360, ge=0, le=360, description="Maximum allowed angle for the motor in degrees.")
    home_angle: float = Field(90, ge=0, le=360, description="Angle for home position in degrees.")

    revopoint: Optional[RevopointMotorConfig] = Field(
        default=None,
        description="Revopoint BLE backend settings (used when driver='revopoint').",
    )

    @model_validator(mode="before")
    @classmethod
    def _default_revopoint_settings(cls, data):
        if isinstance(data, dict) and data.get("driver") == "revopoint":
            if data.get("revopoint") is None:
                data = dict(data)
                data["revopoint"] = {}
        return data

    @model_validator(mode='after')
    def check_angles(self) -> Self:
        if self.min_angle > self.max_angle:
            raise ValueError("min_angle cannot be greater than max_angle.")
        if  self.home_angle  < self.min_angle or self.home_angle > self.max_angle:
            raise ValueError("home angle must be between min_angle and max_angle.")
        return self

    @model_validator(mode="after")
    def check_driver(self) -> Self:
        if self.driver == "gpio":
            missing = [
                field
                for field in ("direction_pin", "enable_pin", "step_pin")
                if getattr(self, field) is None
            ]
            if missing:
                raise ValueError(
                    "driver='gpio' requires " + ", ".join(missing)
                )
        return self

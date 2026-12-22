# Revopoint Dual Axis Turntable backend

OpenScan3 can drive a **Revopoint Dual Axis Turntable** (A230 / A230-II) over
Bluetooth Low Energy as a drop-in replacement for the two GPIO stepper motors.
Everything above the motor controller — the scan task / path planner, the
`/motors` API, the device status WebSocket broadcasts, camera handling, project
and task management — is reused unchanged.

The backend is **config-selectable per motor** (`"driver": "revopoint"`). GPIO
stepper configs and behaviour are untouched; existing device configs keep
working with `driver` defaulting to `"gpio"`.

> Status: the protocol rules implemented here were validated on real hardware
> with a separate controller, and the Python integration is covered by
> fake-transport unit tests. **The OpenScan3 integration itself has not yet
> been run against a physical table** — see
> [What still needs on-hardware validation](#what-still-needs-on-hardware-validation).

## Architecture

```
scan_task / paths / API / websockets
                │  (unchanged OpenScan3 motor interface)
                ▼
   motors.create_motor_controller(motor)      ← dispatches on motor.settings.driver
        │                              │
        │ driver="gpio"                │ driver="revopoint"
        ▼                              ▼
   MotorController (GPIO stepper)   RevopointMotorController  (one per axis)
                                        │  blocking move_to / move_degrees,
                                        │  busy/angle/target state, limits,
                                        │  home/calibrate, idle callbacks
                                        ▼
                              RevopointTurntable (client.py)
                              • shared one BLE link for both axes
                              • connect sequence, STOP handshake retry/relink
                              • reply correlation (+OK/+DATA/+FAIL)
                              • rotation: command + settle polling
                              • tilt: software micro-steps + timed waits
                                        │  transport protocol (connect/write/read/disconnect)
                                        ▼
                                  BleakTransport (transport.py)  ← bleak, lazy import
                                  (tests use an in-memory fake transport)
```

Code layout (`openscan_firmware/controllers/hardware/revopoint/`):

| File | Role |
| --- | --- |
| `protocol.py` | Pure wire protocol: frame builders, `+OK/+DATA/+FAIL` parser, incremental frame decoder, angle normalisation, tilt micro-step sequencing/timing, tilt-answer correlation. No I/O. |
| `transport.py` | `RevopointTransport` protocol + `BleakTransport` (unfiltered scan matched on local name, GATT service/characteristic discovery for `FFE1`, vendor `FF02` notify, notify-confirm settle, connect retry). |
| `client.py` | `RevopointTurntable`: one shared BLE connection, connect sequence, command/reply correlation with sequence marks, rotation settle polling, tilt micro-steps, stop/zero, error types. |
| `motor_controller.py` | `RevopointMotorController` implementing OpenScan3's motor controller interface, plus the shared-client registry. |
| `../../config/motor.py` | `MotorConfig.driver`, optional GPIO pins, nested `RevopointMotorConfig`. |
| `../../hardware/motors.py` | `create_motor_controller()` dispatches to the GPIO or Revopoint controller; both live in the same motor registry. |

`bleak` is an optional dependency (lazy import), so the firmware still starts
on machines without BLE libraries:

```bash
pip install "openscan-firmware[revopoint]"   # or: pip install bleak
```

## Axis mapping

The table has exactly two axes: continuous **rotation** and **tilt**
(±30° hardware travel, object-safe window ±20° recommended).

| OpenScan3 motor | Revopoint axis | Angle semantics |
| --- | --- | --- |
| `turntable` | `rotation` | OpenScan3 angle 0–360°, shortest-path moves, full-turn wrap. |
| `rotor` | `tilt` | OpenScan3 angle is the polar/tilt angle. `tilt = angle − tilt_zero_angle`; `tilt_zero_angle` defaults to **90°** (= level/0° tilt, matching the classic rig where 90° is horizontal). |

Recommended rotor limits: `min_angle: 70`, `max_angle: 110` → tilt −20°…+20°.
The controller additionally clamps every tilt target to the hardware ±30°
whatever the configured limits are, and never lets the model report an angle
the hardware could not reach.

Axis resolution: `revopoint.axis` is explicit in the sample config; if omitted
it is inferred from the motor name (`turntable` → rotation, `rotor` → tilt).

### Rotation details

* Commands are relative (`+CT,TURNANGLE=<deg>;`). OpenScan3's shortest-path
  logic (in `_move_to_target_angle`) turns absolute `move_to` targets into a
  signed relative move; the 0–360 wrap is handled exactly like the GPIO
  controller.
* The table has no completion notification. After a command the client polls
  `+QT,CHANGEANGLE;` every `settle_poll_s` (0.25 s) and declares the axis
  settled after `settle_stable_s` (0.5 s) of unchanged readback (tolerance
  0.3°, wrap-safe comparison). Timeout is `settle_timeout_s` (60 s).
* Readbacks wrap inconsistently (`-156.5` vs `203.5` for the same heading), so
  every value is normalised into `(-180, 180]` before comparison and mapped to
  `[0, 360)` for the OpenScan3 model.
* The table does not home rotation and a power bounce resets its counter. On
  each successful connect sequence the controller aligns its angle model with
  the live readback (fed through `connect_generation`); stepped scans do not
  need an absolute platter zero. Absolute rotation angles must not be persisted
  across a possible power loss.

### Tilt details

* `+CR,TILTVALUE=<deg>;` is absolute and clamped by firmware to ±30°. The
  tilt readback is **static/stuck** on real hardware and `+CR,TILTSPEED=` is
  accepted but **ignored**, so tilt cannot be settled or slowed down by the
  firmware.
* Tilt moves are therefore **software micro-steps**: the client walks from the
  last commanded tilt to the target in `tilt_micro_step_deg` (2°) absolute
  increments, each followed by a blind timed wait
  `step / tilt_rate_deg_per_s × tilt_step_safety + tilt_step_margin_s`
  (`8.8 °/s`, 1.3, 0.3 s) plus `tilt_micro_pause_s` (0.8 s) so the object
  settles; a final short step lands exactly on the target, followed by
  `tilt_settle_dwell_s`. A 10° tilt is 5 small nudges instead of one abrupt
  swing that could slide the object off.
* The client tracks the commanded tilt state (`tilt_position_deg`) and also
  exposes `last_readings.tilt` from `+QR,TILTANGLE;` (multi-field reply — the
  live value is the **last** field).
* At connect the hardware zero `+CR,TOZERO;` is issued with a worst-case timed
  wait; the model is set to `tilt_zero_angle`. `calibrate` on the tilt axis
  re-issues `+CR,TOZERO;`. Homing (`move_to_home`) moves to `home_angle`
  (default 90° = level). There is no physical endstop; configuring one for a
  Revopoint axis is ignored with a warning.

### Shared connection

Only one BLE connection is allowed at a time. Both axis controllers obtain the
same `RevopointTurntable` client from a registry keyed by BLE address (if
configured) or device name, with reference counting; the link is disconnected
when the last controller is removed or the device is re-initialised. Command /
reply exchanges are serialised by a lock, so concurrent `move_to_point()` calls
(rotation + tilt `asyncio.gather`) interleave safely on the shared link.

## Configuration

Select the backend per motor with `driver: "revopoint"`. GPIO pin fields are
not needed for Revopoint motors (they remain required, and validated, for
`driver: "gpio"`).

Sample rig config: [`settings/device/revopoint_turntable_custom.json`](../settings/device/revopoint_turntable_custom.json).

```json
{
  "motors": {
    "rotor": {
      "driver": "revopoint",
      "steps_per_rotation": 3200,
      "min_angle": 70,
      "max_angle": 110,
      "home_angle": 90,
      "revopoint": { "axis": "tilt" }
    },
    "turntable": {
      "driver": "revopoint",
      "steps_per_rotation": 3200,
      "min_angle": 0,
      "max_angle": 360,
      "home_angle": 0,
      "revopoint": {
        "axis": "rotation",
        "rotation_speed_s_per_rev": 17.5
      }
    }
  }
}
```

`steps_per_rotation`, `acceleration`, `max_speed` are still required by the
shared `MotorConfig` schema; for Revopoint axes they only feed generic
fallback/optimizer estimates (axis-aware estimates come from the Revopoint
motion config below).

### `revopoint` settings

| Field | Default | Meaning |
| --- | --- | --- |
| `axis` | inferred from motor name | `"rotation"` or `"tilt"`. |
| `device_name` | `"REVO_DUAL_AXIS_TABLE"` | BLE local name to scan for. |
| `address` | `null` | Optional BLE address to pin the device (useful with several tables nearby). |
| `tilt_zero_angle` | `90` | OpenScan3 motor angle that is 0° tilt; `tilt = angle − tilt_zero_angle`. |
| `tilt_min_deg` | `-20` | Lower safety bound for commanded tilt (hardware is ±30; default ±20 prevents objects sliding off). |
| `tilt_max_deg` | `20` | Upper safety bound for commanded tilt (must be > `tilt_min_deg`; clamped into hardware ±30). |
| `rotation_speed_s_per_rev` | `17.5` | Rotation speed in **seconds per revolution** (bigger = slower; 17.5 is the hardware floor; ≥17.5 enforced). Set only while stopped; `+QT,TURNSPEED` does not echo it, verify by timing. |
| `tilt_speed_s_per_sweep` | `45.0` | Sent at connect; accepted and ignored by firmware (must be ≥40; lower values get `+FAIL,ERR=007`). |
| `tilt_micro_step_deg` | `2.0` | Tilt micro-step size. |
| `tilt_micro_pause_s` | `0.8` | Pause after each micro-step wait. |
| `tilt_rate_deg_per_s` | `8.8` | Measured hardware tilt rate used for timed waits. |
| `tilt_step_safety` | `1.3` | Safety multiplier on each step's timed wait. |
| `tilt_step_margin_s` | `0.3` | Fixed margin added to each step's wait. |
| `tilt_settle_dwell_s` | `1.0` | Dwell after a tilt move / hardware zero. |
| `power_up_grace_s` | `5.0` | Wait after connecting before trusting the table. |
| `settle_poll_s` | `0.25` | Rotation settle poll interval. |
| `settle_stable_s` | `0.5` | Readback must be unchanged this long to be settled. |
| `settle_tolerance_deg` | `0.3` | Unchanged tolerance (wrap-safe). |
| `settle_timeout_s` | `60.0` | Rotation settle timeout. |
| `ack_timeout_s` | `10.0` | Reply timeout for commands/queries. |
| `poll_timeout_s` | `2.0` | Per-query reply timeout while settle-polling. |
| `first_command_timeout_s` | `3.0` | Handshake STOP reply timeout. |
| `first_command_attempts` | `3` | STOP sends per link before relinking. |
| `first_command_backoff_s` | `1.0` | Backoff base between handshake retries (doubles). |
| `reconnect_cycles` | `2` | Disconnect + rescan + reconnect cycles before failing the connect. |

These are per-motor config settings and can also be read/updated through the
existing settings API (`GET/PUT/PATCH /motors/{name}/settings`). Changing
`revopoint` settings pushes the new rotation/tilt speed to a connected, idle
link; changing `device_name`/`address` requires re-initialising the device
config (reload the device configuration).

### Scan settings

OpenScan3's scan settings have their own `min_theta`/`max_theta` (default
12°–125° for a full classic rig). With the Revopoint tilt mechanism mapped
onto `rotor` (70°–110° = ±20°), set the scan's theta range inside the rotor's
configured angle window, e.g. `min_theta: 70`, `max_theta: 110`. Out-of-range
targets are clamped by the motor controller like any other limit, which would
produce repeated positions at the clamped extremes.

## API usage

Everything works through the existing endpoints — no Revopoint-specific API.

```bash
# Status of both axes (same shape as the GPIO controller)
curl http://<firmware>:8000/motors/
curl http://<firmware>:8000/motors/turntable

# Tilt to OpenScan angle 100 (with tilt_zero_angle=90 this is +10° tilt).
curl -X PUT 'http://<firmware>:8000/motors/rotor/angle?degrees=100'

# Rotate 90° clockwise (relative; blocks until the readback is stable).
curl -X PATCH http://<firmware>:8000/motors/turntable/angle \
     -H 'Content-Type: application/json' -d '{"degrees": -90}'

# Home: rotor -> home_angle (90° = level), turntable -> home_angle
curl -X PUT http://<firmware>:8000/motors/rotor/home
```

`PUT /{motor}/angle` blocks until the move completes (rotation: until the
settle poll declares stillness; tilt: until the micro-step walk and dwell
finish). During a move `busy` is true and `target_angle` is set; the same
status is broadcast over the device WebSocket (`motors.<name>.busy`). A
`stop()` request halts rotation via `+CT,STOP;` (or aborts the tilt micro-step
walk via `+CR,STOP;`), keeping the angle reached so far. There is no
pause/resume: resuming means issuing the remainder as a new move.

Tilt is zeroed automatically at connect (`+CR,TOZERO;`). The controller's
`calibrate()` is used by OpenScan3's recalibration paths (e.g.
`calibrate_mode: "calibrate_on_home"` / wake), where it re-zeros tilt or
re-aligns rotation with the readback. The
`PUT /motors/{name}/endstop-calibration` endpoint still returns HTTP 422 for a
Revopoint axis because the table has no endstop (`status.endstop` is `null`);
use the home endpoint or reconnect instead.

`PUT /{motor}/angle-override` works as before but is best avoided for
Revopoint axes: the table's central angle model is aligned from the readback at
connect and tracked from commands/timed waits afterwards.

## Hardware quirks handled

* **Unfiltered BLE scan**: advertisement lists `FFE1` (not `FFE0`); discovery
  scans everything, matches the local name (or address), then hunts `FFE1`
  under any service.
* **Notify before ready**: subscribes `FFE1` and the vendor
  `02F00000-0000-0000-0000-00000000FF02` notify characteristic, waits for the
  subscription to complete plus a 0.4 s settle before the first write.
* **Flaky connect / silent first command**: STOP handshake retried with
  exponential backoff, then bounded disconnect+rescan+reconnect cycles; connect
  itself retries with abort-by-local semantics (teardown between attempts).
* **Power-up spin**: after connecting, the sequence sends `+CT,STOP;` and
  `+CR,STOP;` before anything else; speeds are set only while stopped.
* **Tilt readback static / TILTSPEED ignored**: command + timed wait in 2°
  micro-steps.
* **Rotation readback wrapping / crosstalk**: all angles normalised; rotation
  queries discard tilt-shaped `+DATA=min,max,current;` replies and take the
  **last** field for multi-field replies.
* **Speed while moving**: refused locally; the firmware rejects with
  `+FAIL,ERR=004` which surfaces as `RevopointFirmwareError(code="004")`.
* **One connection at a time**: shared per-device client with refcounting.
* **Startup grace**: 5 s after connect before trusting positions (configurable).

## Limitations

* Only two axes exist: continuous rotation and ±30° (±20° safe) tilt. Flips of
  the object or a full 0–180° polar sweep need manual intervention / a
  different rig.
* The tilt rate is fixed at ~8.8 °/s; slow tilts cost `micro_step + pause` per
  command (e.g. a 20° move with defaults takes roughly 20/2 × (0.6 + 0.8) +
  1 s ≈ 15 s), and this dominates scan time. Tune `tilt_micro_step_deg` /
  `tilt_micro_pause_s` at your own risk (the object can slide at fast moves).
* The tilt readback is not trustworthy, so the tilt angle is tracked in
  software. If the table is moved by hand or power-cycled, re-run
  `endstop-calibration` (or reconnect) before relying on tilt angles.
* Rotation has no absolute reference across power bounces; don't persist
  platter angles.
* Pause/resume is not supported by the firmware; stop halts in place and
  discards the rest of the commanded move.
* Speed changes take effect on the next connect, or immediately via settings
  update only when the link is connected and idle. `QT,TURNSPEED` does not echo
  the new value.
* Revopoint axes must be named `rotor` and/or `turntable` (or have explicit
  `revopoint.axis`), because `move_to_point()` and the scan task look those
  names up; the engine has no other axes.
* Endstops are not supported on Revopoint axes: `status.endstop` is `null` and
  the `/endstop-calibration` API endpoint returns 422 for those motors.
  `controller.calibrate()` (used by OpenScan3's recalibration paths) zeroes
  tilt / aligns rotation instead of sweeping a GPIO endstop.
* Only BLE is implemented (`bleak`); USB serial isn't a transport on this table.
* While the BLE link is down, commands raise `RevopointNotConnectedError` /
  `RevopointTransportError` (HTTP 500 from the API); there is no background
  auto-reconnect loop between moves beyond the connect-time retry cycles.
* Polling settle adds ~0.5–1 s latency per rotation move; the scan task's
  adaptive waits in `move_to_point()` use these estimates.

## What still needs on-hardware validation

The protocol rules come from a hardware-validated reference controller, but
this fork's integration has only been exercised with a fake transport. Before
relying on it, validate on the real table (Raspberry Pi BlueZ or Mac):

1. `pip install bleak`, activate the sample config, start the firmware, check
   logs for `Revopoint GATT ready` (write char `FFE1`, notify chars
   `FFE1`/`FF02`) and `Revopoint connect sequence done`.
2. First-command reliability under `bleak` (the STOP handshake retry/relink
   paths were tuned for CoreBluetooth; verify timing and `notify_settle` on
   BlueZ).
3. Rotation: settle polling timing/stability on the real readback, direction
   sign (does `+CT,TURNANGLE=+` rotate the platter the way OpenScan3 expects),
   `PATCH`/`PUT` response latency, and whether `move_to_point()`'s adaptive
   timeouts are comfortable for 180° moves at 17.5 s/rev.
4. Tilt: verify the ±30° clamp, the 8.8 °/s rate against the chosen
   `tilt_rate_deg_per_s`, that `tilt_zero_angle=90` really is level for the
   mounted rig, object stability with the default 2°/0.8 s micro-step, and the
   worst-case `TOZERO` wait at connect.
5. Concurrent rotation + tilt moves through `move_to_point()` on one shared
   link (reply interleaving under real BLE notification timing).
6. `stop()` during a long move via the API / `move_to_point()` graceful-wait
   path; confirm the reported angle matches the physical position.
7. Power-cycle / connection-drop recovery: confirm the reconnect path and
   model re-alignment after a power bounce (rotation readback resets).
8. Run a small real scan with `min_theta`/`max_theta` inside the rotor window
   and verify frame-to-pose tagging / path optimization estimates.
9. Speed settings via `PUT /motors/{name}/settings`: verify timing (the speed
   query does not echo the accepted value).
10. BLE coexistence with other USB/Bluetooth peripherals on the scanner host.

## Tests

Fake-transport unit tests (no BLE hardware, no `bleak` required):

```bash
pytest tests/controllers/hardware/test_revopoint_turntable.py -q
```

They cover frame builders/parsers, chunked frame decoding, angle normalisation
and wrap-safe differences, tilt-answer correlation, micro-step sequencing/timing,
the connect sequence and handshake retry/reconnect paths, rotation settle
polling/timeout/stop, readback wrap and crosstalk, tilt clamping/micro-steps/stop,
`+FAIL` handling, speed floor/busy rejection, factory dispatch + shared client,
both axes via `move_to_point()`, status shape, settings validation and the
sample device config.

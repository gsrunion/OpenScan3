"""Transport abstraction + BLE (bleak) implementation for the Revopoint table.

The motion layer only talks to :class:`RevopointTransport`: connect, write one
ASCII frame, read decoded :class:`~.protocol.Reply` objects, disconnect. That
keeps the protocol and motion logic fully testable with an in-memory fake and
keeps ``bleak`` an optional dependency (imported lazily on first connect).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional, Protocol, runtime_checkable

from openscan_firmware.controllers.hardware.revopoint.protocol import (
    ADVERTISED_NAME,
    FrameDecoder,
    Reply,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class RevopointError(RuntimeError):
    """Base class for all Revopoint backend errors."""


class RevopointNotConnectedError(RevopointError):
    """A command was attempted with no live BLE link."""


class RevopointFirmwareError(RevopointError):
    """The firmware answered ``+FAIL,ERR=nnn;``."""

    def __init__(self, code: str, frame: Optional[str] = None) -> None:
        self.code = code
        self.frame = frame
        suffix = f" to {frame}" if frame else ""
        super().__init__(f"Revopoint firmware rejected command{suffix} (ERR={code})")


class RevopointTimeoutError(RevopointError):
    """No expected reply arrived within the deadline."""

    def __init__(self, frame: str) -> None:
        self.frame = frame
        super().__init__(f"No reply to {frame!r} before timeout")


class RevopointBusyError(RevopointError):
    """A command was refused locally because an axis is moving."""


class RevopointTransportError(RevopointError):
    """Transport/link level failure (connect failure, dropped link, ...)."""


# ---------------------------------------------------------------------------
# Transport protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class RevopointTransport(Protocol):
    """Byte/frame level transport for the table's serial-over-BLE link.

    Implementations know nothing about motion: they move ASCII frames in and
    decoded replies out. ``read()`` must block until the next reply arrives and
    return ``None`` once the link is down / torn down (so the client's reader
    task can exit). ``connect()`` must be idempotent after a ``disconnect()``
    (used by the reconnect cycles).
    """

    async def connect(self) -> None:
        """Establish the link (scan + connect + subscribe for BLE)."""
        ...

    async def write(self, frame: str) -> None:
        """Write one complete ASCII frame, e.g. ``"+CT,TURNANGLE=30;"``."""
        ...

    async def read(self) -> Optional[Reply]:
        """Await the next decoded reply, or ``None`` when the link is down."""
        ...

    async def disconnect(self) -> None:
        """Tear the link down and release resources."""
        ...


# ---------------------------------------------------------------------------
# BLE implementation (bleak)
# ---------------------------------------------------------------------------

#: Advertised service UUID observed on the table (older notes say the GATT
#: service is FFE0 while the advertisement lists FFE1; discovery is therefore
#: unfiltered and FFE1 is hunted for under whichever service holds it).
WRITE_CHAR_SHORT = "ffe1"
SERIAL_SERVICE_SHORT = "ffe0"
#: Second vendor notify channel (``02F00000-...-FE00`` service, FF02 notify).
VENDOR_NOTIFY_UUID = "02f00000-0000-0000-0000-00000000ff02"
VENDOR_NOTIFY_SHORT = "ff02"


def _uuid_ends_with(uuid: str, short: str) -> bool:
    """Match a 16-bit short id against a short or 128-bit Bluetooth UUID.

    Standard 128-bit UUIDs embed the short id as ``0000<short>-0000-1000-8000-
    00805f9b34fb`` (e.g. FFE1 -> ``0000ffe1-...``), so a plain ``endswith`` never
    matches them; vendor UUIDs like ``02f00000-...-ff02`` do end with it.
    """
    compact = uuid.lower().replace("-", "")
    short = short.lower()
    if compact == short or compact.endswith(short):
        return True
    return len(compact) == 32 and compact.startswith("0000") and compact[4:8] == short


class BleakTransport:
    """Real-hardware transport using ``bleak`` (Cross-platform BLE).

    ``bleak`` is imported lazily so importing this module (and the whole
    firmware) works on machines without BLE dependencies installed. Install it
    with ``pip install bleak`` or ``pip install 'openscan-firmware[revopoint]'``.
    """

    def __init__(
        self,
        device_name: str = ADVERTISED_NAME,
        address: Optional[str] = None,
        *,
        scan_timeout: float = 8.0,
        connect_timeout: float = 20.0,
        max_connect_attempts: int = 5,
        retry_delay: float = 1.0,
        notify_timeout: float = 6.0,
        notify_settle: float = 0.4,
    ) -> None:
        self.device_name = device_name
        self.address = address
        self.scan_timeout = scan_timeout
        self.connect_timeout = connect_timeout
        self.max_connect_attempts = max(1, int(max_connect_attempts))
        self.retry_delay = retry_delay
        self.notify_timeout = notify_timeout
        self.notify_settle = notify_settle

        self._client = None
        self._write_char = None
        self._write_response = False
        self._notify_chars: list = []
        self._decoder = FrameDecoder()
        self._queue: asyncio.Queue[Optional[Reply]] = asyncio.Queue()
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    # -- connect ---------------------------------------------------------

    async def connect(self) -> None:
        try:
            import bleak  # noqa: F401  (lazy optional dependency)
        except ImportError as exc:  # pragma: no cover - depends on env
            raise RevopointTransportError(
                "bleak is not installed; install it with "
                "`pip install 'openscan-firmware[revopoint]'` (or `pip install bleak`)"
            ) from exc

        if self._connected and self._client is not None:
            return

        import bleak

        last_error: Optional[BaseException] = None
        for attempt in range(1, self.max_connect_attempts + 1):
            try:
                await self._attempt_connect(bleak)
                logger.info(
                    "Revopoint BLE link ready (%s, attempt %d)",
                    self.address or self.device_name,
                    attempt,
                )
                return
            except Exception as exc:  # noqa: BLE001 - retried, then re-raised
                last_error = exc
                logger.warning(
                    "Revopoint BLE connect attempt %d/%d failed: %s",
                    attempt,
                    self.max_connect_attempts,
                    exc,
                )
                await self._teardown()
                if attempt < self.max_connect_attempts:
                    await asyncio.sleep(self.retry_delay)
        if isinstance(last_error, RevopointError):
            raise last_error
        raise RevopointTransportError(
            f"Could not connect to Revopoint turntable "
            f"({self.address or self.device_name}): {last_error}"
        ) from last_error

    async def _attempt_connect(self, bleak) -> None:
        self._decoder.reset()
        self._queue = asyncio.Queue()

        device = await self._scan(bleak)
        if device is None:
            raise RevopointTransportError(
                f"Revopoint turntable not found "
                f"(name={self.device_name!r}, address={self.address!r}); "
                "is it powered on, advertising and not held by another app?"
            )

        client = bleak.BleakClient(
            device,
            disconnected_callback=self._handle_disconnect,
            timeout=self.connect_timeout,
        )
        try:
            await asyncio.wait_for(client.connect(), timeout=self.connect_timeout)
        except Exception:
            try:
                await client.disconnect()
            except Exception:  # noqa: BLE001 - best effort cleanup
                pass
            raise

        # Track the client immediately so a failure during discovery/subscribe
        # still tears the half-open link down in _teardown().
        self._client = client
        services = list(client.services)
        if not services:
            raise RevopointTransportError("No GATT services found on the turntable")

        await self._select_and_subscribe(client, services)
        self._connected = True

    async def _scan(self, bleak):
        """Unfiltered scan matched on local name (or address)."""
        target_name = (self.device_name or ADVERTISED_NAME).strip().upper()
        target_address = (self.address or "").strip().upper()
        candidates: list[tuple[object, str, str]] = []
        try:
            found = await bleak.BleakScanner.discover(
                timeout=self.scan_timeout, return_adv=True
            )
            for device, adv in found.values():
                local_name = getattr(adv, "local_name", None) or ""
                candidates.append(
                    (
                        device,
                        local_name or getattr(device, "name", None) or "",
                        getattr(device, "address", None) or "",
                    )
                )
        except TypeError:
            # Older bleak without return_adv=True.
            devices = await bleak.BleakScanner.discover(timeout=self.scan_timeout)
            for device in devices:
                candidates.append(
                    (
                        device,
                        getattr(device, "name", None) or "",
                        getattr(device, "address", None) or "",
                    )
                )

        # Prefer an exact address match when one is configured, else the
        # advertised local name (the advertisement lists FFE1, so no service
        # UUID filter is used).
        if target_address:
            for device, _name, addr in candidates:
                if addr.strip().upper() == target_address:
                    return device
        for device, name, _addr in candidates:
            if name.strip().upper() == target_name:
                return device
        # Some platforms only expose the name on the device object after
        # discovery; if exactly one unnamed/new device is around and no address
        # was pinned, do not guess. Return None so the error is actionable.
        return None

    async def _select_and_subscribe(self, client, services) -> None:
        all_chars = [
            char for service in services for char in service.characteristics
        ]

        def can_write(char) -> bool:
            return bool(
                {"write", "write-without-response"} & set(char.properties)
            )

        def can_notify(char) -> bool:
            return bool({"notify", "indicate"} & set(char.properties))

        ffe1 = next(
            (c for c in all_chars if _uuid_ends_with(c.uuid, WRITE_CHAR_SHORT)), None
        )
        vendor_notify = next(
            (c for c in all_chars if _uuid_ends_with(c.uuid, VENDOR_NOTIFY_SHORT)), None
        )

        candidate_service_chars = []
        for service in services:
            if _uuid_ends_with(service.uuid, SERIAL_SERVICE_SHORT) or _uuid_ends_with(
                service.uuid, WRITE_CHAR_SHORT
            ):
                candidate_service_chars.extend(service.characteristics)

        write_char = None
        if ffe1 is not None and can_write(ffe1):
            write_char = ffe1
        if write_char is None:
            write_char = next(
                (c for c in candidate_service_chars if can_write(c)), None
            )
        if write_char is None:
            write_char = next((c for c in all_chars if can_write(c)), None)
        if write_char is None:
            raise RevopointTransportError(
                "No writable characteristic (expected FFE1) on the turntable"
            )

        self._write_response = "write" in set(write_char.properties) and (
            "write-without-response" not in set(write_char.properties)
        )

        notify_chars = []
        if ffe1 is not None and can_notify(ffe1):
            notify_chars.append(ffe1)
        if vendor_notify is not None and can_notify(vendor_notify):
            notify_chars.append(vendor_notify)
        if not notify_chars:
            fallback = next(
                (c for c in candidate_service_chars if can_notify(c)), None
            ) or next((c for c in all_chars if can_notify(c)), None)
            if fallback is not None:
                notify_chars.append(fallback)
        if not notify_chars:
            raise RevopointTransportError(
                "No notifying characteristic (expected FFE1) on the turntable"
            )

        subscribed = []
        for index, char in enumerate(notify_chars):
            try:
                await asyncio.wait_for(
                    client.start_notify(char, self._handle_notify),
                    timeout=self.notify_timeout,
                )
                subscribed.append(char)
                logger.debug(
                    "Revopoint: subscribed to notify char %s", char.uuid
                )
            except Exception as exc:  # noqa: BLE001
                if index == 0:
                    raise RevopointTransportError(
                        f"Failed to subscribe to notify characteristic "
                        f"{char.uuid}: {exc}"
                    ) from exc
                logger.warning(
                    "Revopoint: could not subscribe secondary notify char %s: %s",
                    char.uuid,
                    exc,
                )

        self._write_char = write_char
        self._notify_chars = subscribed
        # Give the controller a moment after the CCCD write before the first
        # command; a command written before notify is live loses its reply.
        if self.notify_settle > 0:
            await asyncio.sleep(self.notify_settle)
        logger.info(
            "Revopoint GATT ready: write=%s notify=%s",
            write_char.uuid,
            [c.uuid for c in subscribed],
        )

    # -- notifications ---------------------------------------------------

    def _handle_notify(self, _sender, data: bytearray) -> None:
        try:
            text = bytes(data).decode("ascii", errors="ignore")
        except Exception:  # pragma: no cover - decode never raises with ignore
            return
        if not text:
            return
        for reply in self._decoder.feed(text):
            # Log the raw wire form for multi-field replies (the live value is
            # the last field; the first can be a constant that misleads).
            if reply.kind.value == "data" and len(reply.values) > 1:
                logger.debug("Revopoint multi-field reply: %s", reply.wire)
            try:
                self._queue.put_nowait(reply)
            except Exception:  # pragma: no cover - unbounded queue
                logger.exception("Revopoint: failed to queue reply")

    def _handle_disconnect(self, _client) -> None:
        if self._connected:
            logger.warning("Revopoint BLE link disconnected")
        self._connected = False
        self._write_char = None
        try:
            self._queue.put_nowait(None)
        except Exception:  # pragma: no cover
            pass

    # -- IO --------------------------------------------------------------

    async def write(self, frame: str) -> None:
        if not self._connected or self._client is None or self._write_char is None:
            raise RevopointNotConnectedError("Revopoint BLE link is not connected")
        try:
            await self._client.write_gatt_char(
                self._write_char,
                frame.encode("ascii"),
                response=self._write_response,
            )
        except Exception as exc:  # noqa: BLE001
            self._connected = False
            raise RevopointTransportError(
                f"BLE write failed for {frame!r}: {exc}"
            ) from exc

    async def read(self) -> Optional[Reply]:
        reply = await self._queue.get()
        return reply

    # -- teardown --------------------------------------------------------

    async def disconnect(self) -> None:
        await self._teardown()
        try:
            self._queue.put_nowait(None)
        except Exception:  # pragma: no cover
            pass

    async def _teardown(self) -> None:
        client = self._client
        self._connected = False
        self._write_char = None
        notify_chars = list(self._notify_chars)
        self._notify_chars = []
        self._client = None
        self._decoder.reset()
        if client is None:
            return
        try:
            for char in notify_chars:
                try:
                    await client.stop_notify(char)
                except Exception:  # noqa: BLE001 - best effort
                    pass
        finally:
            try:
                await client.disconnect()
            except Exception:  # noqa: BLE001 - best effort
                pass

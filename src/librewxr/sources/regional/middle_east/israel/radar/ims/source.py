# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""IMS (Israel Meteorological Service) radar source.

The IMS radar page is driven by an anonymous JSON endpoint,
``/he/radar_satellite``, which lists the recent ``IMSRadar4GIS`` frames
(5-min native cadence, ~2 h of history) together with the product's
colour legend (``radar_colorbar``: 16 stops from 0.1 to 200 mm/h).  Each
frame is a 940x940 palette PNG with a transparent background, so no
basemap has to be separated from the precipitation.

Frame times (``forecast_time``) are Israel local wall-clock times and
are converted to UTC through ``Asia/Jerusalem``.  Only files ending in
``_0.png`` are valid frames, matching the operator's own viewer.

The legend is decoded from each listing response, the way the PAGASA
source decodes its response colormap, with a verbatim fallback table for
a missing or malformed legend.  Rain rates map to dBZ through
Marshall-Palmer (Z = 200 R^1.6).
"""
import asyncio
import io
import logging
import math
import time
from collections.abc import Awaitable
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import httpx
import numpy as np
from PIL import Image

from librewxr.data.regions import RegionDef
from librewxr.data.retry import retry_get
from librewxr.sources._helpers import _dbz_float_to_uint8

from .regions import IMS_NORTH, IMS_SIZE, IMS_SOUTH

logger = logging.getLogger(__name__)

_LOCAL_TZ = ZoneInfo("Asia/Jerusalem")

_NATIVE_CADENCE_SEC = 300

# The frames are drawn with a continuous ramp between the legend stops,
# not with the stops alone - three quarters of the rainy pixels of a
# typical frame fall between two stops.  The ramp is sampled this many
# times between each pair of neighbouring stops, interpolating colour and
# dBZ together, and a pixel takes the dBZ of its nearest sample.
_RAMP_STEPS = 32

# Squared RGB distance below which a pixel matches a ramp sample.  The
# operator's ramp is not exactly linear between the published stops
# (about a tenth of the rainy pixels sit up to ~40 per channel off it),
# and every opaque pixel of a frame is radar data - the background is
# transparent - so the threshold is wide and only rejects foreign marks.
_MAX_RGB_DIST2 = 1600

# Verbatim copy of ``radar_colorbar`` as served on 2026-12-07, used when
# a listing response carries no usable legend.
_FALLBACK_LEGEND: tuple[tuple[str, float], ...] = (
    ("#ff00fe", 200.0), ("#d00078", 100.0), ("#e10a12", 50.0),
    ("#fb3f00", 40.0), ("#ff7d01", 30.0), ("#ffa800", 24.0),
    ("#ffcf00", 18.0), ("#fefd19", 13.0), ("#7cff21", 9.0),
    ("#12f218", 6.0), ("#01d31c", 4.0), ("#00b02c", 2.0),
    ("#008c4d", 1.2), ("#00a09b", 0.7), ("#00c3c9", 0.2),
    ("#0165ef", 0.1),
)


def _rain_rate_to_dbz(rate_mm_h: float) -> float:
    """Marshall-Palmer: dBZ = 10 log10(200 R^1.6)."""
    return 10.0 * math.log10(200.0) + 16.0 * math.log10(rate_mm_h)


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.strip().lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def _parse_legend(payload: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return the sampled colour ramp of a listing response's legend.

    The result is (rgb int32 [M,3], dBZ float32 [M]), ordered from the
    lightest rain to the heaviest.
    """
    stops: list[tuple[str, float]] = []
    try:
        items = payload["data"]["radar_colorbar"]["items"].values()
        for item in items:
            stops.append((item["color"], float(item["mark"])))
    except (KeyError, TypeError, ValueError, AttributeError):
        stops = []
    if len(stops) < 2 or any(rate <= 0 for _, rate in stops):
        stops = list(_FALLBACK_LEGEND)
    stops.sort(key=lambda stop: stop[1])
    stop_rgb = np.array([_hex_to_rgb(color) for color, _ in stops], dtype=np.float32)
    stop_dbz = np.array([_rain_rate_to_dbz(rate) for _, rate in stops], dtype=np.float32)
    fractions = np.arange(_RAMP_STEPS, dtype=np.float32) / _RAMP_STEPS
    rgb = [stop_rgb[i] + (stop_rgb[i + 1] - stop_rgb[i]) * fractions[:, None] for i in range(len(stops) - 1)]
    dbz = [stop_dbz[i] + (stop_dbz[i + 1] - stop_dbz[i]) * fractions for i in range(len(stops) - 1)]
    rgb.append(stop_rgb[-1:])
    dbz.append(stop_dbz[-1:])
    return np.rint(np.concatenate(rgb)).astype(np.int32), np.concatenate(dbz).astype(np.float32)


def _parse_frames(payload: dict) -> dict[int, str]:
    """Return {utc unix ts: file path} for the valid ``IMSRadar4GIS`` frames."""
    frames: dict[int, str] = {}
    try:
        items = payload["data"]["types"]["IMSRadar"]
    except (KeyError, TypeError):
        return frames
    for item in items:
        try:
            file_name = item["file_name"]
            local = datetime.strptime(item["forecast_time"], "%Y-%m-%d %H:%M:%S")
        except (KeyError, TypeError, ValueError):
            continue
        if item.get("type") != "IMSRadar4GIS" or not file_name.endswith("_0.png"):
            continue
        ts = int(local.replace(tzinfo=_LOCAL_TZ).timestamp())
        frames[ts] = file_name
    return frames


def _relabel_to_slot(frames: dict[int, str], publish_lag_sec: int, now_unix: int | None = None) -> dict[int, str]:
    """Shift the frames so the newest is labelled at the current wall-clock 5-min slot.

    IMS publishes each frame ~5-20 min after its scan time, so labelled by
    scan time the newest store slot would be empty on nearly every fetch.
    As with MMD (see ``_frame_timestamps`` there), the newest frame is
    labelled at the current slot instead and the older ones keep their
    spacing - unless the newest is more than ``publish_lag_sec`` old, which
    is then genuinely old data and keeps its scan time.  ``now_unix``
    defaults to ``time.time()``.
    """
    if not frames:
        return {}
    now = int(time.time()) if now_unix is None else int(now_unix)
    newest = max(frames)
    offset = (now // _NATIVE_CADENCE_SEC) * _NATIVE_CADENCE_SEC - newest
    if now - newest > publish_lag_sec or offset <= 0:
        return dict(frames)
    return {ts + offset: file_name for ts, file_name in frames.items()}


def _mercator_y(lat: float) -> float:
    return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def _mercator_source_rows() -> np.ndarray:
    """For each row of the latitude grid, the image row that covers it.

    The operator's viewer stretches the image between its bounds with a
    Leaflet image overlay, i.e. evenly in Web Mercator, so image rows are
    spaced evenly in Mercator y rather than in latitude - up to ~3 km
    apart in the middle of the image.  LibreWXR stores the region as an
    even latitude grid, so rows are remapped to it.
    """
    north, south = _mercator_y(IMS_NORTH), _mercator_y(IMS_SOUTH)
    lats = IMS_NORTH - (np.arange(IMS_SIZE) + 0.5) * (IMS_NORTH - IMS_SOUTH) / IMS_SIZE
    rows = [(north - _mercator_y(lat)) / (north - south) * IMS_SIZE - 0.5 for lat in lats]
    return np.clip(np.rint(rows), 0, IMS_SIZE - 1).astype(np.intp)


_SOURCE_ROWS = _mercator_source_rows()


def _decode_frame(png_bytes: bytes, palette_rgb: np.ndarray, palette_dbz: np.ndarray) -> np.ndarray:
    """Decode an ``IMSRadar4GIS`` PNG into the shared uint8 dBZ encoding."""
    img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    if img.size != (IMS_SIZE, IMS_SIZE):
        raise ValueError(f"IMS frame unexpected size {img.size}, expected {(IMS_SIZE, IMS_SIZE)}")
    rgba = np.asarray(img)
    opaque = rgba[:, :, 3] > 0
    dbz = np.full(opaque.shape, -33.0, dtype=np.float32)
    if opaque.any():
        colors, inverse = np.unique(rgba[:, :, :3][opaque].astype(np.int32), axis=0, return_inverse=True)
        dists = np.sum((colors[:, None, :] - palette_rgb[None, :, :]) ** 2, axis=2)
        nearest = np.argmin(dists, axis=1)
        matched = dists[np.arange(colors.shape[0]), nearest] <= _MAX_RGB_DIST2
        color_dbz = np.where(matched, palette_dbz[nearest], -33.0).astype(np.float32)
        dbz[opaque] = color_dbz[inverse.ravel()]
    return _dbz_float_to_uint8(dbz[_SOURCE_ROWS])


class IMSSource:
    """IMS ``IMSRadar4GIS`` radar source.

    One listing request per refresh gives the frame times, file paths and
    legend; frame PNGs are downloaded lazily, only for the slots the
    fetcher asks for, and kept decoded in a small cache keyed by file, as
    relabelling (``_relabel_to_slot``) can move a frame to another slot
    between listings.  Requests are snapped to the 5-min native cadence, so
    the source serves both the default 10-min store grid and a 5-min one
    (``LIBREWXR_FETCH_INTERVAL=300``).
    """

    _LIST_PATH = "/he/radar_satellite"
    _REFRESH_TTL_SEC = 120
    _CACHE_MAX = 48

    def __init__(self, base_url: str = "https://ims.gov.il", interval_sec: int = 600, publish_lag_sec: int = 1200):
        self._base_url = base_url.rstrip("/")
        self._interval_sec = interval_sec
        self._publish_lag_sec = publish_lag_sec
        self._client: httpx.AsyncClient | None = None
        self._frames: dict[int, str] = {}
        self._palette_rgb, self._palette_dbz = _parse_legend({})
        self._decoded: dict[str, np.ndarray] = {}
        self._last_list_unix = 0.0
        self._lock = asyncio.Lock()

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(30.0, connect=10.0),
                follow_redirects=True,
                headers={"User-Agent": "LibreWXR"},
            )
        return self._client

    def fetch_frame(self, region: RegionDef, minutes_ago: int | datetime) -> Awaitable[np.ndarray | None]:
        """Resolve the slot now and return the coroutine that fetches it.

        ``minutes_ago`` is relative to the slot the fetcher was on when it
        built the request, but the request may only run minutes later,
        queued behind other regions' downloads.  Resolving the timestamp
        when the request is created, instead of when it runs, keeps a
        request that runs after a slot boundary from landing on the
        neighbouring frame - two slots then held the same IMS image.
        """
        if isinstance(minutes_ago, datetime):
            return self.fetch_archive_frame(region, minutes_ago)
        now_rounded = (int(time.time()) // self._interval_sec) * self._interval_sec
        return self._fetch_for_ts(now_rounded - minutes_ago * 60)

    async def fetch_archive_frame(self, region: RegionDef, dt: datetime) -> np.ndarray | None:
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return await self._fetch_for_ts(int(dt.timestamp()))

    async def _fetch_for_ts(self, ts: int) -> np.ndarray | None:
        ts = (ts // _NATIVE_CADENCE_SEC) * _NATIVE_CADENCE_SEC
        async with self._lock:
            if ts not in self._frames and time.time() - self._last_list_unix >= self._REFRESH_TTL_SEC:
                await self._refresh_listing()
            file_name = self._frames.get(ts)
            if file_name is None:
                return None
            cached = self._decoded.get(file_name)
            if cached is not None:
                return cached
            decoded = await self._download(file_name)
            if decoded is None:
                return None
            self._decoded[file_name] = decoded
            while len(self._decoded) > self._CACHE_MAX:
                del self._decoded[next(iter(self._decoded))]
            return decoded

    async def _refresh_listing(self) -> None:
        """Fetch the frame list and legend as a first-time visitor would.

        The site answers with sticky load-balancer cookies; a client that
        keeps sending them stays pinned to one backend, which was seen to
        keep serving a listing that stopped advancing while fresh visitors
        got new frames, so the cookies are dropped before each listing.
        """
        client = await self._get_client()
        client.cookies.clear()
        url = f"{self._base_url}{self._LIST_PATH}"
        resp = await retry_get(client, url, log_name="IMS")
        self._last_list_unix = time.time()
        if resp is None or resp.status_code != 200:
            logger.warning("IMS listing failed: %s (%s)", None if resp is None else resp.status_code, url)
            return
        try:
            payload = resp.json()
        except ValueError:
            logger.warning("IMS listing is not JSON (%s)", url)
            return
        frames = _parse_frames(payload)
        if not frames:
            logger.warning("IMS listing carried no IMSRadar4GIS frames")
            return
        self._frames = _relabel_to_slot(frames, self._publish_lag_sec)
        self._palette_rgb, self._palette_dbz = _parse_legend(payload)

    async def _download(self, file_name: str) -> np.ndarray | None:
        client = await self._get_client()
        url = f"{self._base_url}{file_name}"
        resp = await retry_get(client, url, log_name="IMS")
        if resp is None or resp.status_code != 200:
            logger.warning("IMS frame failed: %s (%s)", None if resp is None else resp.status_code, url)
            return None
        try:
            return await asyncio.to_thread(_decode_frame, resp.content, self._palette_rgb, self._palette_dbz)
        except Exception:
            logger.exception("IMS decode failed (%s)", url)
            return None

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

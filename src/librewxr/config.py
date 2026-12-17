# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
import logging
import math
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings

logger = logging.getLogger(__name__)


# Per-deployment defaults for settings whose sensible value depends on the
# deployment shape.  Single mode (one container, fetcher + renderer in the
# same process) was removed: a legacy ``single`` token now runs the multi
# architecture with a 1-worker "legacy_single" profile so existing
# single-mode deployments keep their old resource footprint.  Anything the
# user leaves at the sentinel value 0 is filled in from here by
# ``_apply_mode_defaults`` below.  Multi values are PER WORKER — total RAM
# scales with workers count.
_MODE_DEFAULTS: dict[str, dict[str, int]] = {
    "legacy_single": {
        "workers": 1,
        "tile_cache_mb": 200,
        "coord_cache_size": 2048,
        "coord_store_mb": 4096,
        "warm_coord_zoom": 4,
        "render_threads": 0,
    },
    "multi": {
        "workers": 16,
        "tile_cache_mb": 128,
        "coord_cache_size": 512,
        "coord_store_mb": 8192,
        # No eager coordinate warm in render workers: they serve immediately
        # from the on-disk state snapshot and coordinate entries load lazily
        # through the shared coord store.  A negative value here is the
        # "disabled" resolution (see warm_coord_zoom below).
        "warm_coord_zoom": -1,
        "render_threads": 4,
    },
}


class Settings(BaseSettings):
    model_config = {"env_prefix": "LIBREWXR_", "env_file": ".env", "extra": "ignore"}

    host: str | None = None
    port: int = 8080
    public_url: str = "http://localhost:8080"

    # MCP (Model Context Protocol) server.  When enabled (default) the
    # MCP HTTP transport is mounted inside the FastAPI app at
    # ``mcp_path``; a separate stdio transport is available via
    # ``python -m librewxr.mcp`` (requires LIBREWXR_CACHE_DIR).
    mcp_enabled: bool = True
    mcp_path: str = "/mcp"

    # WebSocket push channel.  When enabled (default) a WebSocket
    # endpoint is mounted at ``websocket_path`` that pushes topic
    # payloads (weather-maps, alerts, storm-cells, lightning) to
    # connected clients when the underlying data changes.
    websocket_enabled: bool = True
    websocket_path: str = "/v2/ws"

    # Operational monitoring endpoints.  ``dashboard_path`` serves the
    # self-contained health dashboard page (a single offline HTML asset
    # that polls /health client-side); ``metrics_path`` serves the same
    # health snapshot in Prometheus text-exposition format.  Both are
    # read-only and additive.  Disabling one means its route is not
    # mounted at all (a request is a plain 404), same as the WebSocket
    # channel above.
    dashboard_enabled: bool = True
    dashboard_path: str = "/dashboard"
    metrics_enabled: bool = True
    metrics_path: str = "/metrics"

    # Optional direct TLS termination.  Leave both unset (the default) to
    # serve plain HTTP and let a reverse proxy / tunnel handle TLS.  Set
    # both to absolute paths to have uvicorn serve HTTPS itself.
    ssl_certfile: str | None = None
    ssl_keyfile: str | None = None
    # External color-scheme table: local path or http(s) URL to a
    # color_table.csv-shaped file.  Empty = packaged built-in table.
    color_schemes_file: str = ""
    fetch_interval: int = 600  # seconds between fetches (10 min = radar frame cadence)
    max_frames: int = 12
    max_zoom: int = 12
    # Root log level: DEBUG / INFO / WARNING / ERROR / CRITICAL
    # (case-insensitive; normalized to uppercase by the validator).
    log_level: str = "INFO"
    # File capturing WARNING+ records (rotated 5 MB x 3); empty = disabled
    log_file: str = "logs/librewxr.log"
    # Deployment shape.  Drives sensible defaults for workers, tile cache,
    # coord cache, and warm_coord_zoom via ``_apply_mode_defaults``.
    #   multi  - pipeline sidecar + N renderer workers sharing memmap state
    # Single mode was removed; a legacy "single" token now resolves to
    # "multi" with a 1-worker, single-flavoured defaults profile (flagged
    # via ``legacy_single`` below).  Reads LIBREWXR_MODE first, then falls
    # back to Docker Compose's COMPOSE_PROFILES so docker users only need
    # to set one env var.  Any token other than "single" resolves to
    # "multi".
    mode: Literal["single", "multi"] = Field(
        "multi",
        validation_alias=AliasChoices("LIBREWXR_MODE", "COMPOSE_PROFILES"),
    )
    # Internal migration flag: set when a removed single-mode value is
    # detected in LIBREWXR_MODE / COMPOSE_PROFILES.  Not intended for
    # direct user configuration.
    legacy_single: bool = False
    # All five below use 0 as a "use mode default" sentinel.  Set an
    # explicit value to override the per-deployment default in _MODE_DEFAULTS.
    tile_cache_mb: int = 0  # Max tile cache size in MB (byte-capped); 0 = mode default
    coord_cache_size: int = 0  # LRU entries per coordinate cache; 0 = mode default
    # Shared on-disk coordinate-array store (see data/coord_store.py).  The
    # six cached tile-coordinate functions in tiles/coordinates.py publish /
    # read their computed arrays here so multi-worker deployments compute
    # each array once globally instead of once per worker.  Best-effort: any
    # store failure falls back to the in-process compute path.
    coord_store_enabled: bool = True  # Kill switch; False bypasses the store entirely
    coord_store_mb: int = 0  # Coord-store size cap in MB; 0 = deployment default (legacy_single 4096, multi 8192)
    # Shared on-disk encoded-tile store (see tiles/shared_tile_store.py).
    # Render workers publish / read encoded tile bytes on
    # the shared cache volume so one worker's encode serves all workers.
    # Content-versioned keys (built by the wiring) make stale entries
    # unreachable between fetch cycles.  Semantics:
    #   None          - auto: a 2048 MB budget (the wiring decides).
    #   0 or negative - disabled.
    #   positive      - explicit MB budget for the shared encoded-tile
    #                   store.
    shared_tile_store_mb: int | None = None
    memory_limit_mb: int = 0  # Container memory limit in MB (0 = auto-detect)
    memory_pressure_check_interval: int = 30  # Seconds between memory pressure checks
    smooth_radius: float = 1.0  # Baseline Gaussian blur radius; renderer auto-scales it up at high zoom on coarse sources
    noise_floor_dbz: float = 10.0  # Minimum dBZ to display; lower values are zeroed out
    despeckle_min_neighbors: int = 3  # Min non-zero neighbors (of 8) to keep a pixel; 0 to disable
    webp_quality: int = 100  # WebP quality: 100 = lossless (default), 1-99 = lossy at that quality
    workers: int = 0  # Number of uvicorn worker processes; 0 = deployment default
    # Per-worker render compute pool size (the thread pool that runs
    # per-tile geometry computes in a render worker); 0 = mode default
    # (legacy_single 0 = auto, resolved by the consumer; multi 4).  The
    # legacy LIBREWXR_WARMER_THREADS name is still accepted as an alias.
    render_threads: int = Field(
        0,
        validation_alias=AliasChoices(
            "LIBREWXR_RENDER_THREADS", "LIBREWXR_WARMER_THREADS",
        ),
    )
    # Pre-warm coordinate caches up to this zoom as a background task at
    # startup (0 = deployment default: legacy_single warms to 4, multi does
    # no eager warm — see _MODE_DEFAULTS).  Any negative value disables the
    # warm entirely in either profile; any positive value forces that zoom
    # in either profile.  The warm never blocks the server from accepting
    # requests, and coordinate wrappers fill unwarmed entries on demand
    # via the shared on-disk store either way.
    warm_coord_zoom: int = 0
    enabled_regions: str = "ALL"  # Region spec: CONUS, US, ALL, or comma-separated region names
    # Global radar-layer toggle.  When False, no radar provider gets
    # instantiated — every MRMS / IEM / MSC / OPERA / MARN / CWA / MMD
    # fetcher is skipped, region-coverage masks are empty, and the radar
    # tile path returns "no data" so the IFS-derived cloud cover or the
    # real-satellite layer takes over the entire map.  Useful for
    # satellite-only deployments and for faster startup during
    # development of non-radar features.  Per-source toggles below
    # still apply when this is True.
    radar_enabled: bool = True
    # Master switch for every regional NWP source — HRRR, HRRR-Alaska,
    # HRDPS, AROME-OM family, DMI DINI, ICON-EU, WRF-SMN, JMA MSM.  When False,
    # the NWP chain collapses to ECMWF IFS alone, keeping the global
    # precipitation layer intact.  Useful for fast startup during
    # satellite-only or nowcast-only development.  Per-source
    # ``*_enabled`` toggles still apply when this is True.
    regional_nwp_enabled: bool = True
    # Master switch for the satellite layer.  Backs the /v2/satellite/...
    # endpoint with NOAA's hourly global GMGSI mosaic (LW + VIS via
    # composite — see docs/satellite-implementation-plan.md).  When
    # False, the satellite endpoint returns 503 and the catalog's
    # ``satellite.infrared`` array is empty (same pattern as
    # ``radar_enabled``).  Per-channel toggles below still apply when
    # this is True.
    satellite_enabled: bool = True
    # Per-channel GMGSI toggles.  LW backs the IR night side of the
    # composite; VIS adds the daytime reflected-sunlight overlay with
    # natural terminator crossfade.  Disabling VIS while LW stays on
    # degrades the composite to LW-only without breaking the endpoint.
    gmgsi_lw_enabled: bool = True
    gmgsi_vis_enabled: bool = True
    # Number of hourly satellite frames retained per channel.  GMGSI
    # publishes one frame per hour, so 12 ≈ 12 hours of animation.
    # At ~15 MB per channel per frame, 12 × 2 channels ≈ 360 MB resident.
    satellite_max_frames: int = 12
    # Deadline for one satellite fetch pass (list + download + decode of
    # any missing hours in the retention window).  The per-channel fetch
    # runs as a detached background task that is *skipped* — not retried —
    # while the previous one is still running, so without a deadline a
    # single hung S3 connection freezes the channel until restart while
    # radar keeps updating.  A full 12-frame cold fill takes well under a
    # minute on a slow link; 10 minutes is generous for steady state
    # (one ~7.5 MB file per hour).
    satellite_fetch_timeout: float = 600.0
    # US-side radar data source (USCOMP / AKCOMP / HICOMP / PRCOMP / GUCOMP).
    # Three modes:
    #   mrms_fallback  - (default) MRMS primary + IEM fallback when MRMS fails.
    #                    Best coverage, slightly more bandwidth.
    #   mrms           - MRMS only, no fallback.  Pure MRMS where available,
    #                    gaps show as empty (IFS fills in).  Least bandwidth.
    #   iem            - Legacy IEM N0Q.  NEXRAD-only.
    # Canada-side (CACOMP) is controlled independently by ``ca_source``.
    na_source: Literal["mrms", "mrms_fallback", "iem"] = "mrms_fallback"
    # Canada-side radar data source (CACOMP).  Three modes, fully independent
    # of ``na_source``:
    #   mrms_with_msc_blend - (default) MRMS primary covering southern Canada,
    #                         MSC Canada blended in to fill gaps north of MRMS's
    #                         bbox, MSC fallback if MRMS fails.  Best coverage.
    #   mrms                - MRMS only.  Southern Canada covered by MRMS's CONUS
    #                         product; northern Canada (outside MRMS bbox) falls
    #                         through to IFS.  No MSC fetched at all.
    #   msc                 - MSC Canada standalone.  Native ECCC composite for
    #                         all of Canada, no MRMS contribution to CACOMP.
    ca_source: Literal["msc", "mrms", "mrms_with_msc_blend"] = "mrms_with_msc_blend"
    iem_base_url: str = "https://mesonet.agron.iastate.edu"
    msc_canada_base_url: str = "https://geo.weather.gc.ca"
    mrms_base_url: str = "https://mrms.ncep.noaa.gov/2D"
    opera_base_url: str = "https://s3.waw3-1.cloudferro.com"
    # Ordered OPERA bucket URLs (host + bucket, no trailing slash).  The
    # source tries them in order and keeps using whichever one last served
    # data.  The second entry is the ECMWF-hosted backup that EUMETNET
    # moves Open Radar Data to while the Cloudferro bucket is unavailable.
    # A customised ``opera_base_url`` (legacy: host only, ``/openradar-24h``
    # implied) replaces the first entry unless this list is set explicitly
    # -- see ``_apply_opera_base_url``.
    opera_bucket_urls: list[str] = [
        "https://s3.waw3-1.cloudferro.com/openradar-24h",
        "https://object-store.os-api.cci1.ecmwf.int/openradar-24h-backup",
    ]
    # El Salvador MARN/SNET 120 km radar via anonymous Google Cloud Storage
    # bucket ``radar-images-sv``.  5-min cadence, PNG with HSV-style hue
    # gradient.  Region group: CENTRAL_AMERICA.
    marn_base_url: str = "https://storage.googleapis.com"
    # Taiwan CWA QPESUMS composite (O-A0059-001) via anonymous AWS S3
    # (``cwaopendata`` in ``ap-northeast-1``).  10-min cadence, XML format,
    # raw dBZ in scientific-notation floats.  Region group: TAIWAN.
    cwa_base_url: str = (
        "https://cwaopendata.s3.ap-northeast-1.amazonaws.com"
    )
    # MET Malaysia (Jabatan Meteorologi Malaysia) radar composite via
    # anonymous HTTPS at ``api.met.gov.my``.  10-min native cadence — one
    # animated GIF per fetch carries 6 frames (~60 min of backfill).
    # Decoded via 18-stop palette → dBZ table, sub-rectangle split into
    # MYPENINSULAR + MYEAST regions.  CC-BY-4.0 licensed.  Shares the
    # SOUTHEAST_ASIA region group with PAGASA (PHCOMP).
    mmd_base_url: str = "https://api.met.gov.my"
    mmd_enabled: bool = True
    # Publication lag (seconds) used as a ceiling when labelling frame
    # timestamps.  MET publishes each 10-min slot ~11 minutes after its
    # real data time, so the newest frame on the server is up to ~10 min
    # stale; the decoder labels the newest GIF frame at the current
    # wall-clock 10-min slot so the renderer's "current" slot is always
    # populated.  This setting still acts as a stale-content ceiling — a
    # response whose ``Last-Modified`` is more than this far behind wall
    # clock is treated as legitimately old data, not relabelled forward.
    mmd_publish_lag_sec: int = 600
    # IMS (Israel Meteorological Service) radar via the anonymous JSON +
    # PNG endpoints behind the IMS radar page.  ILCOMP region, MIDDLE_EAST
    # group.  5-min native cadence; serves both the 10-min and a 5-min
    # store grid.
    ims_base_url: str = "https://ims.gov.il"
    ims_enabled: bool = True
    # Publication lag (seconds) used as a ceiling when labelling frame
    # timestamps, as with mmd_publish_lag_sec.  IMS publishes each 5-min
    # frame ~5-20 min after its scan time; the newest listed frame is
    # labelled at the current wall-clock 5-min slot so the newest slot is
    # populated, unless it is older than this, in which case it keeps its
    # scan time and ILCOMP falls through to RRQPE.
    ims_publish_lag_sec: int = 1200
    # PAGASA (Philippine Atmospheric, Geophysical and Astronomical
    # Services Administration) PANAHON radar mosaic via the anonymous
    # same-origin JSON+PNG API at panahon.gov.ph (the old CDN host was
    # retired ~Nov 2026 with no announced successor).  10-min native
    # cadence matches the 10-min store grid exactly, so each requested
    # slot maps 1:1 to a native frame.  The upstream serves a 1x1
    # placeholder PNG (HTTP 200) whenever the radar renderer is
    # unavailable; the source's 2048x2048 decode guard treats that as a
    # failed frame.  Public domain license per Philippine IP code
    # RA 8293 §176; attribution to PAGASA in README.
    pagasa_base_url: str = "https://panahon.gov.ph"
    pagasa_enabled: bool = True
    # DPC Italy national radar composite via the open Radar-DPC v2 REST API
    # (``radar-api.protezionecivile.it``).  Anonymous, 5-min native cadence,
    # Float32 GeoTIFF in spherical Transverse Mercator, CC-BY-SA 4.0.  Sole
    # Italian native source — pairs with OPERA in the EUROPE region group;
    # ITCOMP wins precedence over OPERA where it covers (Italy is not in
    # the EUMETNET OPERA station list, so OPERA-over-Italy is edge-of-range
    # data from neighbours).
    dpc_base_url: str = "https://radar-api.protezionecivile.it"
    dpc_enabled: bool = True
    # JMA HRPN (High-Resolution Precipitation Nowcast) composite for Japan.
    # Anonymous S3-backed CDN at ``www.jma.go.jp/bosai/jmatile/data/nowc/``,
    # 5-min cadence, XYZ tile pyramid in JMA's standard 10-stop palette PNG
    # encoding (4-bit palette for populated tiles, 8-bit RGBA for empty).
    # One contribution from one package: the analysis leg (basetime ==
    # validtime) ingested as standard radar.  The forecast leg
    # (validtime > basetime) is NOT ingested — JPCOMP nowcast comes from
    # internal optical-flow extrapolation.  JMA Public Data
    # License v1.0 — CC-BY equivalent with commercial reuse explicitly
    # permitted, attribution required.
    jma_base_url: str = "https://www.jma.go.jp/bosai/jmatile/data/nowc"
    jma_enabled: bool = True
    # Tile zoom level used for the fetch+stitch pipeline.  JMA's HRPN
    # pyramid only serves real PNG palette data at EVEN zoom levels
    # (z=4, 6, 8, 10); odd zooms return empty RGBA placeholder PNGs.
    # z=8 (~1.25 km/px, ~420 tiles per frame) matches the JPCOMP grid
    # resolution (0.0125°/px ≈ 1.4 km/px) exactly.  Affordable now
    # that the JMA N2 forecast leg is gone — analysis-only at z=8
    # is ~420 tiles per 10-min cycle.  z=6 (~30 tiles, 5 km/px) is
    # the bandwidth-saver fallback if cold-start is a problem.
    # z=7 / z=9 must NOT be used — they look syntactically valid but
    # produce all-empty frames.
    jma_zoom: int = 8
    ecmwf_s3_bucket: str = "openmeteo"
    ecmwf_s3_region: str = "us-west-2"
    ecmwf_s3_prefix: str = "data_spatial/ecmwf_ifs"
    ecmwf_snow_ratio_threshold: float = 0.5
    # Temperature threshold (°C) for snow classification in regional NWP
    # sources that don't carry a native snow-ratio field.  Each source
    # computes snow = (T_2m < threshold).  1.5 °C matches Open-Meteo's
    # softer threshold and captures wet-snow at ground level without
    # painting cold rain as snow.  Used by HRRR, HRRR-Alaska, JMA MSM,
    # WRF-SMN, DMI DINI, and ICON-EU.  IFS uses its native snowfall
    # ratio (``ecmwf_snow_ratio_threshold`` above) instead.
    regional_snow_temp_threshold: float = 1.5
    # Apply the same Farneback optical-flow temporal interpolation we use
    # on hourly IFS frames to regional NWP sources whose native cadence
    # is also hourly (WRF-SMN, DMI DINI, ICON-EU, JMA MSM).  Without this,
    # a moving precip cell appears to cross-fade between hourly bracket
    # frames at intermediate query times, producing a visible "two faint
    # copies" ghost.  With this on, the cell translates smoothly along
    # the motion vectors.  Adds ~5-10 s of CPU per source per fetch
    # cycle.  Set to False to fall back to linear time blending.
    regional_interpolation: bool = True
    ecmwf_max_timesteps: int = 0  # 0 = auto (derived from max_frames)
    ecmwf_interpolation: bool = True  # Optical flow interpolation of IFS hourly data to 10-min frames
    # Disable IFS entirely (skip the global precipitation fallback).  Useful
    # for isolating regional NWP layers during debugging — anywhere outside
    # the regional models will simply show zero precipitation.  Default
    # leaves IFS on; turn off only when you specifically want to see what
    # a regional model contributes on its own.
    ecmwf_enabled: bool = True
    # NOAA Enterprise Rain Rate (RRQPE) GLB-5 blend — satellite-derived
    # *observed* precipitation on a global uniform 0.02° grid, consumed
    # from the anonymous NOAA Open Data bucket
    # ``noaa-enterprise-rainrate-pds``.  Because it is observations
    # rather than model output it is ingested as a RADAR source (a single
    # coarse global region, ``sources/world/rrqpe``) rather than an NWP
    # chain member: it participates in the radar compositor, nowcast
    # extrapolation, carry-forward, and state sync like any other region,
    # and only ever answers for past valid times — future / nowcast
    # timestamps fall through to the models.
    rrqpe_enabled: bool = True
    rrqpe_base_url: str = "https://noaa-enterprise-rainrate-pds.s3.amazonaws.com"
    # How long after a 10-min scan start the file is considered safely
    # published.  The fetch window ends at ``now - publish_delay`` so
    # not-yet-published slots are never requested; a missed scan simply
    # has no key in its hour directory and is skipped.
    rrqpe_publish_delay_minutes: int = 15
    # Display calibration shift applied after Z-R conversion of RRQPE rain
    # rates.  Empirical: with the scale_factor double-unpack decode bug
    # fixed (Oct 2026), a single-scene comparison against MRMS
    # MergedReflectivityQCComposite (Great Lakes / New York, 2026-10-16
    # 10:00Z) put the zero-offset median ~13 dB hot vs radar; -7 realigns
    # it.  Provisional -- recalibrate against MRMS/OPERA across multiple
    # scenes before treating this as settled.
    rrqpe_dbz_offset: float = -7.0
    # Integer block-averaging factor for the 0.02° native grid
    # (1/2/4 → 0.02°/0.04°/0.08°).  2 is the default: each decoded
    # ~117 MB float32 frame becomes a ~29 MB uint8 store.
    rrqpe_downsample: int = 2
    # Match slack around the ideal constant-shift target slot: every frame
    # is served the scan exactly ``RRQPE_LAG_SECONDS`` (30 min) its senior
    # (see the RRQPE grid), and this value bounds how far the nearest
    # stored scan may sit from that ideal target.  At the default it
    # tolerates up to ~2 consecutive missed scan slots before the region
    # declines for the affected frames — carry-forward / NWP fill take
    # over until the next fetch cycle heals.  Not a publish-lag cap: the
    # shift is constant by design.  Future/nowcast timestamps are
    # rejected by the wall-clock observed-only gate in the RRQPE grid.
    rrqpe_match_tolerance_seconds: int = 1800
    # North American NWP source for the chain. "ifs" uses ECMWF IFS as the
    # only source (current behavior). "hrrr" prepends NOAA HRRR-subh as the
    # CONUS-priority source, falling back to IFS outside HRRR's domain.
    na_nwp_source: Literal["ifs", "hrrr"] = "ifs"
    hrrr_s3_bucket: str = "noaa-hrrr-bdp-pds"
    hrrr_s3_region: str = "us-east-1"
    hrrr_publish_delay_minutes: int = 55  # subh files typically publish ~55 min after run init
    # NOAA HRRR-Alaska is bundled with HRRR-CONUS — both are NCEP's
    # HRRR run on disjoint domains and share the same anonymous S3
    # bucket, so ``LIBREWXR_NA_NWP_SOURCE=hrrr`` enables both.  Alaska
    # runs separately at native 3 km polar stereographic, 3-hourly
    # cycles (00/03/06/09/12/15/18/21Z), 0-48 h horizon, hourly wrfsfcf
    # surface files (no subh — Alaska runs only have hourly steps).
    # The publish delay is set independently because the AK run takes
    # longer to finish than CONUS subh.
    hrrr_alaska_publish_delay_minutes: int = 80  # full run (0-48 h) typically published within ~80 min
    # European NWP profile for the chain.  Each profile names the full
    # set of European sources that get instantiated (the chain order
    # itself is fixed: narrowest-domain first).
    #   "ifs"                 - no regional NWP; IFS is the only source.
    #   "icon_eu_only"        - DWD ICON-EU (~7 km, 3-hourly) ahead of IFS.
    #   "dini_only"           - DMI DINI (2 km native LCC, 3-hourly) ahead
    #                           of IFS, without ICON-EU; IFS fills
    #                           everything outside DINI's footprint
    #                           (Iberia, southern Italy, the Balkans,
    #                           eastern Europe).
    #   "dini_with_icon_eu"   - DMI HARMONIE-AROME DINI (2 km native LCC,
    #                           3-hourly) ahead of ICON-EU ahead of IFS.
    #                           DINI covers most of populated Europe;
    #                           ICON-EU stays in the chain to fill
    #                           Iberia, southern Italy, the Balkans, and
    #                           eastern Europe past Poland that DINI
    #                           doesn't reach.
    eu_nwp_profile: Literal["ifs", "icon_eu_only", "dini_only", "dini_with_icon_eu"] = "ifs"
    icon_eu_base_url: str = "https://opendata.dwd.de/weather/nwp/icon-eu/grib"
    icon_eu_publish_delay_minutes: int = 240  # main runs typically publish ~3-4h after init; 4h is conservative
    # dBZ calibration shift applied after Z-R conversion of ICON-EU
    # precipitation rates.  Marshall-Palmer (Z = 200 * R^1.6) is for
    # stratiform rain at the surface; radar reflectivity is sampled at
    # the brightest part of the storm column and tends to read 5-10
    # dBZ higher than the surface rate would predict.  Tune up to make
    # convective cells closer in colour to OPERA radar.
    icon_eu_dbz_offset: float = 12.0
    # DMI HARMONIE-AROME DINI is published anonymously on AWS Open Data
    # (s3://dmi-opendata in eu-north-1).  Each (run, lead) is a single
    # ~600 MB GRIB2 file; we fetch only the tp message (~9 MB) per leadtime
    # via byte-range, locating it via a one-per-run header walk.
    dmi_dini_s3_bucket: str = "dmi-opendata"
    dmi_dini_s3_region: str = "eu-north-1"
    dmi_dini_publish_delay_minutes: int = 180  # files publish ~3 h after run init
    # Same Marshall-Palmer caveat as ICON-EU.  HARMONIE has no native
    # composite reflectivity output so we derive dBZ from accumulated tp.
    dmi_dini_dbz_offset: float = 12.0
    # ECCC HRDPS continental: 2.5 km native rotated lat/lon, 4 cycles/day
    # (00/06/12/18 UTC), 48 h horizon, 1-hour APCP accumulation.  Anonymous
    # HTTPS via dd.weather.gc.ca — no auth, no API key.  Independent toggle
    # from na_nwp_source: HRDPS covers Canada + the northern fringe of
    # CONUS, disjoint enough from HRRR's CONUS focus to layer cleanly
    # (HRRR first inside CONUS where it's denser; HRDPS second to fill
    # Canada).  The base URL is the dd.weather.gc.ca root — the URL
    # builder appends the date-prefixed archive path so we can fetch
    # runs from yesterday across midnight UTC without the ``/today/``
    # tree rolling out from under us.
    hrdps_enabled: bool = True
    hrdps_base_url: str = "https://dd.weather.gc.ca"
    hrdps_publish_delay_minutes: int = 240   # ~3.5-4 h after init; 4 h conservative
    hrdps_dbz_offset: float = 6.0            # same Marshall-Palmer caveat as DINI/ICON-EU
    # Météo-France AROME Antilles: 1.3 km native, 0.025° (~2.5 km) regular
    # lat/lon public dist, 4 cycles/day (00/06/12/18 UTC), 48 h horizon,
    # cumulative-since-init total precipitation.  Anonymous via the
    # data.gouv.fr open-data portal — no API key.  Independent toggle
    # since the Antilles domain is disjoint from every other regional
    # source in the chain (Caribbean, abuts the existing PRCOMP radar).
    arome_antilles_enabled: bool = True
    # Météo-France migrated PNT distribution off object.data.gouv.fr to
    # direct OVH Swift hosting around 2026-01.  Old host returns 404 for
    # all runs; the data.gouv.fr API now redirects every download to the
    # OVH bucket below.  Same path layout (/pnt/{run}/arome-om/...).
    arome_antilles_base_url: str = "https://meteofrance-pnt.s3.rbx.io.cloud.ovh.net"
    arome_antilles_publish_delay_minutes: int = 420   # ~7 h after init for full 0..48h
    arome_antilles_dbz_offset: float = 6.0            # same Marshall-Palmer caveat as DINI/ICON-EU
    # Météo-France AROME Outre-Mer variants — same upstream + format +
    # decoder as Antilles via the shared AROMEOverseasGrid base.  Each
    # covers a separate French overseas territory (and surrounding
    # waters / nearby islands).  4 cycles/day, 48 h horizon, 0.025°
    # regular lat/lon, anonymous, Etalab v2.0.  Defaults enabled.
    #
    # GUYANE — French Guiana (+ Suriname, Amapá Brazil borders).
    arome_guyane_enabled: bool = True
    arome_guyane_base_url: str = "https://meteofrance-pnt.s3.rbx.io.cloud.ovh.net"
    arome_guyane_publish_delay_minutes: int = 420
    arome_guyane_dbz_offset: float = 6.0
    # INDIEN — Réunion, Mayotte, Comoros, much of Madagascar + adjacent
    # SW Indian Ocean (~3700×2500 km, the largest of the AROME-OM grids).
    arome_indien_enabled: bool = True
    arome_indien_base_url: str = "https://meteofrance-pnt.s3.rbx.io.cloud.ovh.net"
    arome_indien_publish_delay_minutes: int = 420
    arome_indien_dbz_offset: float = 6.0
    # NCALED — Nouvelle-Calédonie + adjacent SW Pacific (Vanuatu side).
    arome_ncaled_enabled: bool = True
    arome_ncaled_base_url: str = "https://meteofrance-pnt.s3.rbx.io.cloud.ovh.net"
    arome_ncaled_publish_delay_minutes: int = 420
    arome_ncaled_dbz_offset: float = 6.0
    # POLYN — French Polynesia (Society, Tuamotu, Marquesas archipelagoes)
    # spread across the S Pacific.
    arome_polyn_enabled: bool = True
    arome_polyn_base_url: str = "https://meteofrance-pnt.s3.rbx.io.cloud.ovh.net"
    arome_polyn_publish_delay_minutes: int = 420
    arome_polyn_dbz_offset: float = 6.0
    # SMN Argentina WRF-DET: 4 km LCC over Argentina + Chile + Uruguay
    # + Bolivia + Paraguay + S. Brazil — first regional NWP for the
    # South American Cone.  Anonymous AWS Open Data S3 (smn-ar-wrf in
    # us-west-2), 4 cycles/day (00/06/12/18 UTC), 72 h horizon, NetCDF4
    # files (~34 MB each).  Independent toggle since this is the only
    # source covering the South American chain slot.
    wrf_smn_enabled: bool = True
    wrf_smn_s3_bucket: str = "smn-ar-wrf"
    wrf_smn_s3_region: str = "us-west-2"   # bucket region per x-amz-bucket-region
    wrf_smn_publish_delay_minutes: int = 240          # ~3-4 h after init for full 0..72h
    wrf_smn_dbz_offset: float = 6.0                   # same Marshall-Palmer caveat as DINI/ICON-EU
    # JMA MSM (Mesoscale Model) for Japan + adjacent East Asia: native 5 km
    # (0.0625° lon × 0.05° lat), 8 cycles/day (00/03/06/09/12/15/18/21 UTC),
    # 78 h horizon from the main 00Z/12Z runs (39 h others), hourly steps.
    # Distributed via Open-Meteo's anonymous AWS Open Data mirror (same
    # ``openmeteo`` bucket we use for IFS).  Pairs with the JMA HRPN radar
    # (analysis leg → JPCOMP) to give the East Asia chain slot a high-
    # resolution Japanese mesoscale NWP overlay instead of falling through
    # to global IFS.  ~3 MB per fetch (~4 .om files × ~800 KB each in the
    # 3-hour window), ~50 MB resident.  Independent toggle since this is
    # the only source covering the East Asia NWP chain slot.
    jma_msm_enabled: bool = True
    jma_msm_s3_bucket: str = "openmeteo"
    jma_msm_s3_region: str = "us-west-2"
    jma_msm_s3_prefix: str = "data_spatial/jma_msm"
    jma_msm_publish_delay_minutes: int = 300          # ~5 h after init for full run write-out
    jma_msm_dbz_offset: float = 6.0                   # same Marshall-Palmer caveat as DINI/ICON-EU
    nowcast_enabled: bool = True  # Generate precipitation nowcast via radar extrapolation + IFS
    nowcast_frames: int = 6  # Number of 10-min forecast frames (6 = 60 min)
    nowcast_blend_mode: str = "blended"  # "radar", "blended", or "model"
    nowcast_coarsen_enabled: bool = True  # Progressive smoothing of extrapolated radar with lead time
    nowcast_coarsen_max_km: float = 3.0  # Effective resolution floor reached at the last blend step
    # Separate optical-flow computation used by the /v2/radar motion-arrow
    # overlay.  Arrows key off per-region Farneback flow between the two
    # most recent radar frames; that flow is otherwise computed only as a
    # byproduct of ``nowcast_enabled``, so before this toggle existed,
    # disabling nowcast silently broke the arrow direction (every tile fell
    # through to the coarse ECMWF IFS wind field).  Default ON so arrows
    # "just work" regardless of the nowcast state; an operator who wants
    # zero flow CPU sets both ``nowcast_enabled=false`` AND
    # ``arrow_flow_enabled=false`` (the arrow overlay is then suppressed
    # entirely — see ``routes.radar_tile``).
    arrow_flow_enabled: bool = True
    # Cap on the longest dimension passed to Farneback when computing flow
    # for arrows-only (``nowcast_enabled=false, arrow_flow_enabled=true``).
    # Arrows draw on a 32/48px grid and downsample flow 10-30x while
    # drawing, so a high-resolution flow field is wasted work — 500 hits
    # the arrow-visible quality ceiling at ~4x the speed of the 1000-pixel
    # field used for nowcast extrapolation (which feeds ``cv2.remap`` and
    # needs the pixel sharpness).  No effect when nowcast is on, since that
    # path uses the module constant ``_TARGET_FLOW_DIM`` in nowcast.py.
    arrow_flow_target_dim: int = 500
    # Resolution of the global composite NWP flow raster used by the
    # arrow overlay outside radar coverage, in degrees.  0.25 (default)
    # gives a 721×1440 float32 grid (~4 MB, <1s Farneback/cycle).  The
    # 32/48px arrow draw grid can't resolve finer detail at most zooms,
    # so coarser is cheaper for no visible loss.  Finer values help
    # only at high zoom inside small convective cells — which inside
    # radar coverage already get the fine per-region radar flow, so
    # the composite only fills NWP-only regions where sub-0.25° detail
    # doesn't matter.  Advanced tuning; not exposed in .env.example.
    arrow_nwp_flow_resolution_deg: float = 0.25
    # Storm-cell detection (for the ?cells= tile overlay + future MCP tool).
    # Runs cv2 connectedComponentsWithStats on the latest radar frame each
    # fetch cycle; detected cells + their motion vectors are stored in
    # StormCellStore and read by the renderer's present_tile on demand.
    storm_cells_enabled: bool = True
    storm_cells_min_dbz: int = 40  # Minimum dBZ for a pixel to be part of a cell
    storm_cells_min_area_km2: float = 25.0  # Minimum cell area in km^2 (filter noise/small cells)
    # Lightning (flash points; per-family booleans - NOAA GOES GLM and
    # EUMETSAT MTG LI (API credentials), FengYun later)
    lightning_enabled: bool = True           # LIBREWXR_LIGHTNING_ENABLED
    lightning_noaa_enabled: bool = True      # LIBREWXR_LIGHTNING_NOAA_ENABLED
    # EUMETSAT MTG LI needs a free Data Store registration + API key/secret;
    # with either credential empty the family stays inactive.
    lightning_eumetsat_enabled: bool = True      # LIBREWXR_LIGHTNING_EUMETSAT_ENABLED
    lightning_eumetsat_api_key: str = ""         # LIBREWXR_LIGHTNING_EUMETSAT_API_KEY
    lightning_eumetsat_api_secret: str = ""      # LIBREWXR_LIGHTNING_EUMETSAT_API_SECRET
    lightning_fetch_interval: int = 300      # LIBREWXR_LIGHTNING_FETCH_INTERVAL (seconds)
    lightning_max_age: int = 7200           # LIBREWXR_LIGHTNING_MAX_AGE (seconds; 7200 = 2 h, matching the radar frame history)
    lightning_max_draw_per_tile: int = 1000 # LIBREWXR_LIGHTNING_MAX_DRAW_PER_TILE
    # External hooks (see hooks.py): operator commands the data pipeline runs
    # when a handoff file is complete, so a post-processing or mirroring
    # script outside LibreWXR needs no poller.  Shell-style command lines
    # (split with shlex, no shell); empty = off.  The event's context arrives
    # in LIBREWXR_HOOK_* environment variables.
    hook_state_cmd: str = ""        # LIBREWXR_HOOK_STATE_CMD: after every state.json write
    hook_nowcast_cmd: str = ""      # LIBREWXR_HOOK_NOWCAST_CMD: once per new nowcast
    hook_lightning_cmd: str = ""    # LIBREWXR_HOOK_LIGHTNING_CMD: after every lightning artifact write
    hook_timeout: float = 540.0     # LIBREWXR_HOOK_TIMEOUT (seconds; a hook running longer is killed)
    # Snapshot sync (see data/snapshot_sync.py): the pipeline publishes each
    # state.json and the files it names to an artifact store (any fsspec URL:
    # s3://bucket/prefix, file:///path), and render nodes without a pipeline
    # run ``python -m librewxr.snapshot_pull`` to bring them into their own
    # cache.  Empty = off (the shared-filesystem handoff, unchanged).
    snapshot_sync_url: str = ""           # LIBREWXR_SNAPSHOT_SYNC_URL
    snapshot_sync_endpoint_url: str = ""  # LIBREWXR_SNAPSHOT_SYNC_ENDPOINT_URL (S3-compatible stores)
    snapshot_sync_workers: int = 8        # LIBREWXR_SNAPSHOT_SYNC_WORKERS (parallel transfers)
    snapshot_pull_interval: float = 10.0  # LIBREWXR_SNAPSHOT_PULL_INTERVAL (seconds between manifest polls)
    cache_dir: str = ""  # Persistent cache directory for fetched grids; empty = per-host tempdir fallback with a one-time warning
    # Optional directory for stores whose contents are fully regenerated
    # every fetch cycle (nowcast frames + optical-flow fields, per-timestamp
    # precip masks, storm cells, and the RRQPE source scan cache).  Empty
    # (default) keeps them under LIBREWXR_CACHE_DIR, unchanged.  When set,
    # point it at a RAM-backed filesystem (tmpfs / /dev/shm) shared by the
    # pipeline and ALL render workers at the SAME absolute path: state.json
    # records absolute memmap paths, so every process that applies state.json
    # must resolve them.  Its pages count against the container memory limit.
    # Durable stores (radar frames, NWP/satellite grids, coordinate + shared
    # tile stores, state.json itself) always stay under LIBREWXR_CACHE_DIR
    # regardless.
    volatile_cache_dir: str = ""

    # Multi-worker tile-server split.  When render_only is True, this
    # process skips fetcher / NWP grid / satellite / nowcast initialisation
    # and instead memory-maps an existing snapshot under cache_dir
    # written by ``python -m librewxr.data_pipeline``.  cache_dir is
    # required in render-only mode.
    render_only: bool = False
    # Seconds between state.json mtime polls in render-only mode.  The
    # file is rewritten once per fetch_interval (default 600 s) so a 1 s
    # poll is responsive without burning CPU.
    state_poll_interval: float = 1.0
    # Seconds to wait for the data pipeline to write its first state.json
    # before failing loudly.  0 = wait forever.
    state_wait_timeout: float = 300.0
    # Seconds uvicorn's master waits for a worker healthcheck ping before
    # killing + respawning the worker.  Render workers can stall past the
    # 5 s default when they page-fault freshly written memmap frames off a
    # slow backing disk while holding the GIL; 30 s lets a stalled worker
    # recover instead of being SIGKILLed.  0 = uvicorn's built-in default.
    worker_healthcheck_timeout: int = 30  # seconds; 0 = uvicorn default (5)
    # Pipeline-only (multi mode): after each fetch cycle, preload freshly
    # written memmap frame files into the host page cache via
    # posix_fadvise(WILLNEED) so render workers don't cold-fault on slow
    # disks (the host page cache is shared between the pipeline and
    # renderer containers).
    pagecache_prime_enabled: bool = True

    # WMO CAP Weather Alerts
    alerts_enabled: bool = True
    alerts_fetch_interval: int = 300  # 5 minutes, aligned to clock boundaries
    alerts_cache_dir: str = ""  # Cache dir for geocode tables + NWS zones; empty = system temp
    alerts_concurrency: int = 5  # Max concurrent WMO HTTP connections
    # Master switch for the ingest-time alert-type filter: drops test messages
    # and law-enforcement / missing-person alerts.  Off = ingest every alert.
    alerts_filter_enabled: bool = True

    # Tile request tracking — observational only; surfaces hot tiles in /health
    # for diagnostic use.  Originally instrumentation for a planned adaptive
    # warming pass, but multi-worker mode made cold-render stalls imperceptible
    # in practice, so the warming policy itself isn't shipping.
    tile_tracking_enabled: bool = True
    tile_tracking_min_zoom: int = 7  # Track only z >= this (overview zooms are pre-warmed anyway)
    tile_tracking_max_entries: int = 10_000  # Cap per-tile counters; halves when full
    # Tile-request history: periodically snapshot the cumulative tile
    # counters above into a bounded in-memory ring served at
    # ``tile_history_path`` (GET /health/tile-history by default).  The
    # window is interval x entries - 300 s x 288 = 24 h at the defaults.
    # Capture runs in every render worker whether or not anyone views the
    # dashboard, and the ring resets when the worker restarts.
    tile_history_enabled: bool = True
    tile_history_interval_s: int = 300  # Seconds between snapshots
    tile_history_max_entries: int = 288  # Ring size; window = interval x entries (288 x 300s = 24h)
    tile_history_path: str = "/health/tile-history"
    download_retries: int = 1  # Retries on transient download errors (0 = no retry, 1 = one retry)
    # Maximum number of NWP auxiliary-grid fetches running in parallel
    # inside one fetch cycle.  Each grid loads tens-to-hundreds of MB
    # during decode, so the cap bounds peak RAM at ~N × per-grid working
    # set.  4 fits comfortably in 8 GB; bump higher for fatter rigs to
    # bring fetch-cycle wall time closer to the slowest single source.
    nwp_fetch_concurrency: int = 4
    # Maximum number of radar region-frame fetches (live or archive)
    # running in parallel inside one fetch cycle.  Each in-flight fetch
    # can hold 100-200 MB during decode (MRMS), so 8 caps transient
    # decode RAM around 1.6 GB; raise on fatter rigs to shorten backfill
    # wall time.
    radar_fetch_concurrency: int = 8
    # Overall deadline for one radar region-frame fetch (live or
    # archive).  Per-source httpx read timeouts only bound the time
    # *between* reads, so a slow-drip server that trickles a few bytes
    # per minute never trips them; without an overall deadline a single
    # hung region stalls the per-cycle gather — and with it frame
    # updates for every region.  A fetch that runs past the deadline is
    # cancelled and takes the existing warn-and-skip path, with
    # carry-forward bridging the gap on the next cycle.  180 s sits far
    # above any healthy fetch; 0 disables the deadline.
    radar_fetch_timeout: float = 180.0
    cors_origins: list[str] = ["*"]

    @model_validator(mode="before")
    @classmethod
    def _resolve_mode(cls, data):
        """Resolve LIBREWXR_MODE / COMPOSE_PROFILES into the deployment shape.

        Single mode was removed.  A ``single`` token now selects the multi
        architecture with the legacy 1-worker defaults profile, flagged via
        ``legacy_single`` so ``_apply_mode_defaults`` can emit the migration
        warning.  COMPOSE_PROFILES is comma-separated (e.g. ``"multi,manual"``);
        the ``manual`` profile is used for one-off services like clear-cache,
        so we only care whether ``single`` or ``multi`` is in the list.
        Unknown values resolve to ``multi`` rather than failing Literal
        validation — unrelated values in COMPOSE_PROFILES shouldn't crash
        startup.  Pydantic-settings hands this before-validator the raw source
        dict keyed by the validation alias (``LIBREWXR_MODE``) when sourced
        from the environment, and by ``mode`` for direct keyword construction,
        so both are handled.
        """
        if not isinstance(data, dict):
            return data
        raw = data.get(
            "mode",
            data.get("LIBREWXR_MODE", data.get("COMPOSE_PROFILES")),
        )
        data.pop("mode", None)
        data.pop("LIBREWXR_MODE", None)
        data.pop("COMPOSE_PROFILES", None)
        if isinstance(raw, str):
            tokens = {t.strip() for t in raw.split(",") if t.strip()}
        else:
            tokens = set()
        data["LIBREWXR_MODE"] = "multi"
        data["legacy_single"] = "multi" not in tokens and "single" in tokens
        return data

    @field_validator("log_level")
    @classmethod
    def _normalize_log_level(cls, v: str) -> str:
        """Validate + canonicalize LIBREWXR_LOG_LEVEL via the shared helper."""
        from librewxr.logging_setup import normalize_level
        return normalize_level(v)

    @field_validator("opera_bucket_urls")
    @classmethod
    def _normalize_opera_bucket_urls(cls, v: list[str]) -> list[str]:
        """Strip trailing slashes and blanks; require at least one bucket."""
        urls = [u.strip().rstrip("/") for u in v if u.strip()]
        if not urls:
            raise ValueError("opera_bucket_urls needs at least one bucket URL")
        return urls

    @model_validator(mode="after")
    def _apply_opera_base_url(self):
        """Keep a customised LIBREWXR_OPERA_BASE_URL working.

        ``opera_base_url`` predates ``opera_bucket_urls`` and holds only the
        host, with the ``/openradar-24h`` bucket implied.  When it is set
        but the bucket list is not, it replaces the first (primary) bucket
        and the backup entries stay in place.  An explicit
        ``opera_bucket_urls`` always wins.
        """
        fields_set = self.model_fields_set
        if "opera_base_url" in fields_set and "opera_bucket_urls" not in fields_set:
            self.opera_bucket_urls = [
                f"{self.opera_base_url.rstrip('/')}/openradar-24h",
                *self.opera_bucket_urls[1:],
            ]
        return self

    @model_validator(mode="after")
    def _apply_mode_defaults(self):
        """Fill in deployment-appropriate defaults for any setting left at 0."""
        profile = "legacy_single" if self.legacy_single else "multi"
        defaults = _MODE_DEFAULTS[profile]
        if self.legacy_single:
            logger.warning(
                "LIBREWXR_MODE/COMPOSE_PROFILES=single: single mode was removed. "
                "Running the multi-worker architecture with 1 worker and legacy "
                "single-mode cache defaults. See docs/single-mode-migration.md. "
                "To keep the old single mode permanently, pin your checkout to "
                "the git tag 'single-mode-final'."
            )
        for name, value in defaults.items():
            if hasattr(self, name) and getattr(self, name) == 0:
                setattr(self, name, value)
        return self

    def get_ecmwf_max_timesteps(self) -> int:
        """Return effective ECMWF timestep count.

        If ecmwf_max_timesteps > 0, use it as-is (user override).
        Otherwise auto-derive from max_frames + nowcast_frames, with two
        extra hourly buckets so the window still covers both ends of the
        radar/nowcast span when ``now`` falls between hourly IFS marks
        (worst case can drift the window up to ~1h on each side).
        """
        if self.ecmwf_max_timesteps > 0:
            return self.ecmwf_max_timesteps
        past_hours = math.ceil(self.max_frames * self.fetch_interval / 3600)
        # IFS timesteps are only consumed by the nowcast blend path (the
        # arrow-flow-only path uses past radar frames, not IFS forecasts),
        # so the future-timestep budget stays empty whenever nowcast is
        # off, regardless of ``arrow_flow_enabled``.
        future_hours = (
            math.ceil(self.nowcast_frames * self.fetch_interval / 3600)
            if self.nowcast_enabled else 0
        )
        return past_hours + future_hours + 2

    def get_enabled_regions(self) -> list[str]:
        """Resolve the region spec into individual region names."""
        from librewxr.data.regions import resolve_regions
        return resolve_regions(self.enabled_regions)


@lru_cache(maxsize=1)
def _warn_missing_cache_dir(path: str) -> None:
    """Emit the missing-LIBREWXR_CACHE_DIR warning exactly once per path."""
    logger.warning(
        "LIBREWXR_CACHE_DIR is unset; using %s for the persistent cache. "
        "Set LIBREWXR_CACHE_DIR explicitly to keep a stable cache across "
        "restarts.",
        path,
    )


def resolve_cache_dir(settings) -> Path:
    """Return the effective persistent cache directory.

    ``settings.cache_dir`` is honoured when set; otherwise a stable
    per-host fallback under the system temp directory is returned and a
    one-time warning is logged.  The ``cache_dir`` field itself is left
    untouched, so callers that rely on its empty-means-in-memory semantics
    are unaffected.
    """
    if settings.cache_dir:
        return Path(settings.cache_dir)
    fallback = Path(tempfile.gettempdir()) / "librewxr-cache"
    _warn_missing_cache_dir(str(fallback))
    return fallback


def resolve_volatile_dir(settings) -> Path | None:
    """Return the volatile store directory, or None when unset."""
    if not settings.volatile_cache_dir:
        return None
    return Path(settings.volatile_cache_dir)


settings = Settings()

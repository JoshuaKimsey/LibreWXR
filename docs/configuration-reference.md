# LibreWXR Configuration Reference

All settings are configured via environment variables prefixed with `LIBREWXR_` or through a `.env` file. Copy `.env.example` to `.env` and adjust as needed. Every setting has a sensible default — you only need to set what you want to change.

LibreWXR uses [Pydantic Settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/) for configuration. Environment variables take precedence over `.env` file values.

This document is the **full** reference for every setting LibreWXR understands. The trimmed `.env.example` only covers the commonly-tuned subset; the advanced knobs (per-source publish delays, dBZ calibration offsets, source base URLs) are documented here.

## Table of Contents

- [Server](#server)
- [Radar Data](#radar-data)
- [Regions](#regions)
- [Tile Rendering](#tile-rendering)
- [Deployment Mode, Workers, and Memory](#deployment-mode-workers-and-memory)
- [Deployment Architecture (Pipeline + Render Workers)](#deployment-architecture-pipeline--render-workers)
- [ECMWF IFS Global Coverage](#ecmwf-ifs-global-coverage)
  - [Global: NOAA RRQPE](#global-noaa-rrqpe)
- [Regional NWP Sources](#regional-nwp-sources)
  - [North American: HRRR / HRRR-Alaska](#north-american-hrrr--hrrr-alaska)
  - [North American: HRDPS](#north-american-hrdps)
  - [European: DMI DINI + ICON-EU](#european-dmi-dini--icon-eu)
  - [Caribbean: AROME Antilles](#caribbean-arome-antilles)
  - [South American: WRF-SMN](#south-american-wrf-smn)
  - [East Asia: JMA MSM](#east-asia-jma-msm)
- [Nowcasting](#nowcasting)
- [Storm-Cell Detection](#storm-cell-detection)
- [Lightning](#lightning)
- [Satellite (GMGSI)](#satellite-gmgsi)
- [Weather Alerts (WMO CAP)](#weather-alerts-wmo-cap)
- [Persistent Cache](#persistent-cache)
- [Performance and Reliability](#performance-and-reliability)
- [External Hooks](#external-hooks)
- [Network Split (Snapshot Sync)](#network-split-snapshot-sync)
- [Tile Request Tracking](#tile-request-tracking)
- [MCP Server](#mcp-server)
- [WebSocket Push Channel](#websocket-push-channel)
- [Monitoring (Dashboard + Prometheus)](#monitoring-dashboard--prometheus)
- [RAM Sizing Guide](#ram-sizing-guide)
- [Example Configurations](#example-configurations)

---

## Server

### `LIBREWXR_HOST`

The network interface the server binds to. When unset (`None`), the listen is dual-stack on capable systems — both IPv4 and IPv6 — but the exact bind depends on the uvicorn worker count:
- **Single worker** (`LIBREWXR_WORKERS=1`, or bare metal with `LIBREWXR_WORKERS` unset): `None` is passed straight to uvicorn, whose asyncio server opens the IPv4 and IPv6 wildcard sockets separately — the behaviour since commit `f1eea96` ("Default host to None (dual-stack) instead of 0.0.0.0 (IPv4-only)").
- **`workers > 1`** (the Docker renderer's profile default, 16): uvicorn binds its own shared socket in the parent process before spawning workers, and that path cannot accept `host=None` — it crashes startup with `TypeError: str, bytes or bytearray expected, not NoneType`. LibreWXR resolves the unset host itself (`_resolve_bind_host` in `main.py`, PR #57) to the IPv6 wildcard `::` — again dual-stack on Linux and macOS defaults — falling back to `0.0.0.0` on hosts without IPv6 support.

Most self-hosters want the new behaviour, but if your reverse proxy or network only speaks IPv4, set this explicitly:

| Value | Behaviour |
|---|---|
| `0.0.0.0` | IPv4 wildcard (all interfaces). Backwards-compatible with pre-`f1eea96` behaviour — what most IPv4-only deployments behind nginx / cloudflared will want. |
| `127.0.0.1` | IPv4 loopback only — useful when a sidecar proxy on the same host is the only client that should reach LibreWXR. |
| `::` | IPv6 wildcard (implies dual-stack on most kernels). |
| `<other IP>` | Bind to one specific interface. |

| | |
|---|---|
| **Default** | `None` — dual-stack: single worker via uvicorn/asyncio, `workers > 1` via `_resolve_bind_host` (`::`, or `0.0.0.0` without IPv6) |
| **Type** | string \| None |

### `LIBREWXR_PORT`

The port the server listens on.

In Docker deployments the renderer pins the in-container bind to 8080 (`LIBREWXR_PORT: "8080"` in `docker-compose.yml`, which overrides any `.env` value), so `LIBREWXR_PORT` there controls only the published host port via the `${LIBREWXR_PORT:-8080}:8080` mapping. On bare metal it remains the bind port as before.

| | |
|---|---|
| **Default** | `8080` |
| **Type** | integer |

### `LIBREWXR_SSL_CERTFILE` / `LIBREWXR_SSL_KEYFILE`

Paths to a TLS certificate and key for direct uvicorn termination. Both must be set for TLS to activate; setting only one has no effect. Leave unset to serve plain HTTP behind a reverse proxy.

| | |
|---|---|
| **Default** | unset (both) |
| **Type** | string (both) |

### `LIBREWXR_PUBLIC_URL`

The public-facing URL of your LibreWXR instance. This value is returned in the `host` field of `/public/weather-maps.json` responses. Clients use it to construct full tile URLs.

Set this to whatever URL users will use to reach your instance (e.g., your domain name, Cloudflare Tunnel URL, or reverse proxy address).

| | |
|---|---|
| **Default** | `http://localhost:8080` |
| **Type** | string |

**Example:**
```bash
LIBREWXR_PUBLIC_URL=https://radar.example.com
```

### `LIBREWXR_CORS_ORIGINS`

Allowed CORS origins for cross-origin requests from web browsers.

| | |
|---|---|
| **Default** | `["*"]` (all origins) |
| **Type** | list of strings |

If you restrict this, make sure your web app's origin is included or tile requests from browsers will fail silently.

### `LIBREWXR_LOG_LEVEL`

Root log level for the Rich-tagged console output (the `[tag] message` format shared with uvicorn's own loggers).  One of `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` — case-insensitive, normalized to uppercase.  At the default `INFO`, boot status, fetch-cycle timing, and per-source fetch durations are visible while per-cycle noise (memmap-directory lines, per-source ingest summaries, fetch-cycle-start banners, retry attempts) stays at `DEBUG`.

| | |
|---|---|
| **Default** | `INFO` |
| **Type** | string |

**Example:**
```bash
LIBREWXR_LOG_LEVEL=DEBUG
```

---

### `LIBREWXR_LOG_FILE`

Path to a rotating log file capturing WARNING and above (warnings, errors, and exception tracebacks) in addition to the Rich-tagged console output. Enabled by default at `logs/librewxr.log`; each file is capped at 5 MB with 3 rotated backups (`librewxr.log`, `.1`, `.2`, `.3`). Set it to an empty value to disable the file entirely - console behaviour is unchanged.

| | |
|---|---|
| **Default** | `logs/librewxr.log` (enabled; empty disables) |
| **Type** | string (file path) |

Relative paths resolve against the process working directory - the project root for local runs, `/app` in the container. The stock docker-compose.yml sets `LIBREWXR_LOG_FILE=/logs/librewxr.log` and bind-mounts `./logs:/logs`, so every Docker deployment maps the container log to `./logs/` in the clone directory on the host with zero setup. In multi mode every process (pipeline and all render workers) appends to the same file.

**Example:**
```bash
LIBREWXR_LOG_FILE=logs/librewxr.log
```

---

## Radar Data

### `LIBREWXR_RADAR_ENABLED`

Master toggle for all radar sources. When false, every radar provider is skipped (MRMS/IEM/MSC/OPERA/DPC/MARN/CWA/JMA/MMD/PAGASA/IMS/RRQPE), coverage masks come up empty, and radar tiles return no data. NWP and satellite are unaffected.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

### `LIBREWXR_FETCH_INTERVAL`

Seconds between radar data fetches. Frame timestamps are always aligned to clock boundaries (e.g., :00, :10, :20) regardless of when the server starts.

The default of 600 seconds (10 minutes) matches Rain Viewer's cadence. IEM publishes US composites every 5 minutes; MRMS publishes every 2 minutes. Setting the interval below 300 seconds is not recommended as most sources don't update faster than that.

Cadence note: frames are stored on `LIBREWXR_FETCH_INTERVAL` slots, but regions scan
upstream at their own pace - RRQPE, Taiwan CWA, MET Malaysia and PAGASA publish
600-second scans, so any interval below 600 (e.g. 300) deterministically repeats the
same scan across consecutive stored frames and the animation freezes between scans.
Other sources repeat a scan whenever a slot's file is missing and the source's
nearest/at-or-before fallback re-serves the previous one. The default 600 keeps every
enabled region stepping one scan per frame. A server-side fix (interpolating slots
that would repeat a scan) is planned for 1.2.0 - see `ROADMAP.md` and issue #69.

| | |
|---|---|
| **Default** | `600` |
| **Type** | integer |
| **Unit** | seconds |

### `LIBREWXR_MAX_FRAMES`

Number of past radar frames to keep in memory. Each frame stores radar data for all enabled regions.

At the default 10-minute cadence:
- 12 frames = 2 hours of history
- 18 frames = 3 hours
- 24 frames = 4 hours

More frames = longer animation history = more RAM usage.

| | |
|---|---|
| **Default** | `12` |
| **Type** | integer |

### `LIBREWXR_NA_SOURCE`

US-side radar data source — applies to USCOMP, AKCOMP, HICOMP, PRCOMP, and GUCOMP only. **Canada (CACOMP) is controlled independently** by `LIBREWXR_CA_SOURCE`. Three modes:

- **`mrms_fallback`** (default) — NCEP MRMS quality-controlled mosaics as the primary source, with IEM NEXRAD fallback when MRMS fails for a specific frame. Best coverage.
- **`mrms`** — NCEP MRMS only, no fallback. Pure MRMS where available; gaps inside the RRQPE band fall through to the global observed RRQPE layer first, then ECMWF IFS (poleward / fringe / RRQPE-decline). Least bandwidth.
- **`iem`** — Legacy mode. IEM NEXRAD N0Q only. NEXRAD-only without quality control. Simplest and most battle-tested, but fewer radars and no QC.

| | |
|---|---|
| **Default** | `mrms_fallback` |
| **Type** | string |
| **Values** | `mrms_fallback`, `mrms`, `iem` |

**Note:** This setting does not affect the OPERA (Europe) source, which always uses EUMETNET OPERA via MeteoGate S3.

### `LIBREWXR_CA_SOURCE`

Canada-side radar data source — applies to CACOMP only. Fully independent of `LIBREWXR_NA_SOURCE`: any US choice can be combined with any Canada choice. Three modes:

- **`mrms_with_msc_blend`** (default) — NCEP MRMS as the primary source covering southern Canada via its CONUS product, with MSC Canada blended in to fill gaps north of MRMS's bbox (latitudes north of ~55°N) and as a fallback if MRMS fails. Best coverage.
- **`mrms`** — NCEP MRMS only via the CONUS product. Southern Canada is covered; northern Canada (outside the MRMS bbox) falls through to the global observed RRQPE layer first, then ECMWF IFS. No MSC fetched.
- **`msc`** — MSC Canada standalone — Environment and Climate Change Canada's native composite covering all of Canada (RADAR_1KM_RRAI via WMS, MRMS makes no contribution to CACOMP).

| | |
|---|---|
| **Default** | `mrms_with_msc_blend` |
| **Type** | string |
| **Values** | `mrms_with_msc_blend`, `mrms`, `msc` |

**Combinations:** With independent US/Canada knobs you can, for example, run `NA_SOURCE=mrms_fallback` + `CA_SOURCE=msc` to use MRMS for the US but stay on ECCC's native composite for Canada, or `NA_SOURCE=iem` + `CA_SOURCE=mrms` to use legacy IEM for the US while still getting MRMS-quality data for southern Canada.

### `LIBREWXR_MRMS_BASE_URL`

Base URL for NCEP MRMS data products. Each region (CONUS, Alaska, Hawaii, Caribbean, Guam) has its own subdirectory under this path.

| | |
|---|---|
| **Default** | `https://mrms.ncep.noaa.gov/2D` |
| **Type** | string |

Only change this if you're mirroring MRMS data to a custom endpoint.

### `LIBREWXR_IEM_BASE_URL`

Base URL for the Iowa Environmental Mesonet NEXRAD composites (US regions). Only used when `LIBREWXR_NA_SOURCE` is `iem` (primary) or `mrms_fallback` (US-side fallback).

| | |
|---|---|
| **Default** | `https://mesonet.agron.iastate.edu` |
| **Type** | string |

### `LIBREWXR_MSC_CANADA_BASE_URL`

Base URL for the Environment and Climate Change Canada MSC GeoMet WMS service (Canadian radar). Only used when `LIBREWXR_CA_SOURCE` is `msc` (primary) or `mrms_with_msc_blend` (blend partner + fallback).

| | |
|---|---|
| **Default** | `https://geo.weather.gc.ca` |
| **Type** | string |

### `LIBREWXR_OPERA_BUCKET_URLS`

Ordered list of OPERA CIRRUS composite S3 buckets (European radar via MeteoGate), each given as host plus bucket name. Every bucket must use the same object layout (`YYYY/MM/DD/OPERA/COMP/OPERA@YYYYMMDDTHHMM@0@DBZH.h5`). The source keeps using the bucket that last served data and moves on to the next one only when every look-back slot is missing (404, or 403 from a bucket that hides missing keys), the server returns a 5xx error or the request fails at the network level, logging a line only when the active bucket changes. The second default entry is the ECMWF-hosted backup that EUMETNET switches Open Radar Data to while the Cloudferro bucket is unavailable.

| | |
|---|---|
| **Default** | `["https://s3.waw3-1.cloudferro.com/openradar-24h", "https://object-store.os-api.cci1.ecmwf.int/openradar-24h-backup"]` |
| **Type** | list of strings |

**Example:**
```bash
LIBREWXR_OPERA_BUCKET_URLS='["https://s3.waw3-1.cloudferro.com/openradar-24h", "https://object-store.os-api.cci1.ecmwf.int/openradar-24h-backup"]'
```

### `LIBREWXR_OPERA_BASE_URL`

Legacy host-only setting for the primary OPERA bucket; the bucket path `/openradar-24h` is appended. When set and `LIBREWXR_OPERA_BUCKET_URLS` is not, it replaces the first entry of the bucket list (`<base>/openradar-24h`) and the ECMWF backup stays second. Ignored when `LIBREWXR_OPERA_BUCKET_URLS` is set.

| | |
|---|---|
| **Default** | `https://s3.waw3-1.cloudferro.com` |
| **Type** | string |

### `LIBREWXR_MARN_BASE_URL`

Base URL for the MARN/SNET (El Salvador) radar bucket on Google Cloud Storage. The source reads the `radar-images-sv` bucket anonymously under this host. Only used when `SVCOMP` or the `CENTRAL_AMERICA` group is in `LIBREWXR_ENABLED_REGIONS`.

| | |
|---|---|
| **Default** | `https://storage.googleapis.com` |
| **Type** | string |

### `LIBREWXR_CWA_BASE_URL`

Base URL for the Taiwan CWA QPESUMS composite bucket on AWS S3 (`cwaopendata` in `ap-northeast-1`). The source reads archive XML keys at `/history/Observation/{YYYYMMDDHHMM}compref_mosaic.xml` (no separator dot between the timestamp and the product name). Only used when `TWCOMP` or the `TAIWAN` group is in `LIBREWXR_ENABLED_REGIONS`.

| | |
|---|---|
| **Default** | `https://cwaopendata.s3.ap-northeast-1.amazonaws.com` |
| **Type** | string |

### Japan: JMA HRPN

#### `LIBREWXR_JMA_ENABLED`

JMA HRPN radar toggle; false drops JPCOMP from the ALL and JAPAN groups.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

#### `LIBREWXR_JMA_BASE_URL`

Base URL for the JMA HRPN public tile pyramid. The source fetches and stitches the 10-stop-palette PNG tiles under the `nowc` data tree anonymously (JMA Public Data License v1.0; attribution required).

| | |
|---|---|
| **Default** | `https://www.jma.go.jp/bosai/jmatile/data/nowc` |
| **Type** | string |

#### `LIBREWXR_JMA_ZOOM`

HRPN tile zoom; even values only (z=8 matches JPCOMP's ~1.4 km grid; z=7 or z=9 produce all-empty frames).

| | |
|---|---|
| **Default** | `8` |
| **Type** | integer |

### `LIBREWXR_MMD_BASE_URL`

Base URL for the MET Malaysia radar composite endpoint. The animated GIF at `{base}/static/images/radar-latest.gif` carries 6 frames at 10-min cadence (~60 min of backfill per fetch). CC-BY-4.0 — attribution required. Only used when `MYPENINSULAR`, `MYEAST`, or the `SOUTHEAST_ASIA` group is in `LIBREWXR_ENABLED_REGIONS`.

| | |
|---|---|
| **Default** | `https://api.met.gov.my` |
| **Type** | string |

### `LIBREWXR_MMD_ENABLED`

Master toggle for the MET Malaysia source. When `false`, drops `MYPENINSULAR` and `MYEAST` from the active region set even if a group alias (`SOUTHEAST_ASIA`, `ALL`) would otherwise pull them in.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

### `LIBREWXR_MMD_PUBLISH_LAG_SEC`

MET publishes each 10-min slot ~11 minutes after its real data time, so the newest frame on the server is up to ~10 min stale. The decoder therefore labels the newest GIF frame at the current wall-clock 10-min slot so the renderer's "current" slot is always populated; `mmd_publish_lag_sec` acts as a stale-content ceiling — a response whose `Last-Modified` is further behind wall clock than this is treated as legitimately old data, not relabelled forward.

| | |
|---|---|
| **Default** | `600` |
| **Type** | integer (seconds) |

### `LIBREWXR_PAGASA_BASE_URL`

Base URL for the PAGASA PANAHON radar API. The JSON timeline endpoint at `{base}/api/v1/radar/timeline?sublayer=mosaic-reflectivity` returns 9 frames at 10-min cadence with explicit UTC `observed_at_unix` timestamps, plus `tile_version` and the reflectivity `colormap`/`scale.max` the source decodes with. The image endpoint at `{base}/api/v1/radar-data-image?sublayer=mosaic-reflectivity&t={observed_at_unix}&mode=dbz&size=2048&v={tile_version}` serves the matching 2048×2048 RGBA PNGs; a response-provided 14-stop 0-80 dBZ palette is authoritative, with a verbatim fallback table shipping in the source. While the upstream radar renderer is unavailable the image endpoint returns HTTP 200 with a 1×1 placeholder PNG, which the source's size guard skips as a failed frame. Public domain per Philippine IP code RA 8293 §176. Only used when `PHCOMP` or the `SOUTHEAST_ASIA` group is in `LIBREWXR_ENABLED_REGIONS`.

| | |
|---|---|
| **Default** | `https://panahon.gov.ph` |
| **Type** | string |

### `LIBREWXR_PAGASA_ENABLED`

Master toggle for the PAGASA Philippines source. When `false`, drops `PHCOMP` from the active region set even if a group alias (`SOUTHEAST_ASIA`, `ALL`) would otherwise pull it in.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

### `LIBREWXR_IMS_BASE_URL`

Base URL for the IMS (Israel Meteorological Service) radar endpoints. The listing JSON at `{base}/he/radar_satellite` returns ~2 h of Bet Dagan frames at 5-min cadence plus the legend; each frame is a 940×940 palette PNG fetched from the file path the listing gives. Anonymous, no API key. IMS site-wide terms of use — attribution required. Only used when `ILCOMP` or the `MIDDLE_EAST` group is in `LIBREWXR_ENABLED_REGIONS`.

| | |
|---|---|
| **Default** | `https://ims.gov.il` |
| **Type** | string |

### `LIBREWXR_IMS_ENABLED`

Master toggle for the IMS Israel source. When `false`, drops `ILCOMP` from the active region set even if a group alias (`MIDDLE_EAST`, `ALL`) would otherwise pull it in.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

### `LIBREWXR_IMS_PUBLISH_LAG_SEC`

IMS publishes each 5-min frame up to ~20 minutes after its scan time. The source therefore labels the newest listed frame at the current wall-clock 5-min slot (the same relabel as `LIBREWXR_MMD_PUBLISH_LAG_SEC`) so the newest slot is populated; this setting is the ceiling — a newest frame older than this is treated as legitimately old data, not relabelled forward. The region is then left empty for that slot (IMS opts out of carry-forward) and RRQPE fills the area.

| | |
|---|---|
| **Default** | `1200` |
| **Type** | integer (seconds) |

### `LIBREWXR_DPC_BASE_URL`

Base URL for the DPC Italian national radar composite REST API. The source hits `{base}/findLastProductByType?type=VMI` for the latest timestamp, then `POST {base}/downloadProduct` for a 300–900 s pre-signed S3 URL. Anonymous, no API key. **CC-BY-SA 4.0** — attribution "Radar-DPC" required and derivative tiles inherit the share-alike clause. Only used when `ITCOMP` or the `EUROPE` group is in `LIBREWXR_ENABLED_REGIONS`.

| | |
|---|---|
| **Default** | `https://radar-api.protezionecivile.it` |
| **Type** | string |

### `LIBREWXR_DPC_ENABLED`

Master toggle for the DPC Italy source. When `false`, drops `ITCOMP` from the active region set even if the `EUROPE` group alias or `ALL` would otherwise pull it in. OPERA continues to cover the rest of Europe — note that with DPC disabled, the layer over Italian airspace will be edge-of-range data from neighbouring countries' radars rather than native Italian data.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

---

## Regions

### `LIBREWXR_ENABLED_REGIONS`

Which radar regions to fetch and serve. Accepts group aliases, individual region codes, or comma-separated combinations.

| | |
|---|---|
| **Default** | `ALL` |
| **Type** | string |

**Group aliases:**

| Group | Expands to | Description |
|-------|-----------|-------------|
| `CONUS` | `USCOMP` | Continental US only (lightest option) |
| `US` | `USCOMP`, `AKCOMP`, `HICOMP`, `PRCOMP`, `GUCOMP` | All US regions |
| `CANADA` | `CACOMP` | Canada |
| `CENTRAL_AMERICA` | `SVCOMP` | El Salvador + W. Honduras + S. Guatemala + offshore Pacific |
| `EUROPE` | `ITCOMP`, `OPERA` | DPC Italian national composite (24 radars) + OPERA pan-European composite (184 radars, 27 countries). ITCOMP wins precedence over OPERA where it covers — Italy is not in the EUMETNET OPERA station list. |
| `SOUTHEAST_ASIA` | `MYPENINSULAR`, `MYEAST`, `PHCOMP` | Peninsular Malaysia + N. Sumatra + all of Borneo + Brunei + Singapore (MET Malaysia 12-radar composite) + the Philippines (PAGASA PANAHON 9-radar mosaic) |
| `TAIWAN` | `TWCOMP` | Taiwan + W. Pacific buffer (CWA QPESUMS 7-radar composite) |
| `JAPAN` | `JPCOMP` | Japan (JMA HRPN analysis-leg composite) |
| `MIDDLE_EAST` | `ILCOMP` | Israel and its surroundings (IMS Bet Dagan C-band radar) |
| `ALL` | All of the above (the global RRQPE band is handled separately — see `LIBREWXR_RRQPE_ENABLED`) | Every available region |

**Individual regions:**

| Region | Area | Source | Grid Size | Resolution | RAM / Frame |
|--------|------|--------|-----------|------------|-------------|
| `USCOMP` | Continental US | NCEP MRMS (IEM fallback) | 12200 x 5400 | 0.005° (~500m) | ~63 MB |
| `AKCOMP` | Alaska | NCEP MRMS (IEM fallback) | 4000 x 1550 | 0.01° (~1km) | ~6 MB |
| `HICOMP` | Hawaii | NCEP MRMS (IEM fallback) | 2000 x 1800 | 0.005° (~500m) | ~3.4 MB |
| `PRCOMP` | Puerto Rico | NCEP MRMS (IEM fallback) | 1000 x 1000 | 0.01° (~1km) | ~1 MB |
| `GUCOMP` | Guam | NCEP MRMS (IEM fallback) | 1000 x 1000 | 0.0085° (~850m) | ~1 MB |
| `CACOMP` | Canada | MSC GeoMet (MRMS blending) | 3560 x 1720 | 0.025° (~2.5km) | ~6 MB |
| `SVCOMP` | El Salvador + neighbours | MARN/SNET (San Andrés, 120 km) | 409 x 342 | 0.00926° (~1km) | <1 MB |
| `OPERA` | Europe | EUMETNET OPERA (MeteoGate S3) | 3800 x 4400 | 1km (LAEA) | ~16 MB |
| `ITCOMP` | Italy | DPC (Radar-DPC v2 REST API) | 1200 x 1400 | 1km (tmerc) | ~7 MB |
| `TWCOMP` | Taiwan + W. Pacific | CWA QPESUMS (cwaopendata S3) | 921 x 881 | 0.0125° (~1.4km) | ~3 MB |
| `JPCOMP` | Japan (JMA HRPN analysis-leg composite) | JMA HRPN (jmatile nowc tile pyramid) | 2160 x 1920 | 0.0125° (~1.4 km) | ~4 MB |
| `MYPENINSULAR` | Peninsular Malaysia + N. Sumatra | MET Malaysia (12-radar composite) | 424 x 551 | 0.022° lon / 0.019° lat (~2.5km) | <1 MB |
| `MYEAST` | East Malaysia (Borneo) + Brunei | MET Malaysia (12-radar composite) | 640 x 570 | 0.022° lon / 0.019° lat (~2.5km) | <1 MB |
| `PHCOMP` | Philippines (Luzon, Visayas, Mindanao) | PAGASA PANAHON (9-radar mosaic) | 2048 x 2048 | 0.0069° lon / 0.0091° lat (~770m) | ~4 MB |
| `ILCOMP` | Israel + surroundings | IMS (Bet Dagan C-band radar) | 940 x 940 | 0.0065° lon / 0.0054° lat (~600m) | ~1 MB |
| `RRQPE` | Global 60S-70N band, all longitudes (always-on) | NOAA Enterprise Rain Rate GLB-5 (satellite-derived observed precip; the compositor's coarsest tier, filling only pixels no finer radar region claims) | 9000 x 3250 | 0.04° (~4.4km) | ~29 MB |

**Examples:**
```bash
LIBREWXR_ENABLED_REGIONS=CONUS            # Continental US only
LIBREWXR_ENABLED_REGIONS=US               # All US regions
LIBREWXR_ENABLED_REGIONS=EUROPE           # Europe only
LIBREWXR_ENABLED_REGIONS=CANADA           # Canada only
LIBREWXR_ENABLED_REGIONS=CONUS,EUROPE     # Continental US + Europe
LIBREWXR_ENABLED_REGIONS=US,CANADA        # US + Canada
LIBREWXR_ENABLED_REGIONS=ALL              # Everything
```

---

## Tile Rendering

### `LIBREWXR_MAX_ZOOM`

Maximum tile zoom level. Higher values allow more detail when zoomed in but use more memory for cached tiles. 12 is the maximum supported by the source data resolution.

| | |
|---|---|
| **Default** | `12` |
| **Type** | integer |
| **Range** | 0 - 12 (advisory — 12 is the source-data maximum; the API accepts higher values if you raise it, but tiles show no finer detail) |

### `LIBREWXR_SMOOTH_RADIUS`

Baseline Gaussian blur radius applied when smoothing is enabled in the tile URL (`smooth=1`). The renderer auto-scales this up at high zoom on coarse sources (OPERA's 2 km LAEA grid, MRMS, MMD, etc.) by measuring how many tile pixels each region pixel covers — so this value is the floor for fine sources at low zoom, not the cap. Set to 0 to disable smoothing entirely, even when clients request it.

| | |
|---|---|
| **Default** | `1.0` |
| **Type** | float |

**Recommended range:** 2.0 - 4.0. Rain Viewer used approximately 3.0.

### `LIBREWXR_NOISE_FLOOR_DBZ`

Minimum dBZ value to display. Pixels below this threshold are made transparent. Filters out ground clutter, anomalous propagation, and weak noise.

For reference on the dBZ scale:
- 5 dBZ = barely detectable
- 10 dBZ = very light precipitation
- 20 dBZ = light rain

| | |
|---|---|
| **Default** | `10.0` |
| **Type** | float |

Set to `-32` to disable and show everything.

### `LIBREWXR_DESPECKLE_MIN_NEIGHBORS`

Speckle filter strength. A pixel is removed if it has fewer than this many non-zero neighbors (out of 8 surrounding pixels). Removes isolated radar artifacts and ground clutter.

| | |
|---|---|
| **Default** | `3` |
| **Type** | integer |
| **Range** | 0 - 8 |

- `0` = disabled
- `2` = light filtering
- `3` = moderate (recommended)
- `4+` = aggressive (may remove edges of real precipitation)

### `LIBREWXR_WEBP_QUALITY`

WebP encoding quality for tiles requested in `.webp` format. Does not affect PNG tiles.

| | |
|---|---|
| **Default** | `100` |
| **Type** | integer |
| **Range** | 1 - 100 |

- `100` = lossless (default; best quality, larger files)
- `1-99` = lossy at that quality (e.g. `65` is roughly 4x smaller than lossless but visibly softens saturated radar colors)

The lossless path uses libwebp's fast `method=1` preset: sizes stay within ~1% of max-effort lossless while encoding is 1.5-4x faster.

PNG tiles are encoded adaptively and losslessly: when a tile's final pixels contain at most 256 unique RGBA colors (typical for unsmoothed radar tiles), the encoder builds an exact 8-bit palette from those colors and writes a palette (P-mode) PNG with a `tRNS` chunk carrying full 8-bit alpha; otherwise it writes a plain 32-bit RGBA PNG. No configuration knob is needed — the encoder selects the smaller representation automatically, and both paths reproduce the input pixels bit-for-bit.

### `LIBREWXR_COLOR_SCHEMES_FILE`

Override the built-in color table with an external `color_table.csv`-shaped file. The value is either a local filesystem path or an `http(s)` URL (a GitHub Gist raw link works well for sharing a palette). Empty (the default) serves the packaged built-in table. `file://` URLs are rejected - plain paths only - so what a value means never depends on URL parsing.

The resolved file is the **complete truth** for the scheme set, not a merge over the built-ins: scheme names come from the CSV header and scheme IDs follow column order (`0..N-1`). ID 255 stays the reserved, synthesized "Raw" grayscale scheme and is never named in the header. Format contract:

- one header row (the first cell is decorative; the remaining cells are the scheme names) plus exactly 256 data rows - rows 0-127 are the rain block, rows 128-255 the snow block;
- cells are `#RRGGBBAA`;
- 1-255 scheme columns with unique, non-empty names;
- a 2 MiB size cap.

Resolution is **pipeline-owned**. The data pipeline resolves and strictly validates the source once per fetch cycle, publishes the adopted bytes as a shared artifact under the cache dir, and advertises them in a `palette` section of `state.json`; render workers apply the palette through their existing state poll. Hot reload therefore needs no backend restart - it rides the fetch cadence (`LIBREWXR_FETCH_INTERVAL`). With `LIBREWXR_CACHE_DIR` unset the last-good artifact lives in the per-host tempdir and does not survive a wipe.

Fallback ladder: fresh external fetch -> last-good artifact under the cache dir -> packaged built-ins. A malformed or unreachable source logs a warning and keeps whatever is currently being served - adoption is all-or-nothing, never partial.

Cache behaviour: the applied palette version is fingerprinted into the present-stage tile-cache and shared-tile-store keys, so a palette change can never serve old colors under a reachable key; the geometry cache is unaffected thanks to the compute/present split. Clients may still hold previously fetched tiles until those expire per `Cache-Control` (up to 7200 s for historical frames), so a palette edit reaches a given client on its next refetch.

In a split deployment the source resolves on the **pipeline** host; render hosts need only the same shared cache dir. Absolute paths are recommended - a relative path resolves against the pipeline's working directory. In Docker, a local path must exist inside the pipeline container - bind-mount the file via a gitignored `docker-compose.override.yml` and point the variable at the in-container path; an http(s) URL needs nothing.

`/health` reports the active palette in an additive `color_schemes` section (`version`, `source`, `fetched_at`, `last_status`).

| | |
|---|---|
| **Default** | empty (packaged built-in color table) |
| **Type** | string (local path or `http(s)` URL) |

### `LIBREWXR_TILE_CACHE_MB`

Maximum tile cache size in megabytes, **per worker**. The cache stores pre-presentation `TileGeometry` records — uint8 pixel values plus an optional snow mask — keyed on `(timestamp, z, x, y, tile_size, smooth, snow)`. Color scheme, output format, and arrow style are applied per request in the cheap `present_tile` step, so one cached entry serves every variant of a given viewport. Oldest entries are evicted when this byte limit is reached.

Higher values mean faster tile serving for repeat requests; lower values save RAM. The default is 128 MB per worker (200 MB in the legacy-single profile). At a 512² tile size each geometry entry is ~256 KB, so 200 MB holds ~800 viewport geometries.

The tile cache holds two kinds of entries: computed `TileGeometry` records (the expensive per-tile compositing result) and cached encoded tile bytes (rendered tiles kept for HTTP ETag reuse so repeat requests skip re-encoding — covering present, overlay, and lat/lon-window renders, with `/health` reporting each kind's count and bytes separately via `geometry_entries`, `present_entries`, `overlay_entries`, `window_entries`, and `satellite_entries`). Both share this single byte budget, and the half that overflows the byte cap is evicted via LRU when the cache is full. There is no separate config knob for the encoded-byte cache.

| | |
|---|---|
| **Default** | `128` (multi) / `200` (legacy-single) — set 0 or unset to use the profile default |
| **Type** | integer |
| **Unit** | megabytes |

### `LIBREWXR_COORD_CACHE_SIZE`

Maximum entries per coordinate LRU cache, **per worker**. Controls how many tile-coordinate mappings are kept in memory. There are 6 internal coordinate caches, and each entry is 0.5-2 MB depending on tile size.

These caches are the largest RAM consumer after frame data. Reducing this saves significant RAM at the cost of occasional recomputation (~5-20 ms per cache miss). The default is 512 per worker (2048 in the legacy-single profile).

| | |
|---|---|
| **Default** | `512` (multi) / `2048` (legacy-single) — set 0 or unset to use the profile default |
| **Type** | integer |

### `LIBREWXR_COORD_STORE_ENABLED`

Master switch for the shared on-disk coordinate store (`data/coord_store.py`). When enabled, the six cached tile-coordinate functions in `tiles/coordinates.py` publish their computed arrays to a shared store under `LIBREWXR_CACHE_DIR` and read them back as read-only memmaps, so multi-worker deployments compute each array once globally instead of once per render worker. When `false`, the per-worker in-process coordinate LRU caches are used exactly as before the store existed.

Best-effort: any store failure (unwritable cache dir, corrupt files, version mismatch) is logged once and falls back to the in-process compute path — the store is never a single point of failure. Requires `LIBREWXR_CACHE_DIR`; the store disables itself when the cache dir is unset.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

### `LIBREWXR_COORD_STORE_MB`

Size cap of the shared on-disk coordinate store, in megabytes. The cap is **soft**: the store is pruned once per fetch cycle by the pipeline process (in the pipeline's cycle-complete callback, debounced ~5 s), so it can briefly overshoot between prunes.

The default is 8192 MB (4096 MB in the legacy-single profile). The budget is **shared by ALL render workers** — every worker reads the same on-disk store, so the 8192 MB default covers the combined warm set rather than 8192 MB per worker. Settable via `.env` like any knob; a restart applies the change. Requires `LIBREWXR_CACHE_DIR`; the store disables itself when the cache dir is unset.

| | |
|---|---|
| **Default** | `8192` (multi) / `4096` (legacy-single) — set 0 or unset to use the profile default |
| **Type** | integer |
| **Unit** | megabytes |

### `LIBREWXR_RENDER_THREADS`

Per-render-worker thread pool size for the geometry compute work: region sampling, multi-region compositing, NWP fill / blend, and blur. Each render worker runs its own pool; too small and cold-tile bursts queue, too large and N workers oversubscribe the host. The legacy `LIBREWXR_WARMER_THREADS` name is still accepted as an alias.

| | |
|---|---|
| **Default** | `4` (multi) / `0` = auto, resolved to one fewer than the available cores (legacy-single) — set 0 or unset to use the profile default |
| **Type** | integer |

There is no separate tile-warming pool: the `TileWarmer` was removed, and the empty-tile fast path (`tile_requests.fast_path` in `/health`) plus per-worker LRU caches cover the cold-render case.

### `LIBREWXR_WARM_COORD_ZOOM`

Pre-warm coordinate caches up to this zoom level at startup, as a **background task**: the server starts accepting requests immediately and the warm proceeds alongside serving, so a slow warm on cold storage (ZFS/HDD) never blocks boot. Coordinate caches store tile-to-region pixel index mappings; warming them eliminates cold-start latency from trigonometric projections. Coordinate wrappers handle unwarmed entries gracefully — they compute on demand and publish to the shared on-disk coord store — so lazy loading is always safe.

| | |
|---|---|
| **Default** | `0` (profile default: no eager warm in multi / `4` in the legacy-single profile) |
| **Type** | integer |

Resolution:

- `0` (or unset) — use the profile default: multi render workers do no eager warm at all, building their coordinate caches lazily on first request; the legacy-single profile warms up to zoom 4 in the background.
- Negative (e.g. `-1`) — disable the warm entirely.
- Positive — force that zoom regardless of profile (e.g. `4` re-enables a background warm in multi).

Each zoom level adds ~4x the tiles of the previous (zoom 6 = ~5,500 tiles).

> **Note:** this changes the meaning of `0` relative to earlier releases — `0` previously meant "disabled"; it now means "use the profile default". Use a negative value to disable.

---

## Deployment Mode, Workers, and Memory

### `COMPOSE_PROFILES` / `LIBREWXR_MODE`

The one-process deployment shape was removed; LibreWXR always runs the multi architecture (a data pipeline plus N render workers). Both names resolve to the same `mode` setting, which always resolves to `multi`; `LIBREWXR_MODE` takes precedence when both are set. Docker Compose reads `COMPOSE_PROFILES` natively to pick which services start, and the app reads it as a fallback so docker users only set one env var.

| | |
|---|---|
| **Default** | `multi` |
| **Type** | `multi` (or a legacy `single` alias) |

A legacy `single` token - `COMPOSE_PROFILES=single` or `LIBREWXR_MODE=single` - selects the "legacy-single" defaults profile (1 render worker + legacy cache sizes) and logs a startup warning. It does not change the architecture. See [docs/single-mode-migration.md](single-mode-migration.md).

`LIBREWXR_WORKERS`, `LIBREWXR_TILE_CACHE_MB`, `LIBREWXR_COORD_CACHE_SIZE`, `LIBREWXR_COORD_STORE_MB`, `LIBREWXR_WARM_COORD_ZOOM`, and `LIBREWXR_RENDER_THREADS` all pick profile-appropriate defaults from this setting when left at `0` (or unset).

A companion flag, `LIBREWXR_LEGACY_SINGLE`, is set automatically when the removed `single` token is detected; it is internal and not intended for direct configuration.

### `LIBREWXR_IMAGE_TAG`

Tag of the published image that Docker Compose pulls from `ghcr.io/joshuakimsey/librewxr`; an image publishes there for every release, and `docker compose pull` plus `docker compose up -d` use this tag. Compose interpolation only - the application never reads it (`config.py` does not see it), and `.env.example` ships it as a commented line.

| | |
|---|---|
| **Default** | `latest` (the compose fallback) |
| **Type** | string (an exact release tag to pin, `latest`, or a `sha-*` CI build tag) |

Pinning a release keeps `docker compose pull` from advancing to a newer image until you choose to upgrade. When you build from a checkout, the same tag is applied to the locally built image.

### `LIBREWXR_WORKERS`

Number of uvicorn render-worker processes. The default is 16 (sized for a multi-core rack); the legacy-single profile defaults to 1.

| | |
|---|---|
| **Default** | `16` (multi) / `1` (legacy-single) — set 0 or unset to use the profile default |
| **Type** | integer |

Render workers share radar/NWP/satellite state via memmap snapshots written by the pipeline process. Scale workers across many cores without the per-worker data RAM cost — total RSS ≈ workers × (interpreter ~80 MB + tile cache + coord cache) + a single shared page-cache backing the memmap. Recommended: 8-32 workers depending on rack size; 1-2 for a small box.

When `main.py` auto-spawns the pipeline (bare-metal `python -m librewxr.main` without `LIBREWXR_WORKERS` set), it defaults to 1 render worker.

### `LIBREWXR_MEMORY_LIMIT_MB`

Memory limit in MB for the memory pressure monitor. The monitor checks the container's cgroup usage against this limit using the kernel-irreclaimable share as the decision metric: `anon + shmem` on cgroup v2 (from `memory.stat`), `rss + shmem` on cgroup v1, falling back to the raw usage file (`memory.current` / `memory.usage_in_bytes`) when the stat file can't be parsed, and finally to the worker's own RSS outside containers. Clean file-backed page cache is excluded from the decision metric because in multi mode all render workers memmap the same snapshot files — those pages are shared, clean, and kernel-reclaimable, so they are not actionable pressure (tmpfs-backed cache dirs stay counted via `shmem`). Thresholds: at ~85% it logs an elevated-usage info line; at ~90% each worker evicts half its tile cache and runs `malloc_trim(0)` to return freed pages to the OS; at ~95% the tile and coordinate caches are cleared entirely. Each worker applies a small fixed random offset to its thresholds (warn ±1 percentage point, evict ±2) so workers in a shared cgroup don't trip in lock-step, and an eviction level only acts after two consecutive checks above it; each action tier writes one WARNING to the log file on its first firing of a pressure episode (repeats log at INFO), re-arming only after usage falls back below the warn band, and the warn band itself logs an info line on every check while in it. In multi mode every worker reads the same cgroup figure, so the thresholds fire across all workers in the same check window — the cache evictions add up to a container-wide drop.

| | |
|---|---|
| **Default** | `0` (auto-detect) |
| **Type** | integer |
| **Unit** | megabytes |

When set to `0`, the limit is auto-detected from Docker/cgroup limits or falls back to system RAM.

### `LIBREWXR_MEMORY_PRESSURE_CHECK_INTERVAL`

Seconds between memory pressure checks.

| | |
|---|---|
| **Default** | `30` |
| **Type** | integer |
| **Unit** | seconds |

### `LIBREWXR_SHARED_TILE_STORE_MB`

Budget, in megabytes, of the shared on-disk store of **encoded** tile bytes under `LIBREWXR_CACHE_DIR` (`tiles_shared/`). Render workers publish their freshly-encoded plain past-frame tiles here and read back bytes published by any other worker — one encode serves the whole fleet — instead of each worker redundantly colorizing and encoding the same viewport.

Semantics: unset (`None`) = auto, which resolves to **2048 MB**; `0` or any negative value disables the store entirely; a positive value sets the MB budget explicitly. Content-versioned keys (the frame's content version is folded into each key) make stale entries unreachable between fetch cycles. Correctness invalidation runs in each render worker's state poll; **budget pruning is owned by the pipeline process**, once per fetch cycle (in network-split mode the per-host snapshot puller owns it). Requires `LIBREWXR_CACHE_DIR` (a shared volume).

| | |
|---|---|
| **Default** | unset (auto: `2048`) |
| **Type** | integer (or unset) |
| **Unit** | megabytes |

### Docker memory limits

The compose file caps each container using these env vars (not LIBREWXR_* settings — they're consumed by `deploy.resources.limits` in the YAML directly).

| Var | Default | Container |
|---|---|---|
| `LIBREWXR_PIPELINE_MEMORY` | `12G` | pipeline |
| `LIBREWXR_RENDER_MEMORY` | `18G` | renderer |

Production observation on an 80-core / 32 GB rack (32 render workers): ~16 GB total RSS settled across both containers under continuous traffic.

---

## Deployment Architecture (Pipeline + Render Workers)

This is THE LibreWXR architecture: a data pipeline process plus N tile-server worker processes alongside it, all sharing `LIBREWXR_CACHE_DIR` via memmap files + a single `state.json` snapshot. It bypasses Python's GIL on the tile-render path so a rack's full core count can actually do work, and keeps a fetch crash from taking the tile server down.

Docker Compose starts both services with `COMPOSE_PROFILES=multi`, running the published `ghcr.io/joshuakimsey/librewxr` image pulled with `docker compose pull` then started with `docker compose up -d` (a locally built image instead when you run from a checkout with `docker compose up -d --build`). To run the two processes manually:
   ```bash
   python -m librewxr.data_pipeline                       # pipeline (fetcher)
   LIBREWXR_RENDER_ONLY=1 python -m librewxr.main         # dedicated render server
   ```

Bare metal, `python -m librewxr.main` with no `LIBREWXR_RENDER_ONLY` auto-spawns the pipeline as a child process and serves as a render worker, so a single command still works. `LIBREWXR_RENDER_ONLY=1` is only for dedicated render workers that read an already-running pipeline's snapshot (the Docker renderer service sets it).

### `LIBREWXR_RENDER_ONLY`

When `true` (or `1`), the worker skips fetcher / NWP grid / satellite / nowcast initialization entirely. It only memory-maps the snapshot the pipeline writes and renders tiles from it. When unset, `main.py` auto-spawns the pipeline as a child process.

| | |
|---|---|
| **Default** | `false` |
| **Type** | boolean |

### `LIBREWXR_STATE_POLL_INTERVAL`

Seconds between `state.json` mtime polls in render-only mode. The pipeline rewrites `state.json` once per `LIBREWXR_FETCH_INTERVAL` (default 600 s), so 1 s polls are responsive without burning CPU.

| | |
|---|---|
| **Default** | `1.0` |
| **Type** | float |
| **Unit** | seconds |

### `LIBREWXR_STATE_WAIT_TIMEOUT`

Seconds for render workers to wait for the first `state.json` on cold start before failing loudly. `0` = wait forever.

| | |
|---|---|
| **Default** | `300` |
| **Type** | float |
| **Unit** | seconds |

### `LIBREWXR_WORKER_HEALTHCHECK_TIMEOUT`

Seconds uvicorn's master process waits for a worker healthcheck ping before killing and respawning the worker (applies whenever `LIBREWXR_WORKERS` > 1). Render workers can stall well past the default when they page-fault freshly written memmap frame files off a slow backing disk while holding the GIL; raising this to 30 s lets a stalled worker recover instead of being SIGKILLed. `0` = uvicorn's built-in default (5 s).

| | |
|---|---|
| **Default** | `30` |
| **Type** | integer |
| **Unit** | seconds |

### `LIBREWXR_PAGECACHE_PRIME_ENABLED`

When `true` (default), the data pipeline primes freshly written memmap frame files (radar, NWP, satellite, nowcast, precip-mask) into the host page cache after each fetch cycle via `posix_fadvise(WILLNEED)`. The host page cache is shared between the pipeline and renderer containers, so render workers serve those frames without cold page faults on slow backing disks. Consumed only by the pipeline process.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

---

## ECMWF IFS Global Coverage

LibreWXR uses ECMWF IFS 9 km global data from [Open-Meteo](https://open-meteo.com/) S3 as the terminal model of its NWP chain. IFS provides:

- Model precipitation everywhere the regional NWP chain doesn't reach — for past frames that means poleward of the RRQPE band, the 2-degree fringe excluded by RRQPE's coverage polygon (68-70N, -60 to -58S), and wherever RRQPE declines (missed scans / stale store); within the band, past/current frames come from the always-on observed radar region NOAA RRQPE (below)
- Per-pixel snow/rain classification
- The model side of the nowcast blend tail (RRQPE joins nowcast extrapolation like any radar region)

### `LIBREWXR_ECMWF_ENABLED`

Disable ECMWF IFS entirely. Useful only for isolating regional NWP layers during debugging — the always-on observed radar region RRQPE (see below) still renders the 60S-70N band, so only pixels poleward of the band or in the fringe excluded by RRQPE's coverage polygon will then simply show zero precipitation.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

### `LIBREWXR_ECMWF_S3_BUCKET`

S3 bucket name for Open-Meteo ECMWF data.

| | |
|---|---|
| **Default** | `openmeteo` |
| **Type** | string |

### `LIBREWXR_ECMWF_S3_REGION`

AWS region of the Open-Meteo S3 bucket.

| | |
|---|---|
| **Default** | `us-west-2` |
| **Type** | string |

### `LIBREWXR_ECMWF_S3_PREFIX`

S3 key prefix for ECMWF IFS data.

| | |
|---|---|
| **Default** | `data_spatial/ecmwf_ifs` |
| **Type** | string |

### `LIBREWXR_ECMWF_SNOW_RATIO_THRESHOLD`

Snowfall fraction threshold for per-pixel snow/rain classification. When the snow-to-total precipitation ratio exceeds this value, the pixel is classified as snow and rendered with the snow color palette (when `snow=1` in the tile URL).

| | |
|---|---|
| **Default** | `0.5` |
| **Type** | float |
| **Range** | 0.0 - 1.0 |

### `LIBREWXR_ECMWF_MAX_TIMESTEPS`

Number of ECMWF IFS hourly timesteps to fetch for global precipitation animation.

| | |
|---|---|
| **Default** | `0` (auto) |
| **Type** | integer |

When set to `0` (recommended), the count is derived automatically from `LIBREWXR_MAX_FRAMES` + nowcast frames so the IFS animation covers the same time window as radar. The automatic derivation counts the nowcast frames' term only when nowcasting is enabled, and adds 2 extra hourly buckets so `now` landing between two IFS marks still has neighbors to interpolate from.

### `LIBREWXR_ECMWF_INTERPOLATION`

Enable optical flow interpolation of ECMWF IFS hourly data to 10-minute frames. Uses dense motion vectors (OpenCV Farneback) to animate precipitation movement between IFS hours, so the global IFS layer animates smoothly like real radar data instead of jumping hour-to-hour.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

Adds ~130 MB RAM for synthetic frames and ~5-10 seconds of compute per IFS fetch cycle.

### Global: NOAA RRQPE

NOAA's Enterprise Rain Rate (RRQPE) GLB-5 blend is ingested as a single coarse global **radar** region (lat 60°S-70°N, all longitudes): satellite-derived **observed** precipitation on a global 0.02° grid, block-averaged to 0.04° at the default downsample, consumed from the anonymous NOAA Open Data bucket `noaa-enterprise-rainrate-pds`. It sorts **last** in the multi-region compositor — the bottom tier that fills only pixels no finer radar region claims, so it never overwrites a Doppler composite's authoritative "no echo" zeros. Because it is observations rather than model output it only ever answers for past / observed frame times; it joins radar nowcast extrapolation and blend-weight fade like any other region, the fetcher's carry-forward covers late scans, and the region is **always-on** — it keeps fetching and rendering even when `LIBREWXR_ENABLED_REGIONS` is a narrow group.

It is an IR-based satellite **estimate**, not a measurement: it underestimates warm / stratiform rain, is unreliable over snow and ice surfaces, and only covers the 60°S-70°N geostationary ring. Scans publish on a 10-min cadence with ~17-min median latency.

Data is distributed under the NOAA Open Data Dissemination (NODD) program. Attribution is requested: "Precipitation data from NOAA Enterprise Rain Rate (RRQPE)". No endorsement by NOAA is implied, and don't present modified data as unaltered NOAA data. Blend inputs include JMA Himawari-9 and EUMETSAT Meteosat-9/10; courtesy attribution to the contributing agencies is appreciated but not required.

#### `LIBREWXR_RRQPE_ENABLED`

Master switch for the RRQPE layer.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

#### `LIBREWXR_RRQPE_BASE_URL`

S3 bucket for the NOAA Enterprise Rain Rate GLB-5 files.

| | |
|---|---|
| **Default** | `https://noaa-enterprise-rainrate-pds.s3.amazonaws.com` |
| **Type** | string |

#### `LIBREWXR_RRQPE_PUBLISH_DELAY_MINUTES`

How long after a 10-min scan start the file is considered safely published. The fetch window ends at `now - publish_delay`, so not-yet-published slots are never requested; a missed scan simply has no key in its hour directory and is skipped.

| | |
|---|---|
| **Default** | `15` |
| **Type** | integer |
| **Unit** | minutes |

#### `LIBREWXR_RRQPE_DBZ_OFFSET`

dBZ calibration shift applied after Z-R conversion of RRQPE rain rates (Marshall-Palmer 200·R^1.6). Provisional display calibration: with the `scale_factor` double-unpack decode bug fixed (Oct 2026), a single-scene comparison against MRMS MergedReflectivityQCComposite (Great Lakes / New York, 2026-10-16 10:00Z) left RRQPE ~13 dB hot at zero offset, so the default shifts it down. Recalibrate against MRMS/OPERA across multiple scenes before treating this as settled.

| | |
|---|---|
| **Default** | `-7.0` |
| **Type** | float |
| **Unit** | dBZ |

#### `LIBREWXR_RRQPE_DOWNSAMPLE`

Integer block-averaging factor for the 0.02° native grid (1/2/4 → 0.02°/0.04°/0.08°). 2 is the default: each decoded ~117 MB float32 frame becomes a ~29 MB uint8 store.

| | |
|---|---|
| **Default** | `2` |
| **Type** | integer |
| **Values** | `1` (0.02° native) · `2` (0.04°) · `4` (0.08°) |

#### `LIBREWXR_RRQPE_MATCH_TOLERANCE_SECONDS`

Match slack around the ideal constant-shift target slot. Every frame is served the scan exactly `RRQPE_LAG_SECONDS` (30 min) its senior — a **constant shift** that keeps the frame → scan mapping deterministic 1:1, so consecutive frames step one scan per frame (no freezing, no skipping). The target 30-min-old scan is essentially always published given the product's ~13-25 min publish latency, so the target slot exists every cycle; the fib is a constant ~30 min — honest staleness over fabricated motion (previously the shift wobbled between 2-3 slots as latency varied, freezing or skipping frames). This value bounds how far the nearest stored scan may sit from that ideal target: at the default it tolerates up to ~2 consecutive missed scan slots before the region declines for the affected frames (carry-forward / NWP fill take over until the next fetch cycle heals). It is not a publish-lag cap — the shift is constant by design.

| | |
|---|---|
| **Default** | `1800` |
| **Type** | integer |
| **Unit** | seconds |

---

## Regional NWP Sources

LibreWXR layers a chain of regional rapid-refresh NWP models on top of the global ECMWF IFS layer. At each pixel, the chain dispatches to the **narrowest** model whose domain covers it, soft-feathering at every domain edge so seams don't show. See [`coverage.md`](coverage.md) for visual maps of every radar + NWP domain.

Most regional sources also classify each pixel as snow vs rain from their own 2-metre temperature field. The threshold is shared across all of them via [`LIBREWXR_REGIONAL_SNOW_TEMP_THRESHOLD`](#librewxr_regional_snow_temp_threshold). HRRR-CONUS, HRRR-Alaska, WRF-SMN, DMI DINI, ICON-EU, and JMA MSM all classify natively; HRDPS and AROME Antilles fall through to IFS for snow detection (HRDPS is expected to be replaced by RRFSv1 mid-2026; AROME Antilles is tropical so the question rarely matters).

Each regional source supports the same set of advanced tuning knobs:

- `<SOURCE>_PUBLISH_DELAY_MINUTES` — how long after a model run's init time its files become available upstream. The fetcher won't try to read a run published more recently than this.
- `<SOURCE>_DBZ_OFFSET` — a dBZ calibration shift applied after Marshall-Palmer Z-R conversion (only for sources that derive reflectivity from precipitation rate, not those with native composite reflectivity). Marshall-Palmer is for stratiform rain at the surface; radar reads 5-10 dBZ higher at the brightest part of the storm column, so a positive offset brings model output closer to OPERA / NEXRAD radar in colour.
- `<SOURCE>_BASE_URL` (HTTPS sources) or `<SOURCE>_S3_BUCKET` + `<SOURCE>_S3_REGION` (AWS Open Data sources) — should rarely need changing; the defaults point at the upstream-provider buckets.

### `LIBREWXR_REGIONAL_NWP_ENABLED`

Master switch for all regional NWP. When false the NWP chain collapses to ECMWF IFS alone. RRQPE is unaffected (it is an observed radar region, not NWP).

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

### North American: HRRR / HRRR-Alaska

NOAA HRRR runs at 3 km native resolution on disjoint CONUS (LCC) and Alaska (polar stereographic) domains, both via the same anonymous AWS Open Data bucket. CONUS uses the `wrfsubhf` 15-min sub-hourly product; Alaska uses hourly `wrfsfcf`. The two domains share one toggle: enabling `hrrr` turns on both.

#### `LIBREWXR_NA_NWP_SOURCE`

| | |
|---|---|
| **Default** | `ifs` |
| **Type** | string |
| **Values** | `ifs`, `hrrr` |

- **`ifs`** — IFS only; no regional NWP over CONUS or Alaska.
- **`hrrr`** — Adds HRRR-CONUS (3 km LCC, 15-min subh, hourly cycles) and HRRR-Alaska (3 km polar stereo, hourly wrfsfcf, 3-hourly cycles) to the chain.

#### `LIBREWXR_HRRR_S3_BUCKET`

| | |
|---|---|
| **Default** | `noaa-hrrr-bdp-pds` |
| **Type** | string |

#### `LIBREWXR_HRRR_S3_REGION`

| | |
|---|---|
| **Default** | `us-east-1` |
| **Type** | string |

#### `LIBREWXR_HRRR_PUBLISH_DELAY_MINUTES`

Minutes after HRRR-CONUS run init before the `wrfsubhf` files are typically published.

| | |
|---|---|
| **Default** | `55` |
| **Type** | integer |
| **Unit** | minutes |

#### `LIBREWXR_HRRR_ALASKA_PUBLISH_DELAY_MINUTES`

HRRR-Alaska run takes longer than CONUS subh — the full 0–48 h horizon is typically published ~80 min after run init. Bump higher if you see 404s on the freshest cycle.

| | |
|---|---|
| **Default** | `80` |
| **Type** | integer |
| **Unit** | minutes |

HRRR's native composite reflectivity field is used directly — no `DBZ_OFFSET` needed (no Marshall-Palmer conversion).

### North American: HRDPS

ECCC HRDPS Continental at 2.5 km rotated lat/lon. 4 cycles/day (00/06/12/18 UTC), 48 h horizon, 1-hour APCP accumulation. Anonymous HTTPS via dd.weather.gc.ca. Covers Canada + the northern fringe of CONUS — disjoint enough from HRRR's CONUS focus that they layer cleanly (HRRR first inside CONUS where it's denser, HRDPS second to fill Canada).

#### `LIBREWXR_HRDPS_ENABLED`

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

#### `LIBREWXR_HRDPS_BASE_URL`

| | |
|---|---|
| **Default** | `https://dd.weather.gc.ca` |
| **Type** | string |

The URL builder appends the date-prefixed archive path so backfill spans midnight UTC cleanly without the `/today/` tree rolling out from under an in-flight fetch.

#### `LIBREWXR_HRDPS_PUBLISH_DELAY_MINUTES`

| | |
|---|---|
| **Default** | `240` (~4 hours) |
| **Type** | integer |
| **Unit** | minutes |

#### `LIBREWXR_HRDPS_DBZ_OFFSET`

| | |
|---|---|
| **Default** | `6.0` |
| **Type** | float |
| **Unit** | dBZ |

### European: DMI DINI + ICON-EU

LibreWXR's European NWP chain uses both **DMI HARMONIE-AROME DINI** (2 km native LCC) and **DWD ICON-EU** (~7 km regridded lat/lon). DINI covers most of populated Europe (UK, France, Benelux, Germany, Alps, Czechia, Poland, southern Scandinavia, Iceland); ICON-EU fills the European remainder DINI doesn't reach (Iberia, southern Italy, Greece, the Balkans, and eastern Europe past Poland).

#### `LIBREWXR_EU_NWP_PROFILE`

| | |
|---|---|
| **Default** | `ifs` |
| **Type** | string |
| **Values** | `ifs`, `icon_eu_only`, `dini_only`, `dini_with_icon_eu` |

- **`ifs`** — IFS only; no regional NWP over Europe.
- **`icon_eu_only`** — DWD ICON-EU ahead of IFS. Free DWD opendata HTTPS — no auth. Covers all of Europe broadly.
- **`dini_only`** — DMI HARMONIE-AROME DINI ahead of IFS, without ICON-EU. Anonymous AWS Open Data S3. IFS fills everything outside DINI's footprint (Iberia, southern Italy, the Balkans, eastern Europe).
- **`dini_with_icon_eu`** — DMI HARMONIE-AROME DINI ahead of ICON-EU ahead of IFS. Anonymous AWS Open Data S3. Best European coverage; adds ~250 MB RAM total.

(Renamed from `LIBREWXR_EU_NWP_SOURCE` on 2026-05-03 — the old `dmi_dini` value implicitly loaded ICON-EU too, which was surprising. The new profile names make the loaded set obvious.)

#### `LIBREWXR_ICON_EU_BASE_URL`

| | |
|---|---|
| **Default** | `https://opendata.dwd.de/weather/nwp/icon-eu/grib` |
| **Type** | string |

#### `LIBREWXR_ICON_EU_PUBLISH_DELAY_MINUTES`

DWD main runs typically publish ~3-4 h after init.

| | |
|---|---|
| **Default** | `240` |
| **Type** | integer |
| **Unit** | minutes |

#### `LIBREWXR_ICON_EU_DBZ_OFFSET`

| | |
|---|---|
| **Default** | `12.0` |
| **Type** | float |
| **Unit** | dBZ |

#### `LIBREWXR_DMI_DINI_S3_BUCKET`

| | |
|---|---|
| **Default** | `dmi-opendata` |
| **Type** | string |

#### `LIBREWXR_DMI_DINI_S3_REGION`

| | |
|---|---|
| **Default** | `eu-north-1` |
| **Type** | string |

#### `LIBREWXR_DMI_DINI_PUBLISH_DELAY_MINUTES`

DMI files publish ~3 h after run init.

| | |
|---|---|
| **Default** | `180` |
| **Type** | integer |
| **Unit** | minutes |

#### `LIBREWXR_DMI_DINI_DBZ_OFFSET`

| | |
|---|---|
| **Default** | `12.0` |
| **Type** | float |
| **Unit** | dBZ |

### Caribbean: AROME Antilles

Météo-France AROME Antilles at 1.3 km native resolution, public-dist as 0.025° regular lat/lon. 4 cycles/day (00/06/12/18 UTC), 48 h horizon. Anonymous via the data.gouv.fr open-data portal. Covers Guadeloupe, Martinique, Saint Martin, Saint-Barthélemy, and the surrounding waters of the eastern Caribbean (~22.9°N → 9.7°N, -75.3°E → -51.7°E). Tiny in-memory cost since the domain is small.

#### `LIBREWXR_AROME_ANTILLES_ENABLED`

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

#### `LIBREWXR_AROME_ANTILLES_BASE_URL`

| | |
|---|---|
| **Default** | `https://meteofrance-pnt.s3.rbx.io.cloud.ovh.net` |
| **Type** | string |

#### `LIBREWXR_AROME_ANTILLES_PUBLISH_DELAY_MINUTES`

Full 0..48h files publish ~6-7 h after init; 7 h is conservative.

| | |
|---|---|
| **Default** | `420` |
| **Type** | integer |
| **Unit** | minutes |

#### `LIBREWXR_AROME_ANTILLES_DBZ_OFFSET`

| | |
|---|---|
| **Default** | `6.0` |
| **Type** | float |
| **Unit** | dBZ |

### Météo-France AROME Outre-Mer (other variants)

The remaining four AROME-OM variants share the same upstream, file
format, cadence, and decoder as Antilles (via the
`AROMEOverseasGrid` family base in `sources/_shared/arome.py`).
Each is independently toggleable. All four are tropical /
sub-tropical and skip snow-mask classification + optical-flow
interpolation (their natively-hourly cadence is fine for animation
at small domain sizes).

| Variant | Token | Domain (~km E-W × N-S) | Coverage | Chain priority |
|---|---|---|---|---|
| AROME Guyane | `GUYANE` | 1156 × 877 | French Guiana + Suriname + Amapá borders | 26 |
| AROME Indien | `INDIEN` | 3742 × 2492 (largest AROME-OM) | Réunion + Mayotte + Comoros + most of Madagascar + Tanzania coast | 27 |
| AROME Nouvelle-Calédonie | `NCALED` | 1357 × 1360 | New Caledonia + Loyalty Islands + Vanuatu side | 28 |
| AROME Polynésie | `POLYN` | 1365 × 1404 | Society + Tuamotu archipelagoes | 29 |

Each variant exposes four settings analogous to Antilles:
`LIBREWXR_AROME_{VARIANT}_ENABLED`,
`LIBREWXR_AROME_{VARIANT}_BASE_URL`,
`LIBREWXR_AROME_{VARIANT}_PUBLISH_DELAY_MINUTES`, and
`LIBREWXR_AROME_{VARIANT}_DBZ_OFFSET`. Defaults match Antilles
(`true`, `https://meteofrance-pnt.s3.rbx.io.cloud.ovh.net`, `420`,
`6.0`).

Each variant exposes the same four knobs; the literal names, defaults, and meanings:

| Env var | Default | Meaning |
|---|---|---|
| `LIBREWXR_AROME_GUYANE_ENABLED` | `true` | French Guiana (+ Suriname / Amapá border areas) on/off |
| `LIBREWXR_AROME_GUYANE_BASE_URL` | `https://meteofrance-pnt.s3.rbx.io.cloud.ovh.net` | AROME-OM PNT object-store host |
| `LIBREWXR_AROME_GUYANE_PUBLISH_DELAY_MINUTES` | `420` | publish lag for the 0..48 h run |
| `LIBREWXR_AROME_GUYANE_DBZ_OFFSET` | `6.0` | Marshall-Palmer calibration shift |
| `LIBREWXR_AROME_INDIEN_ENABLED` | `true` | Réunion, Mayotte, the Comoros, most of Madagascar + the SW Indian Ocean on/off |
| `LIBREWXR_AROME_INDIEN_BASE_URL` | `https://meteofrance-pnt.s3.rbx.io.cloud.ovh.net` | AROME-OM PNT object-store host |
| `LIBREWXR_AROME_INDIEN_PUBLISH_DELAY_MINUTES` | `420` | publish lag for the 0..48 h run |
| `LIBREWXR_AROME_INDIEN_DBZ_OFFSET` | `6.0` | Marshall-Palmer calibration shift |
| `LIBREWXR_AROME_NCALED_ENABLED` | `true` | Nouvelle-Calédonie + the adjacent SW Pacific on/off |
| `LIBREWXR_AROME_NCALED_BASE_URL` | `https://meteofrance-pnt.s3.rbx.io.cloud.ovh.net` | AROME-OM PNT object-store host |
| `LIBREWXR_AROME_NCALED_PUBLISH_DELAY_MINUTES` | `420` | publish lag for the 0..48 h run |
| `LIBREWXR_AROME_NCALED_DBZ_OFFSET` | `6.0` | Marshall-Palmer calibration shift |
| `LIBREWXR_AROME_POLYN_ENABLED` | `true` | French Polynesia (Society, Tuamotu, Marquesas) on/off |
| `LIBREWXR_AROME_POLYN_BASE_URL` | `https://meteofrance-pnt.s3.rbx.io.cloud.ovh.net` | AROME-OM PNT object-store host |
| `LIBREWXR_AROME_POLYN_PUBLISH_DELAY_MINUTES` | `420` | publish lag for the 0..48 h run |
| `LIBREWXR_AROME_POLYN_DBZ_OFFSET` | `6.0` | Marshall-Palmer calibration shift |

### South American: WRF-SMN

Servicio Meteorológico Nacional Argentina WRF-DET at 4 km LCC. First regional NWP for the South American Cone — covers Argentina, Chile, Uruguay, Paraguay, Bolivia, southern Brazil + adjacent oceans. Anonymous AWS Open Data (smn-ar-wrf in us-west-2). 4 cycles/day, 72 h horizon. Files are NetCDF4 (~34 MB each — the only non-GRIB source in the chain).

#### `LIBREWXR_WRF_SMN_ENABLED`

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

#### `LIBREWXR_WRF_SMN_S3_BUCKET`

| | |
|---|---|
| **Default** | `smn-ar-wrf` |
| **Type** | string |

#### `LIBREWXR_WRF_SMN_S3_REGION`

| | |
|---|---|
| **Default** | `us-west-2` |
| **Type** | string |

Note the bucket lives in **us-west-2**, not us-east-1 as the AWS Open Data Registry page suggests.

#### `LIBREWXR_WRF_SMN_PUBLISH_DELAY_MINUTES`

Full 0..72h files publish ~3-4 h after init; 4 h is conservative.

| | |
|---|---|
| **Default** | `240` |
| **Type** | integer |
| **Unit** | minutes |

#### `LIBREWXR_WRF_SMN_DBZ_OFFSET`

| | |
|---|---|
| **Default** | `6.0` |
| **Type** | float |
| **Unit** | dBZ |

### East Asia: JMA MSM

Japan Meteorological Agency Mesoscale Model at native 5 km (0.0625° lon × 0.05° lat) over 22.4–47.6°N × 120–150°E — Japan + Korean Peninsula + Taiwan + Yellow Sea + adjacent waters of the western Pacific. 8 cycles/day (00/03/06/09/12/15/18/21 UTC), hourly forecast steps, 78 h horizon from the main 00Z/12Z runs (39 h from the others). Distributed via Open-Meteo's anonymous AWS Open Data mirror (`openmeteo` bucket in us-west-2 — same bucket as IFS). Pairs with the JMA HRPN radar composite (JPCOMP) to give Japan a proper mesoscale NWP overlay instead of falling through to global IFS. JMA's direct JMBSC feed is paid-contract-only; the Open-Meteo mirror is the workaround.

#### `LIBREWXR_JMA_MSM_ENABLED`

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

#### `LIBREWXR_JMA_MSM_S3_BUCKET`

| | |
|---|---|
| **Default** | `openmeteo` |
| **Type** | string |

#### `LIBREWXR_JMA_MSM_S3_REGION`

| | |
|---|---|
| **Default** | `us-west-2` |
| **Type** | string |

#### `LIBREWXR_JMA_MSM_S3_PREFIX`

| | |
|---|---|
| **Default** | `data_spatial/jma_msm` |
| **Type** | string |

#### `LIBREWXR_JMA_MSM_PUBLISH_DELAY_MINUTES`

Full run write-out completes ~5 h after init (the published `latest.json`'s `last_modified_time` typically lags `reference_time` by 5h).

| | |
|---|---|
| **Default** | `300` |
| **Type** | integer |
| **Unit** | minutes |

#### `LIBREWXR_JMA_MSM_DBZ_OFFSET`

| | |
|---|---|
| **Default** | `6.0` |
| **Type** | float |
| **Unit** | dBZ |

### `LIBREWXR_REGIONAL_SNOW_TEMP_THRESHOLD`

Temperature threshold for native snow/rain classification across every regional NWP source that derives a snow mask from its own 2-metre temperature field (HRRR-CONUS, HRRR-Alaska, WRF-SMN, DMI DINI, ICON-EU, JMA MSM). Pixels colder than this threshold are tagged as snow and rendered with the snow palette when `snow=1` is set on the tile URL.

| | |
|---|---|
| **Default** | `1.5` |
| **Type** | float |
| **Unit** | degrees Celsius |

1.5 °C is a typical near-surface snow-vs-rain transition line. Drop towards 0 °C for a stricter "only true freezing" definition; raise to 2-3 °C to catch wet snow / sleet conditions that visually behave like snow on the ground.

### `LIBREWXR_REGIONAL_INTERPOLATION`

Enable optical-flow temporal interpolation of hourly regional NWP frames to 10-minute steps. Uses the same OpenCV Farneback dense flow we apply to ECMWF IFS, applied at the end of each fetch cycle to every regional source whose native cadence is hourly (currently WRF-SMN, DMI DINI, ICON-EU, JMA MSM).

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

Without this, a moving precip cell appears to cross-fade between hourly bracket frames at intermediate query times, producing a visible "two faint copies" ghost. With it, the cell translates smoothly along motion vectors. Adds ~2-10 s of CPU per source per fetch cycle (smallest grid ~2 s, largest ~10 s). Snow masks ride alongside precip through the same interpolation step.

### `LIBREWXR_NWP_FETCH_CONCURRENCY`

Maximum number of NWP grid fetches running in parallel inside one fetch cycle. Each grid loads tens-to-hundreds of MB during decode, so this caps peak transient RAM at ~N × per-grid working set.

| | |
|---|---|
| **Default** | `4` |
| **Type** | integer |

4 fits comfortably in 8 GB; bump to 6-8 on bigger rigs (multi mode has a separate pipeline container with its own memory budget, so it can usually go higher) to bring cycle wall time closer to the slowest single source.

### `LIBREWXR_RADAR_FETCH_CONCURRENCY`

Maximum number of radar region-frame fetches (live or archive) running in parallel inside one fetch cycle. Each in-flight fetch can hold 100-200 MB during decode (MRMS), so this caps peak transient RAM at ~N x per-frame working set.

| | |
|---|---|
| **Default** | `8` |
| **Type** | integer |

8 caps transient decode RAM around 1.6 GB; raise on fatter rigs to shorten backfill wall time.

### `LIBREWXR_RADAR_FETCH_TIMEOUT`

Overall deadline for one radar region-frame fetch (live or archive). A source that trickles data past the deadline is skipped for that pass — carry-forward bridges the gap — instead of stalling frame updates for every region. `0` disables the deadline.

| | |
|---|---|
| **Default** | `180.0` |
| **Type** | float |
| **Unit** | seconds |

---

## Nowcasting

Precipitation nowcasting is an experimental feature that extrapolates recent radar data forward using optical flow to generate short-range forecast frames. The frames can optionally be blended with the active NWP model's forecast.

### `LIBREWXR_NOWCAST_ENABLED`

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

When enabled, nowcast frames appear in the `radar.nowcast` array of the `/public/weather-maps.json` response.

### `LIBREWXR_NOWCAST_FRAMES`

Number of nowcast frames to generate. Each frame covers one `LIBREWXR_FETCH_INTERVAL`.

| | |
|---|---|
| **Default** | `6` |
| **Type** | integer |

At the default 10-minute cadence, 6 frames = 60 minutes of forecast. More frames extend the forecast range but accuracy decreases at the far end.

### `LIBREWXR_NOWCAST_BLEND_MODE`

Controls how radar extrapolation and the NWP model forecast are combined during the first 60 minutes of the nowcast window. Beyond 60 minutes, the pure NWP model is always used regardless of this setting.

The model side is taken from the active NWP chain — **HRRR over CONUS, HRDPS over Canada, DINI/ICON-EU over Europe, AROME Antilles over the Caribbean, WRF-SMN over the S. American Cone, and ECMWF IFS everywhere else.**

| | |
|---|---|
| **Default** | `blended` |
| **Type** | string |
| **Values** | `radar`, `blended`, `model` |

The value is not validated: anything other than exactly `radar` or `model` falls through to the blended curve silently.

- **`radar`** — Pure radar extrapolation for the first 60 minutes. Closest to Rain Viewer behavior. Visibly diverges from reality past ~30 minutes for fast-moving convection, since the extrapolation has no skill at cell initiation or dissipation.
- **`blended`** (default) — Smooth transition from radar-heavy to model-heavy. The blend curve is `0.20 + 0.80 * (1 - t)^1.4` where `t` is normalized time from 0 to 1 across the 60-min window — about 100% radar at T+0, ~82% radar at T+10 min, ~50% at T+30 min, ~20% radar at T+60 min. Spatial feathering at radar coverage boundaries prevents hard seams. Leverages the regional NWP chain quality for the far end of the window.
- **`model`** — Pure NWP forecast for all nowcast frames. Most spatially consistent but misses fine detail from recent radar observations.

(Value renamed from `ifs` to `model` after the regional NWP chain shipped — the model side is no longer IFS-only.)

### `LIBREWXR_NOWCAST_COARSEN_ENABLED`

Progressive spatial coarsening of the optical-flow-extrapolated radar fields in the nowcast pipeline.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

When enabled, each extrapolated forecast frame is Gaussian-smoothed with a sigma that ramps quadratically with lead time — negligible at T+10, the full `LIBREWXR_NOWCAST_COARSEN_MAX_KM` effective-resolution floor at the last blend step. Farneback optical flow produces melted/filamented high-spatial-frequency warping artifacts at long lead times; the lead-time-ramped low-pass attenuates exactly those artifacts and honestly encodes the growing positional uncertainty of the extrapolation. Early frames stay crisp; only the internal optical-flow path is smoothed — external nowcast contribution frames (e.g. JMA HRPN for JPCOMP) pass through untouched.

### `LIBREWXR_NOWCAST_COARSEN_MAX_KM`

Effective resolution floor reached at the last blend step, in kilometres.

| | |
|---|---|
| **Default** | `3.0` |
| **Type** | float |

The Gaussian sigma at forecast step `t` (normalized to the blend window) is `max_km * t²` in kilometres — so at the default 3.0 km and 10-minute cadence the T+60 field is smoothed to roughly the resolution of a 3 km NWP grid while the T+10 field is left effectively untouched. Setting this to `0` (or disabling `LIBREWXR_NOWCAST_COARSEN_ENABLED`) disables the smoothing entirely.

### `LIBREWXR_ARROW_FLOW_ENABLED`

The `/v2/radar/...` tile endpoint accepts an `?arrows=` query param that overlays semi-transparent precipitation-direction arrows on areas with active precipitation. Arrows key off per-region optical flow computed between the two most recent radar frames; outside radar coverage, a single **composite NWP flow raster** (built from `NWPChain.sample()` at T and T−1) drives the arrows — reflecting whichever regional NWP source is active at each point (HRRR over CONUS, ICON-EU over Europe, JMA MSM over Japan, IFS elsewhere) rather than IFS alone.

Before this toggle existed, optical flow was computed only as a byproduct of nowcast generation — so disabling `LIBREWXR_NOWCAST_ENABLED` silently broke arrow direction (every tile fell through to the coarse ECMWF IFS wind field, producing the "incorrect, randomly placed" arrows reported in [issue #7](https://github.com/JoshuaKimsey/LibreWXR/issues/7)).

With this toggle on (the default), arrows get real storm motion regardless of the nowcast state — both from radar (per-region, fine-grained) and from the composite NWP raster (one global field, coarse but covers every NWP source at once):

| `nowcast_enabled` | `arrow_flow_enabled` | Flow CPU | Arrows | Nowcast frames |
|---|---|---|---|---|
| `true`  | (any)   | full | correct (radar + composite NWP flow) | generated |
| `false` | `true`  | ~25-35% of full nowcast | **correct** (radar + composite NWP flow at reduced resolution) | none |
| `false` | `false` | zero | suppressed entirely | none |

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

Note: Farneback optical flow is the expensive part of the nowcast pipeline (~90% of the per-cycle ~44s in the default 13-region config); extrapolation/IFS-blend is comparatively cheap. Disabling nowcast but keeping arrow flow on therefore saves only **~10-20% CPU** vs full nowcast — not ~90%. **The real escape hatch for CPU-conscious operators is disabling both `nowcast_enabled` and `arrow_flow_enabled`** — that fully suppresses the overlay (the `?arrows=` query becomes a no-op) and pays zero flow CPU.

Inside radar coverage, the per-region radar flow wins (arrows reflect observed storm motion, even when stationary). Outside radar coverage, the composite NWP flow fills in — arrow presence is gated on the NWP chain's own precip at the point (above the noise floor), so arrows now appear wherever the chain shows precip, not just where IFS does. This fixes the long-standing "HRRR precip present but IFS dry → no arrows" gap.

### `LIBREWXR_ARROW_FLOW_TARGET_DIM`

Longest dimension (in pixels) passed to the Farneback optical-flow algorithm when computing flow for the arrow-only path (`nowcast_enabled=false, arrow_flow_enabled=true`). Larger grids are downscaled to this before the flow computation, then the flow vectors are upscaled back to the original resolution.

| | |
|---|---|
| **Default** | `500` |
| **Type** | integer |

Arrows draw on a 32-pixel (256-tile) or 48-pixel (512-tile) grid and downsample flow ~10-30x while drawing, so a high-resolution flow field is wasted work for arrow purposes — 500 reaches the arrow-visible quality ceiling at roughly 4× the speed of the 1000-pixel field used for nowcast extrapolation (which feeds `cv2.remap` and needs the pixel sharpness).

**No effect when nowcast is on** — that path uses the module constant `_TARGET_FLOW_DIM = 1000` in `nowcast.py`, so the two paths no longer share tuning. If you turn nowcast back on, you don't need to revisit this setting.

### `LIBREWXR_ARROW_NWP_FLOW_RESOLUTION_DEG`

Resolution of the global composite NWP flow raster used by the arrow overlay outside radar coverage, in degrees. One Farneback pass per fetch cycle over two `NWPChain.sample()` snapshots at T and T−1.

| | |
|---|---|
| **Default** | `0.25` |
| **Type** | float |

At 0.25° the raster is 721×1440 float32 (~4 MB per snapshot; ~8 MB for the two-channel flow output). The 32/48px arrow draw grid can't resolve finer detail at most zooms, so coarser is cheaper for no visible loss. Finer values help only at high zoom inside small convective cells — and inside radar coverage those cells already get the fine per-region radar flow (which wins by construction), so the composite only fills NWP-only regions where sub-0.25° detail doesn't matter. This is an advanced tuning knob not surfaced in `.env.example`.

---

## Storm-Cell Detection

Storm-cell detection uses OpenCV `connectedComponentsWithStats` on the latest radar frame to identify convective cells, compute their centroids and motion vectors (from the nowcast optical flow), and store them in `StormCellStore`. The renderer overlays cell outlines and arrows on radar tiles via the `?cells=light|dark` query parameter.

Detection runs once per fetch cycle, after nowcast generation, so it can reuse the just-computed optical flow. The data is included in the `state.json` snapshot so multi-mode render workers can serve it without running detection themselves.

### `LIBREWXR_STORM_CELLS_ENABLED`

Master switch for storm-cell detection. When `false`, no detection runs and the `?cells=` query parameter is a no-op on the tile endpoint.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

### `LIBREWXR_STORM_CELLS_MIN_DBZ`

Minimum dBZ threshold for a pixel to be considered part of a storm cell. Pixels below this value are ignored by the connected-components algorithm.

| | |
|---|---|
| **Default** | `40` |
| **Type** | integer |
| **Unit** | dBZ |

40 dBZ corresponds to moderate convection — the typical boundary between light stratiform rain and organized convective cores. Lower values (e.g., 35) will detect more diffuse cells but may increase false positives from bright-band contamination and ground clutter.

### `LIBREWXR_STORM_CELLS_MIN_AREA_KM2`

Minimum area for a connected component to be reported as a storm cell, in square kilometres. Filters out noise, speckle, and very small convective cores.

| | |
|---|---|
| **Default** | `25.0` |
| **Type** | float |
| **Unit** | km² |

At 25 km², a cell needs to be roughly 5×5 km to register — well below the size of a single thunderstorm cell (~10-50 km² at the lower end), while still filtering out speckle and isolated clutter pixels. Increase to e.g. 100 km² to report only the largest organized mesoscale features. Decrease to e.g. 5 km² for very fine-grained detection, at the cost of more noise.

---

## Lightning

LibreWXR ingests lightning flash points from two satellite families -- NOAA GOES GLM (Geostationary Lightning Mapper) on GOES-East + GOES-West, and the EUMETSAT Meteosat-12 MTG Lightning Imager over Europe / Africa / the Atlantic / the western Indian Ocean -- on one clock-aligned fetch loop and overlays them on radar tiles via the `?lightning=` query parameter. The NOAA family is anonymous (NODD S3 buckets); the EUMETSAT family is the project's one deliberate API-key source and stays off unless credentials are configured. Flashes are held as structured points in `LightningStore` (retention-scaled RAM ceiling, warn-once) and written to a shared on-disk artifact `<cache_dir>/lightning/current.npz`, with per-satellite resume watermarks in `<cache_dir>/lightning/watermark.json`. There is deliberately no `state.json` section — the artifact is the cross-process handoff (the shared-tile-store / precip-mask pattern), and render workers plus the stdio MCP transport refresh it via a cheap mtime stat on demand. The store always holds every flash inside the window; only a presentational per-tile draw cap trims the overlay. Served on tiles via `?lightning=`, as GeoJSON at `/v2/lightning`, and through the MCP `get_recent_lightning` tool. Per-flash `energy` is carried in each family's own unit (joules for GOES GLM, `mW.m-2.sr-1` radiance for Meteosat-12), reported per satellite in `/health`.

`?lightning=` values: `""` = off; `1` / `true` / `dots` = small energy-scaled dots (default); `bolts` = a hand-authored vector bolt polygon (deliberately not a text glyph, so there is no font dependency). The overlay draws at constant brightness with no age fade and attaches to every requested frame's own 10-minute slot window `(T-600, T]` (a strike exactly on the boundary belongs to the earlier frame; strikes older than `LIBREWXR_LIGHTNING_MAX_AGE` render plain). Unknown values fall back to off silently, matching `cells`/`arrows`.

### `LIBREWXR_LIGHTNING_ENABLED`

Master switch for the lightning layer and the MCP `get_recent_lightning` tool. When `false`, the fetcher loop does not run, `?lightning=` is a no-op on the tile endpoint, `/v2/lightning` returns 503, and the tool degrades to an empty list.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

### `LIBREWXR_LIGHTNING_NOAA_ENABLED`

Per-family switch for the NOAA GOES GLM flash family (GOES-East + GOES-West). Satellite identity is internal and never configured; families are the knob. FengYun's family boolean lands alongside its decoder.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

### `LIBREWXR_LIGHTNING_EUMETSAT_ENABLED`

Per-family switch for the EUMETSAT MTG LI flash family — Meteosat-12 (MTG-I1) at 0°E, satellite identity `meteosat12`, L2 per-flash points from the Data Store collection `EO:EUM:DAT:0691`. The family additionally requires both API credentials below: with the boolean left at `true` but no key pair configured, the family logs once and stays off, so an instance without credentials behaves exactly as it did before — fully anonymous, GOES GLM only. Without credentials no request is made to EUMETSAT at all.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

### `LIBREWXR_LIGHTNING_EUMETSAT_API_KEY`

EUMETSAT Data Store consumer key — one half of the key pair that unlocks the Meteosat-12 flash family. The Data Store is the project's only credentialed upstream, so this is the only API-key variable LibreWXR has.

Registration is free and takes a few minutes:

1. Register an account at https://user.eumetsat.int.
2. Accept the Data Store terms of use on your first visit to https://data.eumetsat.int.
3. Generate the consumer-key / consumer-secret pair at https://api.eumetsat.int/api-key, then set this variable and `LIBREWXR_LIGHTNING_EUMETSAT_API_SECRET`.

Both halves must be set — a key without its secret leaves the family off. The pipeline exchanges the pair for an 8-hour bearer token from `POST https://api.eumetsat.int/token` automatically, refreshing ahead of expiry, so there is no manual token handling. Search is anonymous; only granule downloads are authenticated. The service rate limit (40 requests/second) sits far above LibreWXR's cadence of one small ZIP per 10-minute granule per loop.

EUMETSAT data is free and unrestricted under CC-BY-4.0, redistribution included; attribution `Contains modified EUMETSAT Meteosat data 2026` is required when you redistribute it. The one-off exception to the project's no-API-keys rule, and its rationale, are recorded in [docs/source-survey.md](source-survey.md#lightning--implemented).

| | |
|---|---|
| **Default** | *(empty — family off)* |
| **Type** | string |

### `LIBREWXR_LIGHTNING_EUMETSAT_API_SECRET`

EUMETSAT Data Store consumer secret — the other half of the pair described under `LIBREWXR_LIGHTNING_EUMETSAT_API_KEY`; the registration walkthrough, token exchange, and licence terms live there. This one is an actual secret: supply it through `.env` or the orchestrator's secret store, not a committed file.

| | |
|---|---|
| **Default** | *(empty — family off)* |
| **Type** | string |

### `LIBREWXR_LIGHTNING_FETCH_INTERVAL`

How often (in seconds) the clock-aligned lightning fetch loop runs. The loop is its own knob so disabling alerts never disables lightning and vice versa.

| | |
|---|---|
| **Default** | `300` |
| **Type** | integer |
| **Unit** | seconds |

### `LIBREWXR_LIGHTNING_MAX_AGE`

Age in seconds of flash history retained in the store; older points are trimmed oldest-first. Also clamps the `minutes=` parameter on the MCP tool and `/v2/lightning`.

| | |
|---|---|
| **Default** | `7200` |
| **Type** | integer |
| **Unit** | seconds |

7200 s = 2 hours, matching the 12-frame x 10-minute radar history (`LIBREWXR_MAX_FRAMES` x 10 minutes) so every past radar frame's 10-minute lightning slot is still populated when the timeline is replayed; at a shorter retention the older frames would render plain.

The store's RAM ceiling scales with retention at 500k points per 30 minutes of history, floored at 500k — 2,000,000 points at the 2-hour default. It is a warn-once circuit breaker, not a data policy: drop-oldest trimming stays the same and normal load holds far fewer points. The `ceiling_trimmed_total` counter in `/health` reports how many points it has dropped.

The API defaults are deliberately unchanged by this: `/v2/lightning` and the MCP `get_recent_lightning` tool default to `minutes=30`, and the WebSocket `lightning` topic's subscribe snapshot is pinned to the last 30 minutes as a bounded bootstrap. Deeper history is an explicit `minutes` request — `?minutes=120` returns the full two-hour window — and WebSocket deltas stay watermark-based, so raising retention never inflates the live tail.

The GLM fetcher's cold-start listing walks every S3 day-directory from the retention cutoff back to now, so a pipeline start just after midnight UTC still picks up the previous UTC day's files instead of missing them.

### `LIBREWXR_LIGHTNING_MAX_DRAW_PER_TILE`

Presentational cap on the number of flashes drawn per tile. When a tile holds more flashes than this, glyphs are chosen strongest-by-energy (logged at DEBUG). It removes nothing from the store or the API — the store and MCP always see every flash in the window; this only bounds the per-tile draw cost during dense outbreaks.

| | |
|---|---|
| **Default** | `1000` |
| **Type** | integer |

---

## Satellite (GMGSI)

Real satellite imagery backed by NOAA's GMGSI hourly global mosaic — GOES-East + GOES-West + Meteosat-9 + Meteosat-10 + Himawari-9, composited and re-projected by NESDIS into a single equirectangular file per hour per channel. LibreWXR ingests two channels (longwave IR + visible) and renders the `/v2/satellite/...` tile endpoint as a VIS-over-LW composite with a natural day/night terminator crossfade. Coverage extends to ±72.7° latitude.

When the satellite layer is disabled, the endpoint returns 503 and the catalog's `satellite.infrared` array is empty (mirrors the `LIBREWXR_RADAR_ENABLED=false` behaviour).

### `LIBREWXR_SATELLITE_ENABLED`

Master switch for the satellite layer.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

### `LIBREWXR_GMGSI_LW_ENABLED`

Per-channel toggle for GMGSI longwave IR (~12 µm). LW is the 24/7 base of the composite and works on the night side too. Disabling it alongside VIS effectively disables the layer.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

### `LIBREWXR_GMGSI_VIS_ENABLED`

Per-channel toggle for GMGSI visible (~0.6 µm). VIS adds the daytime reflected-sunlight overlay; on the night side it contributes nothing. Disabling VIS while LW stays on degrades the composite to LW-only without breaking the endpoint.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

### `LIBREWXR_SATELLITE_MAX_FRAMES`

Number of hourly satellite frames retained per channel. GMGSI publishes one frame per hour, so 12 ≈ 12 hours of animation. Each frame is ~15 MB, so 12 frames × 2 channels ≈ 360 MB resident.

| | |
|---|---|
| **Default** | `12` |
| **Type** | integer |

### `LIBREWXR_SATELLITE_FETCH_TIMEOUT`

Deadline for one satellite fetch pass (list + download + decode). A hung S3 connection skips the channel for that pass rather than retrying.

| | |
|---|---|
| **Default** | `600.0` |
| **Type** | float |
| **Unit** | seconds |

---

## Weather Alerts (WMO CAP)

Fetches global weather alerts from severeweather.wmo.int. The geocode tables used to turn national area codes into polygons are downloaded on first startup and cached locally: MeteoAlarm geocodes (~33 MB), the DWD Warngebiete WFS GeoJSON layers (~12 MB) and the BoM AAC shapefiles (~22 MB, fetched over FTP). They are loaded once per process lifetime. Updates are clock-aligned (:00, :05, :10, …). US alerts come directly from the NWS API; zone-based alerts (e.g. Tornado Watches) are resolved to zone polygons at ingest, with zone geometries disk-cached for 30 days — no per-request NWS queries are needed. See [docs/alerts.md](alerts.md) for the full ingest, geocode-table and entry-semantics guide.

### `LIBREWXR_ALERTS_ENABLED`

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

### `LIBREWXR_ALERTS_FILTER_ENABLED`

Ingest-time alert-type filter. Drops test messages and law-enforcement / missing-person alerts (AMBER, Silver, criminal activity) from both ingest paths — the WMO CAP feeds and the NWS API — while keeping weather and all-hazard emergency alerts (earthquake, hazmat, evacuation, civil emergency, 911 outages, ...). Alerts with a missing or unrecognised category are kept, so a malformed feed never loses its alerts. Set to `false` to ingest every alert.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

### `LIBREWXR_ALERTS_FETCH_INTERVAL`

How often (in seconds) to refresh alerts. Matches the upstream update cadence at 300 s; setting to 600 s halves the request volume.

| | |
|---|---|
| **Default** | `300` |
| **Type** | integer |
| **Unit** | seconds |

### `LIBREWXR_ALERTS_CONCURRENCY`

Max concurrent HTTP connections when fetching each agency's declared CAP feed and the CAP documents behind it.

| | |
|---|---|
| **Default** | `5` |
| **Type** | integer |

### `LIBREWXR_ALERTS_CACHE_DIR`

Cache directory for the downloaded geocode tables (MeteoAlarm geocodes, DWD Warngebiete layers, BoM AAC shapefiles), which live under `<dir>/alerts/`, and for the NWS zone cache. Empty = system temp.

| | |
|---|---|
| **Default** | *(empty)* |
| **Type** | string |

---

## Persistent Cache

### `LIBREWXR_CACHE_DIR`

Cache directory for processed grids (GMGSI satellite, NWP, alerts geocodes, master state snapshot). When set, data is saved as memory-mapped files that survive restarts, crashes, and container recreation — no need to re-download from upstream on startup. The pipeline and renderers must share this directory.

| | |
|---|---|
| **Default** | *(empty — falls back to `<system-temp>/librewxr-cache` with a one-time warning)* |
| **Type** | string |

When unset, the app uses a stable per-host fallback under the system temp directory and logs a one-time warning. That works, but the cache is not stable across reboots and, in Docker, both services must agree on the path.

- Docker: set automatically via a named volume in `docker-compose.yml`; both the pipeline and renderer containers mount it.
- Local dev: set to a local path like `./cache`.

---

### `LIBREWXR_VOLATILE_CACHE_DIR`

Optional directory for stores whose contents are **fully regenerated every fetch cycle**: nowcast frames + optical-flow fields, per-timestamp precip masks, storm cells, and the RRQPE source scan cache. Point it at a RAM-backed filesystem (tmpfs / `/dev/shm`) to move that per-cycle write traffic off the durable SSD/NVMe cache volume. None of these stores is ever read back across restarts — render workers reopen them only through the absolute memmap paths recorded in `state.json`.

| | |
|---|---|
| **Default** | *(empty — the stores stay under `LIBREWXR_CACHE_DIR`)* |
| **Type** | string |

When empty the behavior is unchanged: every store lives under `LIBREWXR_CACHE_DIR`. When set, the pipeline constructs `NowcastStore`, `StormCellStore`, `PrecipMaskStore`, and the RRQPE scan cache under this directory instead.

Durable stores — radar frames, NWP/satellite grids, the coordinate store, the shared tile store, and `state.json` itself — **always** stay under `LIBREWXR_CACHE_DIR` regardless of this setting.

The mount must exist at the **same absolute path in the pipeline and every render worker**. `state.json` records absolute memmap paths, so each process that applies the snapshot (`__setstate__`) must resolve them at that path. A shared host tmpfs bind mount (`source == target`) works; `docker-compose.yml` carries a commented example on both services. This applies when the processes share a filesystem: in [network split mode](network-split.md) the puller rewrites these paths to the render host's own cache.

The update-safe route is a gitignored `docker-compose.override.yml`, which Compose auto-merges on top of the tracked file at runtime (no `-f` chain) and which survives `git pull` untouched:

```yaml
# docker-compose.override.yml - host-specific deltas, gitignored.
# Auto-merged on top of docker-compose.yml at runtime (no -f chain).
# Keeps the tracked compose file pristine so `git pull` never conflicts.

services:
  pipeline:
    # Override volume entries with NEW container paths append to the
    # base mounts (the named cache volume and other base mounts stay
    # intact; an entry targeting the same container path as a base
    # entry replaces it).  Bind the host tmpfs at the SAME absolute
    # path the env var names - both sides must match because
    # state.json records absolute memmap paths.
    volumes:
      - /dev/shm/librewxr:/dev/shm/librewxr

  renderer:
    volumes:
      - /dev/shm/librewxr:/dev/shm/librewxr
```

Set `LIBREWXR_VOLATILE_CACHE_DIR=/dev/shm/librewxr` once in the shared `.env` (compose's `env_file` feeds **both** services from it) - or in an override `environment:` block on each service, which takes precedence over `env_file`.

Host prep: the **host** `/dev/shm` defaults to half of host RAM — check `df -h /dev/shm` against the sizing figures above before enabling. Using the container's own `/dev/shm` is a different story: Docker gives every container a **64 MiB** `/dev/shm` by default, and the host's `df -h /dev/shm` says nothing about it. `docker-compose.yml` now sets `shm_size: "2g"` on both services; read the real figure with `docker compose exec pipeline df -h /dev/shm` and raise it via an override for bigger volatile footprints.

An undersized (or unbacked) volatile directory can surface as a fatal `SIGBUS` mid-write: a memmap fill faults its pages in, and the kernel turns an out-of-space fault into a signal no Python handler can catch, so the pipeline process disappears instead of raising. The memmap writers now pre-flight the free space and raise an actionable `RuntimeError` (naming the directory, the free and needed bytes, and the fix) whenever the shortfall is detectable before the write.

The example is deliberately minimal - an override file can carry any other host-specific deltas alongside (thread caps, cache re-binds, tunnels); the two volume lines are all the volatile routing itself needs.

**Sizing.** Budget roughly:

- **nowcast**: `nowcast_frames` x (sum of enabled region frame bytes + optical-flow fields) — tens of MB for a single region, ~200+ MB globally.
- **RRQPE scan window**: `(history + tolerance) / 600 s` slots, ~29 MB each at the default `downsample=2`.
- **masks**: ~0.26 MB x (`max_frames` + `nowcast_frames`).
- **storm cells**: ~9 KB per region.

Recommend **2 GB** of headroom for a global deployment: the real footprint lands around 1.2-1.5 GB, and the writers require ~10% slack on top of each payload before starting. Single-region deployments need less. tmpfs pages count against the container memory limit, so leave room in `LIBREWXR_PIPELINE_MEMORY` / `LIBREWXR_RENDER_MEMORY` (or the host RAM) for the store contents.

---

## Performance and Reliability

### `LIBREWXR_DOWNLOAD_RETRIES`

Number of retries on transient download errors (connection refused, timeout, DNS failure, truncated response). Each retry waits 1 second before trying again. Applies to all data sources: radar, NWP, satellite, alerts.

| | |
|---|---|
| **Default** | `1` |
| **Type** | integer |

`0` = fail immediately, `1` = one retry (2 total attempts).

---

## External Hooks

The data pipeline hands its results to other processes through files: the `state.json` snapshot after every fetch cycle, the nowcast memmaps it names, and the lightning artifact. A hook runs an operator-supplied command (a script outside LibreWXR) the moment one of those files is complete, so post-processing or mirroring (exporting the nowcast to another format, syncing the cache to object storage for render nodes on other hosts, ...) needs no poller.

Each hook is a shell-style command line, split with `shlex` and run directly (no shell), as a child of the pipeline process with the pipeline's own environment plus the event's context:

| Variable | Set for | Value |
|---|---|---|
| `LIBREWXR_HOOK_EVENT` | all | `state`, `nowcast` or `lightning` |
| `LIBREWXR_CACHE_DIR` | all | the cache directory (also inherited from the pipeline's environment) |
| `LIBREWXR_HOOK_STATE_PATH` | `state`, `nowcast` | path of the `state.json` just written |
| `LIBREWXR_HOOK_WRITTEN_AT` | `state`, `nowcast` | the snapshot's `written_at` (unix seconds) |
| `LIBREWXR_HOOK_RADAR_TS` | `nowcast` | timestamp of the latest radar frame, the one the nowcast extrapolates |
| `LIBREWXR_HOOK_NOWCAST_TS` | `nowcast` | comma-separated nowcast valid times, ascending |
| `LIBREWXR_HOOK_NOWCAST_DIR` | `nowcast` | directory of the nowcast memmaps named in `state.json` |
| `LIBREWXR_HOOK_LIGHTNING_PATH` | `lightning` | path of the lightning artifact just written |
| `LIBREWXR_HOOK_LIGHTNING_VERSION` | `lightning` | the artifact's content version |

The `state.json` named by `LIBREWXR_HOOK_STATE_PATH` is gzip-compressed on disk (the name is historical; `load_state` sniffs the magic bytes). A hook that reads it must decompress first — `gzip.open(path)` in Python, `zcat` in a shell; a plain `json.load(open(path))` fails.

A hook never affects the pipeline: a non-zero exit is logged with the last lines of its output, one that overruns `LIBREWXR_HOOK_TIMEOUT` is killed, and a trigger that arrives while the previous run of the same hook is still going is skipped (the next trigger carries newer data). On shutdown the pipeline waits for a running hook before removing its stores. Hooks run only in the pipeline process; render workers never fire them.

### `LIBREWXR_HOOK_STATE_CMD`

Command run after every `state.json` write. The pipeline writes the snapshot at the end of each fetch cycle and also mid-cycle (on radar frame merges and satellite fetches), so expect several runs per cycle; use it to mirror the cache.

| | |
|---|---|
| **Default** | empty (off) |
| **Type** | string (command line) |

### `LIBREWXR_HOOK_NOWCAST_CMD`

Command run once per nowcast: after the first `state.json` write whose nowcast belongs to the latest radar frame (a mid-cycle snapshot that already lists the new radar frame but still carries the previous frame's nowcast does not count). The snapshot names every nowcast memmap, so the command can read the complete nowcast from `state.json`.

| | |
|---|---|
| **Default** | empty (off) |
| **Type** | string (command line) |

### `LIBREWXR_HOOK_LIGHTNING_CMD`

Command run after every write of the lightning artifact (`<cache_dir>/lightning/current.npz`), i.e. once per lightning fetch interval while GLM data is enabled.

| | |
|---|---|
| **Default** | empty (off) |
| **Type** | string (command line) |

### `LIBREWXR_HOOK_TIMEOUT`

Seconds a hook may run before it is killed. Keep it below the fetch interval so a stuck hook cannot skip every later trigger.

| | |
|---|---|
| **Default** | `540` |
| **Type** | float |
| **Unit** | seconds |

---

## Network Split (Snapshot Sync)

Carries the pipeline/renderer handoff over an artifact store so the data pipeline and the render workers can run on different servers; see [docs/network-split.md](network-split.md). The pipeline publishes each `state.json` and the files it names; a puller (`python -m librewxr.snapshot_pull`) on each render host brings them into that host's cache, where render-only workers read them as usual. Off by default: the shared-filesystem handoff is unchanged. On the Compose side, the `render-node` profile starts the `puller` + `renderer-node` pair (see [docs/network-split.md](network-split.md)).

### `LIBREWXR_SNAPSHOT_SYNC_URL`

Where snapshots are published (pipeline) or pulled from (puller): any `fsspec` URL, typically `s3://bucket/prefix`; `file:///path` works for a shared or local disk. Credentials come from the environment (`AWS_*` for S3). Empty disables snapshot sync.

| | |
|---|---|
| **Default** | empty (off) |
| **Type** | string (URL) |

### `LIBREWXR_SNAPSHOT_SYNC_ENDPOINT_URL`

Endpoint of an S3-compatible store (MinIO, OVH, ...) for an `s3://` sync URL. Empty uses AWS.

| | |
|---|---|
| **Default** | empty |
| **Type** | string (URL) |

### `LIBREWXR_SNAPSHOT_SYNC_WORKERS`

Parallel uploads (pipeline) or downloads (puller) per publish or pull.

| | |
|---|---|
| **Default** | `8` |
| **Type** | integer |

### `LIBREWXR_SNAPSHOT_PULL_INTERVAL`

Seconds between manifest polls by the puller. The manifest changes once per fetch cycle, so a few seconds only shortens the lag by that much.

| | |
|---|---|
| **Default** | `10` |
| **Type** | float |
| **Unit** | seconds |

---

## Tile Request Tracking

When enabled, per-tile request counts at high zooms are recorded in memory and surfaced in `/health` under `tile_requests`. Observational only — used to identify hotspots for a future adaptive pre-warming pass. Counters reset on restart.

### `LIBREWXR_TILE_TRACKING_ENABLED`

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

### `LIBREWXR_TILE_TRACKING_MIN_ZOOM`

Track only zoom levels at or above this value. Lower zooms are already cheap to render so they don't need observation.

| | |
|---|---|
| **Default** | `7` |
| **Type** | integer |

### `LIBREWXR_TILE_TRACKING_MAX_ENTRIES`

Cap on per-tile counter entries. When full, the table halves (drops the lower half of counters) and continues.

| | |
|---|---|
| **Default** | `10000` |
| **Type** | integer |

---

## MCP Server

LibreWXR ships a built-in [Model Context Protocol](https://modelcontextprotocol.io/) (MCP) server that exposes data tools to LLM agents. Two transports are available: an **HTTP transport** mounted inside the main FastAPI app (reachable by any HTTP-based MCP client — n8n, Claude Code in proxy mode, custom scripts), and a **stdio transport** that runs as a standalone process for local desktop agents like Claude Desktop.

Both transports require the optional `[mcp]` extra:

```bash
pip install -e ".[mcp]"
```

Without the extra, the HTTP transport is silently disabled at startup with a logged error (traceback), and the stdio entry point (`python -m librewxr.mcp` / `librewxr-mcp`) won't import.

### `LIBREWXR_MCP_ENABLED`

Master switch for the MCP HTTP transport. When `false`, no MCP route is mounted and the MCP lifespan is not combined — the app boots lean without any MCP overhead.

The standalone stdio entry point (`python -m librewxr.mcp` / `librewxr-mcp`) is **unaffected** by this flag — it runs independently, reads `state.json` from `LIBREWXR_CACHE_DIR`, and polls its mtime to stay in sync with the running server.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

### `LIBREWXR_MCP_PATH`

URL path where the MCP HTTP transport is mounted inside the FastAPI app. Change this if you need a different endpoint path (e.g. `/api/mcp`) — for example, if your reverse proxy already uses `/mcp` for something else, or you want the endpoint under an API prefix.

| | |
|---|---|
| **Default** | `/mcp` |
| **Type** | string |

---

## WebSocket Push Channel

LibreWXR can push live data to browsers instead of making them poll. The channel is additive: the HTTP JSON API remains the canonical, Rain Viewer-compatible surface, and every topic ships the exact payload its HTTP route returns.

Four topics are available: `weather-maps` (the `/public/weather-maps.json` payload), `alerts` (`/v2/alerts`), `storm-cells` (`/v2/storm-cells`), and `lightning` (a strike stream, snapshot plus per-connection watermark deltas). The three state-derived topics push only when their content actually changes, at the pipeline snapshot cadence; `lightning` pushes on its own fetch loop. Client integration is documented in [`web-integration-guide.md`](web-integration-guide.md#websocket-endpoint).

`LIBREWXR_CORS_ORIGINS` applies to WebSocket connections too: while it is `*` (the default) any origin may connect, and once it lists explicit origins a browser handshake whose `Origin` header is not in the list is closed with code `1008`. Non-browser clients (no `Origin` header) are always allowed. Per-worker connection counts and per-topic subscriber counts are reported in the `websocket` section of `/health`.

### `LIBREWXR_WEBSOCKET_ENABLED` / `LIBREWXR_WEBSOCKET_PATH`

`LIBREWXR_WEBSOCKET_ENABLED` is the master switch for the push channel. When `false`, no WebSocket route is mounted at all - a connect attempt is a plain failed handshake (HTTP 404) rather than a distinguishable "disabled" close - and `/health` reports `{"enabled": false}` without the connection counters. The HTTP JSON API, the tile endpoints, and the MCP server are unaffected.

`LIBREWXR_WEBSOCKET_PATH` is the URL path the endpoint is served on, read at import time the same way `LIBREWXR_MCP_PATH` is. Change it if your reverse proxy already uses `/v2/ws` for something else, or if you want the channel under an API prefix. Use `wss://` from the browser when TLS terminates at the server or at a proxy in front of it.

| | |
|---|---|
| **Default** | `true` / `/v2/ws` |
| **Type** | boolean / string |

---

## Monitoring (Dashboard + Prometheus)

LibreWXR serves two read-only diagnostic surfaces on top of `/health`: a self-contained dashboard page that polls the endpoint from the browser, and a Prometheus text-exposition exporter over the same payload. Both are additive, both are served by every render worker, and neither is authenticated by the server itself - access control belongs to the reverse proxy. See [`dashboard.md`](dashboard.md) for the endpoint overview, the full metric-name table, scrape guidance, and nginx / Caddy / Traefik basic-auth snippets.

### `LIBREWXR_DASHBOARD_ENABLED`

Master switch for the health dashboard page. When `true` (the default), `GET /dashboard` serves a single packaged HTML asset that polls `/health` client-side, by default every 10 seconds; apart from the hot-tile map's MapLibre GL library (unpkg.com) and OpenFreeMap basemap tiles (tiles.openfreemap.org, with an automatic offline canvas fallback), it makes no external requests. When `false`, no route is mounted at all: a request is a plain `404`, the same semantics as the WebSocket channel. `/health` itself is unaffected.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

### `LIBREWXR_DASHBOARD_PATH`

URL path the dashboard page is served on. Read at import time, so a change takes effect on the next restart. Change it if your reverse proxy already owns `/dashboard`, or to put the page under an internal prefix.

| | |
|---|---|
| **Default** | `/dashboard` |
| **Type** | string |

### `LIBREWXR_METRICS_ENABLED`

Master switch for the Prometheus exporter. When `true` (the default), `GET /metrics` renders the exact `/health` payload in Prometheus text-exposition 0.0.4 (`text/plain; version=0.0.4; charset=utf-8`). Every metric is a gauge; per-worker counters reset when the serving worker restarts. When `false`, no route is mounted at all (a plain `404`). No `prometheus_client` dependency is involved - the exposition is rendered from the health dict with stdlib code only.

Building the health payload is moderately expensive (frame-store lock, tile-cache walk, pulse-file scan), so scrape at 15-60 second intervals and never below one second. See [`dashboard.md`](dashboard.md#prometheus-metrics) for the complete metric table and [`dashboard.md`](dashboard.md#per-worker-semantics) for which series are per-worker versus cluster-wide.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

### `LIBREWXR_METRICS_PATH`

URL path the Prometheus exporter is served on. Read at import time, so a change takes effect on the next restart. Set it to something like `/internal/metrics` when `/metrics` is already claimed by another exporter on the same vhost.

| | |
|---|---|
| **Default** | `/metrics` |
| **Type** | string |

### `LIBREWXR_TILE_HISTORY_ENABLED`

Master switch for the tile-request history endpoint. When `true` (the default), every render worker snapshots its cumulative tile-request counters into a bounded in-memory ring and `GET /health/tile-history` serves that ring as JSON. Capture runs on its own cadence whether or not anyone views the dashboard or reads the endpoint. When `false`, no sampling task is started and no route is mounted at all (a plain `404`). `/health` and `/metrics` are unaffected.

| | |
|---|---|
| **Default** | `true` |
| **Type** | boolean |

### `LIBREWXR_TILE_HISTORY_INTERVAL_S`

Seconds between history snapshots. The retained window is `interval_s x max_entries`: the defaults (300 x 288) cover 24 hours per worker. The ring is per-worker and in-memory, so a worker restart resets its window; long-term history belongs to Prometheus via `/metrics`.

| | |
|---|---|
| **Default** | `300` |
| **Type** | integer |
| **Unit** | seconds |

### `LIBREWXR_TILE_HISTORY_MAX_ENTRIES`

Maximum number of snapshots held in the per-worker ring. When full, the oldest snapshot is dropped. Together with `LIBREWXR_TILE_HISTORY_INTERVAL_S` this sets the window: `288` entries at `300` seconds is 24 hours.

| | |
|---|---|
| **Default** | `288` |
| **Type** | integer |

### `LIBREWXR_TILE_HISTORY_PATH`

URL path the tile-request history endpoint is served on. Read at import time, so a change takes effect on the next restart. Change it if your reverse proxy already owns `/health/tile-history`.

| | |
|---|---|
| **Default** | `/health/tile-history` |
| **Type** | string |

---

## RAM Sizing Guide

### Small box (1-2 render workers)

The pipeline holds the shared radar / NWP / satellite / coordinate state; each render worker adds only its tile cache and Python interpreter overhead (~80 MB), so a 1-2 worker deployment tracks the pipeline footprint.

| Coverage | Estimated RAM |
|---|---|
| CONUS + IFS only, 1 worker, 12 frames | ~3-4 GB |
| CONUS + HRRR + IFS, 1 worker, 12 frames | ~4-5 GB |
| ALL regions + IFS only, 1 worker, 12 frames | ~7-8 GB |
| ALL regions + full NWP chain, 1 worker, 12 frames | ~9-10 GB |

> **Note:** The "ALL regions" rows include the always-on RRQPE global observed region — ~350 MB of frame store (12 × ~29 MB past frames) plus ~175 MB of nowcast-extrapolated frames, per [`self-host-sizing.md`](self-host-sizing.md).

### Larger deployments (8+ render workers)

Render workers share radar/NWP/satellite state via memmap, so adding workers doesn't multiply the data RAM — only the per-worker tile cache and Python interpreter overhead (~80 MB).

| Configuration | Pipeline RAM | Render RAM (total) | Total |
|---|---|---|---|
| ALL regions + full NWP chain, 8 workers | ~8-10 GB | ~3-4 GB | ~12-14 GB |
| ALL regions + full NWP chain, 16 workers | ~8-10 GB | ~5-6 GB | ~14-16 GB |
| ALL regions + full NWP chain, 32 workers | ~8-10 GB | ~7-8 GB | ~16-18 GB |

Production observation on an 80-core / 32 GB rack with 32 workers: ~16 GB total RSS settled across both containers.

---

## Example Configurations

### Minimal (personal use, US only)

```bash
LIBREWXR_PUBLIC_URL=http://localhost:8080
LIBREWXR_ENABLED_REGIONS=CONUS
LIBREWXR_NA_NWP_SOURCE=hrrr           # adds HRRR-CONUS for high-res forecasts
LIBREWXR_HRDPS_ENABLED=false          # not needed without Canada
LIBREWXR_AROME_ANTILLES_ENABLED=false
LIBREWXR_WRF_SMN_ENABLED=false
LIBREWXR_EU_NWP_PROFILE=ifs           # IFS only over Europe (we don't show it)
```

Docker memory limit: ~5 GB

### Full coverage, personal / small server (1 worker)

```bash
COMPOSE_PROFILES=multi                # pipeline + 1 render worker
LIBREWXR_WORKERS=1                     # small box; override the 16-worker default
LIBREWXR_PUBLIC_URL=https://radar.example.com
LIBREWXR_ENABLED_REGIONS=ALL
LIBREWXR_NA_NWP_SOURCE=hrrr
LIBREWXR_HRDPS_ENABLED=true
LIBREWXR_EU_NWP_PROFILE=dini_with_icon_eu
LIBREWXR_AROME_ANTILLES_ENABLED=true
LIBREWXR_WRF_SMN_ENABLED=true
```

Docker memory limit: ~10 GB

### Production (full coverage, busy public instance)

In `.env`:
```bash
COMPOSE_PROFILES=multi                # pipeline + N renderer workers
LIBREWXR_PUBLIC_URL=https://radar.example.com
LIBREWXR_ENABLED_REGIONS=ALL
LIBREWXR_NA_NWP_SOURCE=hrrr
LIBREWXR_HRDPS_ENABLED=true
LIBREWXR_EU_NWP_PROFILE=dini_with_icon_eu
LIBREWXR_AROME_ANTILLES_ENABLED=true
LIBREWXR_WRF_SMN_ENABLED=true
# Optional — bigger box than the 16-worker default:
#LIBREWXR_WORKERS=32
```

Then run:
```bash
docker compose pull
docker compose up -d
```

The profile automatically picks per-worker tile cache, coord cache, and render thread defaults (128 MB / 512 entries / 4 threads per worker). Bump `LIBREWXR_NWP_FETCH_CONCURRENCY` above the default 4 if your pipeline container has the RAM headroom.

Defaults: pipeline cap 12 GB, render cap 18 GB, total ~16 GB RSS in practice.

### Lightweight / low-RAM

```bash
LIBREWXR_ENABLED_REGIONS=CONUS
LIBREWXR_MAX_FRAMES=6
LIBREWXR_COORD_CACHE_SIZE=512
LIBREWXR_TILE_CACHE_MB=50
LIBREWXR_ECMWF_INTERPOLATION=false
LIBREWXR_NOWCAST_ENABLED=false
LIBREWXR_NA_NWP_SOURCE=ifs            # skip HRRR — IFS only
LIBREWXR_HRDPS_ENABLED=false
LIBREWXR_AROME_ANTILLES_ENABLED=false
LIBREWXR_WRF_SMN_ENABLED=false
LIBREWXR_SATELLITE_ENABLED=false
LIBREWXR_ALERTS_ENABLED=false
```

Minimizes RAM at the cost of shorter history (1 hour), slower cache hits, no interpolation/nowcast, no regional NWP, no satellite, no alerts. Docker memory limit: ~1.5 GB.

# THE PUBLIC API (API.LIBREWXR.NET) IS CURRENTLY EXPERIENCING ISSUES DUE TO A PROBLEM WITH THE SERVER RACK HOSTING IT. API SERVICE MAY BE INTERRUPTED, SPOTTY, OR NON-FUNCTIONAL UNTIL THIS IS RESOLVED. MY APOLOGIES FOR THE DISRUPTION.

## If you need radar service restored urgently, please use Pirate Weather's instance of LibreWXR instead: https://docs.pirateweather.net/en/latest/API/radar

<p align="center">
  <img src="LibreWXR-Logo.png" alt="LibreWXR" width="200">
</p>

# LibreWXR

A self-hostable, drop-in replacement for the [Rain Viewer](https://www.rainviewer.com/) API. LibreWXR serves weather radar tiles using freely available radar composite data from multiple sources, with full compatibility for any client built against the Rain Viewer v2 API.

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-blue" alt="License: AGPL-3.0-or-later"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="https://github.com/JoshuaKimsey/LibreWXR/actions/workflows/test.yml"><img src="https://github.com/JoshuaKimsey/LibreWXR/actions/workflows/test.yml/badge.svg" alt="Tests status"></a>
  <a href="https://ko-fi.com/librewxr"><img src="https://img.shields.io/badge/Ko--fi-LibreWXR-FF5E5B" alt="Support on Ko-fi"></a>
</p>

<p align="center">
  <img src="docs/readme-hero.png" alt="LibreWXR rendering radar and satellite layers on a map" width="800">
</p>

<p align="center">
  <img src="docs/readme-demo.gif" alt="Animated radar loop rendered by LibreWXR" width="720">
</p>

## Why?

Rain Viewer recently (as of January 1st, 2026) restricted their free API tier. LibreWXR restores the full pre-restriction functionality as a free, self-hosted service:

| | Rain Viewer free tier | LibreWXR (self-hosted) |
|---|---|---|
| Max zoom level | 7 | 12 (configurable) |
| Color schemes | Universal Blue only | 16 schemes + raw grayscale, fully replaceable |
| Satellite layer | None | Global (GOES / Meteosat / Himawari composite) |
| Forecast layer | None | 60-minute nowcast (radar extrapolation + NWP blend) |
| Lightning overlay | None | GOES GLM + Meteosat-12 LI (EUMETSAT side needs a free API key) |
| Image formats | PNG | PNG + WebP (configurable quality) |
| Permitted use | Personal / educational only | Your server: Your terms (AGPL-3.0-or-later)<br /> Public server - api.librewxr.net: CC-BY-4.0 |
| Uptime & rate limits | Best-effort, none guaranteed | Set by your own infrastructure |

<sub>Rain Viewer free-tier details as published at rainviewer.com/api, current as of October 2026.</sub>

Switching an existing client over? The [Rain Viewer → LibreWXR migration guide](docs/rainviewer-migration-guide.md) covers the two-line change most apps need.

Beyond compatibility, the goal is a far more customizable API backend for self-hosters — configurable regions, radar styles, denoising levels, and more — with no limits on what the API can ingest and output beyond what the implementation allows.

## Features

- **Rain Viewer v2 API compatible** — drop-in replacement, no client changes needed
- **All 16 color schemes** — Black & White, Rainviewer Original, Universal Blue, Titan, The Weather Channel (TWC), Meteored, NEXRAD Level III, Rainbow @ Selex SI, Dark Sky, Datameteo Valerio, Viper HD, MRMS CREF, 33/40 Max Storm, MetService NZ (Dark), Windy, Universal Blue: Enhanced Snow, plus raw grayscale — or serve your own complete scheme set with `LIBREWXR_COLOR_SCHEMES_FILE` (a local CSV or any http(s) URL)
- **Custom color palettes** — point `LIBREWXR_COLOR_SCHEMES_FILE` at a local file or any http(s) URL (a GitHub Gist works) and the resolved table becomes the complete scheme set; palette changes hot-reload on the next fetch cycle with the packaged table as fallback
- **Tile sizes** — 256px and 512px
- **Image formats** — PNG and WebP (with configurable lossy/lossless quality)
- **Smoothing** — zoom-adaptive Gaussian blur with seamless tile boundaries
- **Multi-region coverage** — US (CONUS, Alaska, Hawaii, Puerto Rico, Guam) via NOAA MRMS quality-controlled mosaics with IEM fallback, Europe (OPERA pan-European composite, 184 radars across 27 countries) with the DPC Italian national composite (24 radars) filling Italy where OPERA's neighbour-radar fringe falls short, Canada (MSC GeoMet with MRMS blending), Central America (MARN/SNET El Salvador, 120 km), Taiwan (CWA QPESUMS 7-radar composite, 1.4 km observed dBZ), Japan (JMA HRPN gauge-corrected QPE from 20 C-band radars + AMeDAS), SE Asia (MET Malaysia 12-radar composite covering Peninsular Malaysia, Borneo, Brunei, Singapore, and N. Sumatra; PAGASA PANAHON 9-radar composite covering the Philippines), Israel (IMS Bet Dagan C-band radar, ~240 km), plus a global always-on observed bottom tier — NOAA RRQPE (Enterprise Rain Rate GLB-5, satellite-derived observed precipitation across the 60S-70N band) that fills past/current frames wherever no finer radar region claims the pixel
- **Regional NWP chain** — high-resolution rapid-refresh NWP models layered specificity-first: NOAA HRRR (CONUS + Alaska), ECCC HRDPS (Canada + N. CONUS), DMI HARMONIE-AROME DINI (most of populated Europe), DWD ICON-EU (the European remainder), JMA MSM (Japan + Korean Peninsula + Taiwan + Yellow Sea), SMN WRF-DET (Argentina + S. American Cone), and the full Météo-France AROME Outre-Mer family (Antilles, Guyane, Indien, Nouvelle-Calédonie, Polynésie), all on top of ECMWF IFS for global coverage. Soft-feathering at each domain edge prevents visible seams
- **Modular toggles** — every radar source, regional NWP, satellite channel, and the alerts feed has its own enable flag; master switches (`LIBREWXR_RADAR_ENABLED`, `LIBREWXR_REGIONAL_NWP_ENABLED`, `LIBREWXR_SATELLITE_ENABLED`) collapse whole layers in one line for satellite-only or nowcast-only deployments
- **Global observed precipitation animation** — within the 60S-70N band, the global precipitation animation comes from NOAA RRQPE (Enterprise Rain Rate GLB-5), an always-on observed satellite-derived radar region. ECMWF IFS 9 km model data powers the nowcast blend and fills the layer only poleward of the RRQPE band, in the 2-degree fringe excluded by RRQPE's coverage polygon, and when RRQPE declines (missed scans / stale store). Multi-timestep animation auto-scales to match radar history length
- **Optical flow interpolation** — hourly ECMWF IFS frames are interpolated to 10-minute steps using dense motion vectors, so IFS/model coverage animates smoothly like real radar data instead of jumping hour-to-hour (configurable, enabled by default); within the 60S-70N band the observed global precipitation animation comes from RRQPE's native 10-min scans, not interpolation
- **Precipitation nowcasting (experimental)** — 60-minute short-range forecast by extrapolating recent radar forward using optical flow, with configurable blend mode: smooth radar-to-model blending (default), pure radar extrapolation (closest to Rain Viewer), or pure NWP forecast. The model side is taken from the active NWP chain — HRRR over CONUS, ICON-EU/DINI over Europe, WRF-SMN over the S. American Cone, JMA MSM over Japan + adjacent East Asia, IFS elsewhere. Beyond 60 minutes, always uses pure model. Quality varies by weather pattern — works best for steady, organized precipitation; less reliable for fast-developing convection
- **Precipitation motion arrows** — optional Dark Sky-style arrows showing storm movement direction and speed, derived from optical flow. Available for both radar and ECMWF data globally. Supports light and dark styles for different map themes via `?arrows=light` or `?arrows=dark` query parameter
- **Real satellite imagery (GMGSI composite)** — NOAA's hourly global mosaic (GOES-East + GOES-West + Meteosat-9 + Meteosat-10 + Himawari-9, composited by NESDIS) ingested as longwave IR + visible channels and rendered as a VIS-over-LW composite with a natural day/night terminator crossfade. Day side shows continents and clouds as they appear from space; night side shows cold-cloud IR on a transparent basemap. Up to 12 hours of hourly animation with persistent disk caching. Populates the Rain Viewer-compatible `satellite.infrared` endpoint
- **Weather alerts (WMO CAP + NWS)** — global weather alerts polled every 5 minutes from severeweather.wmo.int, fetching each agency's own declared CAP feed (RSS 2.0 or Atom) and resolving national area codes through geocode tables — MeteoAlarm EMMA_ID/NUTS2/NUTS3 regions for Europe, DWD warn cells for Germany, BoM AAC areas for Australia. US alerts come directly from the NWS API, with zone-based alerts (e.g. Tornado Watches) resolved to zone polygons at ingest. Surfaced through a Rain Viewer-extension alerts API (`/v2/alerts`); see [Weather Alerts](docs/alerts.md). Configurable via `LIBREWXR_ALERTS_ENABLED`
- **Snow detection** — per-pixel snow/rain classification. Regional NWP sources classify natively from their own 2-metre temperature field (HRRR-CONUS, HRRR-Alaska, WRF-SMN, DMI DINI, ICON-EU, JMA MSM); ECMWF IFS snowfall ratio fills everywhere else
- **Noise filtering** — configurable dBZ noise floor and speckle removal
- **Pipeline + render-worker architecture** — a data pipeline process fetches all radar / NWP / satellite / alerts / lightning data while one or more render workers serve tiles from a shared memmap snapshot. Split across processes so every core can render in parallel instead of being GIL-bound at one. `COMPOSE_PROFILES=multi` is the shipped default; a legacy `single` profile maps to one render worker with the legacy-single defaults
- **Persistent disk cache** — radar / NWP / satellite / alerts / lightning data and the resolved color palette are cached to disk with atomic writes, surviving restarts and container recreation without re-downloading from upstream. Configurable via `LIBREWXR_CACHE_DIR` (a per-host tempdir fallback is used, with a warning, when unset)
- **External hooks** — the data pipeline can run operator commands when a handoff file is complete (after every `state.json` write, once per new nowcast, after every lightning artifact write), so a post-processing or mirroring script outside LibreWXR needs no poller. Configurable via `LIBREWXR_HOOK_STATE_CMD` / `LIBREWXR_HOOK_NOWCAST_CMD` / `LIBREWXR_HOOK_LIGHTNING_CMD`; see [External Hooks](docs/configuration-reference.md#external-hooks)
- **Network split mode** — run the data pipeline on one server and render workers on others: the pipeline publishes each snapshot and the files it names to an object store (any `fsspec` URL), and `python -m librewxr.snapshot_pull` on each render host brings them into its own cache for render-only workers. See [Network Split Mode](docs/network-split.md)
- **Memory-efficient storage** — radar frames, NWP grids, satellite frames, and nowcast data are all backed by memory-mapped files, letting the OS page cache manage physical RAM instead of pinning data on the heap. Pages are reclaimed under memory pressure and re-faulted on access
- **Smart fetch optimization** — radar sources skip re-downloading frames already in memory (only ~1 of 12 frames is new each cycle), NWP models skip redundant S3 fetches when the model run hasn't changed, and parallel NWP fetches are concurrency-capped via `LIBREWXR_NWP_FETCH_CONCURRENCY` so peak transient RAM stays bounded
- **Health endpoint** — `/health` for monitoring uptime, per-component memory breakdown, frame count, NWP chain status, alerts status, MCP mount state, websocket channel status (connections, per-topic subscribers), color-scheme status (`color_schemes`), and cache state, plus a `cluster` aggregation of per-worker stats in multi-worker deployments
- **MCP server** for AI agents — query precipitation nowcast, active weather alerts, storm cells, and recent lightning strikes via Model Context Protocol. HTTP transport mounted at `/mcp` for n8n-style automation; stdio transport for local agents like Claude Desktop. See [MCP server](#mcp-server-librewxr-extension) below.
- **Storm-cell detection** — convective cells detected on radar frames each cycle via connected-component labeling at a configurable dBZ threshold. Overlay them on tiles with `?cells=light|dark` (parallel to `?arrows=`). See [Storm-Cell Detection](docs/storm-cells.md).
- **Lightning overlay** — flash points from NOAA GOES GLM (GOES-East + GOES-West) plus, with a free EUMETSAT API key, the Meteosat-12 Lightning Imager (Europe / Africa / the Atlantic / the western Indian Ocean), drawn on radar tiles with `?lightning=dots`/`bolts`; each frame shows the strikes from its own 10-minute window, and the 2-hour default retention matches the radar frame history so the overlay persists across the whole timeline. Also queryable via `/v2/lightning` and the MCP `get_recent_lightning` tool. See [Lightning](docs/lightning.md).
- **WebSocket push channel** — additive /v2/ws endpoint that pushes the exact weather-maps, alerts, storm-cells, and lightning payloads the moment they change, so clients can stop polling; lightning arrives as a live delta stream. Configurable via LIBREWXR_WEBSOCKET_ENABLED / LIBREWXR_WEBSOCKET_PATH. See [Web Integration Guide](docs/web-integration-guide.md#websocket-endpoint).
- **Fully configurable** — all tunable parameters exposed via environment variables

## Current Limitations

- **Limited radar coverage outside US / Canada / Europe / Central America / Taiwan / Japan / SE Asia / Israel** — real radar composites cover the US (CONUS, Alaska, Hawaii, Puerto Rico, Guam), Canada, El Salvador and its neighbours, Europe (via OPERA pan-European composite + DPC for Italy), Taiwan (CWA QPESUMS), Japan (JMA HRPN), Malaysia + Borneo + Brunei + Singapore + N. Sumatra (MET Malaysia), the Philippines (PAGASA PANAHON), and Israel (IMS Bet Dagan). Within the 60S-70N band, the precipitation layer outside these radar domains is satellite-derived OBSERVED data (NOAA RRQPE, Enterprise Rain Rate GLB-5) — an IR-based estimate at 0.04° rather than radar-grade detail. Only poleward of the RRQPE band, in the fringe excluded by RRQPE's coverage polygon, and when RRQPE declines does the regional NWP chain on top of ECMWF IFS fill in — that's a complete picture of global precipitation, but those regions are modelled output, not direct radar observation
- **Experimental nowcasting** — precipitation nowcast uses optical flow extrapolation blended with whichever regional model is active in the active NWP chain (or ECMWF IFS where none is), which works well for steady, organized precipitation but is less reliable for fast-developing convection, cell initiation/dissipation, or complex terrain effects
- **Satellite is hourly, not real-time** — GMGSI publishes one composite per hour with tens of minutes of latency from observation. Native per-satellite feeds (GOES, Himawari, Meteosat) refresh every 5–15 minutes, but at the cost of seam-blending and reprojection work that GMGSI handles upstream. GMGSI also caps at ±72.7° latitude — the deep polar regions are out of frame
- **Lightning coverage follows the GOES + MTG observation footprints** — strikes come from the GOES-East + GOES-West geostationary disks (roughly the Americas, the Atlantic, and the eastern Pacific, to about ±57° latitude per satellite) plus EUMETSAT's Meteosat-12 Lightning Imager at 0°E (Europe, Africa, the Atlantic, and the western Indian Ocean, to about ±79° latitude — enabled with a free EUMETSAT API key). The roughly 80°E–170°E band — South and East Asia and the Maritime Continent — sits outside both views, so no lightning overlay is available there

## API Stability

As of 1.0.0, LibreWXR's public surface is declared stable and follows
semantic versioning - breaking changes to this surface only land in a new
major version:

- **Rain Viewer-compatible HTTP endpoints** - `/v2/weather-maps.json`
  (mirrored at `/public/weather-maps.json`), the radar, satellite, and
  coverage tile endpoints, and the `/v2/alerts`, `/v2/storm-cells`, and
  `/v2/lightning` JSON endpoints, including their response shapes.
- **Tile parameters** - the tile path segments (`timestamp`, `size`,
  zoom/x/y or `lat,lon` window pairs, `color`, the combined `smooth_snow`
  segment, `ext`) and the `arrows`, `cells`, and `lightning` query
  parameters.
- **MCP tools** - `get_precip_nowcast`, `get_active_alerts`,
  `get_storm_cells`, and `get_recent_lightning`, the `/mcp` transport and
  stdio entry point, and the server-card discovery document.
- **WebSocket topics** - `weather-maps`, `alerts`, `storm-cells`, and
  `lightning`, with their payload shapes.

The ops endpoints (`/health`, `/metrics`, `/dashboard`,
`/health/tile-history`) are additive within 1.x: new sections and fields
may appear, but existing ones are not renamed or removed. Everything
else - internal modules, on-disk cache and `state.json` formats,
configuration defaults - may change in any release, so pin exact image
tags when stability matters.

## Coverage

LibreWXR fuses native radar from regional networks across multiple
continents and layers a chain of high-resolution NWP models on top of
ECMWF IFS for global coverage.

**Radar composites:**

![Radar coverage map](docs/coverage-map-radar.png)

**Regional NWP models:**

![Regional NWP coverage map](docs/coverage-map-models.png)

Polygon shapes follow each grid's actual projected domain (LCC, polar
stereographic, LAEA, rotated lat/lon, or regular lat/lon) — not a
misleading lat/lon bounding box — so the curved edges visible on HRRR,
HRDPS, DMI DINI, OPERA, WRF-SMN, and JMA MSM are the real coverage
boundaries. See [`docs/coverage.md`](docs/coverage.md) for a labelled
breakdown of each polygon (resolution, projection, cycle cadence).
Regenerate both PNGs with
[`scripts/generate_coverage_map.py`](scripts/generate_coverage_map.py)
after adding or changing a radar source or NWP grid (the script header
documents the throwaway venv recipe).

### Radar regions

Fifteen radar composites — US (CONUS, Alaska, Hawaii, Puerto Rico, Guam), Canada, Central America, Europe (OPERA pan-European composite + DPC for Italy), Taiwan, Japan, Peninsular + East Malaysia, the Philippines, and Israel — plus the always-on global `RRQPE` observed band. Per-region codes, sources, resolutions, and station counts live in [`docs/coverage.md`](docs/coverage.md); what each region costs in frame memory is in [`docs/self-host-sizing.md`](docs/self-host-sizing.md).

Region groups: `CONUS`, `US`, `CANADA`, `CENTRAL_AMERICA`, `EUROPE`, `SOUTHEAST_ASIA`, `TAIWAN`, `JAPAN`, `MIDDLE_EAST`, `ALL` — freely mixable with individual regions, e.g. `LIBREWXR_ENABLED_REGIONS=CONUS,EUROPE`.

### Regional NWP chain

LibreWXR layers regional NWP models on top of the global IFS layer using
a **specificity-first chain**: at each pixel, the chain dispatches to
the narrowest model whose domain covers it, falling through to wider
models elsewhere. Soft feathering at every domain edge prevents visible
seams where domains meet.

The full model-by-model table (coverage, resolution, projection, cycle cadence, and per-model toggles) is in [`docs/coverage.md`](docs/coverage.md); fine-tuning knobs (`LIBREWXR_*_PUBLISH_DELAY_MINUTES`, `LIBREWXR_*_DBZ_OFFSET`) and the default global-coverage recipe are in [`docs/configuration-reference.md`](docs/configuration-reference.md).

The active chain is logged at startup as `NWP chain: [...]` and surfaced under `/health` for verification.

## Quick Start

LibreWXR always runs as a data pipeline plus one or more render workers.
Docker Compose starts both services for you; the only thing to choose is
how many render workers to run. See [Deployment](#deployment) for the
full architecture.

### Docker

The image is on GitHub Container Registry - multi-arch (`linux/amd64` +
`linux/arm64`) and anonymously pullable. Every release is published with
its exact version tag, plus `latest` and per-commit `sha-*` tags:

```bash
docker pull ghcr.io/joshuakimsey/librewxr:latest
```

That fetches the application image on its own - use it for a custom
compose file, `docker run`, or another orchestrator. The standard
deployment also needs the compose file and `.env.example`, which live in
the repository, so clone first, then pull and start:

```bash
git clone https://github.com/JoshuaKimsey/LibreWXR.git
cd LibreWXR
cp .env.example .env
# Edit .env - set COMPOSE_PROFILES=multi and size LIBREWXR_WORKERS to your box
docker compose pull
docker compose up -d
```

`docker-compose.yml` starts a `pipeline` service (fetches all data and
writes a shared snapshot) and a `renderer` service (serves tiles); both
run the published image, selected by `LIBREWXR_IMAGE_TAG` in `.env`
(default `latest`). Set `LIBREWXR_IMAGE_TAG` to an exact release tag (see
the GitHub releases page) to stay on a release, or a `sha-*` tag to
follow a specific build. Profile, worker-count, and cache defaults are
identical to the build path - see
[Docker (build from source)](#docker-build-from-source) below.

### Customizing the deployment (.env)

`.env` works the same whether you pulled the image or built it - compose
feeds both services from it (`env_file: .env`), and nothing is baked into
the image. Most `LIBREWXR_*` settings take effect by editing `.env` and
recreating: `docker compose up -d` (a plain `restart` will not re-read
`.env`, and the vars below are consumed by compose, not the container).

A few vars are managed by the compose file instead of `.env`:

- **Compose interpolation only** - read by the YAML itself, never passed
  to the app: `COMPOSE_PROFILES`, `LIBREWXR_IMAGE_TAG`, `LIBREWXR_PORT`
  (the host side of the published port mapping),
  `LIBREWXR_PIPELINE_MEMORY`, `LIBREWXR_RENDER_MEMORY`.
- **Pinned by compose** - the `environment:` block in the YAML beats
  `.env` inside the container: `LIBREWXR_CACHE_DIR` (`/data/cache`,
  backed by a named volume), `LIBREWXR_LOG_FILE` (`/logs/librewxr.log`,
  bind-mounted to `./logs`), and on the renderer `LIBREWXR_PORT`
  (container side, always 8080) and `LIBREWXR_RENDER_ONLY` (`1`).
  Setting any of these in `.env` has no effect under the stock compose
  file.

Knobs that need container-level changes - a volatile-cache tmpfs mount,
TLS cert files, a custom cache path - go in a gitignored
`docker-compose.override.yml`: compose merges it automatically and it
survives `git pull`. A local palette file works the same way — bind-mount
it into the pipeline service and point `LIBREWXR_COLOR_SCHEMES_FILE` at the
in-container path; an http(s) URL palette needs no mount.
Recipes and the full per-variable reference:
[`docs/configuration-reference.md`](docs/configuration-reference.md).

### Docker (build from source)

To build from the checkout instead of pulling - for example when
patching the source or running a local commit - the compose file keeps
`build: .` on both services, and these commands build and deploy it:

```bash
git clone https://github.com/JoshuaKimsey/LibreWXR.git
cd LibreWXR
cp .env.example .env
# Edit .env - set COMPOSE_PROFILES=multi and size LIBREWXR_WORKERS to your box
docker compose up -d --build
```

The app reads `COMPOSE_PROFILES` to pick sensible defaults for worker
counts, cache sizes, thread pools, and memory limits. The multi defaults
target an 80-core / 32 GB rack (16 render workers, 12 GB pipeline cap,
18 GB render cap). Tune `LIBREWXR_WORKERS` and the
`LIBREWXR_PIPELINE_MEMORY` / `LIBREWXR_RENDER_MEMORY` env vars in
`.env` for smaller hardware — for a laptop or small VPS,
`LIBREWXR_WORKERS=1` or `2` is plenty.

`COMPOSE_PROFILES=single` still works as a legacy compatibility alias: it
starts the same two services with 1 render worker and the legacy-single
cache defaults, and logs a startup warning. See
[Single-Mode Migration](docs/single-mode-migration.md).

### Manual

Requires Python 3.11+.

```bash
git clone https://github.com/JoshuaKimsey/LibreWXR.git
cd LibreWXR
python3 -m venv .venv
source .venv/bin/activate
pip install .
# Optional extras:
#   pip install -e ".[mcp]"   # MCP server (AI agents, n8n, Claude Desktop)
cp .env.example .env
# Edit .env to taste
python -m librewxr.main
```

The server starts at `http://localhost:8080` by default. Run with no
flags, `main.py` auto-spawns the data pipeline as a child process and
runs this process as a render worker (1 uvicorn worker unless
`LIBREWXR_WORKERS` is set). It begins serving tiles immediately; radar
data loads in the background after startup.

For dedicated multi-process operation — an existing pipeline plus
separate render workers — run the data pipeline as a sidecar and start
the render workers with `LIBREWXR_RENDER_ONLY=1`:

```bash
export LIBREWXR_CACHE_DIR=/path/to/shared/cache    # recommended, shared

# Terminal 1 — data pipeline
python -m librewxr.data_pipeline

# Terminal 2 — tile-server worker pool
LIBREWXR_RENDER_ONLY=1 python -m librewxr.main
```

Both processes need the same `LIBREWXR_CACHE_DIR` pointed at a shared
directory. When it is unset, the app falls back to a per-host tempdir
(`<tmp>/librewxr-cache`) with a one-time warning.

### Auto-updating a Docker deployment

`scripts/update.sh` is the optional update helper for image deployments.
When run, it:

1. Fetches `origin` and fast-forwards the checkout - the compose file, `.env.example`, and the scripts come from git, not from the image.
2. Reconciles `.env` against the pulled `.env.example`, appending settings added upstream so new `LIBREWXR_*` variables land before the restart (existing values are never modified; a backup is written to `.env.bak`).
3. Runs `docker compose pull` then `docker compose up -d` to move both services onto the current `LIBREWXR_IMAGE_TAG`. A pull with nothing new is cheap, so the script is safe to schedule via cron or a systemd timer.

The script is a **no-op by default** on any host. To opt in on a production host:

```bash
touch /path/to/LibreWXR/.auto-update-enabled
```

(Or export `LIBREWXR_AUTO_UPDATE=1` in the environment.) This sentinel is in `.gitignore`, so cloning the repo on a development machine will *not* accidentally enable auto-updates.

A typical cron entry for hourly updates:

```cron
0 * * * * /path/to/LibreWXR/scripts/update.sh >> /var/log/librewxr-update.log 2>&1
```

Use `scripts/update.sh --dry-run` to see what the script would do without making any changes; dry-run is always allowed regardless of the sentinel. `--help` prints the full mode list. `--env` reconciles `.env` with `.env.example` on its own (no pull, no restart).

Deployments that build the image locally instead of pulling a published one are still supported: `scripts/update.sh --build` performs a source rebuild (`docker compose up -d --build`) rather than pulling an image. To move such a deployment onto the published images, see [Transitioning a source-built deployment to the published images](#transitioning-a-source-built-deployment-to-the-published-images) below.

### Transitioning a source-built deployment to the published images

Deployments that built from source (`docker compose up -d --build`) switch
to pulled images in place - the cache volume, bind mounts, logs, and
gitignored `docker-compose.override.yml` all survive. One-time steps:

```bash
git pull --ff-only   # brings the compose image: keys and scripts/update.sh
# in .env: pin LIBREWXR_IMAGE_TAG to a release tag (recommended - a pinned
# tag means docker compose pull never advances until you choose to upgrade)
docker compose pull    # ~370 MB on first pull
docker compose up -d   # no --build from here on
```

Extra services declared in the override file (a tunnel, a proxy) are
untouched - compose only recreates services whose image or config
changed. Verify with `docker compose ps` (both services show the image tag
you pinned) and `/health`. If anything looks wrong, `docker compose up -d --build`
drops you straight back onto a local build from the checkout. Finally
point the cron entry at `scripts/update.sh` (same sentinel opt-in and
flags) - from then on updates are pulls, not rebuilds. Cron entries
created for the previous source-based updater should be repointed the
same way; source checkouts that keep building locally can schedule
`scripts/update.sh --build` instead.

## Usage

### As a Rain Viewer replacement

Point any Rain Viewer-compatible client at your LibreWXR instance. The only change needed is replacing the Rain Viewer host URL with your LibreWXR URL.

For example, in JavaScript:

```javascript
// Before (Rain Viewer)
const apiUrl = "https://tilecache.rainviewer.com";

// After (LibreWXR)
const apiUrl = "http://localhost:8080";
```

### API Endpoints

#### Metadata

```
GET /public/weather-maps.json
```

Returns available radar timestamps and the host URL, matching Rain Viewer's response format:

```json
{
  "version": "2.0",
  "generated": 1773037528,
  "host": "http://localhost:8080",
  "radar": {
    "past": [{"time": 1773030600, "path": "/v2/radar/1773030600"}, ...],
    "nowcast": [{"time": 1773038400, "path": "/v2/radar/1773038400"}, ...],
    "colorSchemes": [{"id": 0, "name": "Black and White"}, {"id": 7, "name": "Rainbow @ Selex SI"}, ...]
  },
  "satellite": {"infrared": [{"time": 1773030600, "path": "/v2/satellite/1773030600"}, ...]}
}
```

#### Radar Tiles

```
GET /v2/radar/{timestamp}/{size}/{z}/{x}/{y}/{color}/{smooth}_{snow}.{ext}
```

| Parameter | Values | Description |
|---|---|---|
| `timestamp` | Unix timestamp | From the metadata endpoint |
| `size` | `256`, `512` | Tile size in pixels |
| `z` | integer | Zoom level |
| `x`, `y` | integer-valued strings | Standard slippy map tile coordinates — segments containing a dot are interpreted as lat/lon (see the Radar Point Tiles section) |
| `color` | `0`-`15`, `255` by default | Color scheme (custom palettes redefine the ID space — see below) |
| `smooth` | `0`, `1` | Enable smoothing |
| `snow` | `0`, `1` | Enable snow precipitation colors |
| `ext` | `png`, `webp` | Image format |

**Optional query parameters:**

| Parameter | Values | Description |
|---|---|---|
| `arrows` | `light`, `dark` | Draw precipitation motion arrows (light for dark maps, dark for light maps) |
| `cells` | `light`, `dark` | Draw detected storm-cell markers (light for dark maps, dark for light maps) |
| `lightning` | `""`, `1`, `true`, `dots`, `bolts` | Draw lightning strike glyphs (`""` / `1` / `true` / `dots` = energy-scaled dots, `bolts` = bolt glyphs; default off, unknown values fall back to off silently) |

Ready-made integration snippets: see [`docs/web-integration-guide.md`](docs/web-integration-guide.md) and the [Examples](#examples) section below.

**Color schemes:**

<!-- BEGIN GENERATED: color-scheme-table -->
| ID | Name |
|---|---|
| 0 | Black and White |
| 1 | Rainviewer Original |
| 2 | Universal Blue |
| 3 | Titan |
| 4 | The Weather Channel (TWC) |
| 5 | Meteored |
| 6 | NEXRAD Level III |
| 7 | Rainbow @ Selex SI |
| 8 | Dark Sky |
| 9 | Datameteo Valerio |
| 10 | Viper HD |
| 11 | MRMS CREF |
| 12 | 33/40 Max Storm |
| 13 | MetService NZ (Dark) |
| 14 | Windy |
| 15 | Universal Blue: Enhanced Snow |
| 255 | Raw (grayscale) |
<!-- END GENERATED: color-scheme-table -->

#### Radar Point Tiles (Lat/Lon Windows)

A fixed-location variant of the radar tile endpoint, centered on an EPSG:4326 coordinate instead of a tile index:

```
GET /v2/radar/{timestamp}/{size}/{z}/{lat}/{lon}/{color}/{smooth}_{snow}.{ext}
```

| Parameter | Values | Description |
|---|---|---|
| `lat`, `lon` | decimal degrees | Image center; path segments containing a dot are treated as lat/lon, plain integer segments as x/y tile indices |
| `size` | `256`, `512` | Image size (intermediate values quantize: `< 512` becomes `256`) |

The center is snapped to the nearest pixel at that zoom; longitude wraps across the antimeridian and latitude clamps to the Web Mercator limit. Unknown timestamps return 404; no-data areas return a transparent 200 PNG; a timestamp of `0` aliases the latest frame, with the resolved timestamp returned in the `X-Frame-Timestamp` header. The `?arrows=` / `?cells=` / `?lightning=` parameters are tile-mode only; the coverage variant is `/v2/coverage/0/{size}/{z}/{lat}/{lon}/0/0_0.png`.

#### Satellite Tiles

```
GET /v2/satellite/{timestamp}/{size}/{z}/{x}/{y}/0/0_0.{ext}
```

| Parameter | Values | Description |
|---|---|---|
| `timestamp` | Unix timestamp | From `satellite.infrared` in the metadata endpoint |
| `size` | `256`, `512` | Tile size in pixels |
| `z`, `x`, `y` | integers | Standard slippy map tile coordinates |
| `ext` | `png`, `webp` | Image format |

Returns NOAA GMGSI satellite tiles: the daytime side shows visible reflectance (continents, oceans, sunlit clouds); the night side falls through to longwave IR. Hourly cadence, global between ±72.7° latitude.

#### Coverage Tiles

```
GET /v2/coverage/0/{size}/{z}/{x}/{y}/0/0_0.png
```

Returns tiles showing where radar data exists (white semi-transparent overlay). A lat/lon window variant is also available at `/v2/coverage/0/{size}/{z}/{lat}/{lon}/0/0_0.png` — see the Radar Point Tiles section for the dot rule and semantics.

#### Weather Alerts (LibreWXR extension)

```
GET /v2/alerts
GET /v2/alerts?lat={lat}&lon={lon}
GET /v2/alerts?bbox=west,south,east,north
```

Returns active weather alerts as a GeoJSON `FeatureCollection`. Each feature carries a `Polygon` or a `MultiPolygon` geometry (merged alerts whose areas do not form one part), with `title`, `severity`, `time`, `expires`, `description`, `regions` (the semicolon-joined area descriptions of the merged alert) and `uri` properties — fed by the WMO CAP feed (global, per-agency RSS 2.0 / Atom feeds) and the NWS API (US direct), with national area codes resolved through geocode tables and US zone-based alerts (e.g. Tornado Watches) resolved to zone polygons at ingest. Point queries (`lat`/`lon`) return containing alerts; `bbox=W,S,E,N` returns intersecting alerts; `simplify` sets polygon simplification in meters (default 1000, `0` = full resolution). Returns `503` if `LIBREWXR_ALERTS_ENABLED=false`. See [Weather Alerts](docs/alerts.md).

#### Storm Cells (LibreWXR extension)

```
GET /v2/storm-cells
GET /v2/storm-cells?lat={lat}&lon={lon}&radius_km={radius}
GET /v2/storm-cells?format=json
```

Returns detected storm cells from the latest radar frame as a GeoJSON `FeatureCollection` (one `Point` feature per cell centroid; `format=json` returns a plain `{generated_at, cells}` payload instead). Each cell carries `area_km2`, `max_dbz`, `motion_speed_kmh` / `motion_heading_deg` (null when no motion data), and `region`. `lat` + `lon` + `radius_km` (default 100) filter to a search radius. Returns `503` when storm-cell detection is disabled.

#### Lightning (LibreWXR extension)

```
GET /v2/lightning
GET /v2/lightning?lat={lat}&lon={lon}&radius_km={radius}
GET /v2/lightning?bbox=west,south,east,north
```

Returns recent lightning strikes as a GeoJSON `FeatureCollection` of `Point` features, each carrying `utc`, `energy` (joules for GOES GLM; flash radiance in mW·m⁻²·sr⁻¹ for Meteosat-12), and `satellite` (`goes18` / `goes19` / `meteosat12`) properties. With no parameters it returns the last 30 minutes; the full 2-hour retention is available via `minutes=120`. `lat` + `lon` (with optional `radius_km`, default 25) returns strikes within distance of the point; `bbox=west,south,east,north` returns strikes inside the rectangle. `minutes` sets the lookback window (clamped to the 2-hour retention) and `limit` caps the results newest-first (default: the full window). Returns `503` when lightning is disabled. Prefer `bbox` or point + `radius_km` during severe outbreaks, and `limit` to cap a large window.

#### WebSocket (LibreWXR extension)

```
WS /v2/ws
WS /v2/ws?topics=weather-maps,lightning
```

Pushes the same JSON payloads as the HTTP endpoints — the weather-maps catalog, alerts, and storm cells as soon as their content changes, and lightning as a snapshot plus a live delta stream — so clients can replace polling. The HTTP API remains the canonical Rain Viewer-compatible surface; the default topic is `weather-maps`, and `LIBREWXR_WEBSOCKET_ENABLED=false` disables the channel outright (the route is simply absent). See [Web Integration Guide](docs/web-integration-guide.md#websocket-endpoint) for the full protocol.

#### Health

```
GET /health
```

Returns server status, its running version, frame count, cache usage, NWP chain state, satellite cache state, alerts status, lightning status, MCP mount state, websocket channel status (connections, per-topic subscribers), and per-component memory breakdown, plus a `cluster` aggregation of per-worker stats in multi-worker deployments.

`GET /dashboard` serves a self-contained operational dashboard page (packaged HTML; the only external requests are the hot-tile map's MapLibre GL library from unpkg.com and OpenFreeMap basemap tiles, with an automatic offline canvas fallback) that polls `/health` client-side; `GET /metrics` exposes the same payload in Prometheus text-exposition format. Both are toggleable (`LIBREWXR_DASHBOARD_ENABLED`, `LIBREWXR_METRICS_ENABLED`) and ship no built-in auth. See [Health Dashboard and Prometheus Metrics](docs/dashboard.md).

#### MCP Server (LibreWXR extension)

LibreWXR exposes an [MCP (Model Context Protocol)](https://modelcontextprotocol.io/) endpoint for AI agents and automation pipelines. Four tools are available:

- `get_precip_nowcast(lat, lon, minutes=60)` — returns future precipitation frames (up to 60 minutes ahead) with dBZ, rain rate (mm/h), data source (`radar` | `nwp` | `none`), blend weight, and coverage (`in_range` | `out_of_range`).
- `get_active_alerts(lat, lon, radius_km=25, severity=None)` — returns a GeoJSON FeatureCollection of alerts within `radius_km` from the merged WMO + NWS store; US zone-based alerts (e.g. Tornado Watches) are resolved to zone polygons at ingest. Returns an empty collection when alerts are disabled or none match; never raises.
- `get_storm_cells(lat, lon, radius_km=100)` — returns a list of detected storm cells within `radius_km` of the point. Each cell dict: `{lat, lon, area_km2, max_dbz, motion_speed_kmh, motion_heading_deg, region}`. Returns an empty list when detection is disabled or no cells are within range; never raises.
- `get_recent_lightning(lat, lon, radius_km=100.0, bbox=None, minutes=30.0, limit=2000)` — returns recent lightning strikes (GOES GLM + EUMETSAT MTG LI when configured) near a point, inside a `bbox`, or across the held window; `minutes` defaults to 30 and clamps to the 2-hour retention. Each strike dict: `{lat, lon, utc, energy, satellite}` (`energy` is joules for GOES, flash radiance in mW·m⁻²·sr⁻¹ for Meteosat-12). Returns an empty list when lightning is disabled or nothing matches; never raises.

The endpoint is mounted at `LIBREWXR_MCP_PATH` (default `/mcp`) when the `[mcp]` extra is installed and `LIBREWXR_MCP_ENABLED=true` (the default). Failures (missing extra, build error) are silently skipped so the REST API still boots; the `/health` endpoint surfaces the actual mount state as `mcp: {enabled, mounted, path, tools}`.

Two transport modes:
- **HTTP (primary, default, for n8n / hosted agents):** POST a JSON-RPC `initialize` request to `<public_url>/mcp`, then call tools via JSON-RPC `tools/call`. The HTTP transport is stateless — each request is self-contained, no `Mcp-Session-Id` is required, and any render worker can serve any request (what makes multi-worker deployments behind a load balancer work).
- **stdio (for local agents like Claude Desktop):** run the `librewxr-mcp` console entry. Requires `LIBREWXR_CACHE_DIR` pointing at the same shared volume the data pipeline (auto-spawned by `librewxr.main`) writes `state.json` into.

See [`docs/mcp-server.md`](docs/mcp-server.md) for full install instructions, transport configuration, example client configs (Claude Desktop, n8n), and the tool reference.

Instances self-describe via `/.well-known/ai-catalog.json` and `<mcp path>/server-card` (SEP-2127 draft) — see [docs/mcp-server.md#discovery](docs/mcp-server.md#discovery).

## Configuration

All settings are configured via environment variables (or a `.env` file). Copy `.env.example` to `.env` and adjust as needed. Every setting has a sensible default, so the service boots with zero configuration:

```bash
LIBREWXR_PUBLIC_URL=https://radar.example.com   # advertised in metadata responses
LIBREWXR_CACHE_DIR=/var/lib/librewxr            # persistent disk cache shared by pipeline + renderers
LIBREWXR_ENABLED_REGIONS=ALL                    # radar regions to enable (see [Coverage](#radar-regions))
LIBREWXR_WORKERS=8                              # render workers, ideally one per physical core
```

(Under the stock `docker-compose.yml`, `LIBREWXR_CACHE_DIR` is pinned to
`/data/cache` in-container via the `librewxr-cache` named volume - that
line is the bare-metal form; a custom container path needs a
`docker-compose.override.yml`.)

Per-source toggles — every radar source, regional NWP model, satellite channel, and the alerts feed — all default to `true`; sources enable by convention, so you only turn off what you don't need.

The full surface (every `LIBREWXR_*` variable with type, default, and range — including per-source NWP publish delays, dBZ calibration offsets, source base URLs, and the external color-palette table) lives in [`docs/configuration-reference.md`](docs/configuration-reference.md), with inline comments in [`src/librewxr/config.py`](src/librewxr/config.py). See `.env.example` for detailed descriptions and tuning guidance for each setting.

## Deployment

LibreWXR runs as a data pipeline plus one or more render workers,
sharing state via memmap files + a `state.json` snapshot on a shared
volume. Docker Compose starts both for you; the `pipeline` and
`renderer` services both belong to the `multi` profile (a legacy
`single` profile starts the same pair). The process layout and data
flow diagrams are in [Architecture](#architecture) below.

```bash
# In .env
COMPOSE_PROFILES=multi

# Then:
docker compose up -d
```

For a laptop, small VPS, or home server, keep the same architecture but
run fewer render workers (`LIBREWXR_WORKERS=1` or `2`). Bare metal,
`python -m librewxr.main` auto-spawns the pipeline and runs one render
worker unless `LIBREWXR_WORKERS` is set.

Tiles are served with `Cache-Control: public, max-age=300`, so any caching
reverse proxy or free-tier CDN works out of the box — for most
self-hosting scenarios, one worker behind Cloudflare is sufficient. RAM
and scaling tables (per-worker-count and per-audience) live in
[`docs/self-host-sizing.md`](docs/self-host-sizing.md). Coming from the
removed one-process deployment: [`docs/single-mode-migration.md`](docs/single-mode-migration.md).

## Architecture

### Process layout

The data pipeline fetches and stores everything; the render side scales
to N worker processes that each map the same files, so 32 workers don't
cost 32× the radar/NWP RAM — just the per-worker tile cache and Python
interpreter overhead.

```
┌────────────────────────────────────────┐    ┌────────────────────────────────────────┐
│   data-pipeline                        │    │   tile-server                          │
│   (one asyncio process)                │    │   (N uvicorn workers,                  │
│                                        │    │    LIBREWXR_RENDER_ONLY=1)             │
│   [radar/NWP/sat/alerts/lightning] ──┐ │    │                                        │
│                                      │ │    │       ┌──> Worker 1 ─┐                 │
│   [Fetchers] ──> [Memmap stores +    │ │    │       ├──> Worker 2 ─┤                 │
│                   state.json         │ │    │       ├──> Worker 3 ─┼──> tiles + API  │
│                   snapshot]          │ │    │       ├──> ...      ─┤                 │
│                                      │ │    │       └──> Worker N ─┘                 │
└────────────────────────────────────────┘    │       (each polls state.json mtime and │
                  │                           │        re-loads stores on change)      │
                  │                           └────────────────────────────────────────┘
                  │                                            │
                  └──────────── shared volume (LIBREWXR_CACHE_DIR) ────────────┘
                                  (memmap files + state.json)
```

This is the right architecture for any deployment — the pipeline/render
split hands one core to each render process instead of serializing the
render path through a single process's GIL, and a fetch crash in the
pipeline no longer takes the tile server down. Production observation on
an 80-core / 32 GB rack: ~16 GB total RSS, all cores active under load.

### Data flow

```
[MRMS / IEM]       ──┐
[MSC Canada]       ──┤
[MARN El Salvador] ──┤
[OPERA / DPC]      ──┼──> [Radar Frames (memmap)] ───┐
[CWA / JMA HRPN]   ──┤     (N frames, multi-region)  │
[MET Malaysia]     ──┤                                │
[PAGASA]           ──┤                                │
[IMS Israel]       ──┘                                │
                                                      │
[HRRR / HRRR-AK]   ──┐                                ├──> [Nowcast Store (memmap)]
[HRDPS]            ──┤                                │     (radar extrap + NWP blend,
[DMI DINI]         ──┤   ┌─> [NWP Chain (memmap)] ───┤      6 frames / 60 min)
[ICON-EU]          ──┼───┤    (per-source feather +   │
[AROME-OM family]  ──┤   │     specificity-first      │
[WRF-SMN]          ──┤   │     blending)              ├──> [FastAPI + Tile Renderer]
[JMA MSM]          ──┤   │                            │      (per-worker LRU cache)
[ECMWF IFS]        ──┘   │                            │
                          │                            │
                          └─> [Optical Flow Interp] ───┤      [Satellite Tile Renderer]
                              (hourly → 10-min)        │       (VIS-over-LW composite)
                                                       │
[NOAA GMGSI S3] ─> [LW + VIS frames] ──> [Disk Cache] ─┤
   (hourly global mosaic)                (atomic writes)│
                                                       │
[WMO CAP] ───────> [Alert Store] ──────────────────────┤
   (per-agency feeds + MeteoAlarm / DWD / BoM geocodes)
                                                       │
[GOES GLM + MTG LI] ─> [Lightning Store] ──────────────┘
   (NOAA NODD S3 + EUMETSAT Data Store, 5-min loop)
```

All stores are memmap-backed — the OS page cache manages physical RAM
and pages are reclaimed under pressure, so total resident set scales
with what's actually being touched, not with what's loaded.

### Adding a new source

Every radar composite and regional NWP grid lives as a self-contained
package under `src/librewxr/sources/` and is auto-discovered at startup.
Adding a new source means creating one directory; the discovery walker
handles registration, so `data/fetcher.py`, `data/regions.py`, and
`data/coverage.py` need no edits.

See [`docs/adding-a-source.md`](docs/adding-a-source.md) for the full
walkthrough — directory layout, provider function shapes, the
country-dir convention, station / range overrides, NWP priority
numbers, worked examples, and a final PR checklist.

## Data Sources

All sources are provided by government-funded institutions and are
freely available for any use. No external dependencies beyond pip — no
GDAL, rasterio, or system geo libraries needed.

### Radar

- **[NCEP MRMS](https://www.ncep.noaa.gov/products/mrms/)** — MultiSensor/3DReflectivity quality-controlled mosaics covering the US plus Canadian radar ingest. 2-min cadence; default source for North American regions. Falls back to IEM NEXRAD N0Q if MRMS is unavailable (`LIBREWXR_NA_SOURCE`).
- **[Iowa Environmental Mesonet (IEM)](https://mesonet.agron.iastate.edu/)** — NEXRAD N0Q composite radar imagery (US regions, legacy fallback for MRMS).
- **[ECCC MSC GeoMet](https://eccc-msc.github.io/open-data/msc-geomet/readme_en/)** — Canadian weather radar composite (RADAR_1KM_RRAI via WMS) — pre-colored PNG decoded via palette reverse-engineering back to dBZ. MRMS blending fills gaps in northern Canada and the Atlantic coast.
- **[MARN / SNET](https://www.snet.gob.sv/)** — Servicio Nacional de Estudios Territoriales (Ministerio de Medio Ambiente y Recursos Naturales, El Salvador), San Andrés 120 km radar product via anonymous Google Cloud Storage. 5-min cadence, covering all of El Salvador + western Honduras + southern Guatemala + offshore Pacific. Continuous HSV hue gradient decoded back to dBZ. Reproduced with attribution per MARN's open-data permission.
- **[EUMETNET OPERA](https://www.eumetnet.eu/activities/observations-programme/current-activities/opera/)** — Pan-European CIRRUS radar composite via [MeteoGate](https://meteogate.eu/) S3. ODIM HDF5, 3800×4400 at 1 km (LAEA), 184 radars across 27 countries.
- **[DPC Radar (Italy)](https://radar-api.protezionecivile.it/)** — Dipartimento della Protezione Civile national VMI composite via the open Radar-DPC v2 REST API. Cloud-Optimized GeoTIFF, 1200×1400 at 1 km (spherical Transverse Mercator), 24 radars (11 DPC-direct + 13 partner), 5-min cadence. Wins precedence over OPERA wherever it covers, because Italy is not in the EUMETNET OPERA station list. Licensed under [CC-BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) — attribution-share-alike (derivative tiles inherit the share-alike clause). Source: Dipartimento della Protezione Civile — Presidenza del Consiglio dei Ministri.
- **[CWA QPESUMS](https://www.cwa.gov.tw/)** — Central Weather Administration of Taiwan, 7-radar composite reflectivity product `O-A0059-001` via the `cwaopendata` AWS bucket. UTF-8 XML with raw dBZ at 1.4 km / 10-min cadence, covering Taiwan + a substantial western Pacific buffer for typhoon tracking. Filename timestamps are Taipei local time (UTC+8); data uses TWD67 datum (sub-pixel offset vs WGS84 at this resolution). Licensed under the [Open Government Data License v1.0](https://data.gov.tw/license) (資料來源：中央氣象署 / Source: Central Weather Administration, Taiwan).
- **[MET Malaysia](https://www.met.gov.my/)** — Jabatan Meteorologi Malaysia, 12-radar national composite (CAPPI 1 km, Rainbow 5 / LEONARDO Germany GmbH processing) via anonymous HTTPS at `api.met.gov.my`. 1352×570 animated GIF carrying 6 frames at 10-min cadence (~60 min of backfill per fetch), decoded via 18-stop palette → dBZ table. Split into `MYPENINSULAR` and `MYEAST` covering Peninsular Malaysia + N. Sumatra and East Malaysia (Borneo) + Brunei respectively. Singapore sits within `MYPENINSULAR`'s KLIA-radar coverage. Licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) (Radar data © Jabatan Meteorologi Malaysia / METMalaysia).
- **[PAGASA](https://www.pagasa.dost.gov.ph/)** — Philippine Atmospheric, Geophysical and Astronomical Services Administration, 9-radar national mosaic via the PANAHON web app's anonymous same-origin API at `panahon.gov.ph` (the old `cdn.panahon.gov.ph` host was retired in November 2026). The JSON timeline endpoint returns 9 frames at 10-min cadence with explicit UTC timestamps plus the reflectivity palette; the images come from the same host's `radar-data-image` route as 2048×2048 RGBA PNGs in EPSG:4326. Decoded via the response-provided 14-stop 0-80 dBZ colormap (a verbatim fallback table ships in the source). Single `PHCOMP` region covering Luzon + Visayas + Mindanao + W. Palawan + edges of Sabah / N. Sulawesi. Public domain per Philippine IP code RA 8293 §176 (government-works exception); attributed to PAGASA / DOST.
- **[JMA HRPN](https://www.jma.go.jp/bosai/nowc/)** — Japan Meteorological Agency High-Resolution Precipitation Nowcast (気象庁ナウキャスト), 20 C-band Doppler radars + AMeDAS rain-gauge network composited as gauge-corrected QPE. Analysis leg only (radar composite); JPCOMP nowcast frames come from LibreWXR's internal optical-flow extrapolation blended with JMA MSM as the regional NWP overlay. Licensed under the [JMA Public Data License v1.0](https://www.jma.go.jp/jma/en/copyright.html) (CC-BY equivalent, commercial reuse permitted with attribution). Source: Japan Meteorological Agency website ([jma.go.jp](https://www.jma.go.jp/)).
- **[IMS](https://ims.gov.il/)** — Israel Meteorological Service, Bet Dagan C-band radar (`ILCOMP`, ~240 km around Bet Dagan) via the anonymous JSON + PNG endpoints behind the IMS radar viewer. 940×940 palette PNG at 5-min cadence (~2 h of history, ~5–20 min publish lag), decoded by sampling the colour ramp between the 16 published legend stops (0.1–200 mm/h, Marshall-Palmer to dBZ). Used under the IMS site-wide [terms of use](https://ims.gov.il/he/termOfuse), which permit copying, distribution and derivative works. Attribution required: the data comes from the Israel Meteorological Service, which bears no responsibility for the data or its use and is not a party to its publication.

### Regional NWP models

Layered ahead of IFS via specificity-first dispatch (see the [Regional NWP chain](#regional-nwp-chain) table for domain coverage and toggles).

- **NOAA HRRR-CONUS** — 3 km LCC, 15-min subh, hourly cycles. Anonymous AWS Open Data.
- **NOAA HRRR-Alaska** — 3 km polar stereographic, hourly wrfsfcf, 3-hourly cycles. Anonymous AWS Open Data.
- **ECCC HRDPS-Continental** — 2.5 km rotated lat/lon, 6-hourly cycles. Anonymous HTTPS via `dd.weather.gc.ca`.
- **DMI HARMONIE-AROME DINI** — 2 km native LCC, 3-hourly cycles. Anonymous AWS Open Data; covers most of populated Europe.
- **DWD ICON-EU** — ~7 km, 3-hourly cycles. DWD opendata; fills the European gaps DINI doesn't reach.
- **Météo-France AROME Outre-Mer family** — five regional grids sharing one Météo-France upstream (anonymous via OVH Object Storage, ~7 h publish delay), 2.5 km native lat/lon, 4 cycles/day:
  - **AROME Antilles** (priority 25) — Guadeloupe + Martinique + eastern Caribbean
  - **AROME Guyane** (priority 26) — French Guiana
  - **AROME Indien** (priority 27) — Réunion + Mayotte + Madagascar + Comoros (the largest of the AROME-OM grids)
  - **AROME Nouvelle-Calédonie** (priority 28) — New Caledonia
  - **AROME Polynésie** (priority 29) — French Polynesia
- **SMN Argentina WRF-DET** — 4 km LCC, 4 cycles/day. Anonymous AWS Open Data; covers the South American Cone.
- **[JMA MSM](https://www.jma.go.jp/jma/en/Activities/nwp.html)** via [Open-Meteo](https://open-meteo.com/) — Japan Meteorological Agency Mesoscale Model (5 km native, Japan + Korean Peninsula + Taiwan + Yellow Sea), republished by Open-Meteo to anonymous AWS Open Data. The regional NWP overlay paired with the JPCOMP radar composite — fills the model side of the nowcast blend with a Japanese mesoscale forecast instead of falling through to global IFS. Licensed [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/); data provided by Open-Meteo.com.

### Global precipitation

- **[ECMWF IFS](https://www.ecmwf.int/)** via [Open-Meteo](https://open-meteo.com/) — ECMWF IFS 9 km global precipitation and snowfall. Marshall-Palmer Z-R conversion with snow/rain classification from snowfall ratio. Hourly frames optical-flow-interpolated to 10-min steps. The model base for precipitation animation and the nowcast blend outside the regional NWP chain — for past frames that means poleward of the RRQPE band, the fringe excluded by RRQPE's coverage polygon, and when RRQPE declines (within the band, NOAA RRQPE below provides the observed global animation). Licensed [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/); data provided by Open-Meteo.com.
- **[NOAA Enterprise Rain Rate (RRQPE)](https://registry.opendata.aws/noaa-ghe/)** — satellite-derived observed precipitation (IR-based estimate), NOAA NODD open data from the anonymous `noaa-enterprise-rainrate-pds` S3 bucket. The GLB-5 blend of geostationary IR rain estimates (inputs include GOES-East/West, EUMETSAT Meteosat-9/10, JMA Himawari-9), 10-min cadence, ~17-min publish latency, 60°S-70°N coverage, native 0.02° grid block-averaged to 0.04°. Because it is observed, not forecast, it serves past frames only — LibreWXR ingests it as a single global radar region at the bottom of the multi-region compositor, filling only pixels no finer radar claims, with the models answering future/nowcast times. Attribution requested: "Precipitation data from NOAA Enterprise Rain Rate (RRQPE)" — no endorsement implied; don't present modified data as unaltered NOAA data.

### Satellite

- **[NOAA GMGSI](https://registry.opendata.aws/noaa-gmgsi/)** — Global Mosaic of Geostationary Satellite Imagery, composited by NESDIS from GOES-East, GOES-West, Meteosat-9, Meteosat-10, and Himawari-9. Ingested as longwave IR + visible channels and rendered as a VIS-over-LW composite with natural day/night terminator. Anonymous AWS Open Data; hourly cadence; ±72.7° latitude coverage. Persistent disk cache survives restarts.

### Lightning

- Lightning: NOAA GOES-R Geostationary Lightning Mapper (GLM) — flash points from GOES-East + GOES-West, ingested from anonymous NOAA NODD S3 as an optional `?lightning=` radar-tile overlay and served through the MCP `get_recent_lightning` tool and the `/v2/lightning` GeoJSON endpoint (no-args 30-minute default window, or `lat` + `lon` + `radius_km`, or `bbox`; the full 2-hour retention is `minutes=120`). Tiles replay each frame's strikes - every frame draws the strikes from its own 10-minute slot window, and the 2-hour retention matches the radar frame history. US public domain; attribution requested-not-required. See [docs/lightning.md](docs/lightning.md) for the full guide.
- Lightning: [EUMETSAT MTG Lightning Imager (LI)](https://user.eumetsat.int/resources/user-guides/mtg-li-level-2-data-guide) — Meteosat-12 (MTG-I1) L2 flash points from the [EUMETSAT Data Store](https://data.eumetsat.int), covering Europe, Africa, the Atlantic, and the western Indian Ocean (~79°N–79°S). The project's one deliberate API-key exception to its anonymous-access rule: free account registration plus an API key pair (`LIBREWXR_LIGHTNING_EUMETSAT_API_KEY` / `LIBREWXR_LIGHTNING_EUMETSAT_API_SECRET`) enables the family — without credentials it stays off and the instance runs fully anonymous. Licensed [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/); attribution required on redistribution: "Contains modified EUMETSAT Meteosat data 2026". See [docs/lightning.md](docs/lightning.md).

### Weather alerts

- **WMO CAP** at [severeweather.wmo.int](https://severeweather.wmo.int/) — global weather alerts read from each agency's declared CAP feed (RSS 2.0 or Atom), every 5 minutes. National area codes resolve through geocode tables: MeteoAlarm EMMA_ID/NUTS2/NUTS3 regions for Europe (Pirate Weather's derived tables), DWD Warngebiete warn cells for Germany (© Deutscher Wetterdienst, CC BY 4.0; underlying geometry © GeoBasis-DE / BKG 2021, Daten modifiziert), and BoM AMOC/AAC areas for Australia (© Commonwealth of Australia, Bureau of Meteorology, CC BY 4.0). Surfaced through a Rain Viewer-extension alerts API; see [docs/alerts.md](docs/alerts.md).

## Examples

The `examples/` directory contains three self-contained HTML files showcasing the LibreWXR feature set. Each file is a single, liftable artifact — copy it into your own project and it runs standalone, no build step required:

- **`leaflet.html`** — Leaflet-based weather map
- **`maplibre.html`** — MapLibre GL JS-based weather map
- **`widget.html`** — dependency-free radar widget built on the lat/lon-centered point-tile API

`hero.html` is a compact, config-locked variant of the Leaflet example used on the marketing site. The two map pages include:
- **Source selector** — switch between local (`localhost:8080`) and the public instance (`api.librewxr.net`) with auto-detection
- **Layer modes** — Radar, Satellite, or Radar + Satellite (satellite as background under radar)
- **Light/dark theme** — toggles both the base map and UI styling
- **Color scheme selector** — the instance's full scheme list (16 + raw grayscale by default), populated from `radar.colorSchemes`
- **Weather-alerts overlay** — severity-styled WMO alert polygons
- **Options panel** — collapsible controls for smoothing, snow mask, PNG/WebP output format, and 256/512px tile size with HiDPI auto-detection
- **Motion arrows** — off, light, or dark
- **Storm-cell markers** — cell detection with light/dark label styles
- **Lightning strikes** — flash-point overlay (GOES GLM + EUMETSAT MTG LI) via the `?lightning=` toggle (dots or bolts)
- **Scrubber bar** — draggable timeline with past/nowcast visual distinction and tick labels
- **Background preloading** — pre-renders all frames with a progress indicator for smooth animation
- **Keyboard shortcuts** — Space to play/pause, arrow keys to step through frames
- **Locate Me** — geolocate and zoom to your position
- **Auto-refresh** — metadata stays current through the `/v2/ws` WebSocket push channel, with automatic fallback to the 5-minute poll

The `widget.html` page is different by design: no map library, no tile grid (with an optional toggleable OpenStreetMap background). It fetches the same `weather-maps.json` catalog, then asks the server for a single image rendered *centered on a chosen location* via the point-tile endpoint (`.../{size}/{z}/{lat}/{lon}/{color}/{smooth}_{snow}.png`). It animates past and nowcast frames with play/pause, preloads ahead, and shows the exact image URL in a click-to-copy box — the drop-in snippet for a RainViewer-style weather card, email, or iframe. Everything configurable sits in one commented block at the top of the script.

### Building / editing

The HTML files are generated — do not hand-edit them. Edit the modular sources in `examples/src/` and rebuild:

```bash
python3 examples/src/build.py           # regenerate all example pages
python3 examples/src/build.py --site    # also regenerate the published site variants
```

Each generated file carries a `GENERATED ... do not edit` header comment.

The map examples auto-detect whether to use your local server or the public instance based on how the file is opened. The widget instead ships an API-source selector in its controls, defaulting to the public instance.

## Supporters

LibreWXR is developed and maintained for free. If it has been useful to you, please consider supporting development via [Ko-Fi](https://ko-fi.com/librewxr), [Liberapay](https://liberapay.com/librewxr), or [PayPal](https://paypal.me/jkimsey95) - every bit helps keep development and hosting going.

With many thanks to those who have supported the project:

- [Dolphin Island Sea Lab - ARCOS](https://www.disl.edu/arcos)
- [Weather Gods](https://apps.apple.com/app/weather-gods/id1041512978)
- [Linecast](https://github.com/ashuttl/linecast)
- To the anonymous Ko-Fi donators: thank you!

## Who's Using LibreWXR

A sample of the projects and deployments built on the LibreWXR API:

| Project | Description |
|---|---|
| [Advanced Weather Widget](https://github.com/pnedyalkov91/advanced-weather-widget) | A modern, highly customizable weather widget built specifically for KDE Plasma 6. |
| [Aether](https://github.com/iamthegreatdestroyer/aether) | One app instead of four subscriptions: Windy-class weather, live aircraft, tides & buoys, trails, and forecast receipts that score themselves. |
| [Cirrus](https://github.com/woheller69/omweather) | Weather and rain radar for any location - worldwide. |
| [DailyWX](https://dailywx.com) | A daily weather game inside a fully featured weather app. |
| [Dolphin Island Sea Lab - ARCOS](https://www.disl.edu/arcos) | An educational initiative focused on collecting real-time environmental monitoring data for Mobile Bay. |
| [FlightScnr Pi](https://github.com/yashmulgaonkar/FlightScnr_Pi) | A round 4″ touch display flight and marine tracker for Raspberry Pi. |
| [Lea Hill Weather](https://lhwx.org) ([GitHub](https://github.com/johlym/leahillwx)) | Rails 8.1 app for lhwx.org: a live personal weather-station dashboard (home, reports, graphs, records, trends, almanac, radar). |
| [Linecast](https://github.com/ashuttl/linecast) | Weather, tides, the sun, the moon, and maps, drawn for the terminal. The Old Farmer's Almanac meets Minitel. |
| [LocalSky](https://github.com/silenthooligan/localsky) | Hyperlocal weather on your hardware. Smart irrigation when you want it. |
| [Merry Sky](https://merrysky.net) | A lightweight forecasting website providing an all-in-one hourly summary of the upcoming temperature, precipitations and more. |
| [MeteoZoom](https://meteozoom.com) | A free worldwide weather portal with minutely precipitation forecasts, live radar and satellite maps, and weather alerts. |
| [MMM-RAIN-MAP](https://github.com/jalibu/MMM-RAIN-MAP) | A MagicMirror² module that displays an animated rain-radar map from LibreWXR or RainViewer on OpenStreetMap. |
| [OSS Weather](https://github.com/Akylas/oss-weather) | An open-source, privacy-first weather app for Android and iOS with LibreWXR radar and satellite available as map layers. |
| [Photo-Planner](https://apps.apple.com/de/app/photo-planner/id6764817751) | An app to visualize the field of view for selected cameras and lenses and overlay it onto a map. |
| [PiClock](https://github.com/n0bel/PiClock) ([PiClock3](https://github.com/n0bel/PiClock3)) | A Fancy Clock built around a monitor and a Raspberry Pi. |
| [Presura](https://presura.eu) | A multi-language weather viewer for the European Union. |
| [RidePilot](https://apps.apple.com/us/app/ridepilot-smart-bike-computer/id6790916720) | A cycling tracking app. |
| [Rueckenwind](https://rueckenwind.piepgras.de) | A cycling navigation app for iOS, built on BRouter and OpenStreetMap. |
| [Sensecast](https://sensecast.app) | A multi-source weather app for iOS and Android that explains the forecast, with Doppler radar frames provided by LibreWXR. |
| [Silver Skies (Desktop)](https://github.com/poliberry/silverskies-desktop) | A desktop weather radar, forecast, and severe alert dashboard (Electron + Next.js). |
| [SkyForge](https://apps.apple.com/us/app/skyforge/id6792437650) | A weather app for iOS with LibreWXR radar and satellite layers in its weather map. |
| [SkyMonitor](https://skymonitor.app) ([GitHub](https://github.com/chicagoeas/sky-monitor)) | SkyMonitor is a weather website that uses multiple APIs to get you the most accurate weather information for where you are! |
| [South Alabama Mesonet](https://mesonet.southalabama.edu) | A network of weather stations monitoring conditions across Southern Alabama. |
| [SparkRadar](https://sparkradar.app) | A weather radar app with LibreWXR powering its International Mosaic layer. |
| [StormView Rewrite](https://github.com/arc360alt/StormView-Rewrite) | A rewritten version of stormview to be faster, lighter. |
| [Variable Weather](https://variablewx.librewxr.net) ([GitHub](https://github.com/JoshuaKimsey/variable-weather)) | Inspired by Breezy Weather, Variable Weather makes it easy and fun to get the weather information you need. |
| [WhatWeather](https://play.google.com/store/apps/details?id=com.kolov.weatherstation) | A weather-station app that repurposes old Android phones and tablets as always-on weather displays. |
| [YAWP (Yet Another Weather Program)](https://play.google.com/store/apps/details?id=com.delatte.yawp) | A full-featured Android weather app with animated radar and nowcast loops, satellite clouds, nearby personal weather stations, widgets, and a live weather wallpaper. |
| [ZeusWatch](https://github.com/SysAdminDoc/ZeusWatch) | A free, open-source Android weather app with a premium dark UI. No API keys required. |

Built something with LibreWXR? Head over to our [Discussions post](https://github.com/JoshuaKimsey/LibreWXR/discussions/29) to get listed.

## License

LibreWXR is licensed under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0-or-later). It is free to use, self-host, modify, and redistribute under those terms, and it always will be. Note that the AGPL's network-use clause (section 13) means that if you run a *modified* version of LibreWXR as a network service, you must make your modified source available to that service's users.

### Commercial licensing

The AGPL is the right fit for the open project and the self-hosting community. But its copyleft and network-use obligations are incompatible with some commercial uses — for example, building LibreWXR into a closed-source product, or running a hosted service on top of it whose modifications you can't release.

If that describes your use case, a separate commercial license is available that lifts the AGPL obligations. This changes nothing about the open project: LibreWXR stays AGPL-licensed and free for everyone else. Reach out to <jkimsey@proton.me> to discuss terms.

## Star History

[![Star History Chart](https://api.star-history.com/chart?repos=joshuakimsey/librewxr&type=date&legend=bottom-right)](https://www.star-history.com/?repos=joshuakimsey%2Flibrewxr&type=date&legend=bottom-right)

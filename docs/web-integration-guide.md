# LibreWXR Web Integration Guide

A tutorial for adding live weather radar to a website using LibreWXR. No prior experience with Rain Viewer or weather tile APIs is assumed.

## Table of Contents

- [How It Works](#how-it-works)
- [Prerequisites](#prerequisites)
- [API Reference](#api-reference)
  - [Weather Maps Endpoint](#weather-maps-endpoint)
  - [Tile URL Format](#tile-url-format)
  - [Satellite Tile URL Format](#satellite-tile-url-format)
  - [Coverage Tile Endpoint](#coverage-tile-endpoint)
  - [Widgets and Single-Location Images](#widgets-and-single-location-images)
  - [Alerts Endpoint](#alerts-endpoint)
  - [Storm Cells Endpoint](#storm-cells-endpoint)
  - [Lightning Endpoint](#lightning-endpoint)
  - [Health Endpoint](#health-endpoint)
  - [WebSocket Endpoint](#websocket-endpoint)
- [Step-by-Step: Leaflet Integration](#step-by-step-leaflet-integration)
  - [1. Basic Map Setup](#1-basic-map-setup)
  - [2. Fetching Radar Metadata](#2-fetching-radar-metadata)
  - [3. Displaying a Radar Frame](#3-displaying-a-radar-frame)
  - [4. Adding Animation Controls](#4-adding-animation-controls)
  - [5. Supporting HiDPI / Retina Displays](#5-supporting-hidpi--retina-displays)
  - [6. Adding Nowcast (Forecast) Frames](#6-adding-nowcast-forecast-frames)
  - [7. Precipitation Motion Arrows](#7-precipitation-motion-arrows)
  - [8. Adding a Satellite Layer](#8-adding-a-satellite-layer)
  - [9. Adding a Weather Alerts Overlay](#9-adding-a-weather-alerts-overlay)
- [Step-by-Step: MapLibre GL JS Integration](#step-by-step-maplibre-gl-js-integration)
  - [1. Basic Map Setup](#1-basic-map-setup-1)
  - [2. Adding a Radar Layer](#2-adding-a-radar-layer)
  - [3. Animating Frames](#3-animating-frames)
  - [4. Adding a Satellite Layer](#4-adding-a-satellite-layer)
- [Tile URL Parameters In Depth](#tile-url-parameters-in-depth)
  - [Color Schemes](#color-schemes)
  - [Smoothing and Snow](#smoothing-and-snow)
  - [Image Format](#image-format)
  - [Arrows Query Parameter](#arrows-query-parameter)
  - [Lightning Query Parameter](#lightning-query-parameter)
- [Tips and Best Practices](#tips-and-best-practices)
- [Refreshing Data](#refreshing-data)
- [Complete Working Examples](#complete-working-examples)

---

## How It Works

LibreWXR serves weather radar as **map tiles** — small square images (256x256 or 512x512 pixels) that slot into a standard web map (like Google Maps, Leaflet, or MapLibre). Each tile covers a specific geographic area at a specific zoom level using the standard "slippy map" coordinate system.

The basic flow for displaying radar on a web page is:

1. **Fetch metadata** — call the API to get a list of available radar timestamps
2. **Build tile URLs** — for a given timestamp, construct URLs that your map library will use to load tile images
3. **Add as a map layer** — the map library requests individual tiles as the user pans and zooms
4. **Animate** — cycle through timestamps to show radar movement over time

Each radar frame represents a 10-minute snapshot of precipitation. The API typically serves 12 past frames (2 hours of history) plus optional nowcast (forecast) frames up to 60 minutes into the future.

LibreWXR also serves **satellite tiles** — real satellite imagery from NOAA's GMGSI hourly global mosaic, rendered as a VIS-over-LW composite (daytime visible reflectance over longwave IR cloud tops, with a natural day/night terminator). These work the same way as radar (fetch timestamps, build URLs, add as a layer) but use a different URL pattern and update hourly instead of every 10 minutes.

Beyond tiles, LibreWXR exposes a **weather alerts API** — a global feed of WMO CAP alerts (severe weather warnings, watches, advisories) returned as a GeoJSON FeatureCollection that you can drop into any map library that consumes GeoJSON.

---

## Prerequisites

- A LibreWXR server to connect to (see below)
- A web page where you can add HTML/CSS/JavaScript
- A map library — this guide covers [Leaflet](https://leafletjs.com/) and [MapLibre GL JS](https://maplibre.org/maplibre-gl-js/docs/)

No API key is required. LibreWXR has no rate limits beyond your server's capacity.

### Using the public instance

If you want to experiment before setting up your own server, you can use the public LibreWXR instance:

```
https://api.librewxr.net
```

Just use this URL wherever you see `http://localhost:8080` in the examples below. The `examples/` directory in the repository contains ready-to-open HTML files — the map examples auto-detect whether to use a local or public API endpoint, and the widget defaults to the public instance via its API-source selector — no setup needed.

When you're ready to self-host, swap the URL to your own server and everything works the same way.

---

## API Reference

### Weather Maps Endpoint

```
GET /public/weather-maps.json
```

This is the starting point for any integration. It returns metadata about all available radar frames. The response is compatible with the Rain Viewer v2 API format.

**Example response:**

```json
{
  "version": "2.0",
  "generated": 1700000000,
  "host": "http://localhost:8080",
  "radar": {
    "past": [
      { "time": 1699999200, "path": "/v2/radar/1699999200" },
      { "time": 1699999800, "path": "/v2/radar/1699999800" },
      { "time": 1700000400, "path": "/v2/radar/1700000400" }
    ],
    "nowcast": [
      { "time": 1700001000, "path": "/v2/radar/1700001000" },
      { "time": 1700001600, "path": "/v2/radar/1700001600" }
    ],
    "colorSchemes": [
      { "id": 0, "name": "Black and White" },
      { "id": 1, "name": "Rainviewer Original" },
      { "id": 7, "name": "Rainbow @ Selex SI" }
    ]
  },
  "satellite": {
    "infrared": [
      { "time": 1699963200, "path": "/v2/satellite/1699963200" },
      { "time": 1699966800, "path": "/v2/satellite/1699966800" }
    ]
  }
}
```

(The real response lists all 16 color schemes in `colorSchemes` with the default packaged table — the example above is abbreviated. A custom palette can define 1-255 schemes instead.)

**Fields:**

| Field | Description |
|-------|-------------|
| `host` | The base URL of the server. Use this to construct full tile URLs. |
| `radar.past` | Array of past (observed) radar frames, oldest first. |
| `radar.nowcast` | Array of forecast frames, nearest future first. May be empty if nowcasting is disabled. |
| `radar.colorSchemes` | Array of available color schemes (`id` and `name`). Use for dynamically populating UI dropdowns. |
| `satellite.infrared` | Array of GMGSI satellite frames, oldest first. Hourly cadence, up to 12 hours. May be empty if satellite is disabled or still loading. |
| `time` | Unix timestamp (seconds) of the frame. |
| `path` | Path prefix for tile requests for this frame. |

### Tile URL Format

```
GET /v2/radar/{timestamp}/{size}/{z}/{x}/{y}/{color}/{smooth}_{snow}.{ext}
```

This is where the actual tile images come from. Your map library will call this URL pattern for every visible tile.

**Path parameters:**

| Parameter | Description | Values |
|-----------|-------------|--------|
| `timestamp` | Unix timestamp from the metadata response | Integer |
| `size` | Tile pixel size | `256` or `512` |
| `z` | Zoom level | `0` to `12` (configurable max) |
| `x` | Tile column | `0` to `2^z - 1` |
| `y` | Tile row | `0` to `2^z - 1` |
| `color` | Color scheme ID | `0` to `15`, or `255` with the default table (custom palettes redefine IDs — see [Color Schemes](#color-schemes)) |
| `smooth_snow` | Smoothing and snow flags, joined with `_` | `{0 or 1}_{0 or 1}` |
| `ext` | Image format | `png` or `webp` |

**Query parameters:**

| Parameter | Description | Values |
|-----------|-------------|--------|
| `arrows` | Precipitation motion arrows | `""` (off), `light`, `dark`, `1`/`true` (alias for light) |
| `cells` | Storm-cell markers (light/dark shape labels, rendered server-side) | `""` (off), `light`, `dark`, `1`/`true` (alias for light) |
| `lightning` | Lightning strike glyphs, GOES GLM + Meteosat-12 (rendered server-side) | `""` (off), `1`/`true`/`dots` (energy-scaled dots), `bolts` (bolt glyphs); unknown values fall back to off silently |

**Example tile URL:**

```
http://localhost:8080/v2/radar/1700000400/256/5/8/12/7/1_0.png
```

This requests a 256px PNG tile at zoom 5, column 8, row 12, using color scheme 7 (Rainbow @ Selex SI), with smoothing enabled and snow coloring disabled.

**Latest-frame alias:** timestamp `0` is accepted in the `{timestamp}` slot as an alias for the newest frame - radar resolves it to the latest past radar frame and the satellite endpoint to the latest GMGSI timestamp, before any caching, so alias URLs key and cache exactly like the canonical ones. Every response (200 or 304) carries the resolved timestamp in the `X-Frame-Timestamp` response header: request e.g. `http://localhost:8080/v2/radar/0/256/5/8/12/7/1_0.png` and read the canonical timestamp from the header instead of polling the metadata endpoint. The alias works on radar tile URLs, lat/lon window URLs (e.g. `http://localhost:8080/v2/radar/0/256/7/52.52/13.405/2/1_1.png`), and satellite tiles.

### Satellite Tile URL Format

```
GET /v2/satellite/{timestamp}/{size}/{z}/{x}/{y}/0/0_0.{ext}
```

Satellite tiles use a simpler URL than radar — there are no color scheme, smoothing, or snow parameters. The `0/0_0` segment is fixed.

**Path parameters:**

| Parameter | Description | Values |
|-----------|-------------|--------|
| `timestamp` | Unix timestamp from `satellite.infrared` in the metadata response | Integer |
| `size` | Tile pixel size | `256` or `512` |
| `z` | Zoom level | `0` to `12` (configurable max) |
| `x` | Tile column | `0` to `2^z - 1` |
| `y` | Tile row | `0` to `2^z - 1` |
| `ext` | Image format | `png` or `webp` |

**Example tile URL:**

```
http://localhost:8080/v2/satellite/1700000400/256/5/8/12/0/0_0.png
```

The satellite layer renders real imagery from NOAA's GMGSI mosaic. The day side shows visible reflectance (continents, oceans, sunlit clouds); the night side shows cold cloud tops in longwave IR on a transparent basemap. The terminator transition is automatic — no client-side logic needed. Hourly updates; coverage extends to ±72.7° latitude.

### Coverage Tile Endpoint

```
GET /v2/coverage/0/{size}/{z}/{x}/{y}/0/0_0.png
```

Returns a tile showing where radar data exists (useful for debugging or displaying coverage boundaries). The coverage tile is always PNG format. A lat/lon window variant also exists at `/v2/coverage/0/{size}/{z}/{lat}/{lon}/0/0_0.png` — see the Widgets and Single-Location Images section for the dot rule and semantics.

### Widgets and Single-Location Images

For widgets that poll a fixed location, request a single image centered on the coordinate instead of managing a tile grid:

```
GET /v2/radar/{timestamp}/256/7/52.52/13.405/2/1_1.png
```

This returns a 256x256 (or 512x512) PNG/WebP centered on the EPSG:4326 coordinate at the given zoom - the center snaps to the nearest pixel, longitude wraps across the antimeridian, and latitude clamps to the Web Mercator limit (+/-85.0511 deg). Path segments containing a dot are treated as lat/lon and plain integer segments as x/y tile indices - use the `{timestamp}` from the metadata response exactly as you would for tiles. The coverage variant is `/v2/coverage/0/{size}/{z}/{lat}/{lon}/0/0_0.png`, and the `?arrows=` / `?cells=` / `?lightning=` query parameters are silently ignored on lat/lon window URLs.

### Alerts Endpoint

```
GET /v2/alerts
GET /v2/alerts?lat={lat}&lon={lon}
GET /v2/alerts?bbox=west,south,east,north
```

Returns active weather alerts as a GeoJSON `FeatureCollection`. Each feature carries the alert geometry (`Polygon`, or `MultiPolygon` for a merged alert whose areas do not form one part) plus CAP metadata in its `properties`. The data source is the WMO CAP feed at severeweather.wmo.int -- each agency's own declared CAP feed, RSS 2.0 or Atom -- plus the NWS API (US, direct), with national area codes resolved through geocode tables and US zone-based alerts like Tornado Watches resolved to zone polygons at ingest, so every alert carries a geometry.

**Query parameters:**

| Parameter | Description |
|-----------|-------------|
| *(none)* | All active alerts worldwide |
| `lat`, `lon` | Alerts whose polygon contains the point (zone-based alerts are resolved to polygons at ingest, so no per-request NWS calls) |
| `bbox` | `west,south,east,north` — alerts whose polygon intersects the box (polygon-only) |
| `simplify` | Polygon simplification tolerance in meters (default `1000`, set `0` for full resolution) |
| `lang` | Preferred alert language (exact match, then primary-subtag match, e.g. `fr` or `fr-CA`); falls back per alert to English, then the alert's first language |

Returns `503 Service Unavailable` if `LIBREWXR_ALERTS_ENABLED=false` on the server.

**Using `simplify`:** the tolerance (meters) controls how aggressively the returned polygons are thinned (topology-preserving Douglas-Peucker). Larger values drop more vertices and shrink the payload; the geometry stays valid either way. Practical values:

- `simplify=1000` (the default) — good for viewport-sized fetches on zoomed-out maps
- `simplify=0` — full-resolution polygons; use when drawing a single alert boundary up close
- `simplify=10000` or more — aggressive trimming for a whole-world overview

Example: `GET /v2/alerts?bbox=-125,24,-66,50&simplify=2000`

Simplification only affects the geometry in the response — point/bbox filtering always runs against full-resolution polygons. The meters-to-degrees conversion is latitude-independent, so the effective tolerance shrinks slightly at high latitudes.

**Example response:**

```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "geometry": {
        "type": "Polygon",
        "coordinates": [[[-95.0, 30.0], [-94.0, 30.0], [-94.0, 31.0], [-95.0, 31.0], [-95.0, 30.0]]]
      },
      "properties": {
        "title": "Severe Thunderstorm Warning",
        "severity": "Severe",
        "time": 1778680800,
        "expires": 1778709600,
        "description": "...",
        "regions": ["Jefferson County"],
        "uri": "https://api.weather.gov/alerts/NWS-IDP-STS-12345678",
        "language": "en-us"
      }
    }
  ]
}
```

The example above shows a single `Polygon`. A merged alert whose areas do not form one part ships a `MultiPolygon` instead, whose `coordinates` nest one level deeper (a list of polygons, each a list of rings).

The `severity` field follows the CAP 1.2 vocabulary (`Extreme` / `Severe` / `Moderate` / `Minor` / `Unknown`), which is convenient for styling — colour polygons by severity and let users filter on it. `time` and `expires` are Unix epochs; `regions` lists the affected area names — for a merged alert that is one semicolon-joined `areaDesc` string — and `uri` links to the full alert text.

See [docs/alerts.md](alerts.md) for the ingest pipeline, the geocode-table registry, and the per-`<info>` entry semantics behind this response.

### Storm Cells Endpoint

```
GET /v2/storm-cells
GET /v2/storm-cells?lat={lat}&lon={lon}&radius_km={radius}
GET /v2/storm-cells?format=json
```

Returns detected convective storm cells from the latest radar frame. The default response is a GeoJSON `FeatureCollection` of `Point` features at each cell centroid (coordinates `[lon, lat]`); pass `format=json` for a plain `{generated_at, cells}` payload instead.

**Query parameters:**

| Parameter | Description |
|-----------|-------------|
| *(none)* | All detected cells worldwide |
| `lat`, `lon` | Only cells within `radius_km` of the point — both required together, otherwise `400` |
| `radius_km` | Search radius in kilometres (default `100`, silently ignored when lat/lon are omitted) |
| `format` | `geojson` (default) or `json` — anything else is rejected with `422` |

Each GeoJSON feature's `properties` carries `area_km2`, `max_dbz`, `motion_speed_kmh`, `motion_heading_deg` (`null` when no motion data), and `region`; the lat/lon centroid lives in the `geometry`. Returns `503 Service Unavailable` when storm-cell detection is disabled on the server.

### Lightning Endpoint

```
GET /v2/lightning
GET /v2/lightning?lat={lat}&lon={lon}&radius_km={radius}
GET /v2/lightning?bbox=west,south,east,north
```

Returns recent lightning strikes as a GeoJSON `FeatureCollection` of `Point` features (coordinates `[lon, lat]`) — NOAA GOES GLM (GOES-East + GOES-West) plus EUMETSAT Meteosat-12 when the server has credentials configured. With no parameters it returns the last 30 minutes of strikes (the `minutes` default), not the whole held window; pass `minutes=120` for the full two-hour history. Point queries return strikes within `radius_km` of `lat`/`lon`; `bbox=west,south,east,north` returns strikes inside the rectangle.

**Query parameters:**

| Parameter | Description |
|-----------|-------------|
| *(none)* | Strikes from the last 30 minutes (the `minutes` default) |
| `lat`, `lon` | Only strikes within `radius_km` of the point — both required together, otherwise `400` |
| `radius_km` | Search radius in kilometres (default `25`, silently ignored when lat/lon are omitted) |
| `bbox` | `west,south,east,north` — only strikes inside the rectangle (used when lat/lon are not both given); malformed boxes are rejected with `400` |
| `minutes` | Lookback window in minutes, clamped to the server's `LIBREWXR_LIGHTNING_MAX_AGE` retention (default `7200` s / 2 h); `minutes=120` returns the full window |
| `limit` | Maximum number of strikes returned, newest first (default: the full requested window, uncapped) |

Each GeoJSON feature's `properties` carries `utc` (ISO 8601), `energy`, and `satellite` (`goes18` / `goes19` / `meteosat12`); the strike location lives in the `geometry`. `energy` follows the satellite's own family unit — joules for GOES GLM, `mW.m-2.sr-1` flash radiance for `meteosat12` — so switch on `satellite` before comparing magnitudes. Returns `503 Service Unavailable` when lightning is disabled on the server.

The default 30-minute window stays bounded even during a severe outbreak. The full two-hour history is an explicit `minutes=120` request and can be large, so for routine polling prefer `bbox` or point + `radius_km` (with `minutes`) and use `limit` to cap a response. Responses of 1 KiB or more are gzipped automatically when the client advertises `Accept-Encoding: gzip` (browsers and standard fetch clients do by default).

### Health Endpoint

```
GET /health
```

Returns server status, frame count, cache usage, RAM stats, NWP chain state, alerts status, satellite cache state, a cluster-wide worker aggregation (multi-worker deployments), and a per-worker `websocket` block (enabled flag, path, connection count, per-topic subscriber counts). Useful for monitoring, not typically needed for web integration.

### WebSocket Endpoint

```
WS /v2/ws
WS /v2/ws?topics=weather-maps,lightning
```

A **push channel** for data you would otherwise poll for. The HTTP JSON API remains the canonical, Rain Viewer-compatible surface - the WebSocket is strictly additive. Every topic ships the exact payload object its HTTP route returns, so your tile layers keep working unchanged and you only replace the "when do I re-fetch?" half of the integration.

The channel is on by default (`LIBREWXR_WEBSOCKET_ENABLED=true`) and served at `LIBREWXR_WEBSOCKET_PATH` (default `/v2/ws`). When it is disabled the route is not mounted at all, so a connect attempt is a plain failed handshake (HTTP 404). On a TLS deployment use `wss://` - everything else about the URL is identical.

**Connecting:** open `ws://<host>:<port>/v2/ws`, optionally with a comma-separated `?topics=` list of the topics you want at connect time. The default is `weather-maps` alone.

```javascript
var ws = new WebSocket("ws://localhost:8080/v2/ws?topics=weather-maps,lightning");
```

On connect the server sends a `hello` message, then one `error` message for any topic name it could not use, then one `snapshot` per subscribed topic **in the order you requested them**. Unknown names are ignored (you get the error, not the data). A topic whose backing data is not wired up on this server (feature disabled, or nothing loaded yet) is left out of `hello`'s `available` list and never subscribed: requesting one - at connect time or via a later `subscribe` - gets you a `topic unavailable` `error` frame and no snapshot, so there is no half-subscribed state to recover from.

**Topics:**

| Topic | `data` payload | Pushed when | Cadence |
|-------|----------------|-------------|---------|
| `weather-maps` | Exactly the `GET /public/weather-maps.json` response | The frame lists actually change (the volatile `generated` timestamp is excluded from change detection - it just records when that payload version was built); a scheme-list change (custom palette applied) pushes too — the palette version is part of the topic's cache key | Pipeline snapshot cadence: the radar fetch cycle (`LIBREWXR_FETCH_INTERVAL`, default `600` s) as picked up by the render worker's `state.json` poll |
| `alerts` | Exactly the `GET /v2/alerts` GeoJSON `FeatureCollection` (unfiltered, default polygon simplification) | The feature collection content changes | Same snapshot cadence |
| `storm-cells` | Exactly the `GET /v2/storm-cells` GeoJSON `FeatureCollection` | The cell list content changes | Same snapshot cadence |
| `lightning` | GeoJSON `FeatureCollection` of lightning strikes (GOES GLM + Meteosat-12) - last 30 minutes on subscribe (pinned bootstrap regardless of retention), only not-yet-delivered strikes on `update` | New strikes land in the shared lightning artifact | The lightning fetch loop (`LIBREWXR_LIGHTNING_FETCH_INTERVAL`, default `300` s) |

Satellite refills and nowcast frame merges ride the same pipeline snapshot, so they can also refresh the three state-derived topics. Nothing is pushed while the underlying content is unchanged, so an idle page costs nothing between fetch cycles.

**Message protocol.** All frames are JSON text frames. Server-to-client message types:

`hello` - sent once, immediately after connecting. `protocol` is the protocol version (`1`); `available` lists the topics this server can serve right now; `subscribed` lists the requested topics that were accepted, in request order.

```json
{"type":"hello","protocol":1,"available":["weather-maps","alerts","storm-cells","lightning"],"subscribed":["weather-maps","lightning"]}
```

`snapshot` - one per subscribed topic on connect (and again after every successful `subscribe`). `data` is the topic payload described in the table above.

```json
{"type":"snapshot","topic":"weather-maps","data":{"version":"2.0","generated":1700000000,"host":"http://localhost:8080","radar":{"past":[{"time":1699999200,"path":"/v2/radar/1699999200"}]}}}
```

`update` - pushed when the topic's content changes. Same `data` shape as the snapshot for that topic.

```json
{"type":"update","topic":"storm-cells","data":{"type":"FeatureCollection","features":[]}}
```

`subscribed` / `unsubscribed` - acknowledgements for your client actions. Each newly subscribed topic gets a fresh `snapshot` right after the ack. Re-subscribing is idempotent: you get the ack and another snapshot (for `lightning` that also moves this connection's delta watermark to the newest strike in the window).

```json
{"type":"subscribed","topics":["alerts","lightning"]}
{"type":"unsubscribed","topics":["storm-cells"]}
```

`error` - malformed JSON, a non-object message, an unknown action, an unknown topic name, an unavailable topic, or a snapshot that could not be built. The connection stays open; the message text says what went wrong.

```json
{"type":"error","message":"unknown topic(s): radar"}
```

Client-to-server messages are actions:

```json
{"action":"subscribe","topics":["alerts","lightning"]}
{"action":"unsubscribe","topics":["storm-cells"]}
```

The single-topic form `{"action":"subscribe","topic":"alerts"}` is accepted too. Anything else is answered with an `error` frame, so a typo never silently stalls your subscription.

**Per-topic notes:**

- **`lightning` is a stream, not a listing.** The snapshot holds every strike in the last 30 minutes, in **ascending chronological order** - oldest first. The 30-minute bootstrap is deliberately pinned regardless of the server's retention (`LIBREWXR_LIGHTNING_MAX_AGE`, default `7200` s / 2 h), so a subscribe never dumps two hours of strikes; use `GET /v2/lightning?minutes=120` to backfill the deeper history. That ordering is deliberately the opposite of `GET /v2/lightning`, which returns newest-first by default: with a stream you append to the end, so the ordering is part of the protocol.
- **Updates are deltas.** Each connection carries a watermark, set from the newest strike in the snapshot it was served. `update` messages carry only strikes strictly newer than anything already delivered to that connection, so a strike is never delivered twice and an empty delta sends no frame at all. Deltas are watermark-based, so a longer retention never inflates the live tail.
- **Late-published strikes are a known gap.** GLM flashes from GOES-East and GOES-West arrive independently, and Meteosat-12 flashes arrive on their own 10-minute granule cadence. If one feed publishes a batch *after* a newer strike from another has already been delivered, those older-but-late strikes never appear in the live tail. Reconnect (or re-send `subscribe` for `lightning`) to reset the watermark and re-sync against the 30-minute bootstrap window.
- **`alerts` can lag by one refresh cycle.** Payloads are built when the pipeline refreshes its alert store, so an alert that has just expired can linger in the pushed collection for up to one refresh cycle.
- **`weather-maps` is the whole map's worth of metadata**, including nowcast and satellite frame lists, `colorSchemes`, and `host` - swap it in wholesale rather than patching individual fields.

**Close codes:**

| Code | Meaning |
|------|---------|
| `1008` | Policy violation: the browser's `Origin` is not in `LIBREWXR_CORS_ORIGINS`, or the channel is shutting down. |
| `1013` | Try again later: this render worker is at its 256-connection cap, or your client was dropped as a slow consumer (its outbound queue overflowed). |
| `1001` | Going away: the server is shutting down, or a write to your socket failed (including the 10 s send timeout). Reconnect with backoff. |

The client should treat every close as "reconnect later" - a `1008` due to origin will simply keep failing, which surfaces a genuine misconfiguration instead of silently dropping data.

**Complete client example.** Framework-free vanilla JS: one socket, auto-reconnect with exponential backoff, `weather-maps` + `lightning` subscribed at connect, and an `update` handler that swaps the animation's frame list or appends strikes.

```javascript
// --- WebSocket push channel ----------------------------------------------
var WS_URL = (location.protocol === "https:" ? "wss://" : "ws://") +
             location.host + "/v2/ws";

var socket = null;
var backoffMs = 1000;          // 1s, doubling...
var BACKOFF_MAX_MS = 30000;
var reconnectTimer = null;
var shuttingDown = false;

var currentFrames = [];        // {time, path} pairs for the animation
var lightningStrikes = [];     // GeoJSON Point features, oldest first

function connect() {
    socket = new WebSocket(WS_URL + "?topics=weather-maps,lightning");

    socket.onopen = function () {
        backoffMs = 1000;      // a good connection resets the schedule
    };

    socket.onmessage = function (event) {
        var msg;
        try {
            msg = JSON.parse(event.data);
        } catch (e) {
            return;            // never trust the frame blindly
        }

        switch (msg.type) {
            case "hello":
                // msg.protocol === 1; msg.available tells you what this
                // server can actually serve right now.
                break;
            case "snapshot":
                handlePayload(msg.topic, msg.data, true);
                break;
            case "update":
                handlePayload(msg.topic, msg.data, false);
                break;
            case "subscribed":
            case "unsubscribed":
                break;         // acks; a snapshot follows for new topics
            case "error":
                console.warn("ws error:", msg.message);
                break;
        }
    };

    socket.onclose = function (event) {
        socket = null;
        if (shuttingDown) return;
        console.warn("ws closed", event.code, "- retrying in", backoffMs, "ms");
        reconnectTimer = setTimeout(function () {
            backoffMs = Math.min(backoffMs * 2, BACKOFF_MAX_MS);
            connect();
        }, backoffMs);
    };
    // onerror always precedes onclose; the retry schedule lives in onclose.
}

function handlePayload(topic, data, isSnapshot) {
    if (topic === "weather-maps") {
        // data === /public/weather-maps.json, so the frame lists are the
        // same objects your HTTP integration already builds tile URLs from.
        var frames = (data.radar.past || []).slice();
        if (data.radar.nowcast && data.radar.nowcast.length) {
            frames = frames.concat(data.radar.nowcast);
        }
        currentFrames = frames;
        restartAnimation(frames);          // your existing scrubber/animation
    } else if (topic === "lightning") {
        if (isSnapshot) {
            lightningStrikes = data.features.slice();   // 30-min snapshot, oldest first
        } else {
            lightningStrikes = lightningStrikes.concat(data.features); // delta
        }
        drawLightning(lightningStrikes);
    } else if (topic === "alerts") {
        setAlerts(data);
    } else if (topic === "storm-cells") {
        setStormCells(data);
    }
}

// Runtime subscription changes - no reconnect needed.
function subscribe(topics) {
    if (socket && socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({ action: "subscribe", topics: topics }));
    }
}

function unsubscribe(topics) {
    if (socket && socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({ action: "unsubscribe", topics: topics }));
    }
}

window.addEventListener("beforeunload", function () {
    shuttingDown = true;
    if (reconnectTimer) clearTimeout(reconnectTimer);
    if (socket) socket.close();
});

connect();
```

`restartAnimation`, `drawLightning`, `setAlerts`, and `setStormCells` stand in for whatever your existing layer code already does - the point is that they now run on push instead of on a timer.

**Reverse proxy configuration.** The upgrade needs HTTP/1.1 and the two hop-by-hop headers passed through. nginx:

```nginx
location /v2/ws {
    proxy_pass http://127.0.0.1:8080;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_set_header Host $host;
    proxy_read_timeout 300s;
}
```

Two things matter: `proxy_http_version 1.1;` (without it the `Upgrade` header is dropped and the handshake fails), and a `proxy_read_timeout` comfortably above the idle gap. The server sends protocol-level WebSocket pings roughly every 20 seconds, which is enough to keep an idle connection alive through any sane timeout - 60 s or more is safe, and the sample above uses 300 s. If you terminate TLS at the proxy, remember the browser side becomes `wss://`. Caddy and Traefik handle the upgrade automatically.

**Multi-worker deployments:** each render worker runs its own hub. Every worker polls the shared `state.json` snapshot independently, so a client receives every push regardless of which worker it landed on - no sticky sessions or shared hub process are needed. A page normally wants one socket no matter how many layers it renders.

**Origin restriction:** `LIBREWXR_CORS_ORIGINS` applies to the WebSocket handshake as well. While it stays at the default `["*"]` any origin may connect; once you list explicit origins, a browser connection whose `Origin` header is not in the list is closed with `1008`. Non-browser clients (no `Origin` header, e.g. a server-side consumer or `wscat`) are always allowed.

**Connection limits:** 256 concurrent sockets per render worker. Each client has a bounded outbound queue (32 frames); a client that cannot drain it - a backgrounded tab on a dead link, typically - is dropped with `1013` rather than being allowed to stall the push loop for everyone else. The reconnect logic in the example above recovers from that automatically.

---

## Step-by-Step: Leaflet Integration

### 1. Basic Map Setup

Start with a basic HTML page with Leaflet and a full-screen map:

```html
<!DOCTYPE html>
<html>
<head>
    <title>Weather Radar</title>
    <meta charset="utf-8"/>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <link rel="stylesheet" href="https://unpkg.com/leaflet/dist/leaflet.css"/>
    <script src="https://unpkg.com/leaflet/dist/leaflet.js"></script>
    <style>
        body { margin: 0; }
        #map { position: absolute; top: 0; left: 0; right: 0; bottom: 0; background: #0f1117; }
    </style>
</head>
<body>
    <div id="map"></div>
    <script>
        var map = L.map('map', { maxZoom: 12 }).setView([39.83, -98.58], 5);

        L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
            attribution: '&copy; OpenStreetMap contributors'
        }).addTo(map);
    </script>
</body>
</html>
```

The dark `background` on `#map` shows through the transparent radar tiles where there is no precipitation and prevents Leaflet's default light-grey flash while tiles load; pick any color that matches your page theme.

This gives you a base map centered on the US. You can change the `setView` coordinates and zoom to center on any region — for example, `[50.0, 10.0]` for Europe, `[56.0, -96.0]` for Canada, `[23.7, 121.0]` for Taiwan, `[13.7, -88.9]` for El Salvador, `[4.0, 109.0]` for the MET Malaysia / Borneo composite, `[13.0, 122.5]` for the PAGASA Philippines composite, or `[31.9, 34.8]` for the IMS Israel radar.

### 2. Fetching Radar Metadata

Next, fetch the list of available radar frames from your LibreWXR server:

```javascript
var LIBREWXR_URL = "http://localhost:8080";

function loadRadarData(callback) {
    var request = new XMLHttpRequest();
    request.open("GET", LIBREWXR_URL + "/public/weather-maps.json", true);
    request.onload = function () {
        var data = JSON.parse(request.response);
        callback(data);
    };
    request.send();
}
```

Or with `fetch` (modern browsers):

```javascript
async function loadRadarData() {
    var response = await fetch(LIBREWXR_URL + "/public/weather-maps.json");
    return await response.json();
}
```

### 3. Displaying a Radar Frame

Once you have the API data, add a radar tile layer for a specific frame:

```javascript
var radarLayer = null;

function showRadarFrame(apiData, frameIndex) {
    // Remove previous layer if any
    if (radarLayer) {
        map.removeLayer(radarLayer);
    }

    var frame = apiData.radar.past[frameIndex];

    // Build the tile URL template
    // Format: {host}{path}/{size}/{z}/{x}/{y}/{color}/{smooth}_{snow}.{ext}
    var tileUrl = apiData.host + frame.path + "/256/{z}/{x}/{y}/7/1_0.png";

    radarLayer = L.tileLayer(tileUrl, {
        tileSize: 256,
        opacity: 0.8,
        maxZoom: 12
    }).addTo(map);
}

// Load and display the most recent frame
loadRadarData(function (data) {
    var lastIndex = data.radar.past.length - 1;
    showRadarFrame(data, lastIndex);
});
```

Key points:
- **Opacity** is set to `0.8` so the base map shows through. Adjust to taste.
- The `{z}/{x}/{y}` placeholders are filled by Leaflet automatically as the user pans and zooms.
- Color scheme `10` (Viper HD) is a clean high-resolution default with a smooth ramp from cyan through green / yellow / red into a magenta convective band. Scheme `7` (Rainbow @ Selex SI) is a good alternative if you prefer a look closer to a traditional weather radar display. See [Color Schemes](#color-schemes) for all options.

### 4. Adding Animation Controls

To animate through frames, cycle the tile layer on a timer. The trick is to pre-load layers so transitions are smooth:

```javascript
var apiData = {};
var frames = [];
var animationPosition = 0;
var animationTimer = null;
var layerCache = {};
var currentLayer = null;

var ANIMATION_DELAY = 500;   // ms between frames
var PAUSE_AT_END = 1500;     // ms pause at the end before looping

function createLayer(frame) {
    return L.tileLayer(apiData.host + frame.path + "/256/{z}/{x}/{y}/7/1_0.png", {
        tileSize: 256,
        opacity: 0.001,  // start invisible; opacity 0 prevents tile loading
        maxZoom: 12
    });
}

function showFrame(position) {
    // Wrap around
    position = ((position % frames.length) + frames.length) % frames.length;
    animationPosition = position;

    var frame = frames[position];

    // Update timestamp display
    var time = new Date(frame.time * 1000);
    document.getElementById("timestamp").textContent =
        time.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

    // Hide current layer
    if (currentLayer) {
        currentLayer.setOpacity(0);
    }

    // Show cached layer or create new one
    if (layerCache[position]) {
        layerCache[position].setOpacity(0.8);
        currentLayer = layerCache[position];
        scheduleNext();
    } else {
        var layer = createLayer(frame);
        layer.on("load", function () {
            layer.setOpacity(0.8);
            if (currentLayer && currentLayer !== layer) {
                currentLayer.setOpacity(0);
            }
            currentLayer = layer;
            layerCache[position] = layer;
            scheduleNext();
        });
        layer.addTo(map);
    }
}

function scheduleNext() {
    if (!animationTimer) return;
    var delay = (animationPosition === frames.length - 1) ? PAUSE_AT_END : ANIMATION_DELAY;
    animationTimer = setTimeout(function () {
        showFrame(animationPosition + 1);
    }, delay);
}

function play() {
    animationTimer = true;
    showFrame(animationPosition + 1);
}

function stop() {
    if (animationTimer) {
        clearTimeout(animationTimer);
        animationTimer = null;
    }
}

// Clear cached layers when the user pans (tiles would be stale)
map.on("movestart", function () {
    stop();
    for (var pos in layerCache) {
        if (parseInt(pos) !== animationPosition) {
            map.removeLayer(layerCache[pos]);
            delete layerCache[pos];
        }
    }
});

// Initialize
loadRadarData(function (data) {
    apiData = data;
    frames = data.radar.past;
    showFrame(frames.length - 1);
});
```

Add controls to your HTML:

```html
<div id="controls" style="position:absolute; top:10px; left:60px; z-index:1000; background:white; padding:8px; border-radius:4px;">
    <button onclick="stop(); showFrame(animationPosition - 1);">&#x2039;</button>
    <button onclick="animationTimer ? stop() : play();">&#x25B6;</button>
    <button onclick="stop(); showFrame(animationPosition + 1);">&#x203A;</button>
    <span id="timestamp"></span>
</div>
```

### 5. Supporting HiDPI / Retina Displays

On high-DPI screens, 256px tiles look blurry. Request 512px tiles instead:

```javascript
var tileSize = window.devicePixelRatio >= 2 ? 512 : 256;

// Use tileSize in your URL but keep tileSize: 256 in Leaflet options
// so it displays at the right size:
var tileUrl = apiData.host + frame.path + "/" + tileSize + "/{z}/{x}/{y}/7/1_0.png";

var layer = L.tileLayer(tileUrl, {
    tileSize: 256,  // display size stays 256
    opacity: 0.8,
    maxZoom: 12
});
```

### 6. Adding Nowcast (Forecast) Frames

Nowcast frames work identically to past frames — they use the same tile URL format. The only difference is they represent predicted future precipitation rather than observed data.

```javascript
loadRadarData(function (data) {
    apiData = data;
    frames = data.radar.past.slice();  // copy past frames

    var nowcastStartIndex = -1;

    // Append nowcast frames if available
    if (data.radar.nowcast && data.radar.nowcast.length > 0) {
        nowcastStartIndex = frames.length;
        frames = frames.concat(data.radar.nowcast);
    }

    // Start on the most recent observed frame
    var startPos = nowcastStartIndex >= 0 ? nowcastStartIndex - 1 : frames.length - 1;
    showFrame(startPos);
});
```

To visually distinguish forecast frames, you can style the timestamp differently:

```javascript
function isNowcastFrame(position) {
    return nowcastStartIndex >= 0 && position >= nowcastStartIndex;
}

// In your showFrame function:
var el = document.getElementById("timestamp");
if (isNowcastFrame(position)) {
    el.style.color = "#0077cc";
    el.textContent += " (Forecast)";
} else {
    el.style.color = "#333";
}
```

During animation, pausing briefly at the boundary between past and nowcast frames (and at the end of the loop) gives users time to notice the transition:

```javascript
function getDelay(position) {
    if (position === nowcastStartIndex - 1) return 1500;  // past/nowcast boundary
    if (position === frames.length - 1) return 1500;       // end of loop
    return 500;
}
```

### 7. Precipitation Motion Arrows

LibreWXR can overlay arrows showing storm movement direction and speed on tiles. Add the `arrows` query parameter to the tile URL:

```javascript
// Append ?arrows=light or ?arrows=dark to the tile URL
var tileUrl = apiData.host + frame.path + "/256/{z}/{x}/{y}/7/1_0.png?arrows=light";
```

- `light` — white arrows, good for dark map themes
- `dark` — dark arrows, good for light map themes

The arrows are rendered server-side into the tile image. They show precipitation motion direction and relative speed based on optical flow analysis of consecutive radar frames.

**Tip:** During animation playback, the arrows can be visually distracting. Consider hiding them while animating and only showing them on the static current frame. To do this, construct the URL without `?arrows=` during playback and add it back when paused.

### 8. Adding a Satellite Layer

LibreWXR serves real satellite imagery from NOAA's GMGSI mosaic as a VIS-over-LW composite (visible reflectance on the day side, longwave IR clouds on the night side, with an automatic terminator crossfade). These use a different tile URL pattern than radar and are typically shown as a separate, toggleable layer.

Satellite frames are listed under `satellite.infrared` in the metadata response. They use hourly timestamps (vs radar's 10-minute cadence) and can cover up to 12 hours of history.

```javascript
var satelliteLayer = null;
var satelliteFrames = [];
var satellitePosition = 0;

function loadSatelliteFrames(apiData) {
    satelliteFrames = apiData.satellite.infrared || [];
}

function showSatelliteFrame(apiData, position) {
    if (satelliteFrames.length === 0) return;

    position = ((position % satelliteFrames.length) + satelliteFrames.length) % satelliteFrames.length;
    satellitePosition = position;

    if (satelliteLayer) {
        map.removeLayer(satelliteLayer);
    }

    var frame = satelliteFrames[position];

    // Satellite URL: {host}{path}/{size}/{z}/{x}/{y}/0/0_0.{ext}
    // Note: no color scheme, smoothing, or snow parameters — the path ends with /0/0_0
    var tileUrl = apiData.host + frame.path + "/256/{z}/{x}/{y}/0/0_0.png";

    satelliteLayer = L.tileLayer(tileUrl, {
        tileSize: 256,
        opacity: 0.6,
        maxZoom: 12
    }).addTo(map);
}
```

**Key differences from radar tiles:**
- URL path ends with `/0/0_0.{ext}` (fixed) instead of `/{color}/{smooth}_{snow}.{ext}`
- No `?arrows=` query parameter
- Lower opacity (0.5–0.7) works well since the day-side composite shows bright continents and a higher opacity can wash out basemap labels
- Hourly cadence — animation is slower, so a longer delay between frames looks more natural
- Returns 503 when the satellite layer is disabled on the server (handle gracefully — show no satellite layer rather than an error toast)

To add a toggle button:

```html
<button id="sat-toggle" onclick="toggleSatellite()">Satellite</button>
```

```javascript
var satelliteVisible = false;

function toggleSatellite() {
    satelliteVisible = !satelliteVisible;
    if (satelliteVisible) {
        showSatelliteFrame(apiData, satelliteFrames.length - 1);
    } else if (satelliteLayer) {
        map.removeLayer(satelliteLayer);
        satelliteLayer = null;
    }
    document.getElementById("sat-toggle").style.opacity = satelliteVisible ? 1.0 : 0.5;
}
```

**Animating satellite independently:** Since satellite updates hourly while radar updates every 10 minutes, you typically animate them on separate timers. The satellite animation loop is the same pattern as radar (section 4) but with a longer delay between frames (1–2 seconds) and using `satelliteFrames` instead of `frames`.

**Layering order:** Add the satellite layer *before* the radar layer so radar overlays on top of clouds. In Leaflet, you can control this with `layer.setZIndex()` or by adding layers in the right order.

### 9. Adding a Weather Alerts Overlay

LibreWXR's `/v2/alerts` endpoint returns active WMO CAP weather alerts as a GeoJSON `FeatureCollection`. Leaflet has built-in GeoJSON support, so dropping alerts onto your map is a few lines:

```javascript
var alertsLayer = null;

async function loadAlerts() {
    if (alertsLayer) {
        map.removeLayer(alertsLayer);
    }

    var response = await fetch(LIBREWXR_URL + "/v2/alerts");
    if (!response.ok) return;  // 503 = alerts disabled on the server

    var geojson = await response.json();

    alertsLayer = L.geoJSON(geojson, {
        style: function (feature) {
            return {
                color: severityColor(feature.properties.severity),
                weight: 2,
                fillOpacity: 0.15,
            };
        },
        onEachFeature: function (feature, layer) {
            var p = feature.properties;
            layer.bindPopup(
                "<strong>" + (p.title || "Alert") + "</strong><br>" +
                "<em>" + (p.regions || []).join(", ") + "</em><br>" +
                "Severity: " + p.severity + "<br>" +
                '<a href="' + p.uri + '" target="_blank" rel="noopener">Details</a>'
            );
        }
    }).addTo(map);
}

function severityColor(severity) {
    switch (severity) {
        case "Extreme":  return "#ff00ff";
        case "Severe":   return "#ff0000";
        case "Moderate": return "#ff8800";
        case "Minor":    return "#ffcc00";
        default:         return "#aaaaaa";
    }
}

// Initial load
loadAlerts();

// Refresh every 5 minutes to match the server's update cadence
setInterval(loadAlerts, 5 * 60 * 1000);
```

**Filtering by viewport:** If you only care about alerts visible on screen, use the `bbox` query parameter:

```javascript
var bounds = map.getBounds();
var bbox = [
    bounds.getWest(), bounds.getSouth(),
    bounds.getEast(), bounds.getNorth()
].join(",");

var response = await fetch(LIBREWXR_URL + "/v2/alerts?bbox=" + bbox);
```

This is much lighter than loading every active alert worldwide when the user is only looking at one country.

**Per-location lookup:** For "what alerts apply where I clicked?" use `lat`/`lon`:

```javascript
map.on("click", async function (e) {
    var response = await fetch(
        LIBREWXR_URL + "/v2/alerts?lat=" + e.latlng.lat + "&lon=" + e.latlng.lng
    );
    var geojson = await response.json();
    // ... show alerts in a popup
});
```

US zone-based alerts (e.g., Tornado Watches) are resolved to zone polygons at ingest, so point lookups see them like any polygon alert. Elsewhere, coverage comes from the national geocode tables — MeteoAlarm regions across Europe, DWD warn cells in Germany, BoM AAC areas in Australia — and an area whose code no table resolves is dropped rather than guessed. See [docs/alerts.md](alerts.md) for the ingest and table details.

**Layer order:** Add alerts *after* radar/satellite so the polygons sit on top. Use a low fill opacity (~0.15) so radar remains visible beneath the alert area.

---

## Step-by-Step: MapLibre GL JS Integration

MapLibre uses a source/layer model instead of Leaflet's direct tile layers. The concepts are the same, but the API is different.

### 1. Basic Map Setup

```html
<!DOCTYPE html>
<html>
<head>
    <title>Weather Radar</title>
    <meta charset="utf-8"/>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <link rel="stylesheet" href="https://unpkg.com/maplibre-gl/dist/maplibre-gl.css"/>
    <script src="https://unpkg.com/maplibre-gl/dist/maplibre-gl.js"></script>
    <style>
        body { margin: 0; }
        #map { position: absolute; top: 0; left: 0; right: 0; bottom: 0; }
    </style>
</head>
<body>
    <div id="map"></div>
    <script>
        var map = new maplibregl.Map({
            container: 'map',
            style: {
                version: 8,
                sources: {
                    osm: {
                        type: 'raster',
                        tiles: ['https://tile.openstreetmap.org/{z}/{x}/{y}.png'],
                        tileSize: 256,
                        attribution: '&copy; OpenStreetMap contributors'
                    }
                },
                layers: [{ id: 'osm', type: 'raster', source: 'osm' }]
            },
            center: [-98.58, 39.83],
            zoom: 4,
            maxZoom: 12
        });

        map.addControl(new maplibregl.NavigationControl());
    </script>
</body>
</html>
```

### 2. Adding a Radar Layer

In MapLibre, you add a **source** (where tiles come from) and a **layer** (how to render them) separately:

```javascript
var LIBREWXR_URL = "http://localhost:8080";

map.on('load', async function () {
    var response = await fetch(LIBREWXR_URL + "/public/weather-maps.json");
    var data = await response.json();

    var latestFrame = data.radar.past[data.radar.past.length - 1];

    // Add the tile source
    map.addSource('radar', {
        type: 'raster',
        tiles: [data.host + latestFrame.path + '/256/{z}/{x}/{y}/7/1_0.png'],
        tileSize: 256,
        maxzoom: 12
    });

    // Add a layer that renders the source
    map.addLayer({
        id: 'radar-layer',
        type: 'raster',
        source: 'radar',
        paint: {
            'raster-opacity': 0.8,
            'raster-opacity-transition': { duration: 0, delay: 0 },
            'raster-fade-duration': 0
        }
    });
});
```

The transition and fade settings of `0` are important — without them, MapLibre will cross-fade between tiles, which looks wrong when switching radar frames.

### 3. Animating Frames

MapLibre requires you to add/remove sources for each frame. Here's the pattern:

```javascript
var loadedPositions = new Set();
var currentLayerId = null;
var frames = [];
var animationPosition = 0;
var animationTimer = null;
var apiData = {};

function showFrame(position) {
    position = ((position % frames.length) + frames.length) % frames.length;
    animationPosition = position;

    var frame = frames[position];
    var sourceId = 'radar-' + position;
    var layerId = 'radar-layer-' + position;

    // Hide previous layer
    if (currentLayerId && currentLayerId !== layerId && map.getLayer(currentLayerId)) {
        map.setPaintProperty(currentLayerId, 'raster-opacity', 0);
    }

    // If already loaded, just show it
    if (loadedPositions.has(position)) {
        map.setPaintProperty(layerId, 'raster-opacity', 0.8);
        currentLayerId = layerId;
        return;
    }

    // Create source + layer
    map.addSource(sourceId, {
        type: 'raster',
        tiles: [apiData.host + frame.path + '/256/{z}/{x}/{y}/7/1_0.png'],
        tileSize: 256,
        maxzoom: 12
    });

    map.addLayer({
        id: layerId,
        type: 'raster',
        source: sourceId,
        paint: {
            'raster-opacity': 0.001,
            'raster-opacity-transition': { duration: 0, delay: 0 },
            'raster-fade-duration': 0
        }
    });

    // Wait for tiles to load, then show
    function onSourceData(e) {
        if (e.sourceId === sourceId && map.isSourceLoaded(sourceId)) {
            map.off('sourcedata', onSourceData);
            map.once('idle', function () {
                map.setPaintProperty(layerId, 'raster-opacity', 0.8);
                if (currentLayerId && currentLayerId !== layerId && map.getLayer(currentLayerId)) {
                    map.setPaintProperty(currentLayerId, 'raster-opacity', 0);
                }
                loadedPositions.add(position);
                currentLayerId = layerId;
            });
        }
    }

    map.on('sourcedata', onSourceData);
}
```

Cleanup on pan (same idea as Leaflet — remove stale layers to free memory):

```javascript
map.on('movestart', function () {
    loadedPositions.forEach(function (pos) {
        if (pos !== animationPosition) {
            var layerId = 'radar-layer-' + pos;
            var sourceId = 'radar-' + pos;
            if (map.getLayer(layerId)) map.removeLayer(layerId);
            if (map.getSource(sourceId)) map.removeSource(sourceId);
        }
    });
    loadedPositions.clear();
    loadedPositions.add(animationPosition);
});
```

### 4. Adding a Satellite Layer

Adding satellite in MapLibre follows the same source/layer pattern. The tile URL is simpler than radar — no color or smoothing parameters.

```javascript
var satelliteSourceId = 'satellite';
var satelliteLayerId = 'satellite-layer';

function showSatelliteLayer(apiData) {
    var irFrames = apiData.satellite.infrared;
    if (!irFrames || irFrames.length === 0) return;

    // Show the most recent satellite frame
    var latestFrame = irFrames[irFrames.length - 1];

    // Remove existing satellite layer/source if present
    if (map.getLayer(satelliteLayerId)) map.removeLayer(satelliteLayerId);
    if (map.getSource(satelliteSourceId)) map.removeSource(satelliteSourceId);

    // Satellite URL: {host}{path}/{size}/{z}/{x}/{y}/0/0_0.{ext}
    map.addSource(satelliteSourceId, {
        type: 'raster',
        tiles: [apiData.host + latestFrame.path + '/256/{z}/{x}/{y}/0/0_0.png'],
        tileSize: 256,
        maxzoom: 12
    });

    // Insert satellite BEFORE radar so radar renders on top
    map.addLayer({
        id: satelliteLayerId,
        type: 'raster',
        source: satelliteSourceId,
        paint: {
            'raster-opacity': 0.6,
            'raster-opacity-transition': { duration: 0, delay: 0 },
            'raster-fade-duration': 0
        }
    }, 'radar-layer-0');  // 'beforeId' — places satellite below radar
}
```

To toggle the satellite layer on and off:

```javascript
function toggleSatellite() {
    if (!map.getLayer(satelliteLayerId)) {
        showSatelliteLayer(apiData);
    } else {
        var current = map.getPaintProperty(satelliteLayerId, 'raster-opacity');
        map.setPaintProperty(satelliteLayerId, 'raster-opacity', current > 0 ? 0 : 0.6);
    }
}
```

To animate through satellite frames, use the same pattern as radar animation (section 3) but with `satellite.infrared` as the frame source, a `'sat-'` prefix for source/layer IDs, and a longer frame delay (1–2 seconds) since satellite updates hourly.

---

## Tile URL Parameters In Depth

### Color Schemes

LibreWXR supports the 9 original Rain Viewer color schemes, a contributed scheme from the Datameteo Educational team, the high-resolution Viper HD palette by Ben Mitchell, the MRMS CREF operational palette used by NOAA/NSSL's MRMS Product Viewer, the 33/40 Max Storm stepped palette from ABC 33/40's Chief Meteorologist James Aydelott via Ben Mitchell's WxTools, the MetService NZ (Dark) scheme, a Windy-inspired radar palette contributed by Gerrit Grunwald, and a raw grayscale mode:

<!-- BEGIN GENERATED: color-scheme-table-descriptions -->
| ID | Name | Description |
|----|------|-------------|
| 0 | Black and White | Grayscale intensity |
| 1 | Rainviewer Original | Classic Rain Viewer colors |
| 2 | Universal Blue | Blue-to-red gradient |
| 3 | Titan | High-contrast scheme |
| 4 | The Weather Channel (TWC) | Matches TWC broadcast colors |
| 5 | Meteored | European-style colors |
| 6 | NEXRAD Level III | US NWS standard radar colors |
| 7 | Rainbow @ Selex SI | Full rainbow gradient (recommended default — closest to standard weather radar) |
| 8 | Dark Sky | Muted, minimal style |
| 9 | Datameteo Valerio | Discrete 5-dBZ stepped scale contributed by Valerio at Datameteo Educational; reads as distinct bins from drizzle through large hail / tornado |
| 10 | Viper HD | High-resolution palette by Ben Mitchell (WxTools.org); cyan-blue through smooth greens into yellow / orange / red, with a magenta band at 55–60 dBZ and a grayscale tail for extreme reflectivity. Also used by RadarScope, Supercell Wx, and others |
| 11 | MRMS CREF | Stepped 5-dBZ operational palette used by NOAA/NSSL's MRMS Product Viewer for composite reflectivity. Cyan through blue / green / yellow / orange / red into a magenta band at 70 dBZ, with light-tan and purple swatches for sub-zero / clear-air returns |
| 12 | 33/40 Max Storm | Stepped 5-dBZ palette designed by ABC 33/40 Chief Meteorologist James Aydelott, published via Ben Mitchell's WxTools (WxTools.org). Green ramp for light precip (10–30 dBZ) stepping through yellow / orange / red for moderate-to-heavy, into a pink / magenta convective band at 55+ dBZ. Snow variant reuses the Universal Blue gradient. Also used by RadarScope, Supercell Wx, and others |
| 13 | MetService NZ (Dark) | MetService New Zealand-inspired palette (dark-basemap variant), contributed by ashuttl via GitHub discussion #4 |
| 14 | Windy | Radar palette inspired by the iOS Windy app, contributed by Gerrit Grunwald (Photo-Planner); gray for light precipitation deepening through blue / teal / green / yellow / orange into deep purple for extreme reflectivity |
| 15 | Universal Blue: Enhanced Snow | Universal Blue's rain colors with a violet snow ramp in the same 5-dBZ steps, for colorful light basemaps (OpenStreetMap Standard, Mapbox Streets) where Universal Blue's pale-blue snow blends into the map's own water and land colors |
| 255 | Raw | Grayscale proportional to dBZ — useful for custom client-side coloring |
<!-- END GENERATED: color-scheme-table-descriptions -->

Use the scheme ID as the `{color}` path parameter. If an invalid ID is provided, the server falls back to Rainbow @ Selex SI (7).

Self-hosted instances can replace the entire scheme set via `LIBREWXR_COLOR_SCHEMES_FILE` — with a custom palette, scheme names come from that file's header and IDs follow column order, so the defaults above (0-14 plus the synthesized 255) no longer apply. Clients should always populate scheme pickers from `radar.colorSchemes` rather than hardcoding the default IDs. See the [configuration reference](configuration-reference.md) for the format contract and fallback behavior.

#### Visual reference

Rain palettes from 0..85 dBZ:

![All rain color schemes](color-schemes-rain.png)

Snow palettes from -10..50 dBZ (selected when the `snow` flag is `1`; classification comes from the regional NWP source or ECMWF IFS):

![All snow color schemes](color-schemes-snow.png)

### Smoothing and Snow

The `{smooth}_{snow}` path segment controls two independent features:

- **Smooth** (`1` = on, `0` = off): Applies a Gaussian blur to soften the pixelated edges of radar data. Especially useful at higher zoom levels. The blur radius is configurable server-side via `LIBREWXR_SMOOTH_RADIUS`.

- **Snow** (`1` = on, `0` = off): When enabled, areas classified as snowfall use an alternate color palette (typically blues/purples instead of greens/yellows). Classification comes from the regional NWP source covering each pixel (HRRR-CONUS / HRRR-Alaska / JMA MSM / WRF-SMN / DMI DINI / ICON-EU each classify natively from their own 2-metre temperature field), or from ECMWF IFS snowfall ratio everywhere else.

Common combinations:
- `0_0` — raw, no smoothing, rain colors only
- `1_0` — smoothed, rain colors only (most common)
- `1_1` — smoothed with snow coloring

### Image Format

- **PNG** (`.png`): Lossless, larger files, universal browser support. Best for exact color reproduction.
- **WebP** (`.webp`): Smaller files, supported by all modern browsers. Quality is configurable server-side via `LIBREWXR_WEBP_QUALITY` (default 100, lossless; set 1-99 for lossy if bandwidth-constrained).

For most web applications, WebP is the better choice — tiles load faster and use less bandwidth with minimal visual difference.

### Arrows Query Parameter

Append `?arrows=light` or `?arrows=dark` to any tile URL to overlay precipitation motion arrows:

```
/v2/radar/1700000400/256/5/8/12/7/1_0.png?arrows=light
/v2/radar/1700000400/256/5/8/12/7/1_0.png?arrows=dark
```

The arrows indicate the direction and relative speed of precipitation movement, derived from optical flow analysis. They are rendered server-side directly into the tile image.

### Lightning Query Parameter

Append `?lightning=dots` (or `?lightning=1` / `?lightning=true`) to any tile URL to overlay lightning strikes — NOAA GOES GLM and, when configured, EUMETSAT Meteosat-12 — as small energy-scaled dots, or `?lightning=bolts` for a hand-authored vector bolt glyph:

```
/v2/radar/1700000400/256/5/8/12/7/1_0.png?lightning=dots
/v2/radar/1700000400/256/5/8/12/7/1_0.png?lightning=bolts
```

| Value | Effect |
|-------|--------|
| `""` (absent) | Off |
| `1`, `true`, `dots` | Small energy-scaled dots |
| `bolts` | Hand-authored vector bolt glyphs |

Unknown values fall back to off silently, matching `?arrows=` / `?cells=`. Glyphs render at constant brightness with no age fade.

Each requested frame draws the strikes that happened during its own 10-minute slot window `(T-600, T]` — a strike exactly on the boundary belongs to the earlier frame — so timeline playback replays the storm instead of showing every strike on every frame. The default retention (`LIBREWXR_LIGHTNING_MAX_AGE`, 2 hours) matches the 12-frame x 10-minute radar history, so the overlay persists across the whole past-frame timeline instead of only the newest few frames; strikes older than the retention age out and render plain. The overlay combines freely with `?arrows=` / `?cells=`, and a presentational strongest-by-energy cap (`LIBREWXR_LIGHTNING_MAX_DRAW_PER_TILE`, default 1000) bounds the per-tile draw cost during dense outbreaks.

Use it for a severe-weather now-reading: with `?arrows=` and `?cells=` also on, strikes colocated with detected cells and steering arrows read as an active convective core.

---

## Tips and Best Practices

### Pixelated rendering

Radar data is inherently blocky. For a crisp, weather-radar look (rather than blurry interpolation), add this CSS:

```css
/* Leaflet */
.leaflet-tile {
    image-rendering: pixelated;
}

/* MapLibre handles this internally */
```

Alternatively, enable smoothing (`1_0`) in the tile URL for a softer appearance.

### Tile size and DPI

- Use `256` for standard displays
- Use `512` for HiDPI / Retina displays (2x device pixel ratio)
- Always set `tileSize: 256` in your map library options — the larger tiles are displayed at the same logical size but with more detail

### Opacity

A radar opacity of `0.7` to `0.8` works well for most base maps. This lets map labels and roads show through the radar overlay. Adjust based on your base map style.

### Layer visibility trick

When pre-loading layers for animation, set opacity to `0.001` rather than `0`. Setting opacity to exactly `0` causes some map libraries to skip loading tiles entirely as an optimization, which defeats the purpose of pre-loading.

### Map pan cleanup

Always clear cached/pre-loaded radar layers when the user pans the map. The tiles are only valid for the viewport that was visible when they loaded. The examples restart background preloading after panning so newly visible tiles get cached.

### CORS

LibreWXR allows all origins by default (`LIBREWXR_CORS_ORIGINS=["*"]`). If you restrict it, make sure your web app's origin is included or tile requests will fail silently.

---

## Refreshing Data

Radar data updates every 10 minutes. Satellite data updates hourly. To keep your map current, re-fetch the metadata periodically and rebuild the frame lists:

```javascript
// Refresh every 5 minutes (server fetches every 10, so 5 ensures prompt updates)
setInterval(function () {
    loadRadarData(function (data) {
        apiData = data;
        frames = data.radar.past.slice();
        if (data.radar.nowcast && data.radar.nowcast.length > 0) {
            frames = frames.concat(data.radar.nowcast);
        }
        // Update satellite frames too
        satelliteFrames = data.satellite.infrared || [];
        // Optionally restart animation
    });
}, 5 * 60 * 1000);
```

If you would rather be told when something changed than poll for it, use the [WebSocket endpoint](#websocket-endpoint): subscribe to `weather-maps` and the server pushes the new payload only when the frame lists actually change, which turns the snippet above into an event handler instead of a `setInterval`.

---

## Complete Working Examples

The `examples/` directory contains generated HTML files, built from the modular sources in `examples/src/` by `python3 examples/src/build.py` — edit the sources there, not the built HTML. Two full map variants, plus a minimal generated `hero.html` and a dependency-free `widget.html`, demonstrate every feature covered in this guide:

- **`examples/leaflet.html`** — Full Leaflet integration
- **`examples/maplibre.html`** — Full MapLibre GL JS integration
- **`examples/widget.html`** — Single-location radar widget (no map library, with a toggleable OSM basemap layer built from plain raster tiles)

The two map examples include:
- **Source selector** — switch between your local server and the public instance (`api.librewxr.net`) without editing code. Auto-detects the best default based on how the file is opened.
- **Layer modes** — Radar, Satellite, or Radar + Satellite (satellite as a cloud background under animated radar)
- **Light/dark theme** — toggles both the base map style and UI colors
- **Color scheme selector** — the instance's full scheme list (16 + raw grayscale by default), populated from `radar.colorSchemes`
- **Motion arrows and nowcast** — with full animation support
- **Draggable scrubber** — timeline with past/nowcast visual distinction and tick labels
- **Weather-alerts overlay** — severity-styled WMO alert polygons (toggleable)
- **Options panel** — collapsible controls for smoothing, snow mask, PNG/WebP output, and 256/512px tile size with HiDPI auto-detection
- **Storm-cell markers** — light/dark cell-detection labels
- **Locate Me** — geolocate and zoom to your position
- **Background preloading** — pre-renders all frames with a progress indicator for smooth playback
- **Keyboard shortcuts** — Space to play/pause, arrow keys to step through frames
- **Auto-refresh** — metadata stays current through the `/v2/ws` WebSocket push channel, with automatic fallback to the 5-minute poll

To use them:

1. Open either HTML file in your browser — no server setup needed if using the public instance
2. To use your local server, start LibreWXR and select "Local (localhost:8080)" from the source dropdown

These examples serve as reference implementations for production web integrations.

The widget page (`examples/widget.html`) demonstrates the single-location image endpoint from [Widgets and Single-Location Images](#widgets-and-single-location-images) in its purest form: one `<img>` centered on a chosen point, no tile grid and no map library. It fetches the same `weather-maps.json` catalog and also receives pushes over the WebSocket channel (`/v2/ws`, polling fallback), cycles past and nowcast frames with play/pause and a small preload pool, and always shows the exact point-tile URL of the image on screen in a click-to-copy box — the drop-in snippet for a weather card, email, or `iframe`. Its API-source selector defaults to the public instance (switch to `Local (localhost:8080)` to target your own server). All configuration lives in one commented block at the top of its script, and it degrades gracefully (auto-retry with backoff, geolocation failures, image load errors).

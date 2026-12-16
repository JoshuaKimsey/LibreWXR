# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey

"""FastMCP app with HTTP and stdio transport support.

Provides:
- ``build_mcp_http_app()`` -- factory for the HTTP transport ASGI app
  (mounted inside the FastAPI app in Phase C).
- ``main()`` -- console entry point for the stdio transport (runs the
  ``build_stdio_lifespan`` from ``context.py`` to pull data from the
  pipeline's ``state.json``).

Tool wrappers read ``routes.*`` lazily (at call time, not at module
load) so they work regardless of which lifespan set the singletons up.
"""

import logging

from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import Response

from librewxr.config import settings
from librewxr.api import routes
from librewxr.api.models import AlertsResponse
from librewxr.mcp import tools
from librewxr.mcp.discovery import package_version, server_card_endpoint

logger = logging.getLogger(__name__)


def _register_tools(mcp: FastMCP) -> None:
    """Register MCP tool wrappers that read ``routes.*`` at call time."""

    @mcp.tool(name="get_precip_nowcast")
    async def _precip_nowcast_tool(
        lat: float,
        lon: float,
        minutes: int = 60,
    ) -> list[dict]:
        """Get a precipitation nowcast for a geographic point.

        Returns a list of future frames (up to ``minutes`` minutes ahead),
        each with timestamp, dBZ, rain rate (mm/h), data source
        (``radar``/``nwp``/``none``), blend weight, and coverage
        (``in_range``/``out_of_range``).  Falls back to NWP when the point
        is outside radar coverage; returns an empty list when nowcast is
        disabled.

        Args:
            lat: Query latitude in degrees (-90 to 90).
            lon: Query longitude in degrees (-180 to 180).
            minutes: Forecast horizon in minutes (1-60, default 60).
        """
        return await tools.get_precip_nowcast(
            routes.nwp_chain,
            routes.nowcast_store,
            routes.enabled_regions or [],
            lat,
            lon,
            minutes,
        )

    @mcp.tool(name="get_active_alerts")
    async def _active_alerts_tool(
        lat: float,
        lon: float,
        radius_km: float = 25.0,
        severity: str | None = None,
        lang: str | None = None,
    ) -> dict:
        """Get active weather alerts within a radius of a geographic point.

        Returns a GeoJSON FeatureCollection of alerts from the merged
        WMO + NWS store; US zone-based alerts (e.g. Tornado Watches) are
        resolved to zone polygons at ingest.  Filter by severity and pick
        the response language.  Returns
        an empty FeatureCollection when alerts are disabled or no alerts
        match; never raises.

        Args:
            lat: Query latitude in degrees (-90 to 90).
            lon: Query longitude in degrees (-180 to 180).
            radius_km: Search radius in kilometres (default 25.0).
            severity: Optional severity filter -- one of
                ``"Extreme"``, ``"Severe"``, ``"Moderate"``, ``"Minor"``.
            lang: Preferred alert language (primary-subtag matching, e.g.
                ``"fr"`` or ``"fr-CA"``); falls back to English then the
                alert's first language.
        """
        result: AlertsResponse = await tools.get_active_alerts(
            routes.alerts_store,
            routes.alerts_enabled,
            lat,
            lon,
            radius_km,
            severity,
            lang,
        )
        return result.model_dump()

    @mcp.tool(name="get_storm_cells")
    async def _storm_cells_tool(
        lat: float,
        lon: float,
        radius_km: float = 100.0,
    ) -> list[dict]:
        """Get detected storm cells within a radius of a geographic point.

        Returns a list of convective cells detected on the latest radar
        frame, each with lat/lon centroid, area (km^2), max dBZ, and
        motion vector (speed in km/h + compass heading).  Filtered to
        cells within ``radius_km`` of the query point.  Returns an empty
        list when storm-cell detection is disabled or no cells are within
        range; never raises.

        Args:
            lat: Query latitude in degrees (-90 to 90).
            lon: Query longitude in degrees (-180 to 180).
            radius_km: Search radius in kilometres (default 100.0).
        """
        return await tools.get_storm_cells(
            routes.storm_cell_store,
            lat,
            lon,
            radius_km,
        )

    @mcp.tool(name="get_recent_lightning")
    async def _lightning_tool(
        lat: float | None = None,
        lon: float | None = None,
        radius_km: float = 100.0,
        bbox: list[float] | None = None,
        minutes: float = 30.0,
        limit: int = 2000,
    ) -> list[dict]:
        """Get recent GOES GLM lightning strikes, optionally near a point.

        Returns a list of recent flash strikes (newest first), each with
        the strike lat/lon, UTC ISO-8601 time, energy (joules), and the
        GOES satellite that observed it.  Filtered to strikes within
        ``radius_km`` of the query point (when both lat and lon are given;
        preferred over ``bbox``) or inside ``bbox`` (when lat/lon are not
        both given), and the last ``minutes`` minutes, capped at ``limit``.
        Returns an empty list when lightning is disabled or nothing
        matches; never raises.

        Args:
            lat: Query latitude in degrees (-90 to 90); optional.
            lon: Query longitude in degrees (-180 to 180); optional.
            radius_km: Search radius in kilometres (default 100.0).
            bbox: Bounding box as [west, south, east, north] degrees;
                optional.  Ignored when both lat and lon are given.
            minutes: Look-back window in minutes (default 30.0).
            limit: Maximum strikes to return, newest first (default 2000).
        """
        return await tools.get_recent_lightning(
            routes.lightning_store,
            lat,
            lon,
            radius_km,
            tuple(bbox) if bbox is not None else None,
            minutes,
            limit,
        )


def build_mcp_http_app():
    """Build the FastMCP instance for the HTTP transport.

    No custom lifespan -- the HTTP path's lifespan comes from
    ``combine_lifespans(librewxr_lifespan, mcp_app.lifespan)`` wired in
    Phase C, not from the FastMCP instance itself.  Tools read
    ``routes.*`` at call time.

    The sub-app serves MCP at its root (``path="/"``) so that mounting it
    at ``settings.mcp_path`` (e.g. ``/mcp``) puts the endpoint at the
    final URL ``/mcp`` -- NOT ``/mcp/mcp``.  See the FastMCP Lifespans
    doc pattern (``mcp.http_app(path="/")`` + ``app.mount("/mcp", ...)``).
    """
    # Stateless HTTP: every request is self-contained (a fresh transport
    # per request, no in-memory session store).  Multi-mode runs N render
    # workers behind one origin (e.g. a cloudflared tunnel); with
    # per-process in-memory sessions the client's next request lands on a
    # different worker and fails with ``-32600 Session not found``.
    # LibreWXR tools are pure reads and need no per-session state, so
    # stateless is spec-blessed and safe.
    mcp = FastMCP("librewxr-mcp", version=package_version())
    _register_tools(mcp)
    # SEP-2127 (draft) MCP server card.  Registered on the FastMCP
    # instance (not the parent app) so it rides the ``mcp_path`` mount
    # prefix automatically: the sub-app serves it at ``/server-card``
    # and the parent ``app.mount(settings.mcp_path, mcp_app)`` puts the
    # final URL at ``<mcp_path>/server-card`` (e.g. ``/mcp/server-card``).
    @mcp.custom_route("/server-card", methods=["GET"], include_in_schema=False)
    async def _server_card(request: Request) -> Response:
        """Serve the discovery server card at ``<mcp_path>/server-card``."""
        return await server_card_endpoint(request)

    return mcp.http_app(path="/", stateless_http=True)


def main() -> None:
    """Console entry point for the stdio transport (``librewxr-mcp``).

    Requires ``LIBREWXR_CACHE_DIR`` to point at the shared volume where
    the data pipeline writes ``state.json`` (``librewxr.main`` auto-spawns
    the pipeline when run without ``LIBREWXR_RENDER_ONLY``).
    """
    from librewxr.mcp.context import build_stdio_lifespan

    if not settings.cache_dir:
        raise SystemExit(
            "LIBREWXR_CACHE_DIR must be set for the stdio MCP transport -- "
            "it's the shared directory the data pipeline writes state.json "
            "into (librewxr.main auto-spawns the pipeline when run without "
            "LIBREWXR_RENDER_ONLY)."
        )
    mcp = FastMCP(
        "librewxr-mcp",
        lifespan=build_stdio_lifespan,
        version=package_version(),
    )
    _register_tools(mcp)
    logger.info("Starting librewxr-mcp stdio transport")
    mcp.run(transport="stdio")

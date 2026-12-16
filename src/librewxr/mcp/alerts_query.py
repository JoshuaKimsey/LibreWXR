# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey

"""MCP tool: query active weather alerts by radius/severity from the merged
WMO + NWS store.  US zone-based alerts (e.g. Tornado Watches) are resolved
to zone polygons at ingest, so no query-time NWS calls exist.

Candidates come from the alerts artifact store's conservative spatial
prefilter (``alerts_near_candidates``); the filters below are unchanged and
stay the geometric authority.

Uses an equirectangular cos(lat) approximation for the km-plane reprojection:
    x_km = (px - lon) * 111.0 * cos(radians(lat))
    y_km = (py - lat) * 111.0
"""

import math
import time

from shapely.errors import GEOSException
from shapely.geometry import Point, Polygon, MultiPolygon, mapping

from librewxr.api.models import AlertsResponse, GeoJSONFeature, AlertProperties
from librewxr.api.routes import _alert_not_expired, _parse_cap_time
from librewxr.data.alerts_response import (
    normalize_lang_query,
    select_language_entries,
)
from librewxr.data.alerts_store import AlertEntry, ensure_valid_polygon


def _reproject_to_km_plane(
    geometry, lon: float, lat: float,
    deg_to_km_lon: float, deg_to_km_lat: float,
):
    """Reproject a shapely Polygon or MultiPolygon to a km-plane centred on (lon, lat).

    Uses the equirectangular cos(lat) approximation (matches the formula at
    ``librewxr.data.coverage``:67-72): x_km = (px - lon) * 111 * cos(lat),
    y_km = (py - lat) * 111.  Returns a Polygon (input was Polygon) or a
    MultiPolygon (input was MultiPolygon) in km-plane coordinates suitable
    for intersection testing against ``Point(0, 0).buffer(radius_km)``.
    """
    if isinstance(geometry, MultiPolygon):
        return MultiPolygon([
            Polygon([
                ((px - lon) * deg_to_km_lon, (py - lat) * deg_to_km_lat)
                for px, py in sub.exterior.coords
            ])
            for sub in geometry.geoms
        ])
    return Polygon([
        ((px - lon) * deg_to_km_lon, (py - lat) * deg_to_km_lat)
        for px, py in geometry.exterior.coords
    ])


async def alerts_within_radius(
    alerts_store,
    lat: float,
    lon: float,
    radius_km: float = 25.0,
    severity: str | None = None,
    lang: str | None = None,
) -> AlertsResponse:
    """Filter alerts by radius from (lat, lon) and optional severity.

    Parameters
    ----------
    alerts_store : AlertsArtifactStore | None
        The alerts artifact store (None when alerts are disabled).  Only a
        conservative candidate set is read from it; this function stays the
        geometric authority for the radius test.
    lat : float
        Query latitude in degrees.
    lon : float
        Query longitude in degrees.
    radius_km : float, optional
        Search radius in kilometres (default 25.0).
    severity : str | None, optional
        If set, only include alerts with this exact severity string.
    lang : str | None, optional
        Preferred alert language; falls back per alert to English then the
        alert's first language (default None = first language).

    Returns
    -------
    AlertsResponse
        A GeoJSON FeatureCollection. Returns an empty collection on degraded input
        (no store, no alerts in radius). Never raises.
    """
    # Degraded empty: no alerts store available
    if alerts_store is None:
        return AlertsResponse(type="FeatureCollection", features=[])

    # Conservative candidate set from the artifact: the SQL bbox prefilter (or
    # a full scan where the envelope cannot be trusted) in original order.
    # Everything below stays the geometric authority.
    alerts = alerts_store.alerts_near_candidates(lat, lon, radius_km)
    now_utc = int(time.time())

    # Precompute constants for the equirectangular km-plane reprojection.
    cos_lat = math.cos(math.radians(lat))
    deg_to_km_lat = 111.0
    deg_to_km_lon = 111.0 * cos_lat
    query_point = Point(lon, lat)
    circle = Point(0.0, 0.0).buffer(radius_km)

    # Group in-range entries per uri in store order; each uri yields one
    # feature (no union here, unlike the whole-collection builder).
    by_uri: dict[str, list[AlertEntry]] = {}

    for alert in alerts:
        # Expiry filter
        if not _alert_not_expired(alert, now_utc):
            continue

        # Severity filter
        if severity is not None and alert.severity != severity:
            continue

        # Need a valid polygon for geometry filtering; repair invalid CAP
        # geometry (intersects/contains raise GEOSException on it) and skip
        # unrecoverable entries -- this tool never raises.
        polygon = (
            ensure_valid_polygon(alert.polygon) if alert.polygon is not None else None
        )
        if polygon is None:
            continue

        # Radius filter: reproject the alert's polygon (which may be a
        # MultiPolygon for alerts spanning disjoint areas, e.g. multi-
        # county warnings) to a local km-plane centred on (lon, lat),
        # then test intersection with a circle of the given radius.
        try:
            reprojected = _reproject_to_km_plane(
                polygon, lon, lat, deg_to_km_lon, deg_to_km_lat,
            )

            within_radius = (
                circle.intersects(reprojected)
                or polygon.contains(query_point)
            )
        except GEOSException:
            continue

        if not within_radius:
            continue

        by_uri.setdefault(alert.url, []).append(alert)

    features: list[GeoJSONFeature] = []
    for uri, entries in by_uri.items():
        chosen = select_language_entries(entries, normalize_lang_query(lang))
        if not chosen:
            chosen = entries
        alert = chosen[0]
        polygon = (
            ensure_valid_polygon(alert.polygon)
            if alert.polygon is not None
            else None
        )
        if polygon is None:
            continue

        # Build GeoJSONFeature mirroring the field mapping at routes.py:704-718
        features.append(
            GeoJSONFeature(
                type="Feature",
                properties=AlertProperties(
                    title=alert.event,
                    severity=alert.severity,
                    time=_parse_cap_time(alert.effective),
                    expires=_parse_cap_time(alert.expires),
                    description=alert.description,
                    regions=[alert.area_desc] if alert.area_desc else [],
                    uri=uri,
                    language=alert.language,
                ),
                geometry=mapping(polygon),
            )
        )

    return AlertsResponse(type="FeatureCollection", features=features)

# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""IMS (Israel Meteorological Service) radar - self-contained source package.

Covers Israel and its surroundings (~240 km around Bet Dagan) through the
anonymous JSON + PNG endpoints behind the IMS radar page.  One region,
``ILCOMP``, in the ``MIDDLE_EAST`` group.
"""
from __future__ import annotations

from .regions import ILCOMP, REGIONS
from .source import IMSSource
from .stations import RANGE_OVERRIDES, STATION_MAP

REGION_GROUP = "MIDDLE_EAST"

__all__ = [
    "ILCOMP",
    "IMSSource",
    "RANGE_OVERRIDES",
    "REGIONS",
    "REGION_GROUP",
    "STATION_MAP",
    "radar_provider",
]


def radar_provider(settings):
    """Return an IMS contribution, or ``None`` when disabled."""
    from librewxr.sources._base import RadarSourceContribution

    if not getattr(settings, "ims_enabled", True):
        return None
    instance = IMSSource(
        getattr(settings, "ims_base_url", "https://ims.gov.il"),
        interval_sec=settings.fetch_interval,
        publish_lag_sec=getattr(settings, "ims_publish_lag_sec", 1200),
    )
    return RadarSourceContribution(
        regions=list(REGIONS),
        instance=instance,
        group=REGION_GROUP,
        station_map={k: list(v) for k, v in STATION_MAP.items()},
        range_overrides=dict(RANGE_OVERRIDES),
        carry_forward=False,
    )

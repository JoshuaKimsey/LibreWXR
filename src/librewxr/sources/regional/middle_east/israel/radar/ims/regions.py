# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""Region definition for the IMS (Israel Meteorological Service) radar.

The ``IMSRadar4GIS`` product is a 940x940 PNG centred on the Bet Dagan
radar.  Bounds are the ones the IMS radar page itself hands to its
Leaflet image overlay (``RADAR_IMAGE_BOUNDS.IMSRadar`` in
``radar-satellite.events.js``), so the image is placed exactly where the
operator's own viewer places it.  The viewer stretches the image evenly
in Web Mercator; the source remaps its rows onto this even latitude grid
(see ``source._mercator_source_rows``).  Pixels are ~0.6 km on both
axes, hence the separate latitude pixel size.
"""
from __future__ import annotations

from librewxr.data.regions import RegionDef


IMS_WEST = 31.7662931774178858
IMS_EAST = 37.864813247553009
IMS_SOUTH = 29.4468656950938161
IMS_NORTH = 34.5318966003582659
IMS_SIZE = 940

ILCOMP = RegionDef(
    name="ILCOMP",
    west=IMS_WEST, east=IMS_EAST, south=IMS_SOUTH, north=IMS_NORTH,
    pixel_size=(IMS_EAST - IMS_WEST) / IMS_SIZE,
    pixel_size_y=(IMS_NORTH - IMS_SOUTH) / IMS_SIZE,
    group="MIDDLE_EAST",
    grid_width=IMS_SIZE, grid_height=IMS_SIZE,
)

REGIONS: list[RegionDef] = [ILCOMP]

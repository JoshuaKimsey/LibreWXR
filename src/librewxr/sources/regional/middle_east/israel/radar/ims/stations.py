# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""IMS radar station inventory.

The ``IMSRadar4GIS`` image is centred on the IMS C-band radar at Bet
Dagan; the centre of the published image bounds lands within a few
hundred metres of it.
"""
from __future__ import annotations


STATIONS: list[tuple[float, float]] = [
    (32.00, 34.82),    # Bet Dagan
]

STATION_MAP: dict[str, list[tuple[float, float]]] = {"ILCOMP": STATIONS}

RANGE_OVERRIDES: dict[str, float] = {}

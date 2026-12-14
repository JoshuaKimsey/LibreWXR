# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
import io
import json
from datetime import datetime, timezone

import httpx
import numpy as np
import pytest
from PIL import Image

pytestmark = pytest.mark.sources

from librewxr.data.regions import REGIONS, resolve_regions
from librewxr.sources.regional.middle_east.israel.radar.ims import IMSSource
from librewxr.sources.regional.middle_east.israel.radar.ims.source import (
    _FALLBACK_LEGEND,
    _decode_frame,
    _parse_frames,
    _parse_legend,
    _rain_rate_to_dbz,
    _relabel_to_slot,
)


def _listing(items=None, legend=None):
    colorbar = legend if legend is not None else {
        str(i + 1): {"color": color, "mark": str(rate)} for i, (color, rate) in enumerate(_FALLBACK_LEGEND)
    }
    return {"data": {"types": {"IMSRadar": items or []}, "radar_colorbar": {"items": colorbar}}}


def _item(local_time, suffix="_0.png", kind="IMSRadar4GIS"):
    stamp = local_time.replace("-", "").replace(" ", "").replace(":", "")[:12]
    return {
        "forecast_time": local_time,
        "file_name": f"/sites/default/files/ims_data/map_images/IMSRadar4GIS/IMSRadar4GIS_{stamp}{suffix}",
        "type": kind,
    }


def _png(color=None, rows=None):
    image = Image.new("RGBA", (940, 940), (0, 0, 0, 0))
    if color is not None:
        for y in rows if rows is not None else range(940):
            for x in range(940):
                image.putpixel((x, y), color + (255,))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _uint8(dbz):
    return int(np.clip((dbz + 32.0) * 2.0, 0, 255))


class TestIlcompRegion:
    def test_ilcomp_in_regions(self):
        assert "ILCOMP" in REGIONS

    def test_ilcomp_group(self):
        assert REGIONS["ILCOMP"].group == "MIDDLE_EAST"
        assert resolve_regions("MIDDLE_EAST") == ["ILCOMP"]

    def test_all_includes_ilcomp(self):
        assert "ILCOMP" in resolve_regions("ALL")

    def test_not_carried_forward(self):
        # IMS publishes ~10 min late; copies of older frames would stand in
        # for the newest slots and play as rain jumping back in time.
        from librewxr.config import settings
        from librewxr.sources.regional.middle_east.israel.radar.ims import radar_provider
        assert radar_provider(settings).carry_forward is False

    def test_ilcomp_dimensions(self):
        region = REGIONS["ILCOMP"]
        assert region.width == 940
        assert region.height == 940


class TestParseFrames:
    def test_local_time_is_converted_to_utc(self):
        # Israel is UTC+2 in winter and UTC+3 in summer.
        frames = _parse_frames(_listing([_item("2026-12-07 13:30:00"), _item("2026-07-01 13:30:00")]))
        assert int(datetime(2026, 12, 7, 11, 30, tzinfo=timezone.utc).timestamp()) in frames
        assert int(datetime(2026, 7, 1, 10, 30, tzinfo=timezone.utc).timestamp()) in frames

    def test_only_valid_frames_are_kept(self):
        frames = _parse_frames(_listing([
            _item("2026-12-07 13:30:00"),
            _item("2026-12-07 13:35:00", suffix="_1.png"),
            _item("2026-12-07 13:40:00", kind="radarComposite"),
        ]))
        assert len(frames) == 1

    def test_missing_types_gives_no_frames(self):
        assert _parse_frames({"data": {}}) == {}


class TestRelabelToSlot:
    frames = {1000 * 300: "a", 1000 * 300 + 300: "b"}

    def test_newest_frame_is_labelled_at_the_current_slot(self):
        relabelled = _relabel_to_slot(self.frames, 1200, now_unix=1000 * 300 + 300 + 610)
        assert relabelled == {1000 * 300 + 600: "a", 1000 * 300 + 900: "b"}

    def test_frames_older_than_the_ceiling_keep_their_scan_time(self):
        assert _relabel_to_slot(self.frames, 1200, now_unix=1000 * 300 + 300 + 1500) == self.frames

    def test_frame_already_at_the_current_slot_is_unchanged(self):
        assert _relabel_to_slot(self.frames, 1200, now_unix=1000 * 300 + 300 + 60) == self.frames

    def test_no_frames(self):
        assert _relabel_to_slot({}, 1200) == {}


class TestDecode:
    def test_legend_stops_decode_to_their_rate(self):
        rgb, dbz = _parse_legend(_listing())
        assert (_decode_frame(_png((0x01, 0x65, 0xEF)), rgb, dbz) == _uint8(_rain_rate_to_dbz(0.1))).all()
        assert (_decode_frame(_png((0xFF, 0x00, 0xFE)), rgb, dbz) == _uint8(_rain_rate_to_dbz(200.0))).all()

    def test_colour_between_stops_decodes_between_their_rates(self):
        # Halfway along the ramp from 13 mm/h (#fefd19) to 18 mm/h (#ffcf00).
        rgb, dbz = _parse_legend(_listing())
        out = _decode_frame(_png((0xFE, 0xE6, 0x0C)), rgb, dbz)
        assert _uint8(_rain_rate_to_dbz(13.0)) < out[5, 5] < _uint8(_rain_rate_to_dbz(18.0))

    def test_transparent_pixels_are_no_data(self):
        rgb, dbz = _parse_legend(_listing())
        out = _decode_frame(_png(), rgb, dbz)
        assert out.shape == (940, 940)
        assert not out.any()

    def test_malformed_legend_falls_back(self):
        rgb, dbz = _parse_legend(_listing(legend={"1": {"color": "#000000", "mark": "oops"}}))
        fallback_rgb, fallback_dbz = _parse_legend(_listing())
        assert np.array_equal(rgb, fallback_rgb)
        assert np.array_equal(dbz, fallback_dbz)

    def test_rows_are_moved_from_mercator_to_latitude_spacing(self):
        # The middle image row is at 32.015N when the image is stretched in
        # Web Mercator, which is row ~465 of the even latitude grid.
        rgb, dbz = _parse_legend(_listing())
        out = _decode_frame(_png((0x00, 0xB0, 0x2C), rows=[470]), rgb, dbz)
        rows = np.nonzero(out.any(axis=1))[0]
        assert 463 <= rows.min() and rows.max() <= 467

    def test_wrong_size_is_rejected(self):
        rgb, dbz = _parse_legend(_listing())
        buffer = io.BytesIO()
        Image.new("RGBA", (10, 10)).save(buffer, format="PNG")
        with pytest.raises(ValueError):
            _decode_frame(buffer.getvalue(), rgb, dbz)


class TestFetch:
    async def test_archive_frame_downloads_listed_file(self):
        listing = _listing([_item("2026-12-07 13:30:00")])
        png = _png((0x00, 0xB0, 0x2C))

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/he/radar_satellite":
                return httpx.Response(200, content=json.dumps(listing), headers={"content-type": "application/json"})
            return httpx.Response(200, content=png, headers={"content-type": "image/png"})

        source = IMSSource("https://ims.example", interval_sec=300)
        source._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        frame = await source.fetch_frame(REGIONS["ILCOMP"], datetime(2026, 12, 7, 11, 30, tzinfo=timezone.utc))
        assert frame is not None
        assert frame[100, 100] == _uint8(_rain_rate_to_dbz(2.0))
        missing = await source.fetch_frame(REGIONS["ILCOMP"], datetime(2026, 12, 7, 11, 35, tzinfo=timezone.utc))
        assert missing is None
        await source.close()

    async def test_a_relabelled_frame_is_downloaded_once(self):
        listing = _listing([_item("2026-12-07 13:30:00")])
        downloads = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/he/radar_satellite":
                return httpx.Response(200, content=json.dumps(listing), headers={"content-type": "application/json"})
            downloads.append(request.url.path)
            return httpx.Response(200, content=_png((0x00, 0xB0, 0x2C)), headers={"content-type": "image/png"})

        source = IMSSource("https://ims.example", interval_sec=300)
        source._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        scan = datetime(2026, 12, 7, 11, 30, tzinfo=timezone.utc)
        await source.fetch_frame(REGIONS["ILCOMP"], scan)
        source._frames = {int(scan.timestamp()) + 300: source._frames[int(scan.timestamp())]}
        moved = await source.fetch_frame(REGIONS["ILCOMP"], datetime(2026, 12, 7, 11, 35, tzinfo=timezone.utc))
        assert moved is not None
        assert len(downloads) == 1
        await source.close()

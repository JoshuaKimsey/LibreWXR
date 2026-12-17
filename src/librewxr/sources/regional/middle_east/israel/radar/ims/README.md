# IMS (Israel Meteorological Service) radar

The Bet Dagan C-band radar of the Israel Meteorological Service, read
from the anonymous JSON + PNG endpoints behind the IMS radar page
(`ims.gov.il/he/RadarSatellite`).

## Coverage

| Region   | Footprint                                         |
| -------- | ------------------------------------------------- |
| `ILCOMP` | Israel and surroundings, ~240 km around Bet Dagan |

The raw image spans ~285 km around the radar; the runtime coverage
mask clips it to the 240 km default Doppler range.

Bounds are the ones the IMS viewer gives its own Leaflet image overlay
(`RADAR_IMAGE_BOUNDS.IMSRadar` in `radar-satellite.events.js`).

## Cadence & latency

- Native cadence: **5 min**; the listing carries ~2 h of frames.
- A frame is published ~5-20 min after its scan time.  As with MMD, the
  newest listed frame is labelled at the current wall-clock 5-min slot
  and the older frames keep their spacing, so the newest store slot is
  populated; each frame's label is ahead of its scan time by the current
  publication lag.
- `LIBREWXR_IMS_PUBLISH_LAG_SEC` (default 1200) is the ceiling: a newest
  frame older than this is treated as genuinely old data and keeps its
  scan time.  ILCOMP opts out of carry-forward, so a slot IMS has no
  frame for is left empty and RRQPE fills the area.
- Requests snap to the 5-min grid, so the source serves the default
  10-min store grid as well as `LIBREWXR_FETCH_INTERVAL=300`.

## Format

`GET /he/radar_satellite` returns the frame list (`data.types.IMSRadar`,
`forecast_time` in Israel local time, valid files end in `_0.png`) and
the legend (`data.radar_colorbar`, 16 stops from 0.1 to 200 mm/h).

Each frame is a 940x940 palette PNG on a transparent background.  The
operator draws a continuous ramp between the legend stops rather than the
stops alone, so the decoder samples that ramp and maps each colour to the
dBZ of its nearest sample (Marshall-Palmer, Z = 200 R^1.6).

## Calibration (provisional)

Measured on 2026-12-14 against 23 live frames (10:15-12:05 Israel time,
161,347 rainy pixels, 199 distinct colours):

- 91.0% of rainy pixels are within an RGB distance of 10 of the sampled
  ramp, 98.9% within 20, and none beyond the 40 match threshold - the
  ramp between the published stops is a close model of the operator's
  colours.  Only 0.5% of the pixels are exactly a legend stop.
- For the 20.2% of pixels more than 6 off the ramp, the ramp samples
  within reach differ by a median of 1.6 dB (2.3 dB at the 90th
  percentile), which bounds what the colour model costs.
- The sample was light rain (decoded 18 dBZ median, 35 dBZ at the 99th
  percentile), so the heavy end of the legend (above ~13 mm/h) is not
  yet measured, and the absolute scale rests on the Marshall-Palmer
  conversion of the published rain rates; it has not been compared with
  an independent radar.  Re-measure during a heavier rain event.

## License & attribution

Site-wide IMS terms of use (ims.gov.il, Hebrew): unless IMS states
otherwise in writing, information on the site may be copied, distributed,
made available to the public, broadcast and used in derivative works.
There is no non-commercial clause and no registration or key.

Conditions:

- **Attribution**, prominently and visibly: the data comes from the
  Israel Meteorological Service, IMS bears no responsibility for the
  data or its use, and IMS is not a party to the publication - worded so
  it does not mislead or harm IMS.  Data processed so that it can not be
  recovered without significant technical effort (non-retrievable value
  added services) is exempt from attribution.
- **No continuity guarantee**: IMS may change the scope, content and
  delivery of the data without notice.  An operator building a
  continuous service has to monitor for gaps and keep a backup at its
  own expense - LibreWXR falls back to the regions below ILCOMP (RRQPE)
  when a frame is missing.
- The user bears sole responsibility for any use; a breach entitles IMS
  to stop providing the data.

The radar endpoints are the ones behind the IMS web viewer, not a
documented API, so their shape can change without notice.

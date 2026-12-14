# LibreWXR — Coverage Maps

Visual reference for the radar composites and regional NWP grids
LibreWXR fuses into its tiles.

**ECMWF IFS is not drawn.** IFS provides 9 km global coverage as the
terminal model of the NWP chain — as a model layer it covers every
pixel everywhere, so showing it as a polygon would just paint the
whole map. Within the 60S-70N band the observed bottom tier is the
always-on RRQPE radar region (see the NOAA RRQPE note below the radar
table). The two maps below highlight where the regional chain wins
over the global IFS model layer.

Polygon shapes follow each grid's actual projected domain (LCC, polar
stereographic, LAEA, rotated lat/lon, or regular lat/lon) — not a
lat/lon bounding box — so the curved edges visible on HRRR, HRDPS,
DMI DINI, OPERA, and WRF-SMN are the real coverage boundaries the
fetcher and renderer respect.

---

## Radar composites

![Radar coverage map](coverage-map-radar.png)

Polygons show the **union of effective coverage circles** around every
radar station in each network — 240 km per NEXRAD/ECCC station,
300 km per OPERA C-band station, matching the runtime coverage mask
in [`librewxr.data.coverage`](../src/librewxr/data/coverage.py). The
bumpy outlines reflect real radar coverage gaps (e.g. far northern
Canada, eastern Aleutians, the Mediterranean between Greece and Cyprus,
the Norwegian/Faroe gap above Iceland) rather than a lat/lon bounding
box that would have implied coverage where none exists.

| Code | Source | Stations | Per-station range | Composite cadence | Composite resolution |
|---|---|---|---|---|---|
| `USCOMP` | NOAA MRMS — CONUS | NEXRAD WSR-88D (146) | 240 km | 2 min | ~0.005° (~500 m) |
| `AKCOMP` | NOAA MRMS — Alaska | NEXRAD WSR-88D (7) | 240 km | 2 min | ~0.01° |
| `HICOMP` | NOAA MRMS — Hawaii | NEXRAD WSR-88D (4) | 240 km | 2 min | ~0.005° |
| `PRCOMP` | NOAA MRMS — Puerto Rico | NEXRAD WSR-88D (1) | 240 km | 2 min | ~0.01° |
| `GUCOMP` | NOAA MRMS — Guam | NEXRAD WSR-88D (1) | 240 km | 2 min | ~0.0085° |
| `CACOMP` | ECCC MSC Canada | S-band dual-pol (33) | 240 km | 6 min | ~0.025° |
| `OPERA` | EUMETNET OPERA | C-band (184, 27 countries) | 300 km | 5 min | 1 km LAEA |
| `ITCOMP` | DPC Italy (VMI) | C-band + X-band (24: 11 DPC + 13 partner) | 150 km | 5 min | 1 km tmerc |
| `SVCOMP` | MARN El Salvador | S-band (1, San Andrés) | 120 km | 5 min | ~0.009° (~1 km) |
| `TWCOMP` | CWA Taiwan QPESUMS | S/C-band (7) | 450 km | 10 min | ~0.0125° (~1.4 km) |
| `MYPENINSULAR` + `MYEAST` | MET Malaysia | S-band (12, national network) | 350-375 km | 10 min | ~0.022° lon / 0.019° lat (~2.5 km) |
| `PHCOMP` | PAGASA Philippines | S-band (9, national mosaic) | 240 km | 10 min | ~0.0069° lon / 0.0091° lat (~770 m) |
| `ILCOMP` | IMS Israel (Bet Dagan) | C-band (1, Bet Dagan) | 240 km | 5 min | ~0.0065° lon / 0.0054° lat (~600 m) |
| `JPCOMP` | JMA HRPN (Japan) | C-band (20) + XRAIN X-band + AMeDAS gauges | 240 km | 5 min | ~0.0125° (~1.4 km) |
| `RRQPE` | NOAA RRQPE (observed) | geostationary IR blend (no radar stations) | — | 10 min | 0.04° stored (0.02° native) |

MRMS and MSC ingest each other's stations along the US/Canada border,
so the cross-border zone has overlap rather than a hard seam.

Italy is **not** in the EUMETNET OPERA station list. What OPERA shows
over Italian airspace is edge-of-range data from neighbouring radars
(France Côte d'Azur, Switzerland, Slovenia, southern Germany, Croatia,
Malta) — wide-beam, low-SNR, clutter-prone. The DPC Italian composite
runs alongside OPERA in the `EUROPE` group with finer `pixel_size`, so
the multi-region compositor lays ITCOMP down first wherever it covers
and OPERA fills the rest of Europe.

Japan's `JPCOMP` is a national QPE composite from JMA's HRPN product
(20 C-band Doppler radars fused with the AMeDAS gauge network).
Analysis-leg only — JMA also publishes a 60-minute forecast leg but
we don't currently ingest it; JPCOMP nowcast frames come from
LibreWXR's internal optical-flow extrapolation, blended with the
**JMA MSM** mesoscale NWP source over the same domain (see the
Regional NWP models section below).

NOAA RRQPE is not a radar network — it is the Enterprise Rain Rate
GLB-5 blend, satellite-derived **observed** precipitation (an IR-based
estimate) covering the 60°S–70°N geostationary ring at all
longitudes.  LibreWXR ingests it as a single coarse global radar
region that sorts **last** in the multi-region compositor: the
always-on observed tier that fills only pixels no finer radar region
claims, beneath every regional composite.  It joins radar nowcast
extrapolation like any other region and stays active even under narrow
`LIBREWXR_ENABLED_REGIONS` specs.

---

## Regional NWP models

![Regional NWP coverage map](coverage-map-models.png)

The NWP chain dispatches per pixel to the **narrowest** model whose
domain covers it, soft-feathering at every domain edge so seams don't
show. Anywhere none of these models reach, ECMWF IFS fills in — for
past frames within the 60S-70N band, RRQPE's observed fill (the
always-on bottom radar tier above) applies first, and the models only
cover the polar fringe outside the band, the fringe excluded by
RRQPE's coverage polygon, and RRQPE-decline pixels.

| Source | Coverage | Resolution | Projection | Cycles | Toggle |
|---|---|---|---|---|---|
| NOAA HRRR-CONUS | Continental US | 3 km | LCC | hourly | `LIBREWXR_NA_NWP_SOURCE=hrrr` |
| NOAA HRRR-Alaska | Alaska + adjacent Pacific | 3 km | polar stereographic | 3-hourly | *(bundled with HRRR)* |
| ECCC HRDPS-Continental | Canada + northern US | 2.5 km | rotated lat/lon | 6-hourly | `LIBREWXR_HRDPS_ENABLED=true` |
| DMI HARMONIE-AROME DINI | Most of populated Europe + Iceland | 2 km | LCC | 3-hourly | `LIBREWXR_EU_NWP_PROFILE=dini_only` *(or `dini_with_icon_eu`)* |
| DWD ICON-EU | Europe (wider than DINI) | ~7 km | regular lat/lon | 3-hourly | `LIBREWXR_EU_NWP_PROFILE=icon_eu_only` *(or `dini_with_icon_eu`)* |
| Météo-France AROME Antilles | Eastern Caribbean (Guadeloupe + Martinique) | 2.5 km | regular lat/lon | 6-hourly | `LIBREWXR_AROME_ANTILLES_ENABLED=true` |
| Météo-France AROME Guyane | French Guiana | 2.5 km | regular lat/lon | 6-hourly | `LIBREWXR_AROME_GUYANE_ENABLED=true` |
| Météo-France AROME Indien | Réunion + Mayotte + Comoros + Madagascar + SW Indian Ocean | 2.5 km | regular lat/lon | 6-hourly | `LIBREWXR_AROME_INDIEN_ENABLED=true` |
| Météo-France AROME Nouvelle-Calédonie | New Caledonia + Vanuatu (SW Pacific) | 2.5 km | regular lat/lon | 6-hourly | `LIBREWXR_AROME_NCALED_ENABLED=true` |
| Météo-France AROME Polynésie | French Polynesia (Society + Tuamotu + Marquesas archipelagoes) | 2.5 km | regular lat/lon | 6-hourly | `LIBREWXR_AROME_POLYN_ENABLED=true` |
| SMN Argentina WRF-DET | South American Cone (AR/CL/UY/PY + S. Brazil + Bolivia) | 4 km | LCC | 6-hourly | `LIBREWXR_WRF_SMN_ENABLED=true` |
| JMA MSM | Japan + Korean Peninsula + Taiwan + Yellow Sea | 5 km | regular lat/lon | 3-hourly | `LIBREWXR_JMA_MSM_ENABLED=true` |
| ECMWF IFS (global fill) | Everywhere else | 9 km | global | 6-hourly | `LIBREWXR_ECMWF_ENABLED=true` |

The HRRR-Alaska polygon wraps across the antimeridian onto the Russian
Far East — the polar-stereographic grid genuinely covers that area
because the central meridian sits at 135°W and the grid extends ~3,900
km eastward from it.

DMI DINI and ICON-EU both cover Europe; when paired, the chain picks
DINI inside its tighter domain and falls through to ICON-EU for the
rest (then IFS beyond ICON-EU). Under the `dini_only` profile DINI runs
alone and IFS fills everything outside its footprint. This is
configurable via
[`LIBREWXR_EU_NWP_PROFILE`](configuration-reference.md#librewxr_eu_nwp_profile).

---

## Regional zooms

The global maps above pack every source into one frame; the per-region
zooms below let you read each network's detail without squinting.
They use a tighter window and a mid-latitude aspect correction so the
country shapes stay square at the visible scale.

### Europe

Radar — OPERA pan-European composite plus the DPC Italian national
composite filling Italy with native data:

![Europe radar coverage](coverage-map-europe-radar.png)

Regional NWP — DMI HARMONIE DINI plus DWD ICON-EU:

![Europe model coverage](coverage-map-europe-models.png)

### North America

Radar — NOAA MRMS (CONUS + Puerto Rico, with the eastern sliver of
Alaska clipping into the window) plus ECCC MSC Canada. Caribbean
radars (Cayman, Bermuda) are tracked in
[`docs/source-survey.md`](source-survey.md) as future additions:

![North America radar coverage](coverage-map-north-america-radar.png)

Regional NWP — NOAA HRRR (CONUS + Alaska), ECCC HRDPS, plus the
Météo-France AROME Antilles + Guyane grids reaching into the Caribbean
fringe:

![North America model coverage](coverage-map-north-america-models.png)

### East Asia

Radar — MET Malaysia (Peninsular Malaysia and East Malaysia / Borneo),
PAGASA Philippines (Luzon, Visayas, and Mindanao), CWA / QPESUMS Taiwan,
and JMA HRPN Japan, with MRMS Guam clipping in from the Western Pacific:

![East Asia radar coverage](coverage-map-east-asia-radar.png)

Regional NWP — JMA MSM, the only regional model in the chain slot for
this part of the world. Covers Japan + the Korean Peninsula + Taiwan +
the Yellow Sea; ECMWF IFS provides the base layer for everything
outside the rectangle:

![East Asia model coverage](coverage-map-east-asia-models.png)

---

## Regenerating the maps

The PNGs are committed to the repository so they appear in the README
and on GitHub without any rendering pipeline. Regenerate them with
[`scripts/generate_coverage_map.py`](../scripts/generate_coverage_map.py)
after adding or changing a radar source or NWP grid. Use a throwaway venv for map regeneration (the script's only dependencies
are matplotlib, pyproj, and shapely):

```bash
python3 -m venv /tmp/coverage-map-venv
/tmp/coverage-map-venv/bin/pip install matplotlib pyproj shapely
curl -L https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson \
     -o /tmp/ne_countries.geojson
/tmp/coverage-map-venv/bin/python scripts/generate_coverage_map.py
```

The script walks each grid's perimeter in its native projection,
inverse-projects each edge sample to WGS84 lat/lon, and renders the
resulting polygon over a Natural Earth Vector 1:110m country basemap.

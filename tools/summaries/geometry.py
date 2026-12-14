"""The summaries' maps: the outlines tools/prepare_zone_geometry.py wrote, projected.

Read with ``json`` and projected here. No geometry library and no plotting library is
imported: the page draws the outlines it is given.
"""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .built_folder import country_of


#: Written by tools/prepare_zone_geometry.py, one per level. Absent is not an
#: error: the maps say what they wanted and the rest of the report is
#: unaffected. Both are cut from the same land, so flipping between the two
#: levels does not move a coastline -- bar a fraction of a pixel on the
#: Norwegian and Swedish mainlands, which are the only ones cut on a grid.
ZONE_ASSET = Path(__file__).resolve().parents[1] / "maps" / "zone_shapes.geojson"
COUNTRY_ASSET = Path(__file__).resolve().parents[1] / "maps" / "country_shapes.geojson"


def _project(lon, lat):
    """Lambert conformal conic, because Europe is tall.

    Plotted as raw degrees, Norway and Finland are stretched sideways by more
    than a factor of two against Spain -- the map would be legible but wrong in
    a way a reader would read as data. Standard parallels at 40N and 65N put the
    distortion where the model has least to say.
    """
    rad = math.pi / 180.0
    phi1, phi2, phi0 = 40.0 * rad, 65.0 * rad, 52.0 * rad
    lambda0 = 15.0 * rad
    n = (math.log(math.cos(phi1) / math.cos(phi2))
         / math.log(math.tan(math.pi / 4 + phi2 / 2) / math.tan(math.pi / 4 + phi1 / 2)))
    f = math.cos(phi1) * math.tan(math.pi / 4 + phi1 / 2) ** n / n

    lon = np.asarray(lon, dtype="float64") * rad
    lat = np.clip(np.asarray(lat, dtype="float64") * rad, -math.pi / 2 + 1e-9, math.pi / 2 - 1e-9)
    rho = f / np.tan(math.pi / 4 + lat / 2) ** n
    rho0 = f / math.tan(math.pi / 4 + phi0 / 2) ** n
    theta = n * (lon - lambda0)
    return rho * np.sin(theta), rho0 - rho * np.cos(theta)


@dataclass
class ZoneShapes:
    """The map asset, or the reason there is not one."""
    by_zone: Dict[str, List] = field(default_factory=dict)
    neighbours: List = field(default_factory=list)
    missing: str = ""

    @property
    def available(self) -> bool:
        return bool(self.by_zone)


def load_zone_shapes(path: Path = None) -> ZoneShapes:
    """The zone boundaries, or an empty result saying why there are none.

    A missing asset is documented degradation, not failure: the rest of the
    report is unaffected and the maps say what they wanted.
    """
    path = path or ZONE_ASSET
    if not path.exists():
        return ZoneShapes(missing=f"no map asset at {path.name}; run tools/prepare_zone_geometry.py")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as error:
        return ZoneShapes(missing=f"the map asset could not be read ({error})")

    by_zone: Dict[str, List] = {}
    neighbours: List = []
    for feature in data.get("features", []):
        properties = feature.get("properties", {})
        polygons = feature.get("geometry", {}).get("coordinates", [])
        if properties.get("role") == "model":
            by_zone.setdefault(str(properties.get("zone")), []).extend(polygons)
        else:
            neighbours.extend(polygons)
    if not by_zone:
        return ZoneShapes(missing="the map asset carries no model zones")
    return ZoneShapes(by_zone=by_zone, neighbours=neighbours)


def _ring_centroid(ring) -> Tuple[float, float, float]:
    """``(x, y, area)`` of one projected ring, by the shoelace formula.

    Area-weighted rather than a mean of vertices: a coastline carries far more
    vertices than an inland border, so a vertex mean drags every Nordic label
    out to sea.
    """
    x, y = _project([p[0] for p in ring], [p[1] for p in ring])
    if len(x) < 3:
        return 0.0, 0.0, 0.0
    cross = x[:-1] * y[1:] - x[1:] * y[:-1]
    area = float(cross.sum()) / 2.0
    if abs(area) < 1e-12:
        return float(x.mean()), float(y.mean()), 0.0
    cx = float(((x[:-1] + x[1:]) * cross).sum() / (6.0 * area))
    cy = float(((y[:-1] + y[1:]) * cross).sum() / (6.0 * area))
    return cx, cy, abs(area)


def _polygons_centroid(polygons: List) -> Optional[Tuple[float, float]]:
    """The centroid of a zone, or of a whole country, weighted by area."""
    total = 0.0
    sx = sy = 0.0
    for polygon in polygons:
        if not polygon:
            continue
        cx, cy, area = _ring_centroid(polygon[0])
        sx += cx * area
        sy += cy * area
        total += area
    if total <= 0:
        return None
    return sx / total, sy / total


def context_polygons(shapes: ZoneShapes, drawn: Sequence[str], zones: bool) -> List:
    """Everything drawn in grey: the neighbour ring, and zones this run does not report.

    The asset carries every zone the crosswalk names, which is more than any one
    scenario builds. A zone that is in the asset but not in this build would
    otherwise be drawn neither as data nor as context, leaving a hole where
    Portugal is.
    """
    out = list(shapes.neighbours)
    for zone, polygons in shapes.by_zone.items():
        if (zone if zones else country_of(zone)) not in drawn:
            out.extend(polygons)
    return out


def shapes_for_areas(shapes: ZoneShapes, areas: Sequence[str], zones: bool) -> Dict[str, List]:
    """Geometry per reported area.

    Each level has its own asset, and the key in it -- ``SE01`` or ``SE`` -- is
    already the area this reports on, so the same lookup serves both: a
    two-letter country code is its own ``country_of``.
    """
    out: Dict[str, List] = {}
    for zone, polygons in shapes.by_zone.items():
        area = zone if zones else country_of(zone)
        if area in areas:
            out.setdefault(area, []).extend(polygons)
    return out


def _outline(polygons: Sequence) -> Tuple[List, List]:
    """An area's outer rings as one projected line, with a gap between its pieces."""
    xs: List = []
    ys: List = []
    for polygon in polygons:
        if not polygon or len(polygon[0]) < 3:
            continue
        ring = polygon[0]
        x, y = _project([p[0] for p in ring], [p[1] for p in ring])
        if xs:
            xs.append(None)
            ys.append(None)
        xs += [round(float(v), 4) for v in x]
        ys += [round(float(v), 4) for v in y]
    return xs, ys

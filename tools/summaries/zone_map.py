"""The model's zones as an SVG map, and where an arrow between two zones is drawn.

    geometry = read_map(pairs)   # {"width", "height", "zones", "around", "links"}

For the results summary's page: each zone's outline as an SVG path in a box 620 units
wide, a point to label it, the land around the model, and for each pair of zones joined
by a line the place, direction and length of its arrow. ``_crossings`` says the rules an
arrow follows.

``read_map(verbose=True)`` prints each sea cable's water and which rule placed it, and
each arrow moved onto a border: what to check a map by after a change here. Reads
tools/maps/zone_shapes.geojson, which tools/prepare_zone_geometry.py writes. Nothing
here imports a geometry library or a plotting library.
"""
from __future__ import annotations

import json
import math

import numpy as np

from .geometry import ZONE_ASSET as MAP


def _project(lon: float, lat: float) -> tuple[float, float]:
    """Lambert's equal-area projection on Europe's usual centre, 52 N 10 E."""
    lam, phi = math.radians(lon - 10.0), math.radians(lat)
    phi0 = math.radians(52.0)
    k = math.sqrt(2.0 / (1.0 + math.sin(phi0) * math.sin(phi) + math.cos(phi0) * math.cos(phi) * math.cos(lam)))
    return (k * math.cos(phi) * math.sin(lam),
            -k * (math.cos(phi0) * math.sin(phi) - math.sin(phi0) * math.cos(phi) * math.cos(lam)))


#: Two zones whose outlines come this near, in the map's own units, share a border.
SHARED_BORDER = 2.5
#: Points tried along the line between two zones' centres.
CENTRE_LINE_POINTS = 240
#: How long an arrow is on the page, in the map's units, unless the sea it crosses is wider.
ARROW_LENGTH = 24.0
#: A sea cable's arrow stops this far from either shore, and keeps this far from the land
#: of any zone it passes.
SHORE_MARGIN = 2.5
SEA_CLEARANCE = 0.5
#: A sea cable leaves the line between the two centres for the shortest clear water when
#: that line crosses this many times as much sea.
DETOUR = 1.5
#: An island counts as a place a cable lands when it is at least this share of its zone's
#: largest piece of land: Funen and Lolland do, Shetland and the Aland islands do not.
LANDING_SHARE = 0.05
#: Two outlines this near are one border, and an arrow moved onto a border starts and ends
#: this far inside its two zones, to either side of itself.
BORDER_TOUCH = 1.0
BORDER_CLEAR = 1.5
#: An arrow pointing from centre to centre stays that way on a border it crosses at 20
#: degrees or more to the border's general direction: the sine of that.
SLANT = 0.342
#: An arrow moved onto a border keeps this far from every other arrow.
ARROW_APART = 5.0
#: The parts of an arrow that have to lie in the zone it leaves and the zone it enters.
ARROW_ENDS = np.array([0.3, 0.4, 0.5])
ARROW_WHOLE = np.linspace(-0.5, 0.5, 21)


class Outline:
    """One closed ring, and which points lie inside it.

    Even-odd ray casting, asked only of the points inside the ring's box: a sea route
    tries tens of thousands of points against every zone, and nearly all of them are
    far from it.
    """

    def __init__(self, ring: np.ndarray):
        ring = np.asarray(ring, dtype=float)
        self.x0, self.y0 = ring[:, 0], ring[:, 1]
        self.x1, self.y1 = np.roll(self.x0, -1), np.roll(self.y0, -1)
        self.box = (self.x0.min(), self.x0.max(), self.y0.min(), self.y0.max())

    def contains_points(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        inside = np.zeros(len(points), dtype=bool)
        near = np.flatnonzero((points[:, 0] >= self.box[0]) & (points[:, 0] <= self.box[1])
                              & (points[:, 1] >= self.box[2]) & (points[:, 1] <= self.box[3]))
        rise = self.y1 - self.y0
        slope = np.divide(self.x1 - self.x0, rise, out=np.zeros_like(rise), where=rise != 0)
        for first in range(0, len(near), 2000):
            part = near[first:first + 2000]
            px, py = points[part, 0][:, None], points[part, 1][:, None]
            spans = (self.y0[None, :] > py) != (self.y1[None, :] > py)
            left = px < self.x0[None, :] + (py - self.y0[None, :]) * slope[None, :]
            inside[part] = (spans & left).sum(axis=1) % 2 == 1
        return inside


def _area(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2


def _dense(ring: np.ndarray, step: float = 1.0) -> np.ndarray:
    """The outline with a point at least every `step`: a straight border has few of its own."""
    following = np.roll(ring, -1, axis=0)
    pieces = [start + np.linspace(0, 1, max(1, int(np.ceil(np.hypot(*(end - start)) / step))), endpoint=False)[:, None]
              * (end - start) for start, end in zip(ring, following)]
    return np.vstack(pieces)


def _border_point(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The middle of two zones' shared border: where an arrow goes when the line between
    the two centres offers no place."""
    apart = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    i, j = np.unravel_index(apart.argmin(), apart.shape)
    if apart[i, j] > SHARED_BORDER:
        return (a[i] + b[j]) / 2
    border = a[apart.min(axis=1) <= SHARED_BORDER]
    middle = border.mean(axis=0)
    return border[np.hypot(border[:, 0] - middle[0], border[:, 1] - middle[1]).argmin()]


def _crossings(pairs, rings: dict, centres: dict, verbose: bool = True) -> dict:
    """Where the arrow of each pair of zones is drawn, which way it points from the first
    to the second, and how long it is.

    An arrow lies on the straight line from one zone's centre to the other's, as maps of
    a power system draw their lines: where that line crosses the border, or for a sea
    cable from the shore it leaves to the shore it reaches. Over land or a strait every
    arrow is as long as every other; a cable over more sea than that is as long as its
    sea, less a margin at each shore, so that Germany's cable to Norway cannot be taken
    for Denmark's.

    Two special rules, where the line between the centres is no place for an arrow:

    - It runs over a third zone on its way, Germany's to Norway over Jutland. A sea
      cable then takes the shortest clear water between the two main lands, clear of
      every zone's land and islands; two zones with a border take the middle of that
      border and still point from centre to centre.
    - It crosses far more sea than the two zones are apart, Sweden's to Finland
      slanting up the Bothnian Sea. The cable takes the shortest clear water instead.
      A strait is left where it is: the rule is for arrows longer than a land arrow.

    And one rule for two zones whose main lands share a border: the arrow starts in the
    first and ends in the second. Where it would not, northern Sweden's to Finland lying
    in the Bothnian Bay, it slides along the border to the nearest place where it does,
    still pointing from centre to centre. Where no place on the border lets that
    direction cross it, northern Norway's to Sweden's SE02 running down the border, the
    arrow crosses the border squarely.
    """
    outlines = {zone: [Outline(np.asarray(ring)) for ring in rings[zone]] for zone in centres}
    landing = {zone: np.vstack([ring for ring in rings[zone]
                                if _area(ring) >= LANDING_SHARE * max(_area(r) for r in rings[zone])])
               for zone in centres}

    def inside(zone: str, points: np.ndarray) -> np.ndarray:
        return np.any([outline.contains_points(points) for outline in outlines[zone]], axis=0)

    def sea_route(a: str, b: str):
        """(start, end) of the shortest clear water between the two main lands, or None."""
        shore_a, shore_b = landing[a], landing[b]
        apart = np.hypot(shore_a[:, None, 0] - shore_b[None, :, 0], shore_a[:, None, 1] - shore_b[None, :, 1])
        order = np.argsort(apart, axis=None)
        along = np.linspace(0.06, 0.94, 23)
        for first in range(0, min(len(order), 12000), 600):
            ia, ib = np.unravel_index(order[first:first + 600], apart.shape)
            pa, pb = shore_a[ia], shore_b[ib]
            step = pb - pa
            length = np.hypot(step[:, 0], step[:, 1])[:, None]
            side = np.stack([-step[:, 1], step[:, 0]], axis=1) / np.where(length == 0, 1, length) * SEA_CLEARANCE
            line = pa[:, None, :] + along[None, :, None] * step[:, None, :]
            blocked = np.zeros(len(pa), dtype=bool)
            for zone in outlines:
                tried = [line] if zone in (a, b) else [line, line + side[:, None, :], line - side[:, None, :]]
                for points in tried:
                    blocked |= inside(zone, points.reshape(-1, 2)).reshape(len(pa), -1).any(axis=1)
            clear = np.flatnonzero(~blocked)
            if len(clear):
                return pa[clear[0]], pb[clear[0]]
        return None

    def along_arrow(at: np.ndarray, way: np.ndarray, shares) -> np.ndarray:
        return at + np.outer(np.asarray(shares) * ARROW_LENGTH, way)

    def own_land(a: str, b: str, at: np.ndarray, way: np.ndarray) -> bool:
        """The arrow starts in the first zone, ends in the second and passes no third."""
        whole = along_arrow(at, way, ARROW_WHOLE)
        return bool(inside(a, whole[:1])[0] and inside(b, whole[-1:])[0]
                    and not np.any([inside(z, whole) for z in outlines if z not in (a, b)]))

    def clearly(a: str, b: str, at: np.ndarray, way: np.ndarray) -> bool:
        """As `own_land`, with room to either side at both ends and no sea under it."""
        side = np.array([-way[1], way[0]]) * BORDER_CLEAR
        tail = np.vstack([along_arrow(at, way, -ARROW_ENDS) + s * side for s in (-1, 0, 1)])
        head = np.vstack([along_arrow(at, way, ARROW_ENDS) + s * side for s in (-1, 0, 1)])
        whole = along_arrow(at, way, ARROW_WHOLE)
        return bool(inside(a, tail).all() and inside(b, head).all()
                    and (inside(a, whole) | inside(b, whole)).sum() >= len(whole) - 1)

    def main_lands_touch(a: str, b: str) -> bool:
        main_a, main_b = max(rings[a], key=_area), max(rings[b], key=_area)
        return np.hypot(main_a[:, None, 0] - main_b[None, :, 0],
                        main_a[:, None, 1] - main_b[None, :, 1]).min() <= SHARED_BORDER

    def border_of(a: str, b: str) -> np.ndarray:
        """Points along the border the two zones share."""
        dense_a = np.vstack([_dense(ring) for ring in rings[a]])
        dense_b = np.vstack([_dense(ring) for ring in rings[b]])
        found = []
        for first in range(0, len(dense_a), 400):
            part = dense_a[first:first + 400]
            apart = np.hypot(part[:, None, 0] - dense_b[None, :, 0], part[:, None, 1] - dense_b[None, :, 1])
            near = apart.min(axis=1) <= BORDER_TOUCH
            found.append((part[near] + dense_b[apart.argmin(axis=1)[near]]) / 2)
        return np.vstack(found)

    def across(border: np.ndarray, at: np.ndarray, a: str, b: str, way: np.ndarray) -> np.ndarray:
        """The direction that crosses the border squarely at a point, from the first zone."""
        near = border[np.hypot(*(border - at).T) <= ARROW_LENGTH / 2]
        near = near if len(near) >= 3 else border
        tangent = np.linalg.svd(near - near.mean(axis=0), full_matrices=False)[2][0]
        normal = np.array([-tangent[1], tangent[0]])
        step = normal * 2 * BORDER_CLEAR
        ahead = int(inside(b, (at + step)[None])[0]) + int(inside(a, (at - step)[None])[0])
        back = int(inside(b, (at - step)[None])[0]) + int(inside(a, (at + step)[None])[0])
        if back > ahead or (back == ahead and float(np.dot(normal, way)) < 0):
            normal = -normal
        return normal

    def on_border(a: str, b: str, anchor: np.ndarray, way: np.ndarray, others: np.ndarray):
        """(point, direction, how) for an arrow the centre line gives no place on land:
        the nearest place on the border that is clear of the arrows already drawn, or
        failing that the nearest place."""
        def free(at, direction) -> bool:
            own = along_arrow(at, direction, ARROW_WHOLE)
            return np.hypot(own[:, None, 0] - others[None, :, 0],
                            own[:, None, 1] - others[None, :, 1]).min() >= ARROW_APART

        border = border_of(a, b)
        general = np.linalg.svd(border - border.mean(axis=0), full_matrices=False)[2][0]
        middle = border[np.hypot(*(border - border.mean(axis=0)).T).argmin()]
        slanted = abs(float(way[0] * general[1] - way[1] * general[0])) >= SLANT
        start, how = (anchor, "slid along the border") if slanted else (middle, "squarely across the border")
        fits = []
        for at in border[np.argsort(np.hypot(*(border - start).T))]:
            direction = way if slanted else across(border, at, a, b, way)
            if clearly(a, b, at, direction):
                if free(at, direction):
                    return at, direction, how
                fits.append((at, direction))
        if fits:
            return *fits[0], how + ", near another arrow"
        return middle, across(border, middle, a, b, way), "squarely across the border, no clear place found"

    out, moved, cables, at_sea, later = {}, [], [], [], []
    for a, b in pairs:
        ca, cb = np.array(centres[a], dtype=float), np.array(centres[b], dtype=float)
        all_a, all_b = np.vstack(rings[a]), np.vstack(rings[b])
        nearest = np.hypot(all_a[:, None, 0] - all_b[None, :, 0], all_a[:, None, 1] - all_b[None, :, 1]).min()
        sea = nearest > SHARED_BORDER
        # The line between the centres: where it leaves the first zone and reaches the second.
        way, length = (cb - ca) / (np.hypot(*(cb - ca)) or 1.0), ARROW_LENGTH
        points = ca + np.linspace(0, 1, CENTRE_LINE_POINTS + 1)[:, None] * (cb - ca)
        in_a, in_b = inside(a, points), inside(b, points)
        reach = int(np.argmax(in_b)) if in_b.any() else CENTRE_LINE_POINTS
        before = np.flatnonzero(in_a[:reach])
        leave = int(before[-1]) if len(before) else 0
        between = np.arange(leave + 1, reach)
        over_third = bool(len(between)) and bool(
            np.any([inside(z, points[between]) for z in outlines if z not in (a, b)]))
        gap = float(np.hypot(*(points[reach] - points[leave])))
        at = None if over_third else (points[leave] + points[reach]) / 2
        if sea:
            route = sea_route(a, b)
            water = float(np.hypot(*(route[1] - route[0]))) if route is not None else None
            # A strait keeps its place on the centre line: the detour only counts where the
            # arrow would be longer than a land arrow.
            long_way = gap - 2 * SHORE_MARGIN > ARROW_LENGTH and gap > DETOUR * water
            if route is not None and (over_third or long_way):
                at, way = (route[0] + route[1]) / 2, (route[1] - route[0]) / (water or 1.0)
                length = max(ARROW_LENGTH, water - 2 * SHORE_MARGIN)
                cables.append((f"{a}-{b}", f"clear water {water:.0f}, "
                               + ("over a third zone" if over_third else f"centre line {gap:.0f}")))
            elif at is not None:
                length = max(ARROW_LENGTH, gap - 2 * SHORE_MARGIN)
                cables.append((f"{a}-{b}", f"centre line {gap:.0f}"
                               + (f", clear water {water:.0f}" if water is not None else "")))
        if at is None:
            at = _border_point(all_a, all_b)
            how = "middle of the border, centre line over a third zone"
        else:
            how = None
        if not sea and not own_land(a, b, at, way):
            if main_lands_touch(a, b):
                later.append((a, b, at, way))
                continue
            at_sea.append(f"{a}-{b}")
        if how:
            moved.append(f"{a}-{b}: {how}")
        out[f"{a}|{b}"] = [round(float(at[0]), 1), round(float(at[1]), 1),
                           round(float(way[0]), 3), round(float(way[1]), 3), round(float(length), 1)]
    # Last, the arrows that have to start in one zone and end in the other: they keep
    # clear of every arrow placed before them.
    for a, b, at, way in later:
        others = np.vstack([np.array([x, y]) + np.outer(ARROW_WHOLE * long, [ux, uy])
                            for x, y, ux, uy, long in out.values()])
        at, way, how = on_border(a, b, at, way, others)
        moved.append(f"{a}-{b}: {how}")
        out[f"{a}|{b}"] = [round(float(at[0]), 1), round(float(at[1]), 1),
                           round(float(way[0]), 3), round(float(way[1]), 3), ARROW_LENGTH]
    if verbose and cables:
        print("Sea cables, in the map's units:\n  " + "\n  ".join(f"{name}: {what}" for name, what in cables))
    if verbose and moved:
        print("Arrows placed on the shared border:\n  " + "\n  ".join(moved))
    if verbose and at_sea:
        print(f"Left on the centre line at sea, the main lands sharing no border: {', '.join(at_sea)}")
    return out


def read_map(pairs=(), width: float = 620.0, verbose: bool = False) -> dict:
    """Each zone's outline as an SVG path in a box `width` wide, a point to label, and
    for each pair of zones joined by a line the point where its arrow is drawn.

    A pair with a zone the map does not have gets no arrow. Without the map's file the
    answer has no zones, and the page says there is no map.
    """
    if not MAP.is_file():
        return {"width": width, "height": 0.0, "zones": {}, "around": [], "links": {}}
    features = json.loads(MAP.read_text(encoding="utf-8"))["features"]
    shapes = {}
    for feature in features:
        geometry = feature["geometry"]
        polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
        shapes[feature["properties"]["zone"]] = (
            feature["properties"]["role"], [[[_project(*p[:2]) for p in ring] for ring in poly] for poly in polygons])
    points = [p for _, polys in shapes.values() for poly in polys for ring in poly for p in ring]
    x0, x1 = min(p[0] for p in points), max(p[0] for p in points)
    y0, y1 = min(p[1] for p in points), max(p[1] for p in points)
    scale = width / (x1 - x0)

    def place(p):
        return (p[0] - x0) * scale, (p[1] - y0) * scale

    out = {"width": round(width, 1), "height": round((y1 - y0) * scale, 1), "zones": {}, "around": [],
           "links": {}}
    outline = {}
    for zone, (role, polys) in shapes.items():
        path, best = [], (0.0, (0.0, 0.0))
        for poly in polys:
            for index, ring in enumerate(poly):
                pts = [place(p) for p in ring]
                if index == 0:
                    outline.setdefault(zone, []).append(np.array(pts))
                path.append("M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + "Z")
                if index == 0:
                    area = cx = cy = 0.0
                    for (xa, ya), (xb, yb) in zip(pts, pts[1:] + pts[:1]):
                        cross = xa * yb - xb * ya
                        area += cross
                        cx += (xa + xb) * cross
                        cy += (ya + yb) * cross
                    if abs(area) > best[0]:
                        best = (abs(area), (cx / (3 * area), cy / (3 * area)))
        if role == "model":
            out["zones"][zone] = {"path": "".join(path), "at": [round(best[1][0], 1), round(best[1][1], 1)]}
        else:
            out["around"].append("".join(path))
    centres = {zone: data["at"] for zone, data in out["zones"].items()}
    out["links"] = _crossings([(a, b) for a, b in pairs if a in centres and b in centres],
                              outline, centres, verbose)
    return out

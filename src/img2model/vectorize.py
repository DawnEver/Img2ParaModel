"""Simple bitmap -> vector (SVG/DXF) utilities.

This module provides a small, dependency-light pipeline that:
- loads an image (PNG/JPG/etc.)
- thresholds and finds contours via OpenCV
- writes the contours as SVG paths or DXF polylines

Dependencies: pillow, numpy, opencv-python, svgwrite, ezdxf
"""

# ruff: noqa: PLC0415
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def bitmap_to_paths(
    image_path: Path | str,
    threshold: int | None = None,
    min_area: float = 10.0,
    approx_epsilon: float | None = None,
    centerline: bool = False,
    line_width: int | None = None,
) -> tuple[list[list[tuple[float, float]]], tuple[int, int]]:
    """Load an image and return contour paths and image size.

    Returns a tuple (paths, (width, height)). Each path is a list of (x,y) points.
    If `centerline` is True, returns single-pixel-width centerlines as open polylines
    (useful for converting stroked lines to a single path).
    """
    image_path = Path(image_path)
    im = Image.open(image_path).convert('L')
    arr = np.array(im)

    # Threshold (Otsu if threshold is None)
    if threshold is None:
        _, thresh = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, thresh = cv2.threshold(arr, int(threshold), 255, cv2.THRESH_BINARY)

    # Invert so foreground is white (contours easier to find)
    fg = 255 - thresh

    paths: list[list[tuple[float, float]]] = []

    if centerline:
        # Produce single-pixel-wide centerlines (skeleton) then extract connected
        # components as polylines. Optionally erode first to better center wide strokes.
        try:
            from skimage.morphology import skeletonize
        except Exception as exc:  # pragma: no cover - friendly error
            msg = 'scikit-image is required for centerline/skeleton mode'
            raise RuntimeError(msg) from exc

        bin_img = (fg > 0).astype(np.uint8)

        if line_width is not None and line_width > 1:
            k = max(1, int(round(line_width) // 2))
            kernel = np.ones((k, k), np.uint8)
            bin_img = cv2.erode(bin_img, kernel, iterations=1)

        # skeletonize expects boolean image with foreground==1
        sk = skeletonize(bin_img > 0)
        sk_img = sk.astype(np.uint8) * 255

        # find connected components / contours on skeleton image
        contours, _ = cv2.findContours(sk_img, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for cnt in contours:
            # contour is a sequence of points; do not close centerlines
            pts = cnt.squeeze()
            if pts.ndim == 1:
                pts = np.expand_dims(pts, 0)
            path = [(float(p[0]), float(p[1])) for p in pts]
            if len(path) >= 2:
                # optionally approximate to reduce vertices
                if approx_epsilon is not None:
                    eps = float(approx_epsilon) * cv2.arcLength(cnt, False)
                    app = cv2.approxPolyDP(cnt, eps, False).squeeze()
                    if app.ndim == 1:
                        app = np.expand_dims(app, 0)
                    path = [(float(p[0]), float(p[1])) for p in app]
                paths.append(path)
        return paths, im.size

    # standard contour extraction (outlines)
    contours, _ = cv2.findContours(fg, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < float(min_area):
            continue
        if approx_epsilon is not None:
            eps = float(approx_epsilon) * cv2.arcLength(cnt, True)
            cnt = cv2.approxPolyDP(cnt, eps, True)
        pts = cnt.squeeze()
        if pts.ndim == 1:
            pts = np.expand_dims(pts, 0)
        # convert to (x,y) float tuples
        path = [(float(p[0]), float(p[1])) for p in pts]
        # require at least two points
        if len(path) >= 2:
            paths.append(path)
    return paths, im.size


def save_svg(
    paths: list[list[tuple[float, float]]],
    size: tuple[int, int],
    out_path: Path | str,
    stroke_width: float = 1.0,
    stroke_color: str = 'black',
    fill: str = 'none',
    close: bool = True,
    use_beziers: bool = False,
) -> None:
    """Save contour paths to an SVG file."""
    try:
        import svgwrite
    except Exception as exc:  # pragma: no cover - friendly error
        msg = 'svgwrite is required to write SVG files'
        raise RuntimeError(msg) from exc

    w, h = size
    out_path = Path(out_path)
    # ensure output directory exists
    if out_path.parent and not out_path.parent.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)
    dwg = svgwrite.Drawing(str(out_path), size=(w, h))
    for pts in paths:
        if len(pts) < 2:
            continue
        # If requested, convert point chains into cubic Beziers via Catmull-Rom -> Bezier
        if use_beziers and len(pts) >= 3:
            beziers = _catmull_to_beziers(pts, closed=(close and pts[0] == pts[-1]))
            # build path: move to first point, then emit cubic bezier commands
            d = [f'M {pts[0][0]} {pts[0][1]}']
            for c1, c2, p in beziers:
                d.append(f'C {c1[0]} {c1[1]} {c2[0]} {c2[1]} {p[0]} {p[1]}')
            if close and (pts[0] == pts[-1]):
                d.append('Z')
            dwg.add(dwg.path(d=' '.join(d), stroke=stroke_color, fill=fill, stroke_width=stroke_width))
        else:
            d = []
            d.append(f'M {pts[0][0]} {pts[0][1]}')
            for x, y in pts[1:]:
                d.append(f'L {x} {y}')
            if close and (pts[0] == pts[-1]):
                d.append('Z')
            dwg.add(dwg.path(d=' '.join(d), stroke=stroke_color, fill=fill, stroke_width=stroke_width))
    dwg.save()


def _catmull_rom_chain(
    points: list[tuple[float, float]], n_points: int = 8, closed: bool = False
) -> list[tuple[float, float]]:
    """Return a list of points interpolated along a Catmull-Rom spline through `points`.

    - `n_points` is the number of interpolated points per segment.
    - If `closed` is True, the spline loops (first point repeated effectively).
    This implementation uses the uniform Catmull-Rom basis and pure numpy math (no extra deps).
    """
    if len(points) < 2:
        return points[:]
    pts = np.array(points, dtype=float)
    if closed:
        # wrap-around for closed curves
        pts = np.vstack([pts, pts[0], pts[1]])
        start = 0
        end = len(points)
    else:
        # pad endpoints by repeating first and last to get natural end segments
        if len(points) == 2:
            # simple linear interpolation between two points
            p0 = pts[0]
            p1 = pts[1]
            out = []
            for t in np.linspace(0.0, 1.0, n_points * 1 + 1)[:-1]:
                out.extend([
                    (float((1 - t) * p0[0] + t * p1[0]), float((1 - t) * p0[1] + t * p1[1]))
                    for t in np.linspace(0.0, 1.0, n_points * 1 + 1)[:-1]
                ])
            out.append((float(p1[0]), float(p1[1])))
            return out
        pts = np.vstack([pts[0], pts, pts[-1]])
        start = 1
        end = len(pts) - 2

    out_pts: list[tuple[float, float]] = []
    # Catmull-Rom basis matrix (uniform)
    for i in range(start, end):
        p0 = pts[i - 1]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[i + 2]
        # generate samples between p1 and p2
        for t in np.linspace(0.0, 1.0, n_points + 1, endpoint=False):
            t2 = t * t
            t3 = t2 * t
            # catmull-rom blending
            x = 0.5 * (
                (2 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
            )
            out_pts.append((float(x), float(y)))
    # append last point of the original (to ensure closure)
    out_pts.append((float(points[-1][0]), float(points[-1][1])))
    return out_pts


def _catmull_to_beziers(
    points: list[tuple[float, float]], closed: bool = False
) -> list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]]:
    """Convert a sequence of points into a list of cubic Bezier segments using Catmull-Rom to Bezier conversion.

    Returns list of (c1, c2, p) where each cubic goes from the previous point to p using control points c1,c2.
    """
    p = np.array(points, dtype=float)
    n = len(p)
    beziers: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = []
    if n < 2:
        return beziers
    if n == 2:
        # no curve, just a line: represent as a degenerate bezier with controls on the line
        p0 = tuple(p[0].tolist())
        p1 = tuple(p[1].tolist())
        c1 = (p0[0] + (p1[0] - p0[0]) / 3.0, p0[1] + (p1[1] - p0[1]) / 3.0)
        c2 = (p0[0] + 2.0 * (p1[0] - p0[0]) / 3.0, p0[1] + 2.0 * (p1[1] - p0[1]) / 3.0)
        beziers.append((c1, c2, p1))
        return beziers

    # pad endpoints for open curves
    if closed:
        pts = np.vstack([p, p[0], p[1]])
        start = 0
        end = n
    else:
        pts = np.vstack([p[0], p, p[-1]])
        start = 1
        end = n - 1

    for i in range(start, end + 0):
        p0 = pts[i - 1]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[i + 2]
        # Catmull-Rom to Bezier conversion (uniform)
        c1 = (p1 + (p2 - p0) / 6.0).tolist()
        c2 = (p2 - (p3 - p1) / 6.0).tolist()
        beziers.append(((float(c1[0]), float(c1[1])), (float(c2[0]), float(c2[1])), (float(p2[0]), float(p2[1]))))
    return beziers


def _perp_distance(pt: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    """Perpendicular distance from pt to line (a->b)."""
    (x, y) = pt
    (x1, y1) = a
    (x2, y2) = b
    dx = x2 - x1
    dy = y2 - y1
    if dx == 0 and dy == 0:
        return float(((x - x1) ** 2 + (y - y1) ** 2) ** 0.5)
    # area*2 / base
    num = abs(dy * x - dx * y + x2 * y1 - y2 * x1)
    den = (dx * dx + dy * dy) ** 0.5
    return float(num / den)


def _rdp(points: list[tuple[float, float]], eps: float) -> list[tuple[float, float]]:
    """Ramer-Douglas-Peucker polyline simplification.

    - `points` is a list of (x,y) tuples.
    - `eps` is the maximum perpendicular distance (in pixels) for a point to be considered on the baseline.
    Returns a simplified list of points including first and last.
    """
    if len(points) < 3:
        return points[:]

    # find point with max distance
    a = points[0]
    b = points[-1]
    max_dist = 0.0
    index = 0
    for i in range(1, len(points) - 1):
        d = _perp_distance(points[i], a, b)
        if d > max_dist:
            index = i
            max_dist = d

    if max_dist > eps:
        # recursively simplify
        left = _rdp(points[: index + 1], eps)
        right = _rdp(points[index:], eps)
        return left[:-1] + right
    return [a, b]


def save_dxf(paths: list[list[tuple[float, float]]], out_path: str) -> None:
    """Save contour paths to a DXF file using ezdxf."""
    try:
        import ezdxf
    except Exception as exc:  # pragma: no cover - friendly error
        msg = 'ezdxf is required to write DXF files'
        raise RuntimeError(msg) from exc

    doc = ezdxf.new(dxfversion='R2010')
    msp = doc.modelspace()
    for pts in paths:
        if len(pts) < 2:
            continue
        # ensure closed
        if pts[0] != pts[-1]:
            pts = [*pts, pts[0]]
        # ezdxf expects an iterable of (x,y)
        msp.add_lwpolyline(pts, close=True)
    # ensure output directory exists
    out_path = Path(out_path)
    if out_path.parent and not out_path.parent.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(str(out_path))


def convert(
    image_path: Path | str,
    out_path: str,
    fmt: str = 'svg',
    threshold: int | None = None,
    min_area: float = 10.0,
    approx_epsilon: float | None = None,
    centerline: bool = False,
    line_width: int | None = None,
    stroke_width: float = 1.0,
    stroke_color: str = 'black',
    fill: str = 'none',
    smooth: bool = False,
    spline_steps: int = 8,
    straighten: bool = False,
    straighten_tol: float = 1.5,
) -> None:
    """High-level conversion helper. fmt should be 'svg' or 'dxf'.

    Supports centerline extraction when `centerline=True` (requires scikit-image).
    """
    paths, size = bitmap_to_paths(
        image_path,
        threshold=threshold,
        min_area=min_area,
        approx_epsilon=approx_epsilon,
        centerline=centerline,
        line_width=line_width,
    )
    # optionally smooth each path with Catmull-Rom before saving
    if smooth and spline_steps > 0:
        smoothed = []
        for p in paths:
            # closed if first==last
            closed = len(p) >= 3 and (p[0][0] == p[-1][0] and p[0][1] == p[-1][1])
            sm = _catmull_rom_chain(p, n_points=spline_steps, closed=closed)
            smoothed.append(sm)
        paths = smoothed

    # optionally straighten (RDP) to replace jagged segments with straight lines
    if straighten and straighten_tol > 0:
        straight = []
        for p in paths:
            if len(p) < 3:
                straight.append(p)
                continue
            simp = _rdp(p, eps=float(straighten_tol))
            straight.append(simp)
        paths = straight

    if fmt.lower() == 'svg':
        save_svg(
            paths, size, out_path, stroke_width=stroke_width, stroke_color=stroke_color, fill=fill, close=not centerline
        )
    elif fmt.lower() == 'dxf':
        save_dxf(paths, out_path)
    else:
        msg = "Unsupported format: choose 'svg' or 'dxf'"
        raise ValueError(msg)

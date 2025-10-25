import argparse
from pathlib import Path

from . import vectorize


def main() -> None:
    """Simple CLI for converting bitmap images to SVG or DXF.

    Usage examples:
      python -m img2model input.png -o output.svg
      python -m img2model photo.jpg -f dxf -o shapes.dxf
    """
    parser = argparse.ArgumentParser(description='Convert bitmap (PNG/JPG) to SVG or DXF')
    parser.add_argument('input', help='Input image file path (png, jpg, etc.)')
    parser.add_argument('-o', '--output', help='Output file path (defaults: same name + .svg)')
    parser.add_argument('-f', '--format', choices=['svg', 'dxf'], default='svg', help='Output format')
    parser.add_argument(
        '--threshold', type=int, default=None, help='Fixed binarization threshold (0-255). If omitted use Otsu'
    )
    parser.add_argument('--min-area', type=float, default=1.0, help='Ignore contours smaller than this area')
    parser.add_argument(
        '--approx-eps',
        type=float,
        default=None,
        help='Optional approx epsilon as fraction of contour perimeter (e.g. 0.01)',
    )
    parser.add_argument('--stroke-width', type=float, default=1.0, help='SVG stroke width')
    parser.add_argument('--stroke-color', default='black', help='SVG stroke color')
    parser.add_argument('--fill', default='none', help="SVG fill setting (default 'none')")
    parser.add_argument(
        '--centerline',
        action='store_true',
        help='Extract centerline (skeleton) for stroked lines instead of outlines; requires scikit-image',
    )
    parser.add_argument(
        '--line-width',
        type=int,
        default=None,
        help='Estimated stroke width in pixels; used to erode before skeletonization',
    )
    parser.add_argument('--smooth', action='store_true', help='Smooth output paths using Catmull-Rom spline')
    parser.add_argument(
        '--spline-steps', type=int, default=8, help='Number of interpolated points per segment when smoothing'
    )
    parser.add_argument(
        '--straighten', action='store_true', help='Replace jagged segments with straight lines using RDP simplification'
    )
    parser.add_argument(
        '--straighten-tol', type=float, default=1.5, help='Tolerance (pixels) for RDP straighten simplification'
    )

    args = parser.parse_args()

    inp = args.input
    out = args.output
    if out is None:
        inp_p = Path(inp)
        out = str(inp_p.with_suffix(f'.{args.format}'))

    vectorize.convert(
        inp,
        out,
        fmt=args.format,
        threshold=args.threshold,
        min_area=args.min_area,
        approx_epsilon=args.approx_eps,
        centerline=args.centerline,
        line_width=args.line_width,
        smooth=args.smooth,
        spline_steps=args.spline_steps,
        straighten=args.straighten,
        straighten_tol=args.straighten_tol,
        stroke_width=args.stroke_width,
        stroke_color=args.stroke_color,
        fill=args.fill,
    )

# img2model - bitmap -> vector converter

This minimal tool converts bitmap images (PNG/JPG) to vector outputs (SVG or DXF).

Usage (after installing dependencies):

```bash
python -m img2model input.png -o output.svg
python -m img2model photo.jpg -f dxf -o shapes.dxf
```

Dependencies (add to your environment): pillow, numpy, opencv-python, svgwrite, ezdxf

The converter does a simple threshold + contour extraction and writes each contour as an SVG path or DXF polyline. It's intended as a starting point — adjust thresholding, approximation, or post-processing for better results.

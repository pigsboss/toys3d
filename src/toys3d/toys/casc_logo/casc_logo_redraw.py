#!/usr/bin/env python3
"""Rebuild the emblem geometry as five concentric rings + four triangular vector faces.

Geometry-only by design: **no letters** ("CASC" or the English wordmark) are
rendered, and no reference bitmap is shipped or required.  Gradients are frozen
in ``casc_logo_config.json`` (fitted offline once from a reference image).

Outputs (default ``out/``):
  emblem_blue.svg / emblem_white.svg     vector masters (geometry only)
  emblem_blue.png / emblem_white.png     raster previews (rsvg-convert)
  white_on_dark.png                      white version on dark background
  steps/01_geometry_diagram.svg|.png     rings/triangles/point annotation
  steps/02_reconstructed.svg|.png        blue master preview
  emf/emblem_blue.emf / emblem_white.emf optional, via LibreOffice
  report.json                            geometry + gradient + output manifest

Example:
    python3 casc_logo_redraw.py --output out --emit-emf
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EMBLEM_ID = "emblem-geometry"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rebuild the emblem geometry as 5 rings + 4 gradient triangle faces (no letters)."
    )
    parser.add_argument("--output", type=Path, default=ROOT / "out",
                        help="Output directory (default: ./out next to this script).")
    parser.add_argument("--config", type=Path, default=ROOT / "casc_logo_config.json",
                        help="Geometry/gradient JSON.")
    parser.add_argument("--svg-only", action="store_true",
                        help="Write SVG masters + report only; skip raster previews.")
    parser.add_argument("--emit-emf", action="store_true",
                        help="Also export EMF through LibreOffice (svgs -> emf).")
    parser.add_argument("--dump-config", action="store_true",
                        help="Print the effective JSON and exit.")
    return parser.parse_args()


def points_map(config: dict) -> dict[str, tuple[float, float]]:
    return {key: (float(v[0]), float(v[1])) for key, v in config["points"].items()}


def polygon_string(points: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in points)


def svg_gradients(config: dict) -> str:
    defs = []
    for gid, grad in config["gradients"].items():
        stops = grad["stops"]
        positions = [0.0, 0.5, 1.0] if len(stops) == 3 else [
            i / (len(stops) - 1) for i in range(len(stops))]
        stop_svg = "".join(
            f'<stop offset="{pos:.3f}" stop-color="{color}"/>'
            for pos, color in zip(positions, stops))
        defs.append(
            f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" '
            f'x1="{grad["x1"]:.2f}" y1="{grad["y1"]:.2f}" '
            f'x2="{grad["x2"]:.2f}" y2="{grad["y2"]:.2f}">{stop_svg}</linearGradient>')
    return "".join(defs)


def build_emblem(config: dict, white: bool = False) -> str:
    """Rings + four triangular faces only. No text elements."""
    ring = config["rings"]
    cx, cy = ring["center"]
    rings = []
    for radius, width, color in zip(ring["radii"], ring["widths"], ring["colors"]):
        stroke = "#FFFFFF" if white else color
        rings.append(
            f'<circle cx="{cx}" cy="{cy}" r="{radius}" fill="none" '
            f'stroke="{stroke}" stroke-width="{width}"/>')
    pts = points_map(config)
    faces = []
    for face in config["faces"]:
        polygon = polygon_string([pts[key] for key in face["polygon"]])
        if white:
            opacity = face["white_opacity"]
            faces.append(f'<polygon points="{polygon}" fill="#FFFFFF" fill-opacity="{opacity}"/>')
        else:
            gradient = face["gradient"]
            faces.append(f'<polygon points="{polygon}" fill="url(#{gradient})"/>')
    return f'<g id="{EMBLEM_ID}">{"".join(rings)}{"".join(faces)}</g>'


def standalone_svg(body: str, config: dict, defs: str = "") -> str:
    width = config["canvas"]["width"]
    height = config["canvas"]["height"]
    defs_block = f"<defs>{defs}</defs>" if defs else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">{defs_block}{body}</svg>')


def white_on_dark_svg(config: dict) -> str:
    width = config["canvas"]["width"]
    height = config["canvas"]["height"]
    bg = config.get("dark_background", "#0F233E")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}"><rect width="{width}" height="{height}" fill="{bg}"/>'
            f'{build_emblem(config, white=True)}</svg>')


def geometry_diagram_svg(config: dict) -> str:
    """Technical annotation of the construction: rings, triangle labels, control points."""
    width = config["canvas"]["width"]
    height = config["canvas"]["height"]
    ring = config["rings"]
    cx, cy = ring["center"]
    pts = points_map(config)
    palette = [("#3CB44B", "#2E7D32"), ("#DC3C3C", "#C62828"),
               ("#F59637", "#D98C2B"), ("#F0C828", "#BE9E14")]
    body = [f'<rect width="{width}" height="{height}" fill="#FFFFFF"/>']
    for radius in ring["radii"]:
        body.append(f'<circle cx="{cx}" cy="{cy}" r="{radius}" fill="none" '
                    f'stroke="#1E5AA0" stroke-width="2.5"/>')
    for index, face in enumerate(config["faces"]):
        fill, outline = palette[index % len(palette)]
        polygon = polygon_string([pts[key] for key in face["polygon"]])
        body.append(f'<polygon points="{polygon}" fill="{fill}" fill-opacity="0.45" '
                    f'stroke="{outline}" stroke-width="4"/>')
    for key, (x, y) in pts.items():
        body.append(f'<circle cx="{x}" cy="{y}" r="7" fill="#111111"/>')
        body.append(f'<text x="{x + 12}" y="{y - 12}" font-family="monospace" '
                    f'font-size="26" fill="#111111">{key}</text>')
    for index, face in enumerate(config["faces"]):
        fill, _ = palette[index % len(palette)]
        y = 24 + index * 34
        label = " + ".join(face["polygon"])
        body.append(f'<rect x="20" y="{y - 16}" width="22" height="20" fill="{fill}"/>'
                    f'<text x="52" y="{y}" font-family="monospace" font-size="20" '
                    f'fill="#111111">T{index + 1} = {label}</text>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">{"".join(body)}</svg>')


def rasterize(svg: Path, png: Path, width: int, height: int) -> bool:
    tool = shutil.which("rsvg-convert")
    if not tool:
        return False
    subprocess.run([tool, "-w", str(width), "-h", str(height), "-o", str(png), str(svg)],
                   check=True, capture_output=True, text=True)
    return True


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.dump_config:
        print(json.dumps(config, ensure_ascii=False, indent=2))
        return 0

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    steps = out / "steps"
    steps.mkdir(exist_ok=True)
    width, height = config["canvas"]["width"], config["canvas"]["height"]
    defs = svg_gradients(config)

    blue_svg = standalone_svg(build_emblem(config), config, defs)
    white_svg = standalone_svg(build_emblem(config, white=True), config)
    diagram_svg = geometry_diagram_svg(config)
    dark_svg = white_on_dark_svg(config)

    outputs: list[Path] = []
    masters = {
        "emblem_blue.svg": blue_svg,
        "emblem_white.svg": white_svg,
        "steps/01_geometry_diagram.svg": diagram_svg,
        "white_on_dark.svg": dark_svg,
    }
    for rel, svg in masters.items():
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(svg, encoding="utf-8")
        outputs.append(path)

    raster_jobs = [
        ("emblem_blue.svg", "emblem_blue.png"),
        ("emblem_white.svg", "emblem_white.png"),
        ("white_on_dark.svg", "white_on_dark.png"),
        ("steps/01_geometry_diagram.svg", "steps/01_geometry_diagram.png"),
    ]
    if not args.svg_only:
        if not shutil.which("rsvg-convert"):
            print("warning: rsvg-convert not found; SVG masters written, raster previews skipped",
                  file=sys.stderr)
        else:
            for src_rel, dst_rel in raster_jobs:
                png = out / dst_rel
                if rasterize(out / src_rel, png, width, height):
                    outputs.append(png)

    if args.emit_emf:
        office = shutil.which("libreoffice") or shutil.which("soffice")
        if not office:
            raise RuntimeError("--emit-emf requires libreoffice/soffice on PATH")
        emf_dir = out / "emf"
        emf_dir.mkdir(exist_ok=True)
        subprocess.run([office, "--headless", "--convert-to", "emf", "--outdir", str(emf_dir),
                        str(out / "emblem_blue.svg"), str(out / "emblem_white.svg")],
                       check=True, capture_output=True, text=True)
        outputs += sorted(emf_dir.glob("*.emf"))

    report = {
        "version": config.get("version", 2),
        "content": "geometry only (5 rings + 4 triangular faces); no letters",
        "canvas": config["canvas"],
        "geometry": {"points": config["points"], "rings": config["rings"],
                     "faces": config["faces"]},
        "gradients": config["gradients"],
        "outputs": [str(path.relative_to(out)) for path in outputs],
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    print(f"Done: {out}")
    print("Letters: none rendered (geometry-only build).")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (json.JSONDecodeError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)

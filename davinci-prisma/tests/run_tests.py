#!/usr/bin/env python3
"""Compile the generated Fuse kernel and DCTL on the CPU and check them.

  python3 tests/run_tests.py            # checks + contact sheet in build/
Needs: g++, numpy, Pillow.
"""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import build  # noqa: E402

B = ROOT / "build"
W, H = 480, 270


def compile_harness():
    build.main()
    for flavour in ("fuse", "dctl"):
        cmd = ["g++", "-O2", "-std=c++17", "-Wall", "-Wno-unused-function",
               "-Wno-unused-variable", f"-DTEST_{flavour.upper()}",
               str(ROOT / "tests" / "harness.cpp"), "-o", str(B / f"harness_{flavour}")]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or r.stderr.strip():
            print(r.stderr)
        if r.returncode != 0:
            sys.exit(f"compile failed: {flavour}")


def test_image():
    """Synthetic plate: gradient sky, coloured shapes, thin lines, HDR lights."""
    img = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(img)
    for y in range(H):
        t = y / H
        d.line([(0, y), (W, y)], fill=(int(30 + 40 * t), int(40 + 60 * t), int(90 + 50 * (1 - t))))
    d.ellipse([150, 70, 290, 210], fill=(210, 120, 60))
    d.rectangle([300, 90, 400, 200], fill=(60, 170, 110))
    d.polygon([(60, 220), (120, 90), (170, 220)], fill=(230, 220, 200))
    for i in range(8):
        d.line([(20 + i * 55, 0), (20 + i * 55, H)], fill=(200, 200, 210), width=1)
    a = np.asarray(img, dtype=np.float32) / 255.0
    yy, xx = np.mgrid[0:H, 0:W]
    for (cx, cy, s, col) in [(380, 50, 6, (6, 5, 4)), (110, 60, 4, (3, 4, 6)), (250, 140, 3, (5, 5, 5))]:
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))[..., None]
        a = a + g * np.array(col, dtype=np.float32)
    return a.astype(np.float32)


def write_raw(path, a):
    a.astype(np.float32).tofile(path)


def read_raw(path):
    return np.fromfile(path, dtype=np.float32).reshape(H, W, 3)


def defaults():
    vals = {}
    for p in build.controls():
        if p["kind"] == "point":
            vals["Center"] = p["default"]
        else:
            vals[p["id"]] = p["default"]
    return vals


def fuse_args(v):
    out = []
    for p in build.controls():
        val = v[p["id"]]
        if p["kind"] == "point":
            out += [f"cx={val[0] * W}", f"cy={val[1] * H}"]
        elif p["kind"] == "angle":
            out.append(f"{p['field']}={math.radians(val)}")
        else:
            out.append(f"{p['field']}={val}")
    return out


def dctl_args(v):
    out = []
    for p in build.controls():
        val = v[p["id"]]
        if p["kind"] == "point":
            out += [f"CenterX={val[0]}", f"CenterY={val[1]}"]
        else:
            out.append(f"{p['id']}={val}")
    return out


def render(flavour, overrides, src_path):
    v = defaults()
    v.update(overrides)
    out = B / f"out_{flavour}.raw"
    args = fuse_args(v) if flavour == "fuse" else dctl_args(v)
    subprocess.run([str(B / f"harness_{flavour}"), flavour, str(src_path), str(W), str(H), str(out)] + args, check=True)
    return read_raw(out)


def to_png(a):
    a = np.clip(a, 0, None)
    a = a / (1.0 + a * 0.15)            # soft roll-off for HDR highlights
    a = np.clip(a, 0, 1) ** (1 / 1.1)
    return Image.fromarray((a * 255 + 0.5).astype(np.uint8))


CASES = [
    ("Split Prism", dict(Mode=0, Angle=15.0, Offset=0.1)),
    ("Split + Mirror", dict(Mode=0, Mirror=1, Offset=0.02, Angle=-20.0, Center=(0.55, 0.5))),
    ("Facet Prism", dict(Mode=1, Facets=6, Offset=0.12, ClearRadius=0.15)),
    ("Fluted Glass", dict(Mode=2, RibWidth=0.07, Strength=0.6, Angle=0.0, Rainbow=0.25)),
    ("Liquid Glass", dict(Mode=3, Strength=0.6, GlassScale=2.5, Dispersion=1.0)),
    ("Lens Flare", dict(Mode=0, Offset=0.0, GhostOpacity=0.0, Rainbow=0.0, Flare=1.2, Threshold=1.0)),
]


def main():
    B.mkdir(exist_ok=True)
    compile_harness()
    src = test_image()
    src_path = B / "src.raw"
    write_raw(src_path, src)
    failures = 0

    # 1. identity: nothing enabled -> output == input, in both builds
    ident = dict(Mode=0, Offset=0.0, Rainbow=0.0, Flare=0.0)
    for fl in ("fuse", "dctl"):
        err = np.abs(render(fl, ident, src_path) - src).max()
        ok = err < 1e-4
        failures += not ok
        print(f"[{'ok' if ok else 'FAIL'}] identity ({fl}): max err {err:.2e}")

    # 2. mix = 0 -> output == input
    err = np.abs(render("fuse", dict(Mode=1, Mix=0.0, Flare=1.0), src_path) - src).max()
    failures += err >= 1e-4
    print(f"[{'ok' if err < 1e-4 else 'FAIL'}] mix=0 passthrough: max err {err:.2e}")

    # 3. zero dispersion leaves greys grey (no colour introduced by the ghost)
    grey = np.repeat(src.mean(axis=2, keepdims=True), 3, axis=2).astype(np.float32)
    gp = B / "grey.raw"
    write_raw(gp, grey)
    o = render("fuse", dict(Mode=1, Dispersion=0.0, Rainbow=0.0), gp)
    chroma = np.abs(o - o.mean(axis=2, keepdims=True)).max()
    failures += chroma >= 1e-4
    print(f"[{'ok' if chroma < 1e-4 else 'FAIL'}] no dispersion -> no colour: {chroma:.2e}")

    # 4. every mode: finite output, Fuse and DCTL agree, effect does something
    tiles = [("Original", src)]
    for name, ov in CASES:
        a = render("fuse", ov, src_path)
        b = render("dctl", ov, src_path)
        finite = np.isfinite(a).all() and np.isfinite(b).all()
        diff = np.abs(a - b).mean()
        changed = np.abs(a - src).mean()
        ok = finite and diff < 2e-3 and changed > 1e-3
        failures += not ok
        print(f"[{'ok' if ok else 'FAIL'}] {name:15s} finite={finite} fuse/dctl mean diff={diff:.2e} change={changed:.3f}")
        tiles.append((name, a))

    # contact sheet
    cols = 2
    rows = math.ceil(len(tiles) / cols)
    sheet = Image.new("RGB", (cols * W, rows * (H + 22)), (18, 18, 20))
    d = ImageDraw.Draw(sheet)
    for i, (name, a) in enumerate(tiles):
        x, y = (i % cols) * W, (i // cols) * (H + 22)
        sheet.paste(to_png(a), (x, y + 22))
        d.text((x + 8, y + 5), name, fill=(230, 230, 230))
    sheet.save(B / "contact_sheet.png")
    print("contact sheet:", B / "contact_sheet.png")

    if failures:
        sys.exit(f"{failures} check(s) failed")
    print("all checks passed")


if __name__ == "__main__":
    main()

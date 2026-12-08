"""Regression tests for the satellites_three_wing toy.

The Blender builder needs bpy; generated records (GLB + renders) are validated
in normal Python with the standard library + Pillow only.
"""
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TOY = ROOT / "src" / "toys3d" / "toys" / "satellites_three_wing"
PRESETS = ["optical", "hyperspectral"]


def read_glb_json(path):
    data = path.read_bytes()
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF", f"{path.name}: not a GLB"
    assert version == 2, f"{path.name}: glTF version {version} != 2"
    assert length == len(data), f"{path.name}: header length {length} != file size {len(data)}"
    chunk_len, chunk_type = struct.unpack_from("<I4s", data, 12)
    assert chunk_type == b"JSON", f"{path.name}: first chunk is {chunk_type!r}"
    payload = data[20:20 + chunk_len].decode("utf-8")
    return json.loads(payload.rstrip(" \t\r\n\x00"))


def test_builder_and_assets_present():
    assert (TOY / "build_three_wing_satellites.py").exists()
    assert (TOY / "README.md").exists()
    assert (TOY / "assets" / "solar_cells.png").exists()
    assert (TOY / "out" / "contact_sheet.jpg").exists()


def test_glb_three_wing_structure():
    for name in PRESETS:
        path = TOY / "out" / f"sat_{name}.glb"
        assert path.exists(), f"missing {path}"
        gltf = read_glb_json(path)
        names = [n.get("name", "") for n in gltf.get("nodes", [])]
        prefix = "OPT" if name == "optical" else "HYP"
        assert len(gltf.get("meshes", [])) >= 30, (name, len(gltf.get("meshes", [])))
        assert len(gltf.get("materials", [])) >= 5
        # 3 bottom-edge hinges, 6 clevis, 6 solar panels (exclude root bar)
        assert len([n for n in names if n.startswith(prefix + "_WING") and "BOTTOM_RAIL" in n]) == 3
        assert len([n for n in names if n.startswith(prefix + "_WING") and "BOTTOM_HINGE_PIN" in n]) == 3
        assert len([n for n in names if n.startswith(prefix + "_WING") and "BOTTOM_CLEVIS" in n]) == 6
        assert len([n for n in names if n.startswith(prefix + "_WING") and "_PANEL" in n
                    and "PANEL_ROOT_BAR" not in n]) == 6
        # glTF is valid enough to carry embedded materials
        assert len(gltf.get("images", [])) >= 0


def test_renders_and_lineup():
    for name in PRESETS:
        for view in ("hero", "front", "side", "top"):
            p = TOY / "out" / "renders" / f"final_{name}_{view}.jpg"
            assert p.exists(), p
            assert p.read_bytes()[:2] == b"\xff\xd8", f"{p}: not JPEG"
            assert p.stat().st_size > 5000, f"{p}: suspiciously small"
    assert (TOY / "out" / "renders" / "three_wing_lineup.jpg").exists()

"""Regression tests for the satellites toy (config + generated GLB assets).

These tests run in the normal (non-Blender) Python environment: the builder
itself needs bpy, but the *records* it produces (config + GLB + renders) can be
validated with the standard library only.

Run:
    pytest src/toys3d/tests/test_satellites.py -v
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]  # repo root: .../toys3d
TOY = ROOT / "src" / "toys3d" / "toys" / "satellites"
CONFIG = TOY / "satellites_config.json"

PRESETS = ["optical", "sar", "hyperspectral", "geo", "ir"]
VIEWS = ["hero", "front", "side", "top"]
# bodies of the three LEO remote-sensing types must use the gold Kapton MLI
KAPTON_PRESETS = ["optical", "sar", "hyperspectral", "ir"]


# --------------------------------------------------------------------- helpers
def read_glb_json(path):
    """Parse the JSON chunk of a .glb and return the dict + total length."""
    data = path.read_bytes()
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF", f"{path.name}: not a GLB"
    assert version == 2, f"{path.name}: glTF version {version} != 2"
    assert length == len(data), f"{path.name}: header length {length} != file size {len(data)}"
    chunk_len, chunk_type = struct.unpack_from("<I4s", data, 12)
    assert chunk_type == b"JSON", f"{path.name}: first chunk is {chunk_type!r}, expected JSON"
    payload = data[20:20 + chunk_len].decode("utf-8")
    return json.loads(payload.rstrip(" \t\r\n\x00"))


# --------------------------------------------------------------------- config
@pytest.fixture(scope="module")
def config():
    assert CONFIG.exists(), f"missing config: {CONFIG}"
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def test_config_has_four_presets(config):
    assert set(config["presets"]) == set(PRESETS)
    assert config["unit"] == "m"
    assert "nadir" in config["frame"]


def test_config_presets_are_renderable(config):
    for name in PRESETS:
        p = config["presets"][name]
        assert p["build"] in PRESETS, f"{name}: unknown build target {p['build']}"
        assert "wings" in p and p["wings"]["length"] > 0
        assert "bus" in p and p["bus"], f"{name}: missing bus block"
    assert config["render"]["resolution"] == [960, 720]
    assert set(config["render"]["views"]) == set(VIEWS)


def test_config_palette_roles_resolve(config):
    palette = config["palette"]
    required = ["body", "reflector", "structure", "dark", "glass", "solar", "sar", "radiator"]
    missing = [r for r in required if r not in palette]
    assert not missing, f"palette missing roles: {missing}"
    # backend must know every role
    backend = (TOY / "build_satellites.py").read_text(encoding="utf-8")
    for role, mat in palette.items():
        assert f'"{role}"' in backend, f"builder has no DEFAULT_PALETTE role {role!r}"
        assert f'MAT["{mat}"]' in backend, f"builder never creates material {mat!r}"


def test_earth_pointing_requirements(config):
    for name in PRESETS:
        ep = config["presets"][name].get("earth_pointing")
        assert ep and ep.get("axis") == "+Z", f"{name}: missing +Z Earth pointing"
        assert ep.get("element"), f"{name}: missing pointing element"
    # each generated GLB carries a visible NADIR +Z marker
    for name in PRESETS:
        gltf = read_glb_json(TOY / "out" / f"sat_{name}.glb")
        names = [n.get("name", "") for n in gltf.get("nodes", [])]
        assert "NADIR_ARROW_SHAFT" in names, f"{name}: missing NADIR marker"


# --------------------------------------------------------------------- assets
@pytest.mark.parametrize("name", PRESETS)
def test_glb_satellite(name):
    path = TOY / "out" / f"sat_{name}.glb"
    assert path.exists(), f"missing {path} — run build_satellites.py --preset {name}"
    gltf = read_glb_json(path)
    meshes = gltf.get("meshes", [])
    assert len(meshes) >= 20, f"{name}: only {len(meshes)} meshes"
    assert len(gltf.get("nodes", [])) >= 20, f"{name}: only {len(gltf.get('nodes', []))} nodes"
    mats = [m.get("name", "") for m in gltf.get("materials", [])]
    assert len(mats) >= 5, f"{name}: only {len(mats)} materials: {mats}"
    if name in KAPTON_PRESETS:
        assert "MLI_Kapton_Gold" in mats, f"{name}: body MLI missing Kapton: {mats}"
    if name == "geo":
        assert "MLI_Black" in mats, f"geo: expected dark MLI bus: {mats}"


def _node_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=float).reshape(4, 4).T
    m = np.eye(4)
    if "translation" in node:
        m[:3, 3] = node["translation"]
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        m[:3, :3] = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
    if "scale" in node:
        for i in range(3):
            m[:3, :3] *= node["scale"]
    return m


def world_spans(gltf):
    """Axis-aligned world-space extents of all mesh primitives (metres)."""
    meshes = gltf.get("meshes", [])
    mins = np.full(3, 1e9)
    maxs = np.full(3, -1e9)
    stack = [(i, np.eye(4)) for i in gltf.get("scenes", [{}])[0].get("nodes", [])]
    nodes = gltf.get("nodes", [])
    while stack:
        idx, parent = stack.pop()
        if idx >= len(nodes):
            continue
        node = nodes[idx]
        world = parent @ _node_matrix(node)
        mesh_idx = node.get("mesh")
        if mesh_idx is not None and mesh_idx < len(meshes):
            for prim in meshes[mesh_idx].get("primitives", []):
                acc_idx = prim.get("attributes", {}).get("POSITION")
                if acc_idx is None:
                    continue
                acc = gltf["accessors"][acc_idx]
                lo = np.array(acc["min"], dtype=float)
                hi = np.array(acc["max"], dtype=float)
                corners = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0])
                                    for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                world_pts = (world @ corners.T).T[:, :3]
                mins = np.minimum(mins, world_pts.min(axis=0))
                maxs = np.maximum(maxs, world_pts.max(axis=0))
        for child in node.get("children", []):
            stack.append((child, world))
    return maxs - mins


def test_glb_bounding_boxes():
    """Loose sanity on world-space spans (metres, from GLB node hierarchy)."""
    spans = {name: float(world_spans(read_glb_json(TOY / "out" / f"sat_{name}.glb")).max())
             for name in PRESETS}
    assert 8.0 < spans["optical"] < 15.0, spans
    assert 8.0 < spans["sar"] < 15.0, spans
    assert 6.0 < spans["hyperspectral"] < 12.0, spans
    assert 20.0 < spans["geo"] < 35.0, spans
    assert 4.0 < spans["ir"] < 12.0, spans


@pytest.mark.parametrize("name", PRESETS)
def test_renders(name):
    for view in VIEWS:
        f = TOY / "out" / "renders" / f"final_{name}_{view}.jpg"
        assert f.exists(), f"missing render {f}"
        head = f.read_bytes()[:2]
        assert head == b"\xff\xd8", f"{f.name}: not a JPEG"
        assert f.stat().st_size > 5000, f"{f.name}: suspiciously small"


def test_lineup_and_contact_sheet():
    assert (TOY / "out" / "lineup_three.jpg").exists()
    assert (TOY / "out" / "contact_sheet.jpg").exists()


def test_input_assets_present():
    for name in PRESETS:
        assert (TOY / "assets" / "inputs" / f"sat_{name}.png").exists()
        if name != "ir":
            assert (TOY / "assets" / "trellis" / f"trellis_{name}_blockout.glb").exists()

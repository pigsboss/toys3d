# -*- coding: utf-8 -*-
"""Procedural satellite proxy models for toys3d (Blender 5.x headless).

Four presets live in ``satellites_config.json``:
  optical / sar / hyperspectral / geo        (units: m, +Z = nadir, Earth-facing)

This is a *visual engineering proxy* generator, not CAD. It follows the same
"static concept image -> AI blockout -> Blender parametric rebuild" chain used
in the source project (see README), but the rebuild half is self-contained here:
no external textures, no network, deterministic output.

Run inside Blender, e.g.:
  blender -b -noaudio -P build_satellites.py -- --preset optical --no-render
  blender -b -noaudio -P build_satellites.py -- --preset all --out out
  blender -b -noaudio -P build_satellites.py -- --help

Outputs (default ``out/``):
  sat_<preset>.glb        Y-up GLB, materials embedded (drop into Unity/UE/three.js)
  sat_<preset>.blend      editable scene (model + studio lights/camera)
  renders/final_<preset>_<view>.jpg|png
  lineup_three.jpg        optional 3-LEO lineup (--lineup)

For mesh-repair experiments with ``toys3d.meshrepair`` / ``meshinspect``,
add ``--export-stl`` to also write ``out/stl/sat_<preset>.stl``.
"""
import bpy
import math
import os
import sys
import json
import argparse
from mathutils import Vector, Euler

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, "satellites_config.json")
DEFAULT_OUT = os.path.join(HERE, "out")
TRELLIS_ASSETS = os.path.join(HERE, "assets", "trellis")

# filled by load_config()
CFG = {}
PAL = {}


# ------------------------------------------------------------------ config
DEFAULT_PALETTE = {
    "body": "kapton",            # gold polyimide MLI (bus / telescope / baffle)
    "reflector": "mli_white",    # antenna reflectors (white coating, not MLI)
    "gold": "mli_gold",
    "structure": "silver",
    "dark": "dark",
    "glass": "glass",
    "radiator": "radiator",
    "radiator_white": "radiator_white",
    "solar": "solar",
    "sar": "sar",
    "mli_black": "mli_black",
    "mli_white": "mli_white",
    "gold_tape": "gold_tape",
}


def load_config(path=None):
    global CFG, PAL
    path = path or DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        CFG = json.load(f)
    PAL = dict(DEFAULT_PALETTE)
    PAL.update(CFG.get("palette", {}))
    return CFG


def preset_cfg(name):
    return CFG["presets"][name]


def M(role):
    """Resolve a semantic material role to its name (so JSON palette can swap it)."""
    return MAT[PAL[role]]


# ------------------------------------------------------------------ materials
def principled(name, color, metallic=0.0, roughness=0.4):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = roughness
    return m


def add_noise_bump(m, scale=30.0, strength=0.15):
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexNoise")
    tex.inputs["Scale"].default_value = scale
    tex.inputs["Detail"].default_value = 4.0
    tex.inputs["Roughness"].default_value = 0.6
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = strength
    nt.links.new(tex.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def gold_polyimide_mli():
    """Kapton gold polyimide MLI: amber-gold, large soft wrinkles + fine foil grain."""
    m = bpy.data.materials.new("MLI_Kapton_Gold")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n1 = nt.nodes.new("ShaderNodeTexNoise"); n1.inputs["Scale"].default_value = 3.6
    n1.inputs["Detail"].default_value = 2.0; n1.inputs["Roughness"].default_value = 0.45
    n2 = nt.nodes.new("ShaderNodeTexNoise"); n2.inputs["Scale"].default_value = 16.0
    n2.inputs["Detail"].default_value = 5.0; n2.inputs["Roughness"].default_value = 0.55
    n3 = nt.nodes.new("ShaderNodeTexNoise"); n3.inputs["Scale"].default_value = 95.0
    n3.inputs["Detail"].default_value = 2.0
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], n2.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], n3.inputs["Vector"])
    m1 = nt.nodes.new("ShaderNodeMixRGB"); m1.blend_type = "MIX"; m1.inputs["Fac"].default_value = 0.30
    nt.links.new(n1.outputs["Fac"], m1.inputs["Color1"])
    nt.links.new(n2.outputs["Fac"], m1.inputs["Color2"])
    m2 = nt.nodes.new("ShaderNodeMixRGB"); m2.blend_type = "ADD"; m2.inputs["Fac"].default_value = 0.10
    nt.links.new(m1.outputs["Color"], m2.inputs["Color1"])
    nt.links.new(n3.outputs["Fac"], m2.inputs["Color2"])
    bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.52
    bump.inputs["Distance"].default_value = 0.055
    nt.links.new(m2.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "B_SPLINE"
    ramp.color_ramp.elements[0].position = 0.22
    ramp.color_ramp.elements[0].color = (0.40, 0.19, 0.028, 1)
    ramp.color_ramp.elements[1].position = 0.80
    ramp.color_ramp.elements[1].color = (0.96, 0.655, 0.165, 1)
    e = ramp.color_ramp.elements.new(0.50); e.color = (0.74, 0.435, 0.055, 1)
    nt.links.new(m1.outputs["Color"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Metallic"].default_value = 0.80
    bsdf.inputs["Roughness"].default_value = 0.35
    try:
        bsdf.inputs["Specular IOR Level"].default_value = 0.5
    except Exception:
        pass
    rr = nt.nodes.new("ShaderNodeMapRange")
    rr.inputs["To Min"].default_value = 0.28; rr.inputs["To Max"].default_value = 0.42
    nt.links.new(n2.outputs["Fac"], rr.inputs["Value"])
    nt.links.new(rr.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def patterned_pbr(name, color1, color2, mortar, scale, metallic, roughness, mortar_size=0.012):
    """Generic tile-grid material (solar cells / SAR waveguide tiles)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.inputs["Scale"].default_value = scale
    brick.inputs["Mortar Size"].default_value = mortar_size
    brick.inputs["Color1"].default_value = (*color1, 1)
    brick.inputs["Color2"].default_value = (*color2, 1)
    brick.inputs["Mortar"].default_value = (*mortar, 1)
    nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])
    nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


MAT = {}


def build_materials():
    MAT["mli_white"] = add_noise_bump(principled("MLI_White", (0.72, 0.74, 0.77), 0.25, 0.42), 55, 0.22)
    MAT["mli_gold"] = add_noise_bump(principled("MLI_Gold", (0.82, 0.55, 0.16), 0.95, 0.28), 40, 0.25)
    MAT["kapton"] = gold_polyimide_mli()
    MAT["silver"] = principled("Silver", (0.55, 0.58, 0.62), 0.95, 0.22)
    MAT["dark"] = principled("Dark", (0.015, 0.018, 0.025), 0.35, 0.35)
    MAT["glass"] = principled("Optics_Glass", (0.004, 0.010, 0.030), 0.25, 0.06)
    MAT["radiator"] = principled("Radiator_Black", (0.010, 0.012, 0.016), 0.05, 0.72)
    MAT["radiator_white"] = add_noise_bump(principled("Radiator_White", (0.80, 0.82, 0.85), 0.10, 0.38), 90, 0.05)
    MAT["mli_black"] = add_noise_bump(principled("MLI_Black", (0.028, 0.026, 0.024), 0.55, 0.42), 45, 0.22)
    MAT["gold_tape"] = principled("Gold_Tape", (0.86, 0.60, 0.20), 1.0, 0.35)
    MAT["solar"] = patterned_pbr("Solar_Cells", (0.012, 0.038, 0.115), (0.020, 0.055, 0.150),
                                 (0.42, 0.45, 0.50), 7.0, 0.30, 0.34, 0.012)
    MAT["sar"] = patterned_pbr("SAR_Array", (0.115, 0.130, 0.150), (0.145, 0.160, 0.180),
                               (0.48, 0.50, 0.53), 11.0, 0.55, 0.38, 0.014)
    MAT["nadir"] = principled("NADIR_Marker", (0.02, 0.85, 1.0), 0.0, 0.25)


# ------------------------------------------------------------------ primitives
def _finish(ob, name, parent, mat):
    ob.name = name
    if parent:
        ob.parent = parent
    if mat:
        ob.data.materials.append(mat)
    return ob


def box(name, loc, size, mat, parent, bevel=0.02, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0))
    ob = bpy.context.object
    ob.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    ob.location = loc
    ob.rotation_euler = rot
    if bevel > 0:
        md = ob.modifiers.new("Bevel", "BEVEL")
        md.width = bevel
        md.segments = 2
    return _finish(ob, name, parent, mat)


def cyl(name, loc, radius, depth, mat, parent, verts=32, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth,
                                        location=loc, rotation=rot)
    return _finish(bpy.context.object, name, parent, mat)


def cone(name, loc, r1, r2, depth, mat, parent, rot=(0, 0, 0), verts=48):
    bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=r1, radius2=r2, depth=depth,
                                    location=loc, rotation=rot)
    return _finish(bpy.context.object, name, parent, mat)


def torus(name, loc, major, minor, mat, parent, rot=(0, 0, 0), mseg=64):
    bpy.ops.mesh.primitive_torus_add(major_radius=major, minor_radius=minor,
                                     major_segments=mseg, minor_segments=12,
                                     location=loc, rotation=rot)
    return _finish(bpy.context.object, name, parent, mat)


def sphere(name, loc, radius, mat, parent, segs=32, rings=16):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=loc,
                                         segments=segs, ring_count=rings)
    return _finish(bpy.context.object, name, parent, mat)


def beam_between(name, p1, p2, radius, mat, parent, verts=12):
    p1, p2 = Vector(p1), Vector(p2)
    d = p2 - p1
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=d.length,
                                        location=(p1 + p2) / 2)
    ob = bpy.context.object
    ob.rotation_euler = d.to_track_quat('Z', 'Y').to_euler()
    return _finish(ob, name, parent, mat)


def solar_wing(prefix, parent, root_xy, direction_deg, length=3.6, width=1.0,
               z=0.0, tilt_deg=0.0, panels=2):
    a = math.radians(direction_deg)
    d = Vector((math.cos(a), math.sin(a), 0.0))
    p = Vector((-d.y, d.x, 0.0))
    origin = Vector((root_xy[0], root_xy[1], z))
    yoke_len = 0.50
    yoke_end = origin + d * yoke_len
    beam_between(prefix + "_YOKE", origin, yoke_end, 0.035, M("structure"), parent)
    cyl(prefix + "_HINGE", origin, 0.075, 0.22, M("structure"), parent, verts=20,
        rot=(0, math.pi / 2, 0)).rotation_euler[2] = a
    panel_len = length / panels
    tilt = math.radians(tilt_deg)
    for i in range(panels):
        c = yoke_end + d * (panel_len * (i + 0.5) + 0.025 * i)
        w = box(f"{prefix}_PANEL{i}", c, (panel_len - 0.04, width, 0.030), M("solar"), parent, bevel=0.006)
        w.rotation_euler[2] = a
        if abs(d.x) >= abs(d.y):
            w.rotation_euler[1] = tilt * (1 if d.x > 0 else -1)
        else:
            w.rotation_euler[0] = -tilt * (1 if d.y > 0 else -1)
        for s_ in (-1, 1):
            off = p * (s_ * width / 2)
            f = box(f"{prefix}_FRAME{i}_{s_}", c + off, (panel_len, 0.030, 0.042),
                    M("structure"), parent, bevel=0.002)
            f.rotation_euler[2] = a
            if abs(d.x) >= abs(d.y):
                f.rotation_euler[1] = tilt * (1 if d.x > 0 else -1)
            else:
                f.rotation_euler[0] = -tilt * (1 if d.y > 0 else -1)
    endc = yoke_end + d * (length + 0.03)
    eb = box(prefix + "_END_BAR", endc, (0.06, width + 0.10, 0.06), M("structure"), parent, bevel=0.004)
    eb.rotation_euler[2] = a
    return endc


def star_tracker(prefix, parent, loc, rot=(0, 0, 0)):
    cyl(prefix + "_BODY", loc, 0.075, 0.20, M("dark"), parent, verts=20, rot=rot)
    cyl(prefix + "_HOOD", (loc[0], loc[1], loc[2] + 0.13), 0.085, 0.10, M("structure"), parent,
        verts=20, rot=rot)


def thruster(prefix, parent, loc, size=0.10):
    cone(prefix, loc, size, size * 0.45, size * 1.4, M("dark"), parent,
         rot=(math.pi, 0, 0), verts=20)


def dish(prefix, parent, loc, r=0.28, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=r, radius2=r * 0.12,
                                    depth=r * 0.18, location=loc, rotation=rot)
    ob = bpy.context.object
    ob.data.materials.append(M("reflector"))
    ob.parent = parent
    ob.name = prefix + "_DISH"
    torus(prefix + "_RIM", loc, r, 0.012, M("gold_tape"), parent, rot=rot)
    off = Vector((0, 0, r * 0.55))
    off.rotate(Euler(rot))
    cyl(prefix + "_FEED", Vector(loc) + off, 0.018, r * 0.8, M("structure"), parent, verts=8, rot=rot)


def new_sat(name):
    e = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(e)
    return e


# ------------------------------------------------------------------ builders
def build_optical(cfg):
    bus = cfg.get("bus", {})
    ap = cfg.get("aperture", {})
    wg = cfg.get("wings", {})
    det = cfg.get("details", {})
    r = bus.get("radius", 1.05)
    h = bus.get("height", 2.30)
    root = new_sat("SAT_OPTICAL")
    b = cyl("OPT_BUS", (0, 0, 0), r, h, M("body"), root, verts=6)
    b.rotation_euler[2] = math.radians(30)
    for z in (-h / 2, h / 2):
        rr = cyl("OPT_RIM", (0, 0, z), r + 0.02, 0.06, M("structure"), root, verts=6)
        rr.rotation_euler[2] = math.radians(30)
        g = cyl("OPT_RIM_GOLD", (0, 0, z * 0.92), r + 0.025, 0.05, M("gold"), root, verts=6)
        g.rotation_euler[2] = math.radians(30)
    ar = ap.get("radius", 0.56)
    ah = ap.get("height", 0.90)
    cyl("OPT_BAFFLE", (0, 0, h / 2 + 0.20 + ah / 2 - 0.15), ar, ah, M("body"), root, verts=64)
    for i, zz in enumerate((1.22, 1.42, 1.62, 1.82)):
        torus(f"OPT_BAFFLE_RING{i}", (0, 0, zz), ar - 0.015 * i, 0.020, M("gold"), root)
    torus("OPT_APERTURE_RIM", (0, 0, h / 2 + ah - 0.21), ar - 0.04, 0.032, M("gold"), root)
    cyl("OPT_APERTURE_TUBE", (0, 0, h / 2 + ah - 0.22), ar - 0.05, 0.05, M("structure"), root, verts=64)
    cyl("OPT_MIRROR", (0, 0, h / 2 + ah - 0.25), ar - 0.08, 0.025, M("glass"), root, verts=64)
    cyl("OPT_INNER_DARK", (0, 0, h / 2 + 0.25), ar - 0.055, ah - 0.1, M("dark"), root, verts=64)
    sphere("OPT_SECONDARY", (0, 0, h / 2 + ah - 0.35), 0.085, M("dark"), root)
    for k, ang in enumerate((0, 120, 240)):
        a = math.radians(ang)
        beam_between(f"OPT_SUNSHADE_STRUT{k}", (math.cos(a) * (ar + 0.04), math.sin(a) * (ar + 0.04), h / 2),
                     (math.cos(a) * (ar + 0.04), math.sin(a) * (ar + 0.04), h / 2 + ah - 0.2),
                     0.018, M("structure"), root)
    cyl("OPT_APERTURE_BASE_RING", (0, 0, h / 2 + 0.10), ar + 0.10, 0.06, M("gold"), root, verts=64)
    cyl("OPT_TOP_DECK", (0, 0, -h / 2 - 0.03), r - 0.10, 0.10, M("gold"), root, verts=6).rotation_euler[2] = math.radians(30)
    for i, ang in enumerate((20, 140, 260)):
        a = math.radians(ang)
        star_tracker(f"OPT_ST{i}", root, (math.cos(a) * r * 0.67, math.sin(a) * r * 0.67, -h / 2 - 0.09))
    dish("OPT_SBAND", root, (r * 0.81, 0.35, -h / 2 - 0.13), det.get("sband_radius", 0.22))
    cyl("OPT_ANT_ROD", (r * 0.52, -0.65, -h / 2 - 0.15), 0.015, 0.45, M("structure"), root, verts=8)
    for ang in det.get("radiator_angles", (90, 210, 330)):
        a = math.radians(ang)
        box("OPT_RADIATOR", (math.cos(a) * (r - 0.03), math.sin(a) * (r - 0.03), 0.25),
            (0.06, 0.55, 1.25), M("radiator"), root, bevel=0.01, rot=(0, 0, a))
    for i, (ang, zc, hh) in enumerate(((0, 0.55, 0.55), (60, -0.35, 0.45), (120, 0.25, 0.35),
                                       (180, -0.15, 0.50), (240, 0.45, 0.40), (300, -0.55, 0.30))):
        a = math.radians(ang)
        box(f"OPT_MLI_PATCH{i}", (math.cos(a) * (r - 0.02), math.sin(a) * (r - 0.02), zc),
            (0.03, 0.38, hh), M("gold") if i % 3 == 0 else M("body"), root, bevel=0.004, rot=(0, 0, a))
    for dx, dy in det.get("thruster_positions", ((0.45, 0.0), (-0.30, 0.35), (-0.30, -0.35))):
        thruster("OPT_THR", root, (dx, dy, -h / 2 - 0.17), 0.12)
    off = wg.get("offset", r + 0.02)
    solar_wing("OPT_WING_R", root, (off, 0.0), 0, length=wg.get("length", 3.8),
               width=wg.get("width", 1.05), z=wg.get("z", 0.18),
               tilt_deg=wg.get("tilt_deg", 0), panels=wg.get("panels", 2))
    solar_wing("OPT_WING_L", root, (-off, 0.0), 180, length=wg.get("length", 3.8),
               width=wg.get("width", 1.05), z=wg.get("z", 0.18),
               tilt_deg=wg.get("tilt_deg", 0), panels=wg.get("panels", 2))
    return root


def build_sar(cfg):
    bus = cfg.get("bus", {})
    arr = cfg.get("array", {})
    wg = cfg.get("wings", {})
    det = cfg.get("details", {})
    bx, by, bz = bus.get("size", (1.9, 1.9, 2.7))
    root = new_sat("SAT_SAR")
    box("SAR_BUS", (0, 0, 0), (bx, by, bz), M("body"), root, bevel=0.05)
    box("SAR_BUS_GOLD", (0, 0, 0.2), (bx + 0.04, by + 0.04, 0.5), M("gold"), root, bevel=0.02)
    for z in (-bz / 2, bz / 2):
        box("SAR_BUS_RAIL", (0, 0, z), (bx + 0.08, 0.12, 0.08), M("structure"), root, bevel=0.01)
    az = arr.get("z", 1.95)
    ax, ay, th = arr.get("size", (3.9, 2.6, 0.12))
    box("SAR_ARRAY", (0, 0, az), (ax, ay, th), M("sar"), root, bevel=0.015)
    for x in (-ax / 2 - 0.05, ax / 2 + 0.05):
        box("SAR_FRAME_X", (x, 0, az), (0.10, ay + 0.12, 0.16), M("structure"), root, bevel=0.01)
    for y in (-ay / 2 - 0.03, ay / 2 + 0.03):
        box("SAR_FRAME_Y", (0, y, az), (ax + 0.12, 0.10, 0.16), M("structure"), root, bevel=0.01)
    for x in (-ax / 3, 0.0, ax / 3):
        box("SAR_RIB", (x, 0, az + th / 2 + 0.03), (0.045, ay - 0.02, 0.045), M("structure"), root, bevel=0.003)
    for sx in (-1, 1):
        for sy in (-1, 1):
            beam_between("SAR_STRUT", (sx * bx * 0.4, sy * by * 0.35, bz / 2 - 0.05),
                         (sx * ax * 0.43, sy * ay * 0.43, az - 0.06), 0.045, M("structure"), root)
    beam_between("SAR_BOOM", (0, 0, bz / 2 - 0.05), (0, 0, az - 0.07), 0.075, M("structure"), root)
    box("SAR_RADIATOR", (0, -by / 2 - 0.04, 0.1), (1.5, 0.06, 1.6), M("radiator"), root, bevel=0.01)
    for i, (dx, dy) in enumerate(((-0.65, -0.65), (0.65, -0.65))):
        star_tracker(f"SAR_ST{i}", root, (dx, dy, bz / 2 + 0.13))
    dish("SAR_SBAND", root, (0.55, 0.75, bz / 2 + 0.18), det.get("sband_radius", 0.24))
    for i, (zc, hh) in enumerate(((0.55, 0.55), (-0.25, 0.45), (-0.85, 0.35))):
        for sx in (-1, 1):
            box("SAR_MLI_PATCH", (sx * (bx / 2 + 0.01), 0.55 if i % 2 == 0 else -0.55, zc),
                (0.03, 0.55, hh), M("gold") if i % 2 == 0 else M("body"), root, bevel=0.004)
    for zc in (-0.9, -0.4):
        beam_between("SAR_HANDRAIL", (-0.75, by / 2 + 0.02, zc), (0.75, by / 2 + 0.02, zc),
                     0.012, M("structure"), root)
    for dx, dy in det.get("thruster_positions", ((0.55, 0.0), (-0.35, 0.55), (-0.35, -0.55))):
        thruster("SAR_THR", root, (dx, dy, -bz / 2 - 0.08), 0.12)
    wy = wg.get("offset", by / 2 + 0.02)
    solar_wing("SAR_WING_R", root, (0.0, wy), 90, length=wg.get("length", 3.6),
               width=wg.get("width", 1.15), z=wg.get("z", 0.1),
               tilt_deg=wg.get("tilt_deg", 0), panels=wg.get("panels", 2))
    solar_wing("SAR_WING_L", root, (0.0, -wy), 270, length=wg.get("length", 3.6),
               width=wg.get("width", 1.15), z=wg.get("z", 0.1),
               tilt_deg=wg.get("tilt_deg", 0), panels=wg.get("panels", 2))
    return root


def build_hyperspectral(cfg):
    bus = cfg.get("bus", {})
    tel = cfg.get("telescope", {})
    wg = cfg.get("wings", {})
    det = cfg.get("details", {})
    bx, by, bz = bus.get("size", (1.55, 1.45, 2.10))
    root = new_sat("SAT_HYPERSPECTRAL")
    box("HYP_BUS", (0, 0, 0), (bx, by, bz), M("body"), root, bevel=0.05)
    box("HYP_BUS_GOLD", (0, 0, 0.55), (bx + 0.04, by + 0.04, 0.45), M("gold"), root, bevel=0.02)
    box("HYP_BUS_BAND", (0, 0, -0.55), (bx + 0.05, by + 0.05, 0.12), M("structure"), root, bevel=0.01)
    tr = tel.get("radius", 0.34)
    th = tel.get("length", 0.95)
    tz = tel.get("base_z", 1.48)
    ty = tel.get("offset_y", 0.34)
    cyl("HYP_TEL", (0.0, ty, tz), tr, th, M("body"), root, verts=48)
    for i, zz in enumerate((1.18, 1.40, 1.62, 1.84)):
        torus(f"HYP_BAFFLE_RING{i}", (0.0, ty, zz), tr - 0.014 * i, 0.018, M("gold"), root)
    torus("HYP_APERTURE_RIM", (0.0, ty, tz + th / 2 + 0.05), tr - 0.04, 0.026, M("gold"), root)
    cyl("HYP_WINDOW", (0.0, ty, tz + th / 2 + 0.02), tr - 0.06, 0.022, M("glass"), root, verts=48)
    for ang in (0, 90, 180, 270):
        a = math.radians(ang)
        box("HYP_TEL_VANE", (math.cos(a) * (tr - 0.19), ty + math.sin(a) * (tr - 0.19), tz + th / 2 - 0.08),
            (0.28, 0.010, 0.010), M("dark"), root, bevel=0.0, rot=(0, 0, a))
    box("HYP_CAL", (0.0, -0.32, tz - 0.35), (0.34, 0.22, 0.18), M("gold"), root, bevel=0.008)
    rw, rh = det.get("cryo_radiator", (1.10, 1.35))
    box("HYP_CRYO_RAD", (0.0, -by / 2 - 0.03, 0.10), (rw, 0.06, rh), M("radiator"), root, bevel=0.01)
    for z in (-0.45, 0.0, 0.45):
        box("HYP_RAD_RIB", (0, -by / 2 - 0.07, z), (rw + 0.02, 0.02, 0.03), M("structure"), root, bevel=0.002)
    for i, (ang, zc, hh) in enumerate(((30, 0.35, 0.5), (110, -0.30, 0.4), (200, 0.15, 0.45), (300, -0.45, 0.3))):
        a = math.radians(ang)
        box(f"HYP_MLI_PATCH{i}", (math.cos(a) * (bx / 2 + 0.01), math.sin(a) * (by / 2 + 0.01), zc),
            (0.03, 0.30, hh), M("gold") if i % 2 == 0 else M("body"), root, bevel=0.004, rot=(0, 0, a))
    star_tracker("HYP_ST0", root, (-bx / 2 + 0.22, 0.42, bz / 2 + 0.08))
    star_tracker("HYP_ST1", root, (bx / 2 - 0.22, -0.35, bz / 2 + 0.08))
    dish("HYP_SBAND", root, (-bx / 2 + 0.22, -0.45, bz / 2 + 0.12), det.get("sband_radius", 0.20))
    cyl("HYP_ANT_ROD", (bx / 2 - 0.30, 0.45, bz / 2 + 0.16), 0.012, 0.40, M("structure"), root, verts=8)
    for dx, dy in det.get("thruster_positions", ((0.35, 0.0), (-0.25, 0.30), (-0.25, -0.30))):
        thruster("HYP_THR", root, (dx, dy, -bz / 2 - 0.03), 0.09)
    off = wg.get("offset", bx / 2 + 0.01)
    solar_wing("HYP_WING_R", root, (off, 0.0), 0, length=wg.get("length", 2.9),
               width=wg.get("width", 0.95), z=wg.get("z", 0.0),
               tilt_deg=wg.get("tilt_deg", 0), panels=wg.get("panels", 2))
    solar_wing("HYP_WING_L", root, (-off, 0.0), 180, length=wg.get("length", 2.9),
               width=wg.get("width", 0.95), z=wg.get("z", 0.0),
               tilt_deg=wg.get("tilt_deg", 0), panels=wg.get("panels", 2))
    return root



def build_ir(cfg):
    """Compact commercial thermal-IR microsat: box bus + nadir IR telescope + cryo radiator + 2 wings.
    Reference envelope: ~100–150 kg class, MWIR/TIR. +Z = nadir."""
    bus = cfg.get("bus", {}); ap = cfg.get("aperture", {}); wg = cfg.get("wings", {})
    det = cfg.get("details", {})
    bx, by, bz = bus.get("size", (0.95, 0.90, 1.35))
    ar = ap.get("radius", 0.28); ah = ap.get("height", 0.48)
    root = new_sat("SAT_IR")
    box("IR_BUS", (0, 0, 0), (bx, by, bz), M("body"), root, bevel=0.04)
    for z in (-bz/2, bz/2):
        box("IR_RAIL", (0, 0, z), (bx+0.04, by+0.04, 0.05), M("structure"), root, bevel=0.006)
    box("IR_GOLD_BAND", (0, 0, 0.18), (bx+0.03, by+0.03, 0.28), M("gold"), root, bevel=0.01)
    # nadir-facing IR telescope on +Z
    z0 = bz/2
    cyl("IR_BAFFLE", (0, 0, z0+0.20), ar+0.04, 0.40, M("body"), root, verts=48)
    for i, z in enumerate((z0+0.05, z0+0.22, z0+0.39)):
        torus("IR_BAFFLE_RING_%d" % i, (0, 0, z), ar+0.04-0.012*i, 0.016, M("gold"), root)
    torus("IR_APERTURE_RIM", (0, 0, z0+0.43), ar, 0.026, M("gold"), root)
    cyl("IR_WINDOW", (0, 0, z0+0.41), ar-0.025, 0.022, M("glass"), root, verts=48)
    cyl("IR_TEL_TUBE", (0, 0, z0+0.18), ar+0.07, 0.12, M("structure"), root, verts=48)
    # cryocooler / radiator on -Y
    box("IR_CRYO_RAD", (0, -by/2-0.03, -0.05), (bx*0.72, 0.05, bz*0.62), M("radiator"), root, bevel=0.008)
    for z in (-0.30, 0.0, 0.30):
        box("IR_RAD_RIB", (0, -by/2-0.07, z), (bx*0.74, 0.02, 0.03), M("structure"), root, bevel=0.002)
    cyl("IR_CRYO_COLDHEAD", (0, -by/2+0.02, 0.10), 0.07, 0.24, M("dark"), root, verts=20)
    # side avionics + star trackers + S-band
    for ang, z in ((90, -0.15), (210, 0.10), (330, -0.25)):
        a = math.radians(ang)
        box("IR_EQ", (math.cos(a)*(bx/2+0.02), math.sin(a)*(by/2+0.02), z), (0.06, 0.22, 0.34),
            M("gold") if ang % 180 == 90 else M("body"), root, bevel=0.006, rot=(0, 0, a))
    star_tracker("IR_ST0", root, (-0.30, 0.28, bz/2+0.10))
    star_tracker("IR_ST1", root, (0.30, -0.22, bz/2+0.10))
    dish("IR_SBAND", root, (0.30, 0.30, bz/2+0.10), det.get("sband_radius", 0.16))
    cyl("IR_ANT_ROD", (-0.32, -0.30, bz/2+0.16), 0.012, 0.28, M("structure"), root, verts=8)
    # two solar wings
    wy = wg.get("offset", bx/2 + 0.02)
    for sign, ang, tag in ((1, 0, "R"), (-1, 180, "L")):
        solar_wing("IR_WING_" + tag, root, (sign*wy, 0.0), ang,
                   length=wg.get("length", 2.25), width=wg.get("width", 0.72),
                   z=wg.get("z", 0.05), tilt_deg=wg.get("tilt_deg", 0), panels=wg.get("panels", 2))
    for dx, dy in det.get("thruster_positions", ((0.35,0.0),(-0.22,0.28),(-0.22,-0.28))):
        thruster("IR_THR", root, (dx, dy, -bz/2-0.08), 0.07)
    return root

def build_geo(cfg):
    bus = cfg.get("bus", {})
    ant = cfg.get("antennas", {})
    wg = cfg.get("wings", {})
    det = cfg.get("details", {})
    bx, by, bz = bus.get("size", (2.20, 2.40, 3.00))
    root = new_sat("SAT_GEO")
    box("GEO_BUS", (0, 0, 0), (bx, by, bz), M("mli_black"), root, bevel=0.06)
    for z in (-bz / 2 + 0.05, bz / 2 - 0.05):
        box("GEO_BUS_RAIL", (0, 0, z), (bx + 0.08, by + 0.08, 0.08), M("structure"), root, bevel=0.01)
    for sx in (-1, 1):
        box("GEO_RAD", (sx * (bx / 2 + 0.01), 0, 0.10), (0.05, by - 0.50, bz - 0.70), M("radiator_white"), root, bevel=0.01)
        for z in (-0.9, -0.3, 0.3, 0.9):
            box("GEO_RAD_RIB", (sx * (bx / 2 + 0.04), 0, z), (0.02, by - 0.48, 0.03), M("structure"), root, bevel=0.002)
    box("GEO_DECK", (0, 0, bz / 2 + 0.06), (bx - 0.10, by - 0.10, 0.12), M("gold"), root, bevel=0.01)
    dishes = ant.get("reflectors", [
        {"name": "L1", "xy": (-1.30, -0.80), "radius": 1.05, "tilt": (-14, -20, 0)},
        {"name": "L2", "xy": (1.30, -0.80), "radius": 1.05, "tilt": (14, 20, 0)},
        {"name": "S1", "xy": (-1.15, 0.95), "radius": 0.62, "tilt": (-10, -30, 0)},
        {"name": "S2", "xy": (1.15, 0.95), "radius": 0.62, "tilt": (10, 30, 0)},
    ])
    for dcfg in dishes:
        name = "GEO_DISH_" + dcfg["name"]
        dx, dy = dcfg["xy"]
        r = dcfg["radius"]
        rot = tuple(math.radians(v) for v in dcfg.get("tilt", (0, 0, 0)))
        h = 0.20
        beam_between(name + "_BOOM", (dx * 0.55, dy * 0.55, bz / 2 + 0.06),
                     (dx, dy, bz / 2 + 0.06 + h * 0.4), 0.05, M("structure"), root)
        cyl(name + "_GIMBAL", (dx, dy, bz / 2 + 0.06 + h * 0.4), 0.10, 0.14, M("dark"), root, verts=20)
        cone(name + "_REF", (dx, dy, bz / 2 + 0.22 + h * 0.4), r, r * 0.06, r * 0.42,
             M("reflector"), root, rot=rot, verts=64)
        torus(name + "_RIM", (dx, dy, bz / 2 + 0.22 + h * 0.4), r * 0.98, 0.015, M("structure"), root, rot=rot)
        cyl(name + "_FEED", (dx, dy, bz / 2 + 0.39 + h * 0.4), 0.10, 0.22, M("gold"), root, verts=24)
        box(name + "_FEEDBOX", (dx, dy, bz / 2 + 0.02), (0.55, 0.35, 0.22), M("gold"), root, bevel=0.006)
    for i, (dx, dy) in enumerate(ant.get("feed_horns", ((-0.28, -0.25), (0.0, -0.25), (0.28, -0.25),
                                                        (-0.28, 0.10), (0.0, 0.10), (0.28, 0.10)))):
        cyl(f"GEO_FEEDHORN{i}", (dx, dy, bz / 2 + 0.14), 0.075, 0.30, M("gold"), root, verts=16)
    cone("GEO_APOGEE_CHAMBER", (0, 0, -bz / 2 - 0.12), 0.42, 0.22, 0.45, M("dark"), root,
         rot=(math.pi, 0, 0), verts=32)
    cone("GEO_APOGEE_NOZZLE", (0, 0, -bz / 2 - 0.52), 0.30, 0.46, 0.50, M("dark"), root,
         rot=(math.pi, 0, 0), verts=32)
    for dx, dy in det.get("sk_thrusters", ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0))):
        cyl("GEO_SK_THR", (dx * bx * 0.42, dy * by * 0.42, -bz / 2 - 0.10), 0.10, 0.22,
            M("dark"), root, verts=16, rot=(math.pi, 0, 0))
    star_tracker("GEO_ST", root, (0, 0, -bz / 2 - 0.08), rot=(math.pi, 0, 0))
    for dx, dy in ((0.55, 0.0), (-0.55, 0.0)):
        box("GEO_SUNSENSOR", (dx, dy, -bz / 2 - 0.10), (0.12, 0.10, 0.05), M("structure"), root, bevel=0.004)
    for dx, dy in ((0.95, 0.75), (-0.95, -0.75)):
        cone("GEO_TTC", (dx, dy, -bz / 2 - 0.05), 0.14, 0.10, 0.22, M("mli_white"), root,
             rot=(math.pi, 0, 0), verts=20)
    wy = wg.get("offset", by / 2 + 0.02)
    for sign, dirdeg, tag in ((1, 90, "R"), (-1, 270, "L")):
        solar_wing("GEO_WING_" + tag, root, (0.0, sign * wy), dirdeg,
                   length=wg.get("length", 11.5), width=wg.get("width", 2.0),
                   z=wg.get("z", 0.30), tilt_deg=wg.get("tilt_deg", 0),
                   panels=wg.get("panels", 5))
    for i, (ang, zc, hh) in enumerate(((45, 0.9, 0.6), (135, -0.6, 0.5), (225, 0.4, 0.6), (315, -0.9, 0.5))):
        a = math.radians(ang)
        box(f"GEO_MLI_PATCH{i}", (math.cos(a) * (bx / 2 + 0.02), math.sin(a) * (by / 2 + 0.02), zc),
            (0.03, 0.55, hh), M("gold") if i % 2 == 0 else M("radiator_white"), root, bevel=0.004, rot=(0, 0, a))
    return root


BUILDERS = {
    "optical": build_optical,
    "sar": build_sar,
    "hyperspectral": build_hyperspectral,
    "geo": build_geo,
    "ir": build_ir,
}


# ------------------------------------------------------------------ studio
def setup_studio(render_cfg):
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_EEVEE"
    try:
        sc.eevee.taa_render_samples = int(render_cfg.get("samples", 32))
    except Exception:
        pass
    rx, ry = render_cfg.get("resolution", (960, 720))
    sc.render.resolution_x = int(rx)
    sc.render.resolution_y = int(ry)
    fmt = str(render_cfg.get("format", "JPEG")).upper()
    sc.render.image_settings.file_format = "JPEG" if fmt in ("JPEG", "JPG") else "PNG"
    if fmt in ("JPEG", "JPG"):
        sc.render.image_settings.quality = int(render_cfg.get("quality", 90))
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    w = bpy.data.worlds.new("StudioWorld")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.012, 0.016, 0.024, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 1.0
    bpy.ops.mesh.primitive_plane_add(size=400, location=(0, 0, -3.2))
    floor = bpy.context.object
    floor.name = "StudioFloor"
    floor.data.materials.append(principled("StudioFloor", (0.030, 0.034, 0.042), 0.0, 0.72))

    def area(name, loc, energy, size, color, target=(0, 0, 0)):
        d = bpy.data.lights.new(name, "AREA")
        d.energy = energy
        d.size = size
        d.color = color
        o = bpy.data.objects.new(name, d)
        bpy.context.collection.objects.link(o)
        o.location = loc
        o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        return o

    area("Key", (7, -9, 11), 4200, 7, (1.0, 0.94, 0.86))
    area("Fill", (-10, -6, 6), 1500, 7, (0.55, 0.72, 1.0))
    area("Rim", (0, 10, 8), 2600, 6, (0.75, 0.86, 1.0))
    area("Top", (0, 0, 14), 900, 8, (1.0, 1.0, 1.0))
    cd = bpy.data.cameras.new("StudioCam")
    cam = bpy.data.objects.new("StudioCam", cd)
    bpy.context.collection.objects.link(cam)
    sc.camera = cam
    cd.lens = 62
    cd.sensor_width = 36
    return sc, cam, cd


def frame_model(objs):
    mn = Vector((1e9,) * 3)
    mx = Vector((-1e9,) * 3)
    allobs = []
    for ob in objs:
        allobs.append(ob)
        allobs.extend(list(ob.children_recursive))
    for ob in allobs:
        if ob.type != "MESH":
            continue
        for c in ob.bound_box:
            w = ob.matrix_world @ Vector(c)
            mn = Vector((min(mn[i], w[i]) for i in range(3)))
            mx = Vector((max(mx[i], w[i]) for i in range(3)))
    return mn, mx, (mn + mx) / 2, max((mx - mn)[i] for i in range(3))


VIEW_DIRS = {
    "hero": (0.62, -0.95, 0.45),
    "front": (0.0, -1.0, 0.06),
    "side": (1.0, 0.0, 0.06),
    "top": (0.02, 0.06, 1.0),
}


def render_views(cam, center, size, path_prefix, views=None, only=None):
    sc = bpy.context.scene
    if views is None:
        views = list(VIEW_DIRS)
    if only:
        views = [v for v in views if v in only]
    for name in views:
        dv = Vector(VIEW_DIRS[name]).normalized()
        cam.data.lens = 62 if name != "top" else 68
        dist = size * (1.55 if name != "top" else 1.55)
        cam.location = center + dv * dist
        cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = f"{path_prefix}_{name}"
        bpy.ops.render.render(write_still=True)
        print("RENDER", sc.render.filepath)


def add_ai_reference(glb_path, name):
    if not glb_path or not os.path.exists(glb_path):
        print("AI_REF missing", glb_path)
        return None
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    before = set(bpy.data.objects)
    try:
        bpy.ops.import_scene.gltf(filepath=glb_path)
    except Exception as e:
        print("AI_REF import failed", e)
        return None
    for o in [o for o in bpy.data.objects if o not in before]:
        for c in list(o.users_collection):
            if c != col:
                c.objects.unlink(o)
        if o.name not in col.objects:
            try:
                col.objects.link(o)
            except Exception:
                pass
        o.hide_render = True
        o.hide_viewport = True
    return col


def export_glb(root, path):
    for ob in bpy.data.objects:
        ob.select_set(False)
    root.select_set(True)
    for ob in root.children_recursive:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = root
    bpy.ops.export_scene.gltf(filepath=path, use_selection=True, export_format="GLB", export_yup=True)
    print("GLB", path)


def export_stl(objs, path):
    """Merged STL of all mesh parts — handy as a fixtures mesh for toys3d.meshinspect."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for ob in bpy.data.objects:
        ob.select_set(False)
    meshes = []
    for ob in objs:
        if ob.type == "MESH":
            meshes.append(ob)
        meshes.extend([c for c in ob.children_recursive if c.type == "MESH"])
    if not meshes:
        print("STL export skipped: no mesh objects")
        return
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    try:
        bpy.ops.wm.stl_export(filepath=path, export_selected_objects=True, apply_modifiers=True)
    except Exception:
        try:
            bpy.ops.export_mesh.stl(filepath=path, use_selection=True)
        except Exception as e:
            print("STL export failed", e)
            return
    print("STL", path)


# ------------------------------------------------------------------ build pipeline

def add_nadir_marker(root, cfg):
    """Explicit +Z Earth-pointing marker for every satellite model.
    The arrow points to +Z = nadir; payload boresight requirement is in cfg['earth_pointing']."""
    ep = cfg.get("earth_pointing", {})
    x, y, _ = ep.get("marker_offset", [1.2, 0.0, 0.0])
    # slim shaft + arrow head + crosshair ring at the +Z end
    cyl("NADIR_ARROW_SHAFT", (x, y, 0.48), 0.022, 0.92, MAT["nadir"], root, verts=16)
    cone("NADIR_ARROW_HEAD", (x, y, 1.02), 0.085, 0.0, 0.22, MAT["nadir"], root, verts=20)
    torus("NADIR_CROSSHAIR", (x, y, 1.14), 0.14, 0.012, MAT["nadir"], root, mseg=32)
    for s in (-1, 1):
        box("NADIR_CROSS_%d" % (s + 2), (x + s * 0.14, y, 1.14),
            (0.24, 0.008, 0.008), MAT["nadir"], root, bevel=0.0)
        box("NADIR_CROSS_Y_%d" % (s + 2), (x, y + s * 0.14, 1.14),
            (0.008, 0.24, 0.008), MAT["nadir"], root, bevel=0.0)
    return root

def build_one(name, cfg, ai_blockout="", do_render=True, only_views=None,
              export=("glb", "blend"), out_dir=DEFAULT_OUT, tag="final"):
    render_cfg = cfg.get("render", {})
    bpy.ops.wm.read_factory_settings(use_empty=True)
    build_materials()
    sc, cam, cd = setup_studio(render_cfg)
    root = BUILDERS[cfg["build"]](cfg)
    add_nadir_marker(root, cfg)
    add_ai_reference(ai_blockout, "AI_BLOCKOUT_REF")
    mn, mx, center, size = frame_model([root])
    print(f"MODEL {name} bbox", tuple(round(v, 2) for v in (mx - mn)),
          "center", tuple(round(v, 2) for v in center))
    if "glb" in export:
        export_glb(root, os.path.join(out_dir, f"sat_{name}.glb"))
    if "blend" in export:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, f"sat_{name}.blend"))
    if "stl" in export:
        export_stl([root], os.path.join(out_dir, "stl", f"sat_{name}.stl"))
    if do_render:
        views = render_cfg.get("views", ["hero", "front", "side", "top"])
        os.makedirs(os.path.join(out_dir, "renders"), exist_ok=True)
        render_views(cam, center, size, os.path.join(out_dir, "renders", f"{tag}_{name}"),
                     views=views, only=only_views)
    return root


def add_label(text, loc, size=0.55, color=(0.92, 0.94, 1.0)):
    cur = bpy.data.curves.new(type="FONT", name="Label_" + text)
    cur.body = text
    cur.size = size
    cur.align_x = "CENTER"
    ob = bpy.data.objects.new("Label_" + text, cur)
    bpy.context.collection.objects.link(ob)
    ob.location = loc
    m = bpy.data.materials.new("LabelMat_" + text)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1)
    em.inputs["Strength"].default_value = 2.2
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    ob.data.materials.append(m)
    ob.rotation_euler = (math.radians(90), 0, 0)
    return ob


def build_lineup(cfg, out_dir=DEFAULT_OUT):
    render_cfg = cfg.get("render", {})
    bpy.ops.wm.read_factory_settings(use_empty=True)
    build_materials()
    sc, cam, cd = setup_studio(render_cfg)
    sc.render.resolution_x = 1920
    sc.render.resolution_y = 1080
    specs = []
    for i, key in enumerate(["optical", "sar", "hyperspectral"]):
        specs.append((key, cfg["presets"][key], (i - 1) * 9.0, 0.0, 0, key.upper()))
    for key, pcfg, x, y, rz, label in specs:
        root = BUILDERS[pcfg["build"]](pcfg)
        root.location = (x, y, 0)
        root.rotation_euler[2] = math.radians(rz)
        bpy.context.view_layer.update()
        mn, mx, c, sz = frame_model([root])
        add_label(label, (x, y, mx.z + 1.4), 0.62)
    mn = Vector((1e9,) * 3)
    mx = Vector((-1e9,) * 3)
    for ob in bpy.data.objects:
        if ob.type != "MESH" or ob.name.startswith("StudioFloor"):
            continue
        for c in ob.bound_box:
            w = ob.matrix_world @ Vector(c)
            mn = Vector((min(mn[i], w[i]) for i in range(3)))
            mx = Vector((max(mx[i], w[i]) for i in range(3)))
    center = (mn + mx) / 2
    maxdim = max((mx - mn)[i] for i in range(3))
    cam.data.lens = 45
    fov = 2 * math.atan(cd.sensor_width / (2 * cam.data.lens))
    dist = (maxdim * 1.35) / (2 * math.tan(fov / 2))
    cam.location = center + Vector((0.0, -1.0, 0.17)).normalized() * dist
    cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = os.path.join(out_dir, "lineup_three")
    bpy.ops.render.render(write_still=True)
    print("LINEUP", sc.render.filepath)


# ------------------------------------------------------------------ CLI
def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(
        prog="build_satellites.py",
        description="Build procedural satellite proxy models (optical/sar/hyperspectral/geo).")
    ap.add_argument("--preset", default="all",
                    help="all or comma list: optical,sar,hyperspectral,geo")
    ap.add_argument("--config", default=DEFAULT_CONFIG, help="JSON config path")
    ap.add_argument("--out", default=DEFAULT_OUT, help="output directory")
    ap.add_argument("--no-render", action="store_true", help="skip renders")
    ap.add_argument("--views", default=None, help="comma list of hero,front,side,top")
    ap.add_argument("--export", default="glb,blend",
                    help="comma list of glb,blend,stl (default glb,blend)")
    ap.add_argument("--lineup", action="store_true", help="also render a 3-LEO lineup")
    ap.add_argument("--no-ai-ref", action="store_true", help="skip hidden TRELLIS blockout reference")
    return ap.parse_args(argv)


def main():
    args = parse_args()
    load_config(args.config)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    names = [n.strip() for n in args.preset.split(",") if n.strip()]
    if names == ["all"] or "all" in names:
        names = list(CFG["presets"])
    unknown = [n for n in names if n not in CFG["presets"]]
    if unknown:
        raise SystemExit(f"unknown preset(s): {unknown}; choose {list(CFG['presets'])} or all")
    only_views = None
    if args.views:
        only_views = {v.strip() for v in args.views.split(",") if v.strip()}
        bad = only_views - set(VIEW_DIRS)
        if bad:
            raise SystemExit(f"unknown views: {bad}; choose {sorted(VIEW_DIRS)}")
    export = tuple(e.strip() for e in args.export.split(",") if e.strip())
    for name in names:
        pcfg = preset_cfg(name)
        blockout = "" if args.no_ai_ref else os.path.join(TRELLIS_ASSETS, f"trellis_{name}_blockout.glb")
        build_one(name, pcfg, ai_blockout=blockout, do_render=not args.no_render,
                  only_views=only_views, export=export, out_dir=out_dir)
    if args.lineup:
        build_lineup(CFG, out_dir=out_dir)
    print("ALL DONE", "presets=", names, "out=", out_dir, "render=", not args.no_render)


if __name__ == "__main__":
    main()

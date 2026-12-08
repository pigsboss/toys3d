# -*- coding: utf-8 -*-
"""Build three-wing proxy 3D models for OPTICAL / HYPERSPECTRAL satellites (toys3d toy).

Pipeline position:
  static concept images (PPT终版_v3/配图AI/refined/sat_*.png)
    -> TRELLIS.2 image-to-3D blockout (3D卫星模型/02_trellis_glb/*.glb)
    -> THIS SCRIPT: Blender parametric reconstruction with engineering-common-sense detail
       (bus + payload + solar wings + antennas + radiators + thrusters + MLI materials)

Units: meters. Canonical frame: +Z = nadir (payload side), +X = solar-wing span for OPT/SAR,
        +Y = along-track. All dimensions are visual proxies, not CAD/contract values.

Run:  blender -b -noaudio -P build_three_satellites.py
Out:  03_blender/sat_optical.blend|.glb, sat_sar.blend|.glb, sat_hyperspectral.blend|.glb,
      three_wing_master.blend, renders in 04_renders/
"""
import bpy, math, os, sys
from mathutils import Vector, Euler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE
OUT_BLEND = os.path.join(ROOT, "out")
OUT_RENDERS = os.path.join(ROOT, "out", "renders")
GLB_DIR = os.path.join(ROOT, "assets", "trellis")
os.makedirs(OUT_BLEND, exist_ok=True); os.makedirs(OUT_RENDERS, exist_ok=True)

SOLAR_TEX = os.path.join(HERE, "assets", "solar_cells.png")

# ---------------------------------------------------------------- materials
def principled(name, color, metallic=0.0, roughness=0.4):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = roughness
    return m

def gold_polyimide_mli():
    """Kapton (gold polyimide) MLI: amber-gold, large-scale crinkle + fine wrinkle, semi-gloss."""
    m = bpy.data.materials.new("MLI_Kapton_Gold"); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    # --- large soft wrinkles (MLI blanket puffs) + medium creases + fine foil grain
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
    # colour: dark amber -> bright gold, driven by blanket-value + noise
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "B_SPLINE"
    ramp.color_ramp.elements[0].position = 0.22
    ramp.color_ramp.elements[0].color = (0.40, 0.19, 0.028, 1)
    ramp.color_ramp.elements[1].position = 0.80
    ramp.color_ramp.elements[1].color = (0.96, 0.655, 0.165, 1)
    e = ramp.color_ramp.elements.new(0.50); e.color = (0.74, 0.435, 0.075, 1)
    nt.links.new(m1.outputs["Color"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Metallic"].default_value = 0.80
    bsdf.inputs["Roughness"].default_value = 0.35
    try: bsdf.inputs["Specular IOR Level"].default_value = 0.5
    except Exception: pass
    # roughness variation from fine noise
    rr = nt.nodes.new("ShaderNodeMapRange"); rr.inputs["From Min"].default_value = 0
    rr.inputs["From Max"].default_value = 1
    rr.inputs["To Min"].default_value = 0.28; rr.inputs["To Max"].default_value = 0.42
    nt.links.new(n2.outputs["Fac"], rr.inputs["Value"])
    nt.links.new(rr.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m

def add_noise_bump(m, scale=30.0, strength=0.15):
    nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexNoise"); tex.inputs["Scale"].default_value = scale
    tex.inputs["Detail"].default_value = 4.0; tex.inputs["Roughness"].default_value = 0.6
    bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = strength
    nt.links.new(tex.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m

MAT = {}
def build_materials():
    MAT["mli_white"] = add_noise_bump(principled("MLI_White", (0.72, 0.74, 0.77), metallic=0.25, roughness=0.42), 55, 0.22)
    MAT["kapton"] = gold_polyimide_mli()
    MAT["mli_gold"]  = add_noise_bump(principled("MLI_Gold", (0.82, 0.55, 0.16), metallic=0.95, roughness=0.28), 40, 0.25)
    MAT["silver"]    = principled("Silver", (0.55, 0.58, 0.62), metallic=0.95, roughness=0.22)
    MAT["dark"]      = principled("Dark", (0.015, 0.018, 0.025), metallic=0.35, roughness=0.35)
    MAT["glass"]     = principled("Optics_Glass", (0.004, 0.010, 0.030), metallic=0.25, roughness=0.06)
    MAT["radiator"]  = principled("Radiator_Black", (0.010, 0.012, 0.016), metallic=0.05, roughness=0.72)
    MAT["radiator_white"] = add_noise_bump(principled("Radiator_White", (0.80, 0.82, 0.85), metallic=0.10, roughness=0.38), 90, 0.05)
    MAT["mli_black"] = add_noise_bump(principled("MLI_Black", (0.028, 0.026, 0.024), metallic=0.55, roughness=0.42), 45, 0.22)
    MAT["gold_tape"] = principled("Gold_Tape", (0.86, 0.60, 0.20), metallic=1.0, roughness=0.35)
    # solar cells: procedural deep-blue cell grid (stable under grazing light)
    m = bpy.data.materials.new("Solar_Cells"); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord"); brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0; brick.offset_frequency = 1
    brick.inputs["Scale"].default_value = 7.0
    brick.inputs["Mortar Size"].default_value = 0.012
    brick.inputs["Brick Width"].default_value = 0.50
    brick.inputs["Row Height"].default_value = 0.50
    brick.inputs["Color1"].default_value = (0.012, 0.038, 0.115, 1)
    brick.inputs["Color2"].default_value = (0.020, 0.055, 0.150, 1)
    brick.inputs["Mortar"].default_value = (0.42, 0.45, 0.50, 1)
    nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])
    nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Metallic"].default_value = 0.30
    bsdf.inputs["Roughness"].default_value = 0.34
    try: bsdf.inputs["Specular IOR Level"].default_value = 0.30
    except Exception: pass
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    MAT["solar"] = m
    # SAR array: tiled waveguide tiles
    m = bpy.data.materials.new("SAR_Array"); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord"); brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.inputs["Scale"].default_value = 11.0
    brick.inputs["Mortar Size"].default_value = 0.014
    brick.inputs["Brick Width"].default_value = 0.5
    brick.inputs["Row Height"].default_value = 0.5
    brick.inputs["Color1"].default_value = (0.115, 0.130, 0.150, 1)
    brick.inputs["Color2"].default_value = (0.145, 0.160, 0.180, 1)
    brick.inputs["Mortar"].default_value = (0.48, 0.50, 0.53, 1)
    nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])
    nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Metallic"].default_value = 0.55; bsdf.inputs["Roughness"].default_value = 0.38
    try: bsdf.inputs["Specular IOR Level"].default_value = 0.25
    except Exception: pass
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    MAT["sar"] = m

# ---------------------------------------------------------------- primitives
def _finish(ob, name, parent, mat):
    ob.name = name
    if parent: ob.parent = parent
    if mat: ob.data.materials.append(mat)
    return ob

def box(name, loc, size, mat, parent, bevel=0.02, rot=(0,0,0)):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0,0,0))
    ob = bpy.context.object
    ob.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    ob.location = loc; ob.rotation_euler = rot
    if bevel > 0:
        md = ob.modifiers.new("Bevel", "BEVEL"); md.width = bevel; md.segments = 2
    return _finish(ob, name, parent, mat)

def cyl(name, loc, radius, depth, mat, parent, verts=32, rot=(0,0,0)):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth, location=loc, rotation=rot)
    return _finish(bpy.context.object, name, parent, mat)

def cone(name, loc, r1, r2, depth, mat, parent, rot=(0,0,0), verts=48):
    bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=r1, radius2=r2, depth=depth, location=loc, rotation=rot)
    return _finish(bpy.context.object, name, parent, mat)

def torus(name, loc, major, minor, mat, parent, rot=(0,0,0), mseg=64):
    bpy.ops.mesh.primitive_torus_add(major_radius=major, minor_radius=minor, major_segments=mseg, minor_segments=12, location=loc, rotation=rot)
    return _finish(bpy.context.object, name, parent, mat)

def sphere(name, loc, radius, mat, parent, segs=32, rings=16):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=loc, segments=segs, ring_count=rings)
    return _finish(bpy.context.object, name, parent, mat)

def beam_between(name, p1, p2, radius, mat, parent, verts=12):
    p1, p2 = Vector(p1), Vector(p2)
    d = p2 - p1; L = d.length
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=L, location=(p1+p2)/2)
    ob = bpy.context.object
    ob.rotation_euler = d.to_track_quat('Z','Y').to_euler()
    return _finish(ob, name, parent, mat)

def solar_wing(prefix, parent, root_xy, direction_deg, length=3.6, width=1.0, z=0.0, tilt_deg=0.0, panels=2):
    """Clean two-section deployable wing: yoke + N panels + frames + end bar (no tilt by default)."""
    a = math.radians(direction_deg)
    d = Vector((math.cos(a), math.sin(a), 0.0))
    p = Vector((-d.y, d.x, 0.0))
    origin = Vector((root_xy[0], root_xy[1], z))
    yoke_len = 0.50
    yoke_end = origin + d*yoke_len
    beam_between(prefix+"_YOKE", origin, yoke_end, 0.035, MAT["silver"], parent)
    cyl(prefix+"_HINGE", origin, 0.075, 0.22, MAT["silver"], parent, verts=20, rot=(0, math.pi/2, 0)).rotation_euler[2] = a
    panel_len = length/panels
    tilt = math.radians(tilt_deg)
    for i in range(panels):
        c = yoke_end + d*(panel_len*(i+0.5) + 0.025*i)
        w = box(f"{prefix}_PANEL{i}", c, (panel_len-0.04, width, 0.030), MAT["solar"], parent, bevel=0.006)
        w.rotation_euler[2] = a
        if abs(d.x) >= abs(d.y):
            w.rotation_euler[1] = tilt * (1 if d.x > 0 else -1)
        else:
            w.rotation_euler[0] = -tilt * (1 if d.y > 0 else -1)
        for s_ in (-1, 1):
            off = p*(s_*width/2)
            f = box(f"{prefix}_FRAME{i}_{s_}", c+off, (panel_len, 0.030, 0.042), MAT["silver"], parent, bevel=0.002)
            f.rotation_euler[2] = a
            if abs(d.x) >= abs(d.y):
                f.rotation_euler[1] = tilt * (1 if d.x > 0 else -1)
            else:
                f.rotation_euler[0] = -tilt * (1 if d.y > 0 else -1)
    # end bar + tip
    endc = yoke_end + d*(length + 0.03)
    eb = box(prefix+"_END_BAR", endc, (0.06, width+0.10, 0.06), MAT["silver"], parent, bevel=0.004)
    eb.rotation_euler[2] = a
    return endc


def edge_hinge_wing(prefix, parent, edge_xy, direction_deg, length=3.2, width=1.0, z=0.0, panels=2):
    """Solar wing on a side-edge hinge: a fixed rail + vertical hinge pin + rotating root spar.
    The wing root is attached along the bus edge by a two-plate clevis; it rotates about ONE axis (Z).
    No single-rod/SADA linkage from the bus centre."""
    a = math.radians(direction_deg)
    d = Vector((math.cos(a), math.sin(a), 0.0))
    p = Vector((-d.y, d.x, 0.0))
    origin = Vector((edge_xy[0], edge_xy[1], z))
    # fixed hinge rail along the bus side edge (vertical, part of bus)
    rail = box(prefix + "_EDGE_RAIL", origin, (0.12, 0.075, 0.95), MAT["silver"], parent, bevel=0.01)
    rail.rotation_euler[2] = a
    # fixed lugs and hinge pin: pin axis is vertical (Z), ONE rotational DOF
    for s in (-1, 0, 1):
        lug = box(prefix + "_LUG_%d" % (s + 2), origin + Vector((0, 0, s * 0.28)),
                  (0.16, 0.14, 0.11), MAT["mli_gold"], parent, bevel=0.008)
        lug.rotation_euler[2] = a
    shaft = cyl(prefix + "_HINGE_PIN", origin, 0.045, 0.86, MAT["silver"], parent, verts=24)
    # rotating root spar runs parallel to the edge; connected to the pin by two clevis plates
    spar = box(prefix + "_ROOT_SPAR", origin + d * 0.115, (0.075, 0.10, 0.82),
               MAT["mli_gold"], parent, bevel=0.006)
    spar.rotation_euler[2] = a
    for s in (-1, 1):
        clevis = box(prefix + "_CLEVIS_%d" % (s + 2), origin + d * 0.085 + Vector((0, 0, s * 0.17)),
                     (0.22, 0.12, 0.06), MAT["silver"], parent, bevel=0.004)
        clevis.rotation_euler[2] = a
    # two parallel root arms (a fork), not a single rod
    root_end = origin + d * 0.40
    for s in (-1, 1):
        arm = box(prefix + "_ROOT_ARM_%d" % (s + 2), (origin + root_end) / 2 + Vector((0, 0, s * 0.095)),
                  (0.36, 0.060, 0.060), MAT["silver"], parent, bevel=0.004)
        arm.rotation_euler[2] = a
    # panel root bar: connects the two fork arms and stiffens the wing root (hinge line)
    prb = box(prefix + "_PANEL_ROOT_BAR", root_end + d * 0.02, (0.08, width + 0.06, 0.09),
              MAT["silver"], parent, bevel=0.004)
    prb.rotation_euler[2] = a
    panel_len = length / panels
    for i in range(panels):
        c = root_end + d * (panel_len * (i + 0.5) + 0.02 * i)
        w = box(f"{prefix}_PANEL{i}", c, (panel_len - 0.04, width, 0.030), MAT["solar"], parent, bevel=0.006)
        w.rotation_euler[2] = a
        for s_ in (-1, 1):
            off = p * (s_ * width / 2)
            f = box(f"{prefix}_FRAME{i}_{s_}", c + off, (panel_len, 0.030, 0.042),
                    MAT["silver"], parent, bevel=0.002)
            f.rotation_euler[2] = a
    endc = root_end + d * (length + 0.03)
    eb = box(prefix + "_END_BAR", endc, (0.06, width + 0.10, 0.06), MAT["silver"], parent, bevel=0.004)
    eb.rotation_euler[2] = a
    return endc


def bottom_edge_hinge_wing(prefix, parent, bus_radius, bus_height, face_deg, length=2.8, width=0.95, panels=2):
    """Wing hinged on the bottom-side edge of a hexagonal bus.
    Hinge line is the bottom edge of one side face (tangent direction), not a side-face point.
    Fixed rail + lugs + hinge pin along that bottom edge; wing rotates about that single horizontal axis."""
    a = math.radians(face_deg)
    rad = Vector((math.cos(a), math.sin(a), 0.0))
    tang = Vector((-math.sin(a), math.cos(a), 0.0))
    flat = bus_radius * math.cos(math.radians(30))  # apothem of hex bus
    z = -bus_height / 2.0 + 0.02
    center = rad * flat + Vector((0, 0, z))
    # fixed rail along bottom-side edge (tangent)
    rail = box(prefix + "_BOTTOM_RAIL", center, (0.10, 0.86, 0.08), MAT["silver"], parent, bevel=0.008)
    rail.rotation_euler[2] = a
    # fixed lugs along the edge
    for s in (-1, 0, 1):
        lug = box(prefix + "_BOTTOM_LUG_%d" % (s + 2), center + tang * (s * 0.29),
                  (0.15, 0.13, 0.14), MAT["mli_gold"], parent, bevel=0.006)
        lug.rotation_euler[2] = a
    # hinge pin runs along the bottom edge (tangent); ONE rotational axis
    p1 = center - tang * 0.40; p2 = center + tang * 0.40
    beam_between(prefix + "_BOTTOM_HINGE_PIN", p1, p2, 0.042, MAT["silver"], parent)
    # rotating wing root spar, also along the edge
    rspar = box(prefix + "_BOTTOM_ROOT_SPAR", center + rad * 0.11, (0.09, 0.90, 0.09),
                MAT["mli_gold"], parent, bevel=0.006)
    rspar.rotation_euler[2] = a
    for s in (-1, 1):
        clevis = box(prefix + "_BOTTOM_CLEVIS_%d" % (s + 2),
                     center + rad * 0.08 + tang * (s * 0.23),
                     (0.18, 0.10, 0.08), MAT["silver"], parent, bevel=0.004)
        clevis.rotation_euler[2] = a
    # two radial root arms from hinge edge to panel root
    root_end = center + rad * 0.36
    for s in (-1, 1):
        arm = box(prefix + "_BOTTOM_ROOT_ARM_%d" % (s + 2),
                  (center + root_end) / 2 + tang * (s * 0.23),
                  (0.28, 0.055, 0.055), MAT["silver"], parent, bevel=0.004)
        arm.rotation_euler[2] = a
    # panel root bar along edge
    prb = box(prefix + "_BOTTOM_PANEL_ROOT_BAR", root_end + rad * 0.02,
              (0.07, width + 0.08, 0.08), MAT["silver"], parent, bevel=0.004)
    prb.rotation_euler[2] = a
    panel_len = length / panels
    for i in range(panels):
        c = root_end + rad * (panel_len * (i + 0.5) + 0.02 * i)
        w = box(f"{prefix}_PANEL{i}", c, (panel_len - 0.04, width, 0.030), MAT["solar"], parent, bevel=0.006)
        w.rotation_euler[2] = a
        for s_ in (-1, 1):
            f = box(f"{prefix}_FRAME{i}_{s_}", c + tang * (s_ * width / 2),
                    (panel_len, 0.030, 0.042), MAT["silver"], parent, bevel=0.002)
            f.rotation_euler[2] = a
    endc = root_end + rad * (length + 0.03)
    eb = box(prefix + "_END_BAR", endc, (0.06, width + 0.10, 0.06), MAT["silver"], parent, bevel=0.004)
    eb.rotation_euler[2] = a
    return endc

def star_tracker(prefix, parent, loc, rot=(0,0,0)):
    cyl(prefix+"_BODY", loc, 0.075, 0.20, MAT["dark"], parent, verts=20, rot=rot)
    cyl(prefix+"_HOOD", (loc[0], loc[1], loc[2]+0.13), 0.085, 0.10, MAT["silver"], parent, verts=20, rot=rot)

def thruster(prefix, parent, loc, size=0.10):
    cone(prefix, loc, size, size*0.45, size*1.4, MAT["dark"], parent, rot=(math.pi,0,0), verts=20)

def dish(prefix, parent, loc, r=0.28, rot=(0,0,0)):
    bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=r, radius2=r*0.12, depth=r*0.18, location=loc, rotation=rot)
    ob = bpy.context.object; ob.data.materials.append(MAT["mli_white"]); ob.parent = parent; ob.name = prefix+"_DISH"
    torus(prefix+"_RIM", loc, r, 0.012, MAT["gold_tape"], parent, rot=rot)
    off = Vector((0,0,r*0.55)); off.rotate(Euler(rot))
    cyl(prefix+"_FEED", Vector(loc)+off, 0.018, r*0.8, MAT["silver"], parent, verts=8, rot=rot)

# ---------------------------------------------------------------- satellite builders
def new_sat(name):
    e = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(e)
    return e

def build_optical():
    """Hexagonal bus + big optical aperture + 2 deployable wings (Beijing-3 class proxy)."""
    root = new_sat("SAT_OPTICAL")
    # bus: hexagonal prism
    b = cyl("OPT_BUS", (0,0,0), 1.05, 2.30, MAT["kapton"], root, verts=6)
    b.rotation_euler[2] = math.radians(30)
    for z in (-1.15, 1.15):
        r = cyl("OPT_RIM", (0,0,z), 1.07, 0.06, MAT["silver"], root, verts=6)
        r.rotation_euler[2] = math.radians(30)
        g = cyl("OPT_RIM_GOLD", (0,0,z*0.92), 1.075, 0.05, MAT["mli_gold"], root, verts=6)
        g.rotation_euler[2] = math.radians(30)
    # optical payload: baffle + aperture on +Z
    cyl("OPT_BAFFLE", (0,0,1.50), 0.56, 0.90, MAT["kapton"], root, verts=64)
    for i, zz in enumerate((1.22, 1.42, 1.62, 1.82)):
        torus(f"OPT_BAFFLE_RING{i}", (0,0,zz), 0.56-0.015*i, 0.020, MAT["mli_gold"], root)
    torus("OPT_APERTURE_RIM", (0,0,1.94), 0.52, 0.032, MAT["mli_gold"], root)
    cyl("OPT_APERTURE_TUBE", (0,0,1.93), 0.51, 0.05, MAT["silver"], root, verts=64)
    cyl("OPT_MIRROR", (0,0,1.90), 0.48, 0.025, MAT["glass"], root, verts=64)
    cyl("OPT_INNER_DARK", (0,0,1.50), 0.505, 1.0, MAT["dark"], root, verts=64)
    for k, ang in enumerate((0, 120, 240)):
        a = math.radians(ang)
        beam_between(f"OPT_SUNSHADE_STRUT{k}", (math.cos(a)*0.60, math.sin(a)*0.60, 1.15),
                     (math.cos(a)*0.60, math.sin(a)*0.60, 1.95), 0.018, MAT["silver"], root)
    sphere("OPT_SECONDARY", (0,0,1.80), 0.085, MAT["dark"], root)
    # spider vanes
    for ang in (0, 90, 180, 270):
        a = math.radians(ang)
        box("OPT_VANE", (math.cos(a)*0.26, math.sin(a)*0.26, 1.865), (0.48, 0.012, 0.012), MAT["dark"], root,
            bevel=0.0, rot=(0,0,a))
    cyl("OPT_APERTURE_BASE_RING", (0,0,1.08), 0.66, 0.06, MAT["mli_gold"], root, verts=64)
    # top deck equipment
    cyl("OPT_TOP_DECK", (0,0,-1.18), 0.95, 0.10, MAT["mli_gold"], root, verts=6).rotation_euler[2] = math.radians(30)
    for i, ang in enumerate((20, 140, 260)):
        a = math.radians(ang)
        star_tracker(f"OPT_ST{i}", root, (math.cos(a)*0.70, math.sin(a)*0.70, -1.24))
    # antennas
    dish("OPT_SBAND", root, (0.85, 0.35, -1.28), 0.22)
    cyl("OPT_ANT_ROD", (0.55,-0.65,-1.30), 0.015, 0.45, MAT["silver"], root, verts=8)
    # side radiators + equipment boxes
    for ang in (90, 210, 330):
        a = math.radians(ang)
        box("OPT_RADIATOR", (math.cos(a)*1.02, math.sin(a)*1.02, 0.25), (0.06, 0.55, 1.25), MAT["radiator"], root,
            bevel=0.01, rot=(0,0,a))
    for ang in (150, 270, 30):
        a = math.radians(ang)
        box("OPT_EQ_BOX", (math.cos(a)*1.00, math.sin(a)*1.00, -0.55), (0.10, 0.30, 0.45), MAT["mli_gold"], root,
            bevel=0.008, rot=(0,0,a))
    # MLI patchwork seams (break up flat surfaces)
    for i, (ang, zc, h) in enumerate(((0, 0.55, 0.55), (60, -0.35, 0.45), (120, 0.25, 0.35),
                                     (180, -0.15, 0.50), (240, 0.45, 0.40), (300, -0.55, 0.30))):
        a = math.radians(ang)
        box(f"OPT_MLI_PATCH{i}", (math.cos(a)*1.03, math.sin(a)*1.03, zc), (0.03, 0.38, h),
            MAT["mli_gold"] if i % 3 == 0 else MAT["kapton"], root, bevel=0.004, rot=(0,0,a))
    # thrusters under the bus
    for dx, dy in ((0.45,0.0),(-0.30,0.35),(-0.30,-0.35)):
        thruster("OPT_THR", root, (dx, dy, -1.32), 0.12)
    # THREE solar wings on BOTTOM-SIDE edges of the hex bus, 120 deg apart
    for i, ang in enumerate((30, 150, 270)):
        bottom_edge_hinge_wing(f"OPT_WING{i}", root, bus_radius=1.05, bus_height=2.30, face_deg=ang,
                               length=2.9, width=1.02, panels=2)
    return root

def build_sar():
    """Elongated box bus + large deployable planar SAR array on +Z + 2 wings."""
    root = new_sat("SAT_SAR")
    box("SAR_BUS", (0,0,0), (1.9, 1.9, 2.7), MAT["kapton"], root, bevel=0.05)
    box("SAR_BUS_GOLD", (0,0,0.2), (1.94, 1.94, 0.5), MAT["mli_gold"], root, bevel=0.02)
    for z in (-1.36, 1.36):
        box("SAR_BUS_RAIL", (0,0,z), (1.98, 0.12, 0.08), MAT["silver"], root, bevel=0.01)
    # SAR planar array on +Z, supported by struts
    az = 1.95
    box("SAR_ARRAY", (0,0,az), (3.9, 2.6, 0.12), MAT["sar"], root, bevel=0.015)
    # array frame
    for x in (-2.0, 2.0):
        box("SAR_FRAME_X", (x,0,az), (0.10, 2.72, 0.16), MAT["silver"], root, bevel=0.01)
    for y in (-1.33, 1.33):
        box("SAR_FRAME_Y", (0,y,az), (4.02, 0.10, 0.16), MAT["silver"], root, bevel=0.01)
    # subpanel ribs
    for x in (-1.0, 0.0, 1.0):
        box("SAR_RIB", (x,0,az+0.055), (0.045, 2.58, 0.045), MAT["silver"], root, bevel=0.003)
    # deployment struts
    for sx in (-1,1):
        for sy in (-1,1):
            beam_between("SAR_STRUT", (sx*0.75, sy*0.65, 1.30), (sx*1.65, sy*1.10, az-0.1), 0.045, MAT["silver"], root)
    beam_between("SAR_BOOM", (0,0,1.30), (0,0,az-0.12), 0.075, MAT["silver"], root)
    # SAR electronics / waveguide
    for x in (-0.55, 0.55):
        box("SAR_ELEC", (x, 0.97, -0.30), (0.55, 0.10, 1.00), MAT["mli_gold"], root, bevel=0.008)
    # radiator on -Y side
    box("SAR_RADIATOR", (0,-1.00,0.1), (1.5, 0.06, 1.6), MAT["radiator"], root, bevel=0.01)
    # star trackers, antenna
    for i, (dx,dy) in enumerate(((-0.65,-0.65), (0.65,-0.65))):
        star_tracker(f"SAR_ST{i}", root, (dx, dy, 1.43))
    dish("SAR_SBAND", root, (0.55, 0.75, 1.48), 0.24)
    cyl("SAR_ANT_ROD", (-0.55, 0.75, 1.50), 0.015, 0.5, MAT["silver"], root, verts=8)
    # MLI patchwork + handrails
    for i, (zc, h) in enumerate(((0.55, 0.55), (-0.25, 0.45), (-0.85, 0.35))):
        for sx in (-1, 1):
            box("SAR_MLI_PATCH", (sx*0.97, 0.55 if i%2==0 else -0.55, zc), (0.03, 0.55, h),
                MAT["mli_gold"] if i % 2 == 0 else MAT["kapton"], root, bevel=0.004)
    for zc in (-0.9, -0.4):
        beam_between("SAR_HANDRAIL", (-0.75, 0.99, zc), (0.75, 0.99, zc), 0.012, MAT["silver"], root)
    # thrusters
    for dx, dy in ((0.55,0.0),(-0.35,0.55),(-0.35,-0.55)):
        thruster("SAR_THR", root, (dx, dy, -1.45), 0.12)
    # solar wings along +/-Y (perpendicular to SAR array)
    solar_wing("SAR_WING_R", root, (0.0, 0.95), 90, length=3.6, width=1.15, z=0.1, tilt_deg=0, panels=2)
    solar_wing("SAR_WING_L", root, (0.0, -0.95), 270, length=3.6, width=1.15, z=0.1, tilt_deg=0, panels=2)
    return root

def build_hyperspectral():
    """Compact HEXAGONAL bus + small spectrometer telescope + cryo radiator + 3 bottom-edge wings."""
    root = new_sat("SAT_HYPERSPECTRAL")
    # hexagonal bus, same family as optical but compact
    hb = cyl("HYP_BUS", (0, 0, 0), 0.92, 1.75, MAT["kapton"], root, verts=6)
    hb.rotation_euler[2] = math.radians(30)
    for z in (-0.875, 0.875):
        r = cyl("HYP_BUS_RIM", (0, 0, z), 0.94, 0.06, MAT["silver"], root, verts=6)
        r.rotation_euler[2] = math.radians(30)
        g = cyl("HYP_BUS_RIM_GOLD", (0, 0, z * 0.97), 0.945, 0.045, MAT["mli_gold"], root, verts=6)
        g.rotation_euler[2] = math.radians(30)
    # gold band / MLI around upper side
    band = cyl("HYP_GOLD_BAND", (0, 0, 0.42), 0.935, 0.35, MAT["mli_gold"], root, verts=6)
    band.rotation_euler[2] = math.radians(30)
    # top deck
    cyl("HYP_TOP_DECK", (0, 0, 0.905), 0.82, 0.08, MAT["mli_gold"], root, verts=6).rotation_euler[2] = math.radians(30)
    # spectrometer telescope on +Z, slightly +Y
    cyl("HYP_TEL", (0.0, 0.18, 1.22), 0.30, 0.62, MAT["kapton"], root, verts=48)
    for i, zz in enumerate((0.98, 1.16, 1.34, 1.50)):
        torus(f"HYP_BAFFLE_RING{i}", (0.0, 0.18, zz), 0.30 - 0.012*i, 0.016, MAT["mli_gold"], root)
    torus("HYP_APERTURE_RIM", (0.0, 0.18, 1.57), 0.27, 0.024, MAT["mli_gold"], root)
    cyl("HYP_WINDOW", (0.0, 0.18, 1.55), 0.25, 0.022, MAT["glass"], root, verts=48)
    for ang in (0, 90, 180, 270):
        aa = math.radians(ang)
        box("HYP_TEL_VANE", (math.cos(aa)*0.13, 0.18 + math.sin(aa)*0.13, 1.50),
            (0.25, 0.010, 0.010), MAT["dark"], root, bevel=0.0, rot=(0, 0, aa))
    box("HYP_CAL", (0.0, -0.18, 1.00), (0.30, 0.20, 0.16), MAT["mli_gold"], root, bevel=0.008)
    # cryo radiator on -Y face
    box("HYP_CRYO_RAD", (0.0, -0.79, 0.0), (0.90, 0.06, 0.92), MAT["radiator"], root, bevel=0.01)
    for z in (-0.30, 0.0, 0.30):
        box("HYP_RAD_RIB", (0.0, -0.83, z), (0.92, 0.02, 0.03), MAT["silver"], root, bevel=0.002)
    # side electronics on hex faces
    for ang, z in ((60, -0.35), (180, -0.10), (300, -0.52)):
        aa = math.radians(ang)
        box("HYP_EQ", (math.cos(aa)*0.80, math.sin(aa)*0.80, z), (0.10, 0.28, 0.48),
            MAT["mli_gold"], root, bevel=0.008, rot=(0, 0, aa))
    # top deck equipment
    star_tracker("HYP_ST0", root, (-0.42, 0.30, 0.98))
    star_tracker("HYP_ST1", root, (0.42, -0.20, 0.98))
    dish("HYP_SBAND", root, (-0.42, -0.32, 1.00), 0.18)
    cyl("HYP_ANT_ROD", (0.35, 0.36, 1.02), 0.012, 0.30, MAT["silver"], root, verts=8)
    # MLI patches on side
    for i, (ang, zc, h) in enumerate(((30, 0.25, 0.36), (110, -0.20, 0.32), (200, 0.10, 0.30), (300, -0.35, 0.28))):
        aa = math.radians(ang)
        box(f"HYP_MLI_PATCH{i}", (math.cos(aa)*0.80, math.sin(aa)*0.80, zc), (0.03, 0.24, h),
            MAT["mli_gold"] if i % 2 == 0 else MAT["kapton"], root, bevel=0.004, rot=(0, 0, aa))
    # thrusters
    for dx, dy in ((0.30, 0.0), (-0.20, 0.24), (-0.20, -0.24)):
        thruster("HYP_THR", root, (dx, dy, -0.96), 0.08)
    # THREE bottom-side edge hinges, 120 deg apart
    for i, ang in enumerate((30, 150, 270)):
        bottom_edge_hinge_wing(f"HYP_WING{i}", root, bus_radius=0.92, bus_height=1.75, face_deg=ang,
                               length=2.15, width=0.86, panels=2)
    return root

def build_geo():
    """GEO high-throughput communication satellite, DFH-4E / ChinaSat-26 class reference.
    Boxy bus + 4 reflector antennas on Earth-facing (+Z) deck + 2 long multi-panel wings along +/-Y
    + apogee engine / thrusters on anti-Earth (-Z) side. Visual proxy, not CAD."""
    root = new_sat("SAT_GEO")
    # bus: DFH-4E class box (approx 2.2 x 2.4 x 3.0 m)
    box("GEO_BUS", (0,0,0), (2.20, 2.40, 3.00), MAT["mli_black"], root, bevel=0.06)
    for z in (-1.45, 1.45):
        box("GEO_BUS_RAIL", (0,0,z), (2.28, 2.48, 0.08), MAT["silver"], root, bevel=0.01)
    # white thermal radiators on +/-X faces
    for sx in (-1,1):
        box("GEO_RAD", (sx*1.12, 0, 0.10), (0.05, 1.90, 2.30), MAT["radiator_white"], root, bevel=0.01)
        for z in (-0.9, -0.3, 0.3, 0.9):
            box("GEO_RAD_RIB", (sx*1.15, 0, z), (0.02, 1.92, 0.03), MAT["silver"], root, bevel=0.002)
    # Earth-facing antenna deck (+Z)
    box("GEO_DECK", (0,0,1.56), (2.10, 2.30, 0.12), MAT["mli_gold"], root, bevel=0.01)
    # antenna farm: 2 large Ka multi-beam reflectors + 2 smaller steerable
    dishes = [
        ("GEO_DISH_L1", (-1.30, -0.80), 1.05, 0.20, (-14, -20, 0)),
        ("GEO_DISH_L2", ( 1.30, -0.80), 1.05, 0.20, ( 14,  20, 0)),
        ("GEO_DISH_S1", (-1.15,  0.95), 0.62, 0.16, (-10, -30, 0)),
        ("GEO_DISH_S2", ( 1.15,  0.95), 0.62, 0.16, ( 10,  30, 0)),
    ]
    for name, (dx, dy), r, h, rot in dishes:
        # support boom + gimbal
        beam_between(name+"_BOOM", (dx*0.55, dy*0.55, 1.60), (dx, dy, 1.62+h*0.4), 0.05, MAT["silver"], root)
        cyl(name+"_GIMBAL", (dx, dy, 1.62+h*0.4), 0.10, 0.14, MAT["dark"], root, verts=20)
        # reflector: shallow cone opening toward +Z (Earth), slight tilt
        cone(name+"_REF", (dx, dy, 1.78+h*0.4), r, r*0.06, r*0.42, MAT["mli_white"], root,
             rot=(math.radians(rot[0]), math.radians(rot[1]), 0), verts=64)
        torus(name+"_RIM", (dx, dy, 1.78+h*0.4), r*0.98, 0.015, MAT["silver"], root,
              rot=(math.radians(rot[0]), math.radians(rot[1]), 0))
        cyl(name+"_FEED", (dx, dy, 1.95+h*0.4), 0.10, 0.22, MAT["mli_gold"], root, verts=24)
        # feed array box behind reflector
        box(name+"_FEEDBOX", (dx, dy, 1.52), (0.55, 0.35, 0.22), MAT["mli_gold"], root, bevel=0.006)
    # Ka multi-beam feed cluster in the middle of deck
    for i, (dx, dy) in enumerate(((-0.28,-0.25),(0.0,-0.25),(0.28,-0.25),(-0.28,0.10),(0.0,0.10),(0.28,0.10))):
        cyl(f"GEO_FEEDHORN{i}", (dx, dy, 1.70), 0.075, 0.30, MAT["mli_gold"], root, verts=16)
    # anti-Earth side: apogee engine + station-keeping thrusters + TT&C
    cone("GEO_APOGEE_CHAMBER", (0,0,-1.62), 0.42, 0.22, 0.45, MAT["dark"], root, rot=(math.pi,0,0), verts=32)
    cone("GEO_APOGEE_NOZZLE", (0,0,-2.02), 0.30, 0.46, 0.50, MAT["dark"], root, rot=(math.pi,0,0), verts=32)
    for dx, dy in ((1.0,1.0),(-1.0,1.0),(1.0,-1.0),(-1.0,-1.0)):
        cyl("GEO_SK_THR", (dx*0.92, dy*0.92, -1.60), 0.10, 0.22, MAT["dark"], root, verts=16, rot=(math.pi,0,0))
    # star trackers + sun sensors on anti-Earth deck
    for dx, dy in ((0.0, 0.0),):
        star_tracker("GEO_ST", root, (dx, dy, -1.58), rot=(math.pi, 0, 0))
    for dx, dy in ((0.55,0.0),(-0.55,0.0)):
        box("GEO_SUNSENSOR", (dx, dy, -1.58), (0.12, 0.10, 0.05), MAT["silver"], root, bevel=0.004)
    # S-band TT&C horns
    for dx, dy in ((0.95,0.75),(-0.95,-0.75)):
        cone("GEO_TTC", (dx, dy, -1.55), 0.14, 0.10, 0.22, MAT["mli_white"], root, rot=(math.pi,0,0), verts=20)
    # long solar wings (5 panels each) along +/-Y
    solar_wing("GEO_WING_R", root, (0.0, 1.22), 90, length=11.5, width=2.0, z=0.30, tilt_deg=0, panels=5)
    solar_wing("GEO_WING_L", root, (0.0, -1.22), 270, length=11.5, width=2.0, z=0.30, tilt_deg=0, panels=5)
    # MLI patchwork on bus
    for i, (ang, zc, h) in enumerate(((45, 0.9, 0.6), (135, -0.6, 0.5), (225, 0.4, 0.6), (315, -0.9, 0.5))):
        a = math.radians(ang)
        box(f"GEO_MLI_PATCH{i}", (math.cos(a)*1.13, math.sin(a)*1.23, zc), (0.03, 0.55, h),
            MAT["mli_gold"] if i % 2 == 0 else MAT["radiator_white"], root, bevel=0.004, rot=(0,0,a))
    return root

# ---------------------------------------------------------------- studio
def setup_studio():
    sc = bpy.context.scene
    try:
        sc.render.engine = "BLENDER_EEVEE_NEXT"
    except TypeError:
        sc.render.engine = "BLENDER_EEVEE"
    try: sc.eevee.taa_render_samples = 64
    except Exception: pass
    sc.render.resolution_x = 1200; sc.render.resolution_y = 900
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 90
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    w = bpy.data.worlds.new("StudioWorld"); sc.world = w; w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.012, 0.016, 0.024, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 1.0
    bpy.ops.mesh.primitive_plane_add(size=400, location=(0,0,-3.2))
    floor = bpy.context.object; floor.name = "StudioFloor"
    fm = principled("StudioFloor", (0.030, 0.034, 0.042), metallic=0.0, roughness=0.72)
    floor.data.materials.append(fm)
    def area(name, loc, energy, size, color, target=(0,0,0)):
        d = bpy.data.lights.new(name, "AREA"); d.energy = energy; d.size = size; d.color = color
        o = bpy.data.objects.new(name, d); bpy.context.collection.objects.link(o); o.location = loc
        o.rotation_euler = (Vector(target)-Vector(loc)).to_track_quat("-Z","Y").to_euler()
        return o
    area("Key", (7,-9,11), 4200, 7, (1.0,0.94,0.86))
    area("Fill", (-10,-6,6), 1500, 7, (0.55,0.72,1.0))
    area("Rim", (0,10,8), 2600, 6, (0.75,0.86,1.0))
    area("Top", (0,0,14), 900, 8, (1.0,1.0,1.0))
    cd = bpy.data.cameras.new("StudioCam"); cam = bpy.data.objects.new("StudioCam", cd)
    bpy.context.collection.objects.link(cam); sc.camera = cam
    cd.lens = 70; cd.sensor_width = 36
    return sc, cam, cd

def frame_model(objs):
    mn = Vector((1e9,)*3); mx = Vector((-1e9,)*3)
    allobs = []
    for ob in objs:
        allobs.append(ob)
        allobs.extend(list(ob.children_recursive))
    for ob in allobs:
        if ob.type != "MESH": continue
        for c in ob.bound_box:
            w = ob.matrix_world @ Vector(c)
            mn = Vector((min(mn[i], w[i]) for i in range(3)))
            mx = Vector((max(mx[i], w[i]) for i in range(3)))
    return mn, mx, (mn+mx)/2, max((mx-mn)[i] for i in range(3))

def render_views(cam, center, size, path_prefix, views=None, only=None):
    sc = bpy.context.scene
    if views is None:
        views = [("hero", (0.62,-0.95,0.45)), ("front", (0.0,-1.0,0.06)),
                 ("side", (1.0,0.0,0.06)), ("top", (0.02,0.06,1.0))]
    if only:
        views = [v for v in views if v[0] in only]
    for name, d in views:
        dv = Vector(d).normalized()
        cd = cam.data
        cd.lens = 62 if name != "top" else 68
        dist = size * (1.55 if name != "top" else 1.55)
        cam.location = center + dv*dist
        cam.rotation_euler = (center-cam.location).to_track_quat("-Z","Y").to_euler()
        sc.render.filepath = f"{path_prefix}_{name}.jpg"
        bpy.ops.render.render(write_still=True)
        print("RENDER", sc.render.filepath)

def add_ai_reference(glb_path, name):
    """Import TRELLIS blockout into a hidden reference collection (documented in .blend)."""
    if not os.path.exists(glb_path):
        print("AI_REF missing", glb_path); return None
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    before = set(bpy.data.objects)
    try:
        bpy.ops.import_scene.gltf(filepath=glb_path)
    except Exception as e:
        print("AI_REF import failed", e); return None
    new = [o for o in bpy.data.objects if o not in before]
    for o in new:
        for c in list(o.users_collection):
            if c != col: c.objects.unlink(o)
        if o.name not in col.objects: 
            try: col.objects.link(o)
            except Exception: pass
    for o in new:
        o.hide_render = True; o.hide_viewport = True
    return col

def export_glb(root, path):
    for ob in bpy.data.objects: ob.select_set(False)
    root.select_set(True)
    for ob in root.children_recursive: ob.select_set(True)
    bpy.context.view_layer.objects.active = root
    bpy.ops.export_scene.gltf(filepath=path, use_selection=True, export_format="GLB", export_yup=True)
    print("GLB", path, os.path.getsize(path)//1024, "KB")

def export_obj(objs, path):
    for ob in bpy.data.objects: ob.select_set(False)
    for ob in objs:
        if ob.type == "MESH": ob.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.wm.obj_export(filepath=path, export_selected_objects=True)
    print("OBJ", path)

# ---------------------------------------------------------------- main
def build_one(name, builder, ai_blockout, do_render=True, only_views=None):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    build_materials()
    sc, cam, cd = setup_studio()
    root = builder()
    add_ai_reference(ai_blockout, "AI_BLOCKOUT_REF")
    mn, mx, center, size = frame_model([root])
    print(f"MODEL {name} bbox", tuple(round(v,2) for v in (mx-mn)), "center", tuple(round(v,2) for v in center))
    # save blend + glb
    blend = os.path.join(OUT_BLEND, f"sat_{name}.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    export_glb(root, os.path.join(OUT_BLEND, f"sat_{name}.glb"))
    # renders
    if do_render:
        render_views(cam, center, size, os.path.join(OUT_RENDERS, f"final_{name}"), only=only_views)
    return root

def add_label(text, loc, size=0.55, color=(0.92, 0.94, 1.0)):
    cur = bpy.data.curves.new(type="FONT", name="Label_"+text)
    cur.body = text; cur.size = size; cur.align_x = "CENTER"
    ob = bpy.data.objects.new("Label_"+text, cur)
    bpy.context.collection.objects.link(ob); ob.location = loc
    m = bpy.data.materials.new("LabelMat_"+text); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1); em.inputs["Strength"].default_value = 2.2
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    ob.data.materials.append(m)
    ob.rotation_euler = (math.radians(90), 0, 0)
    return ob

def build_master():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    build_materials()
    sc, cam, cd = setup_studio()
    sc.render.resolution_x = 1920; sc.render.resolution_y = 1080
    specs = [("SAT_OPTICAL", build_optical, -5.5, 0.0, 0, "OPTICAL", "光学详查（三翼）"),
             ("SAT_HYPERSPECTRAL", build_hyperspectral, 5.5, 0.0, 0, "HYPERSPECTRAL", "高光谱（三翼）")]
    for name, fn, x, y, rz, en, zh in specs:
        root = fn(); root.location = (x, y, 0)
        root.rotation_euler[2] = math.radians(rz)
        bpy.context.view_layer.update()
        mn, mx, c, sz = frame_model([root])
        top = mx.z
        add_label(en, (x, y, top + 1.35), 0.62)
        add_label(zh, (x, y, top + 0.70), 0.44, (0.78, 0.85, 1.0))
    # auto frame all geometry
    mn = Vector((1e9,)*3); mx = Vector((-1e9,)*3)
    for ob in bpy.data.objects:
        if ob.type != "MESH" or ob.name.startswith("StudioFloor"): continue
        for c in ob.bound_box:
            w = ob.matrix_world @ Vector(c)
            mn = Vector((min(mn[i], w[i]) for i in range(3)))
            mx = Vector((max(mx[i], w[i]) for i in range(3)))
    center = (mn + mx) / 2
    maxdim = max((mx - mn)[i] for i in range(3))
    cam.data.lens = 45
    import math as _m
    fov = 2*_m.atan(cd.sensor_width/(2*cam.data.lens))
    dist = (maxdim*1.12) / (2*_m.tan(fov/2))
    cam.location = center + Vector((0.0,-1.0,0.20)).normalized() * dist
    cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = os.path.join(OUT_RENDERS, "three_wing_lineup.jpg")
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT_BLEND, "three_wing_master.blend"))
    bpy.ops.render.render(write_still=True)
    print("LINEUP", sc.render.filepath)

# ---------------------------------------------------------------- CLI
# Registry: model key -> (builder, AI blockout glb, display label)
BUILDERS = {
    "optical": (build_optical, ""),
    "hyperspectral": (build_hyperspectral, ""),
}
ALL_VIEWS = {"hero", "front", "side", "top"}

def _parse_argv():
    """Read args after the Blender '--' separator, e.g.
       blender -b -noaudio -P build_three_satellites.py -- --only optical,sar --no-render
    """
    import argparse
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(prog="build_three_satellites.py",
                                 description="Rebuild satellite proxy models (presets: optical/sar/hyperspectral/geo).")
    ap.add_argument("--only", default="all",
                    help="comma separated presets: optical,sar,hyperspectral,geo or 'all' (default)")
    ap.add_argument("--no-render", action="store_true", help="skip all PNG renders")
    ap.add_argument("--no-master", action="store_true", help="skip the 3-LEO lineup master scene")
    ap.add_argument("--views", default="hero,front,side,top",
                    help="comma separated views for per-model renders (default: hero,front,side,top)")
    ap.add_argument("--no-ai-ref", action="store_true", help="do not import the hidden TRELLIS blockout reference")
    return ap.parse_args(argv)

def main():
    args = _parse_argv()
    only = [k.strip() for k in args.only.split(",") if k.strip()]
    if only == ["all"] or "all" in only:
        only = list(BUILDERS)
    unknown = [k for k in only if k not in BUILDERS]
    if unknown:
        raise SystemExit(f"unknown preset(s): {unknown}; choose from {list(BUILDERS)} or 'all'")
    views = {v.strip() for v in args.views.split(",") if v.strip()}
    if not views <= ALL_VIEWS:
        raise SystemExit(f"unknown view(s): {views - ALL_VIEWS}; choose from {sorted(ALL_VIEWS)}")
    os.makedirs(OUT_BLEND, exist_ok=True)
    for key in only:
        builder, blockout = BUILDERS[key]
        p = None if args.no_ai_ref else blockout
        build_one(key, builder, p if p else "", do_render=not args.no_render, only_views=views)
    if not args.no_master and len(only) == len(BUILDERS):
        build_master()
    print("ALL DONE", "presets=", only, "render=", not args.no_render, "views=", sorted(views))

if __name__ == "__main__":
    main()

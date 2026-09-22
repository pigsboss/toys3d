# src/toys3d/visualization.py
"""
基于 trimesh 的可视化与渲染工具。
"""
import argparse
import colorsys
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh

from .geometrics import (
    extract_boundary_loops,
    expand_face_neighborhood,
    fit_watertight_patch_from_component,
    polygon_area_from_3d_ccw,
    project_vertices_to_shell,
    normalize,
)
from .reporting import (
    load_boundary_component_data,
    load_uncovered_edge_data,
)
from .geometrics.discrete import (
    compute_gwn_on_grid,
    count_w_crossings,
)
from .meshrepair import (
    compute_seifert_curvature_stats,
    compute_seifert_fill_stats,
    generate_seifert_surface,
    print_seifert_fill_stats,
)


def add_axes_to_scene(scene, origin, u_x, u_y, u_z, length=0.3, radius=0.01):
    """在场景中添加红、绿、蓝三根坐标轴箭头。"""
    def add_arrow(o, d, color):
        cyl = trimesh.creation.cylinder(
            radius=radius,
            segment=[o, o + d * length],
        )
        cyl.visual.face_colors = color
        scene.add_geometry(cyl)

        sphere = trimesh.creation.icosphere(subdivisions=2, radius=radius * 3)
        sphere.apply_translation(o + d * length)
        sphere.visual.face_colors = color
        scene.add_geometry(sphere)

    add_arrow(origin, u_x, [255, 0, 0, 255])
    add_arrow(origin, u_y, [0, 255, 0, 255])
    add_arrow(origin, u_z, [0, 0, 255, 255])


def build_defect_visualization(mesh, open_face_mask, nonmanifold_face_mask):
    """
    生成缺陷可视化网格：
    - 灰色：正常面片
    - 黄色：开放边界附近面片
    - 红色：非流形边附近面片
    - 橙色：同时具有两种缺陷的面片
    """
    vis = mesh.copy()
    N = len(vis.faces)

    colors = np.full((N, 4), 200, dtype=np.uint8)
    colors[:, 3] = 255

    open_only = open_face_mask & ~nonmanifold_face_mask
    nonmanifold_only = nonmanifold_face_mask & ~open_face_mask
    both = open_face_mask & nonmanifold_face_mask

    colors[open_only] = [255, 220, 0, 255]
    colors[nonmanifold_only] = [255, 0, 0, 255]
    colors[both] = [255, 128, 0, 255]

    vis.visual.face_colors = colors
    return vis


def build_reliable_visualization(mesh, distances, min_distance):
    """
    根据拓扑距离生成可视化网格。
    - 绿色：可靠
    - 黄色：中间状态
    - 红色：缺陷面
    """
    vis = mesh.copy()
    N = len(vis.faces)

    colors = np.full((N, 4), [255, 0, 0, 255], dtype=np.uint8)
    intermediate = (distances > 0) & (distances < min_distance)
    reliable = distances >= min_distance
    colors[intermediate] = [255, 220, 0, 255]
    colors[reliable] = [0, 200, 0, 255]

    vis.visual.face_colors = colors
    return vis


def make_double_sided(mesh, backface_color=None):
    """
    将网格渲染为双面几何，避免薄壳背面被背面剔除而显示为透明。
    """
    faces = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
    if len(faces) == 0:
        return mesh.copy()

    double_faces = np.vstack([
        faces,
        faces[:, ::-1],
    ])

    vis = trimesh.Trimesh(
        vertices=mesh.vertices.copy(),
        faces=double_faces,
        process=False,
    )

    if hasattr(mesh.visual, 'face_colors') and mesh.visual.face_colors.shape[0] == len(faces):
        colors = np.asarray(mesh.visual.face_colors)
    else:
        colors = np.full((len(faces), 4), [200, 200, 200, 255], dtype=np.uint8)

    if backface_color is None:
        n = len(colors)
        back_colors = np.empty_like(colors)
        for i in range(n):
            r, g, b, a = colors[i].astype(np.float64) / 255.0
            h, s, v = colorsys.rgb_to_hsv(r, g, b)
            back_s = np.clip(s * 0.8, 0.0, 1.0)
            back_v = np.clip(v * 0.5, 0.0, 1.0)
            br, bg, bb = colorsys.hsv_to_rgb(h, back_s, back_v)
            back_colors[i] = np.array([
                br * 255.0,
                bg * 255.0,
                bb * 255.0,
                a * 255.0,
            ], dtype=np.uint8)
    else:
        back_colors = np.full_like(colors, np.asarray(backface_color, dtype=np.uint8))

    vis.visual.face_colors = np.vstack([colors, back_colors])
    return vis


def set_face_alpha(mesh, alpha):
    """将面片颜色 alpha 通道设置为指定透明度。"""
    if hasattr(mesh.visual, 'face_colors') and \
            mesh.visual.face_colors.shape[0] == len(mesh.faces):
        mesh.visual.face_colors[:, 3] = int(np.clip(alpha, 0.0, 1.0) * 255)
    return mesh


def add_wireframe_to_scene(scene, mesh, color=None, radius=None):
    """将网格边以圆柱线段形式加入场景。"""
    if color is None:
        color = np.array([0, 0, 0, 255], dtype=np.uint8)
    else:
        color = np.asarray(color, dtype=np.uint8)

    edges_unique = mesh.edges_unique
    if len(edges_unique) == 0:
        return

    if radius is None or radius <= 0:
        if len(mesh.vertices) == 0:
            radius = 1e-6
        else:
            vmin = mesh.vertices.min(axis=0)
            vmax = mesh.vertices.max(axis=0)
            diag = float(np.linalg.norm(vmax - vmin))
            radius = max(diag * 0.0005, 1e-6)

    for e in edges_unique:
        v0, v1 = mesh.vertices[e[0]], mesh.vertices[e[1]]
        seg = trimesh.creation.cylinder(
            radius=radius,
            segment=[v0, v1],
            sections=4,
        )
        seg.visual.face_colors = color
        scene.add_geometry(seg)


def _high_saturation_hole_palette():
    palette = [
        (255,   0,   0, 255),
        (  0, 255,   0, 255),
        (  0, 128, 255, 255),
        (255, 255,   0, 255),
        (255,   0, 255, 255),
        (  0, 255, 255, 255),
        (255, 128,   0, 255),
        (128,   0, 255, 255),
        (  0, 255, 128, 255),
        (255,   0, 128, 255),
    ]
    return [np.array(c, dtype=np.uint8) for c in palette]


def _greedy_color_hole_loops(loops):
    n = len(loops)
    if n == 0:
        return [], _high_saturation_hole_palette()

    vertex_to_loops = {}
    for i, loop in enumerate(loops):
        for v in loop:
            vertex_to_loops.setdefault(int(v), []).append(i)

    adjacency = [set() for _ in range(n)]
    for loop_indices in vertex_to_loops.values():
        if len(loop_indices) <= 1:
            continue
        for i in loop_indices:
            for j in loop_indices:
                if i != j:
                    adjacency[i].add(j)
                    adjacency[j].add(i)

    palette = _high_saturation_hole_palette()
    color_indices = [None] * n

    for i in range(n):
        used = {color_indices[j] for j in adjacency[i]
                if color_indices[j] is not None}
        chosen = None
        for c in range(len(palette)):
            if c not in used:
                chosen = c
                break
        if chosen is None:
            chosen = i % len(palette)
        color_indices[i] = chosen

    return color_indices, palette


def add_hole_boundaries_to_scene(scene, mesh, radius=None,
                                 min_edges=3, min_area=0.0,
                                 verbose=False):
    """检测闭合孔洞边界环并高亮绘制。"""
    loops = extract_boundary_loops(mesh)

    filtered_loops = []
    for loop in loops:
        if len(loop) < min_edges:
            continue
        pts = mesh.vertices[np.array(loop)]
        area = polygon_area_from_3d_ccw(pts)
        if area < min_area:
            continue
        filtered_loops.append(loop)

    if not filtered_loops:
        if verbose:
            print("  No closed hole boundary loops matching thresholds.")
        return

    color_indices, palette = _greedy_color_hole_loops(filtered_loops)

    if radius is None or radius <= 0:
        if len(mesh.vertices) == 0:
            radius = 1e-6
        else:
            vmin = mesh.vertices.min(axis=0)
            vmax = mesh.vertices.max(axis=0)
            diag = float(np.linalg.norm(vmax - vmin))
            radius = max(diag * 0.001, 1e-6)

    if verbose:
        print(f"  Drawing {len(filtered_loops)} hole boundary loops "
              f"(filtered from {len(loops)} total):")

    for loop_idx, loop in enumerate(filtered_loops):
        color = palette[color_indices[loop_idx]]
        if verbose:
            print(f"    hole {loop_idx}: {len(loop)} edges, color={color.tolist()}")

        for k in range(len(loop)):
            v0 = mesh.vertices[int(loop[k])]
            v1 = mesh.vertices[int(loop[(k + 1) % len(loop)])]
            seg = trimesh.creation.cylinder(
                radius=radius,
                segment=[v0, v1],
                sections=4,
            )
            seg.visual.face_colors = color
            scene.add_geometry(seg)


def _print_projected_boundary_diagnostics(
    loops,
    vertex_to_projected,
    vertex_to_tri,
    vertex_to_dist,
    proxy_mesh,
    source_mesh,
    max_report_loops=None,
    max_report_vertices=20,
):
    """打印投影孔洞边界包围的代理网格顶点信息。"""
    from scipy.spatial import cKDTree

    proxy_vertices = np.asarray(proxy_mesh.vertices, dtype=np.float64)
    if len(proxy_vertices) == 0:
        return

    tree = cKDTree(proxy_vertices)

    if max_report_loops is None or max_report_loops <= 0:
        max_report_loops = len(loops)

    report_loops = loops[:max_report_loops]
    print(f"  Projected boundary diagnostics for {len(report_loops)} loops:")

    for loop_idx, loop in enumerate(report_loops):
        ids = np.array(loop, dtype=np.int64)
        pts = np.array([vertex_to_projected[int(v)] for v in ids], dtype=np.float64)
        original_pts = source_mesh.vertices[ids]

        if len(pts) < 3:
            print(f"  [loop {loop_idx}] skipped: only {len(pts)} projected points")
            continue

        tri_ids = [int(vertex_to_tri[int(v)]) for v in ids]
        dists = [float(vertex_to_dist[int(v)]) for v in ids]

        centroid = pts.mean(axis=0)
        _, _, vh = np.linalg.svd(pts - centroid)
        u = vh[0]
        v = vh[1]

        poly2d = np.column_stack([
            (pts - centroid) @ u,
            (pts - centroid) @ v,
        ])

        radius = float(np.linalg.norm(pts - centroid, axis=1).max()) + 1e-12
        candidate_indices = tree.query_ball_point(centroid, r=radius)

        if not candidate_indices:
            inside_indices = np.array([], dtype=np.int64)
        else:
            cand_pts = proxy_vertices[candidate_indices]
            cand2d = np.column_stack([
                (cand_pts - centroid) @ u,
                (cand_pts - centroid) @ v,
            ])

            inside_mask = [
                point_in_polygon_2d(tuple(p), poly2d)
                for p in cand2d
            ]

            inside_indices = np.asarray(candidate_indices, dtype=np.int64)[inside_mask]

        unique_tri_ids = sorted(set(tri_ids))

        input_hole_area = polygon_area_from_3d_ccw(original_pts)
        projected_area = polygon_area_from_3d_ccw(pts)

        if input_hole_area < 1e-12:
            status = "PSEUDO_HOLE"
        elif projected_area < 1e-12:
            status = "PROJECTION_DEGENERATE"
        else:
            status = "REAL_HOLE"

        print(f"  [loop {loop_idx}]")
        print(f"    status={status}")
        print(f"    boundary_edges={len(ids)}")
        print(f"    input_hole_area={input_hole_area:.6f}")
        print(f"    projected_area={projected_area:.6f}")
        print(f"    projection_dist: "
              f"mean={np.mean(dists):.6f}, max={np.max(dists):.6f}")
        print(f"    projected_boundary_triangles={unique_tri_ids}")
        print(f"    enclosed_proxy_vertices={len(inside_indices)}")

        if len(inside_indices) > 0:
            shown = inside_indices[:max_report_vertices]
            print(f"    enclosed_vertex_indices={shown.tolist()}")

            if len(inside_indices) > max_report_vertices:
                print(
                    f"    ... {len(inside_indices) - max_report_vertices} more"
                )


def point_in_polygon_2d(pt, poly):
    """二维射线法判断点是否在多边形内部。"""
    x, y = pt
    inside = False
    n = len(poly)
    j = n - 1

    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-30) + xi
        ):
            inside = not inside
        j = i

    return inside


def add_boundary_projection_to_scene(scene, boundary_mesh, proxy_mesh,
                                     radius=None, verbose=False,
                                     print_enclosed_vertices=False,
                                     max_report_loops=None,
                                     max_report_vertices=20):
    """将边界环投影到代理网格表面并绘制。"""
    loops = extract_boundary_loops(boundary_mesh)
    if not loops:
        if verbose:
            print("  No boundary loops to project.")
        return

    try:
        all_boundary_verts = np.unique(
            np.concatenate([np.array(loop, dtype=np.int64) for loop in loops])
        )
        points = boundary_mesh.vertices[all_boundary_verts]

        projected_points, distances, triangle_indices = project_vertices_to_shell(
            points, proxy_mesh
        )
    except Exception as e:
        if verbose:
            print(f"  Boundary projection failed: {e}")
        return

    vertex_to_projected = {
        int(v): projected_points[i]
        for i, v in enumerate(all_boundary_verts)
    }

    vertex_to_tri = {
        int(v): triangle_indices[i]
        for i, v in enumerate(all_boundary_verts)
    }

    vertex_to_dist = {
        int(v): distances[i]
        for i, v in enumerate(all_boundary_verts)
    }

    if radius is None or radius <= 0:
        if len(proxy_mesh.vertices) == 0:
            radius = 1e-6
        else:
            vmin = proxy_mesh.vertices.min(axis=0)
            vmax = proxy_mesh.vertices.max(axis=0)
            diag = float(np.linalg.norm(vmax - vmin))
            radius = max(diag * 0.001, 1e-6)

    color = np.array([0, 255, 255, 255], dtype=np.uint8)

    if print_enclosed_vertices:
        _print_projected_boundary_diagnostics(
            loops,
            vertex_to_projected,
            vertex_to_tri,
            vertex_to_dist,
            proxy_mesh,
            source_mesh=boundary_mesh,
            max_report_loops=max_report_loops,
            max_report_vertices=max_report_vertices,
        )

    for loop in loops:
        pts = [vertex_to_projected[int(v)] for v in loop]
        if len(pts) < 2:
            continue

        pts.append(pts[0])
        for i in range(len(pts) - 1):
            seg = trimesh.creation.cylinder(
                radius=radius,
                segment=[pts[i], pts[i + 1]],
                sections=4,
            )
            seg.visual.face_colors = color
            scene.add_geometry(seg)

    if verbose:
        print(f"  Projected {len(loops)} boundary loops onto proxy mesh.")


def load_proxy_mesh(proxy_path):
    """加载代理网格，返回代理网格或 None。"""
    if not proxy_path:
        return None

    proxy = trimesh.load(proxy_path, force="mesh")
    if isinstance(proxy, trimesh.Scene):
        proxy = proxy.dump(concatenate=True)

    if len(proxy.faces) == 0:
        print("[WARNING] Proxy mesh is empty; skipping overlay")
        return None

    return proxy


def add_proxy_overlay_to_scene(scene, proxy, color=None, alpha=0.45,
                               double_sided=True):
    """将代理网格以半透明方式叠加到场景。"""
    if proxy is None:
        return

    if color is not None:
        color_components = color
        if len(color_components) == 3:
            alpha_uint8 = int(np.clip(alpha, 0.0, 1.0) * 255)
            color_arr = [*color_components, alpha_uint8]
        else:
            color_arr = color_components
    else:
        base = [128, 180, 255]
        alpha_uint8 = int(np.clip(alpha, 0.0, 1.0) * 255)
        color_arr = [*base, alpha_uint8]

    color_arr = np.array(color_arr, dtype=np.uint8)
    proxy.visual.face_colors = np.tile(color_arr, (len(proxy.faces), 1))

    if double_sided:
        proxy = make_double_sided(proxy, backface_color=None)

    scene.add_geometry(proxy)


def add_uncovered_edges_to_scene(scene, mesh, data_dir,
                                 radius=None, verbose=False):
    """将 hole diagnosis 中未覆盖的开放边高亮添加到场景。"""
    try:
        uncovered_ids, all_vertex_pairs, categories = load_uncovered_edge_data(data_dir)
    except FileNotFoundError as e:
        if verbose:
            print(f"[WARNING] {e}")
        return

    if len(uncovered_ids) == 0:
        if verbose:
            print("没有未覆盖开放边。")
        return

    uncovered_vertex_pairs = all_vertex_pairs[uncovered_ids]

    category_colors = {
        0: (0, 0, 255, 255),
        1: (255, 255, 0, 255),
        2: (255, 128, 0, 255),
        4: (255, 0, 0, 255),
        5: (128, 128, 128, 255),
    }

    if radius is None or radius <= 0:
        bounds = mesh.bounds
        diag = np.linalg.norm(bounds[1] - bounds[0])
        radius = max(diag * 0.0005, 1e-6)

    if verbose:
        print(f"高亮未覆盖开放边 {len(uncovered_vertex_pairs)} 条")

    for i, (v0, v1) in enumerate(uncovered_vertex_pairs):
        cat = int(categories[i])
        color = category_colors.get(cat, (255, 255, 255, 255))
        seg = trimesh.creation.cylinder(
            radius=radius,
            segment=[mesh.vertices[v0], mesh.vertices[v1]],
            sections=4,
        )
        seg.visual.face_colors = color
        scene.add_geometry(seg)


def print_scene_debug_info(scene, title="Scene Debug Info"):
    """打印场景中几何对象信息。"""
    print(f"\n{'=' * 60}")
    print(f" {title}")
    print(f"{'=' * 60}")

    geometry_items = list(scene.geometry.items())
    if not geometry_items:
        print("  scene is empty")
        return

    print(f"  geometry count: {len(geometry_items)}")

    scene_bounds = None
    for i, (name, geom) in enumerate(geometry_items):
        geom_type = type(geom).__name__
        n_vertices = len(getattr(geom, "vertices", [])) if hasattr(geom, "vertices") else 0
        n_faces = len(getattr(geom, "faces", [])) if hasattr(geom, "faces") else 0

        try:
            bounds = geom.bounds
        except Exception:
            bounds = None

        if bounds is not None:
            bmin = bounds[0]
            bmax = bounds[1]
            extents = bmax - bmin
            center = (bmin + bmax) / 2.0
            diag = float(np.linalg.norm(extents))
        else:
            bmin = np.zeros(3)
            bmax = np.zeros(3)
            extents = np.zeros(3)
            center = np.zeros(3)
            diag = 0.0

        print(f"  [{i}] name={name}")
        print(f"      type={geom_type}")
        print(f"      vertices={n_vertices}, faces={n_faces}")
        print(f"      bounds.min=[{bmin[0]:.6f}, {bmin[1]:.6f}, {bmin[2]:.6f}]")
        print(f"      bounds.max=[{bmax[0]:.6f}, {bmax[1]:.6f}, {bmax[2]:.6f}]")
        print(f"      extents=[{extents[0]:.6f}, {extents[1]:.6f}, {extents[2]:.6f}]")
        print(f"      center=[{center[0]:.6f}, {center[1]:.6f}, {center[2]:.6f}]")
        print(f"      diagonal={diag:.6f}")

        if bounds is not None:
            if scene_bounds is None:
                scene_bounds = bounds.copy()
            else:
                scene_bounds[0] = np.minimum(scene_bounds[0], bmin)
                scene_bounds[1] = np.maximum(scene_bounds[1], bmax)

    if scene_bounds is not None:
        sbmin = scene_bounds[0]
        sbmax = scene_bounds[1]
        sext = sbmax - sbmin
        scent = (sbmin + sbmax) / 2.0
        sdiag = float(np.linalg.norm(sext))
        print("  [scene]")
        print(f"      bounds.min=[{sbmin[0]:.6f}, {sbmin[1]:.6f}, {sbmin[2]:.6f}]")
        print(f"      bounds.max=[{sbmax[0]:.6f}, {sbmax[1]:.6f}, {sbmax[2]:.6f}]")
        print(f"      extents=[{sext[0]:.6f}, {sext[1]:.6f}, {sext[2]:.6f}]")
        print(f"      center=[{scent[0]:.6f}, {scent[1]:.6f}, {scent[2]:.6f}]")
        print(f"      diagonal={sdiag:.6f}")


def _print_camera_info(info):
    """命令行打印摄像机信息。"""
    print("\n[Camera Info]")
    ws = info.get("window_size")
    if ws:
        print(f"  window_size:        {ws[0]} x {ws[1]}")

    if "camera_position_display" in info:
        c = info["camera_position_display"]
        print(f"  camera_position (display): [{c[0]:.6f}, {c[1]:.6f}, {c[2]:.6f}]")
    if "focal_point_display" in info:
        c = info["focal_point_display"]
        print(f"  focal_point (display):     [{c[0]:.6f}, {c[1]:.6f}, {c[2]:.6f}]")
    if "view_up" in info:
        c = info["view_up"]
        print(f"  view_up:            [{c[0]:.6f}, {c[1]:.6f}, {c[2]:.6f}]")
    if "view_direction" in info:
        c = info["view_direction"]
        print(f"  view_direction:     [{c[0]:.6f}, {c[1]:.6f}, {c[2]:.6f}]")
    if "camera_distance" in info:
        print(f"  camera_distance:    {info['camera_distance']:.6f}")
    if "clipping_range" in info:
        c = info["clipping_range"]
        print(f"  clipping_range:     [{c[0]:.6f}, {c[1]:.6f}]")

    if "scene_translation" in info:
        c = info["scene_translation"]
        print(f"  scene_translation:  [{c[0]:.6f}, {c[1]:.6f}, {c[2]:.6f}]")

    if "camera_position_world" in info:
        c = info["camera_position_world"]
        print(f"  camera_position (world):   [{c[0]:.6f}, {c[1]:.6f}, {c[2]:.6f}]")
    if "focal_point_world" in info:
        c = info["focal_point_world"]
        print(f"  focal_point (world):       [{c[0]:.6f}, {c[1]:.6f}, {c[2]:.6f}]")

    err = info.get("error")
    if err:
        print(f"  [ERROR] {err}")


def _capture_vedo_camera_info(plotter_or_viewer):
    """从 vedo Plotter 或 trimesh vedo viewer 捕获相机/窗口信息。"""
    info = {}
    try:
        plt = getattr(plotter_or_viewer, "plotter", plotter_or_viewer)

        win = getattr(plt, "window", None)
        if win is not None:
            sz = win.GetSize()
            info["window_size"] = [int(sz[0]), int(sz[1])]

        cam = getattr(plt, "camera", None)
        if cam is None:
            return {"error": "plotter has no camera"}

        pos = np.asarray(cam.GetPosition(), dtype=np.float64)
        focal = np.asarray(cam.GetFocalPoint(), dtype=np.float64)
        if hasattr(cam, "GetViewUp"):
            up = np.asarray(cam.GetViewUp(), dtype=np.float64)
        else:
            up = np.asarray(cam.GetUp(), dtype=np.float64)

        view_dir = focal - pos
        dist = float(np.linalg.norm(view_dir))

        info["camera_position_display"] = pos.tolist()
        info["focal_point_display"] = focal.tolist()
        info["view_up"] = up.tolist()
        info["view_direction"] = normalize(view_dir).tolist()
        info["camera_distance"] = dist

        cr = cam.GetClippingRange()
        info["clipping_range"] = [float(cr[0]), float(cr[1])]

    except Exception as e:
        info["error"] = str(e)

    return info


def _try_get_trimesh_vedo_viewer():
    """尝试导入 trimesh 内置的 VedoViewer（旧版本才有）。"""
    for module_path in ("trimesh.viewers.vedo_viewer", "trimesh.viewer.vedo_viewer"):
        try:
            mod = __import__(module_path, fromlist=["VedoViewer"])
            return getattr(mod, "VedoViewer", None)
        except Exception:
            continue
    return None


def _show_scene_with_vedo(scene):
    """
    使用 vedo 逐几何显示 trimesh.Scene，保留 PointCloud。

    与原实现（先 scene.to_geometry() 合并）相比，本版：
      - 遍历 scene.geometry，按类型分派到 vedo.Points / vedo.Mesh；
      - 对每个几何手动应用 scene graph 中的节点变换（居中平移等）；
      - PointCloud 的 vertex_colors 传给 vedo.Points 的 pointcolors。

    返回相机信息 dict 或空 dict。
    """
    import vedo

    actors = []

    for name, geom in scene.geometry.items():
        # 应用节点变换（scene.copy() 时的居中平移就在这里面）
        try:
            transform = scene.graph.get(name)[0]
        except Exception:
            transform = None
        if transform is None:
            transform = np.eye(4)
        transform = np.asarray(transform, dtype=np.float64)

        # ---- PointCloud ----
        if isinstance(geom, trimesh.PointCloud):
            pts = np.asarray(geom.vertices, dtype=np.float64)
            if pts.shape[0] == 0:
                continue
            pts_w = trimesh.transform_points(pts, transform)
            vp = vedo.Points(pts_w, r=4)

            colors = None
            vis = getattr(geom, "visual", None)
            if vis is not None:
                try:
                    vc = np.asarray(vis.vertex_colors)
                    if vc.shape[0] == pts_w.shape[0] and vc.shape[1] >= 3:
                        colors = vc[:, :3]
                except Exception:
                    colors = None
            if colors is not None:
                vp.pointcolors = colors
            actors.append(vp)
            continue

        # ---- Trimesh ----
        if isinstance(geom, trimesh.Trimesh):
            if len(geom.faces) == 0:
                continue
            m = geom.copy()
            if not np.allclose(transform, np.eye(4)):
                m.apply_transform(transform)
            actor = vedo.Mesh(m)
            try:
                fc = np.asarray(m.visual.face_colors)
                if fc.shape[0] == len(m.faces):
                    actor.cellcolors = fc[:, :3]
                    if fc.shape[1] == 4:
                        a0 = int(fc[0, 3])
                        if np.all(fc[:, 3] == a0):
                            actor.alpha(float(a0) / 255.0)
            except Exception:
                pass
            actors.append(actor)
            continue

        # ---- 其它几何：尽力而为 ----
        try:
            actors.append(vedo.Mesh(geom))
        except Exception:
            pass

    if not actors:
        print("[WARN] 场景为空，无可显示几何")
        return {}

    plt = vedo.Plotter()
    plt.show(actors, interactive=True)

    return _capture_vedo_camera_info(plt)


def _show_scene_with_camera_info(scene, args, scene_translation=None):
    """统一封装 scene.show()，使用 vedo 显示，并按需捕获/打印相机信息。"""
    info = None

    VedoViewer = _try_get_trimesh_vedo_viewer()
    if VedoViewer is not None:
        class _CameraInfoViewer(VedoViewer):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self.camera_info = None

            def show(self, **kw):
                result = super().show(**kw)
                self.camera_info = _capture_vedo_camera_info(self)
                return result

        viewer = _CameraInfoViewer(scene)
        viewer.show()
        info = viewer.camera_info or {}
    else:
        try:
            info = _show_scene_with_vedo(scene)
        except ImportError as e:
            print(f"[WARN] vedo 未安装，回退到默认显示: {e}")
            scene.show()
            return
        except Exception as e:
            print(f"[WARN] vedo 直接显示失败，回退到默认显示: {e}")
            scene.show()
            return

    if info and scene_translation is not None and "error" not in info:
        t = np.asarray(scene_translation, dtype=np.float64)
        if "camera_position_display" in info:
            info["camera_position_world"] = (
                np.asarray(info["camera_position_display"]) - t
            ).tolist()
        if "focal_point_display" in info:
            info["focal_point_world"] = (
                np.asarray(info["focal_point_display"]) - t
            ).tolist()
        info["scene_translation"] = t.tolist()

    if info and (args.print_camera_info or args.camera_info_output):
        _print_camera_info(info)
        if args.camera_info_output:
            out = Path(args.camera_info_output)
            out.write_text(
                json.dumps(info, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"相机信息已保存: {out}")


def _filter_camera_core_points(points):
    """根据中位数绝对偏差过滤离群点，避免个别原点/错误点拉偏相机。"""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4:
        return points

    med = np.median(points, axis=0)
    dist = np.linalg.norm(points - med, axis=1)
    med_dist = np.median(dist)

    if med_dist < 1e-12:
        return points

    ratio = dist / med_dist
    kept = ratio <= 3.0
    return points[kept]


def _parse_color_string(s):
    """将 'R,G,B,A' 解析为整数列表。"""
    parts = s.split(',')
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            f"Color must be 'R,G,B,A', got '{s}'"
        )
    try:
        return [int(p.strip()) for p in parts]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Color components must be integers, got '{s}'"
        )


def _parse_color_string_flexible(s):
    """将 'R,G,B' 或 'R,G,B,A' 解析为整数列表。"""
    parts = s.split(',')
    if len(parts) not in (3, 4):
        raise argparse.ArgumentTypeError(
            f"Color must be 'R,G,B' or 'R,G,B,A', got '{s}'"
        )
    try:
        return [int(p.strip()) for p in parts]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Color components must be integers, got '{s}'"
        )


def _print_boundary_component_diagnostics(mesh, comp, boundary_type, boundary_id,
                                         neighborhood_depth, print_distribution=False):
    """
    打印指定边界组件/健康孔洞的基础诊断信息。
    """
    print(f"\n[DIAGNOSTICS] 可视化原始网格组件 (boundary_id={boundary_id}, type={boundary_type})")

    edges = comp.get("edge_vertex_pairs", [])
    vertices_set = set()
    for v0, v1 in edges:
        vertices_set.add(int(v0))
        vertices_set.add(int(v1))

    print(f"  边界边数: {len(edges)}")
    print(f"  边界顶点数: {len(vertices_set)}")

    # 顶点度数分布
    degree = Counter()
    for v0, v1 in edges:
        degree[int(v0)] += 1
        degree[int(v1)] += 1

    deg1 = sum(1 for d in degree.values() if d == 1)
    deg2 = sum(1 for d in degree.values() if d == 2)
    deg3plus = sum(1 for d in degree.values() if d >= 3)
    print(f"  度为1的顶点数: {deg1}")
    print(f"  度为2的顶点数: {deg2}")
    print(f"  度为3及以上的顶点数: {deg3plus}")

    seed_faces = comp.get("face_ids", [])
    print(f"  种子面片数: {len(seed_faces)}")

    if print_distribution and neighborhood_depth > 0:
        print("  邻域面片距离分布（距离0=种子面片）:")
        max_display = min(neighborhood_depth, 20)  # 最多显示到20层
        prev_set = set(seed_faces)
        print(f"    距离 0: {len(prev_set)}")
        for d in range(1, max_display + 1):
            cur_set = expand_face_neighborhood(mesh, seed_faces, d + 1)
            new_count = len(cur_set - prev_set)
            print(f"    距离 {d}: {new_count}")
            prev_set = cur_set


def _ensure_consistent_winding(mesh, verbose=False):
    """
    保证网格面片绕向一致——这是 GWN 的数学前提。

    对开片（非水密网格）不能使用 fix_normals（依赖体积符号）。
    使用 fix_winding：沿面邻接图 BFS 传播一致朝向，只需可定向即可。

    返回 (possibly_fixed_mesh, was_modified)：
      - 若输入已一致，直接返回原对象、False；
      - 否则返回一个绕向被修正的副本、True。
    顶点位置不变，因此基于原顶点的 loop 坐标仍然有效。
    """
    try:
        if mesh.is_winding_consistent:
            if verbose:
                print("  [WINDING] 输入网格绕向已一致，无需修正")
            return mesh, False
    except Exception:
        pass

    fixed = mesh.copy()
    try:
        trimesh.repair.fix_winding(fixed)
    except Exception as e:
        if verbose:
            print(f"  [WINDING] fix_winding 失败，保留原网格: {e}")
        return mesh, False

    try:
        consistent_after = bool(fixed.is_winding_consistent)
    except Exception:
        consistent_after = None

    if verbose:
        print(f"  [WINDING] 已执行 fix_winding，修正后一致={consistent_after}")

    return fixed, True


def _gwn_field_to_point_cloud(gx, gy, gz, w, stride=2,
                              vmin=None, vmax=None, alpha=140):
    """
    将 (gx, gy, gz) 上的 GWN 场渲染为按值着色的点云（jet 风格）。

    stride > 1 时按轴降采样（每个轴取 [::stride]），避免场景过密。
    即使 MC 失败也可通过点云观察 w 场的空间分布。
    """
    gx = np.asarray(gx, dtype=np.float64)
    gy = np.asarray(gy, dtype=np.float64)
    gz = np.asarray(gz, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)

    stride = max(1, int(stride))
    gx_s = gx[::stride]
    gy_s = gy[::stride]
    gz_s = gz[::stride]
    ws = w[::stride, ::stride, ::stride]

    GX, GY, GZ = np.meshgrid(gx_s, gy_s, gz_s, indexing="ij")
    pts = np.stack([GX.ravel(), GY.ravel(), GZ.ravel()], axis=1)
    vals = ws.ravel()

    if vmin is None:
        vmin = float(vals.min())
    if vmax is None:
        vmax = float(vals.max())
    span = max(vmax - vmin, 1e-12)

    t = np.clip((vals - vmin) / span, 0.0, 1.0)
    # jet 风格：蓝 -> 青 -> 绿 -> 黄 -> 红
    r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)

    colors = np.zeros((len(pts), 4), dtype=np.uint8)
    colors[:, 0] = (r * 255.0).astype(np.uint8)
    colors[:, 1] = (g * 255.0).astype(np.uint8)
    colors[:, 2] = (b * 255.0).astype(np.uint8)
    colors[:, 3] = int(np.clip(alpha, 0, 255))

    return trimesh.PointCloud(pts, colors)


def _make_arrow_primitive(shaft_radius, shaft_length,
                          head_radius, head_length, sections=6):
    """
    沿 +Z 轴构造箭头（圆柱 + 圆锥）。底端在原点，箭尖在
    z = shaft_length + head_length。
    """
    shaft = trimesh.creation.cylinder(
        radius=shaft_radius, height=shaft_length, sections=sections,
    )
    shaft.apply_translation([0.0, 0.0, shaft_length / 2.0])

    head = trimesh.creation.cone(
        radius=head_radius, height=head_length, sections=sections,
    )
    head.apply_translation([0.0, 0.0, shaft_length + head_length / 2.0])

    return trimesh.util.concatenate([shaft, head])


def _gwn_gradient_to_arrows(gx, gy, gz, w, stride=6, length_scale=1.0,
                            color_mode="magnitude", alpha=220,
                            min_mag_frac=0.001,
                            mag_ref_percentile=90.0,
                            min_len_frac=0.15,
                            thin_r_frac=0.02):
    """
    Quiver 风格的 GWN 梯度箭头。

    - 方向 = ∇w
    - 长度 ∝ |∇w|，以该样本的 mag_ref_percentile 分位数为归一化基准；
      最短为 base_max_len * min_len_frac（避免弱梯度塌缩成点）
    - 粗细固定，等于 thin_r_frac * base_max_len（细）
    - 颜色按 |∇w|（jet）或方向（RGB）
    低于 max(|∇w|)*min_mag_frac 的样本丢弃。

    返回 (arrow_mesh_or_None, stats)。
    """
    gx = np.asarray(gx, dtype=np.float64)
    gy = np.asarray(gy, dtype=np.float64)
    gz = np.asarray(gz, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)

    dx = float(gx[1] - gx[0]) if len(gx) > 1 else 1.0
    dy = float(gy[1] - gy[0]) if len(gy) > 1 else 1.0
    dz = float(gz[1] - gz[0]) if len(gz) > 1 else 1.0

    gw_x, gw_y, gw_z = np.gradient(w, dx, dy, dz)

    stride = max(1, int(stride))
    gx_s = gx[::stride]
    gy_s = gy[::stride]
    gz_s = gz[::stride]
    gwx_s = gw_x[::stride, ::stride, ::stride]
    gwy_s = gw_y[::stride, ::stride, ::stride]
    gwz_s = gw_z[::stride, ::stride, ::stride]

    GX, GY, GZ = np.meshgrid(gx_s, gy_s, gz_s, indexing="ij")
    origins = np.stack([GX.ravel(), GY.ravel(), GZ.ravel()], axis=1)
    gvec = np.stack([gwx_s.ravel(), gwy_s.ravel(), gwz_s.ravel()], axis=1)

    mags = np.linalg.norm(gvec, axis=1)
    max_mag = float(mags.max()) if len(mags) else 0.0
    if max_mag < 1e-15:
        return None, {"reason": "zero_gradient", "n_arrows": 0}

    keep = mags > min_mag_frac * max_mag
    if not keep.any():
        return None, {"reason": "all_below_threshold", "n_arrows": 0}

    origins = origins[keep]
    gvec = gvec[keep]
    mags = mags[keep]
    dirs = gvec / mags[:, None]

    # ---- 幅度归一化（quiver 长度因子） ----
    mag_ref = float(np.percentile(mags, mag_ref_percentile))
    if mag_ref < 1e-15:
        mag_ref = max_mag
    t = np.clip(mags / mag_ref, 0.0, 1.0)
    t = np.maximum(t, min_len_frac)          # 短但可见

    sample_spacing = float(np.mean([dx, dy, dz])) * stride
    base_max_len = 0.9 * sample_spacing * float(length_scale)
    arrow_lengths = base_max_len * t

    # 世界坐标中的固定细半径
    r_world = max(thin_r_frac * base_max_len, 1e-12)

    # 单位箭头：z ∈ [0, 1]，杆半径 1.0，头部半径 1.8
    base_arrow = _make_arrow_primitive(
        shaft_radius=1.0,
        shaft_length=0.7,
        head_radius=1.8,
        head_length=0.3,
        sections=6,
    )
    base_verts = np.asarray(base_arrow.vertices, dtype=np.float64)
    base_faces = np.asarray(base_arrow.faces, dtype=np.int64)
    n_v = len(base_verts)
    n_f = len(base_faces)

    # ---- 颜色 ----
    if color_mode == "magnitude":
        r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
        g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
        b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
        colors = np.stack([r, g, b], axis=1)
    elif color_mode == "direction":
        colors = (dirs + 1.0) * 0.5
    else:
        colors = np.full((len(origins), 3), 0.7)

    n_arrows = len(origins)
    all_verts = np.empty((n_arrows * n_v, 3), dtype=np.float64)
    all_faces = np.empty((n_arrows * n_f, 3), dtype=np.int64)
    all_colors = np.empty((n_arrows * n_f, 4), dtype=np.uint8)

    z_axis = np.array([0.0, 0.0, 1.0])
    a_alpha = int(np.clip(alpha, 0, 255))

    for i in range(n_arrows):
        d = dirs[i]
        c = float(np.dot(z_axis, d))
        if c > 1.0 - 1e-10:
            R = np.eye(3)
        elif c < -1.0 + 1e-10:
            R = np.diag([1.0, -1.0, -1.0])
        else:
            v = np.cross(z_axis, d)
            s = float(np.linalg.norm(v))
            vx = np.array([
                [0.0, -v[2], v[1]],
                [v[2], 0.0, -v[0]],
                [-v[1], v[0], 0.0],
            ])
            R = np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s * s))

        # 各向异性缩放：xy 固定细，z 按该箭头长度
        scale = np.array([r_world, r_world, float(arrow_lengths[i])])
        verts_i = base_verts * scale
        verts_world = verts_i @ R.T + origins[i]

        v0 = i * n_v
        all_verts[v0:v0 + n_v] = verts_world

        f0 = i * n_f
        all_faces[f0:f0 + n_f] = base_faces + v0

        rr, gg, bb = (colors[i] * 255.0).astype(np.uint8)
        all_colors[f0:f0 + n_f, 0] = rr
        all_colors[f0:f0 + n_f, 1] = gg
        all_colors[f0:f0 + n_f, 2] = bb
        all_colors[f0:f0 + n_f, 3] = a_alpha

    arrow_mesh = trimesh.Trimesh(
        vertices=all_verts, faces=all_faces, process=False,
    )
    arrow_mesh.visual.face_colors = all_colors

    stats = {
        "n_arrows": int(n_arrows),
        "mag_max": max_mag,
        "mag_ref": mag_ref,
        "mag_mean_kept": float(mags.mean()),
        "base_max_len": base_max_len,
        "arrow_len_min": float(arrow_lengths.min()),
        "arrow_len_max": float(arrow_lengths.max()),
        "shaft_radius_world": r_world,
        "sample_spacing": sample_spacing,
    }
    return arrow_mesh, stats


# ---------------------------------------------------------------------------
# 自适应多分辨率（AMR）GWN 诊断
# ---------------------------------------------------------------------------
#
# 设计要点：
#   * L0 在 loop bbox（外扩 pad_ratio）的均匀网格上采样 GWN；
#   * 每层的"活跃体素"定义为 |∇w| 排名前 refine_ratio 比例的体素；
#   * 下一层的 bbox = 当前层活跃体素的网格点包围盒，各轴分辨率×2；
#   * 逐层收拢，只有贴近平面的壳层被反复加密。
#
# 颜色约定（L0..L3）：蓝 → 绿 → 黄 → 红。
# ---------------------------------------------------------------------------

_LEVEL_PALETTE = np.array([
    [ 64, 128, 255, 255],   # L0 蓝
    [ 64, 220,  96, 255],   # L1 绿
    [255, 215,   0, 255],   # L2 黄
    [255,  64,  64, 255],   # L3 红
], dtype=np.uint8)


def _points_in_polygon_2d(pts_2d, poly_2d):
    """
    向量化的二维点在多边形内判定（ray-casting）。

    pts_2d : (N, 2) ndarray
    poly_2d : (M, 2) ndarray —— 顺序对应一圈闭合的顶点

    返回 (N,) bool ndarray
    """
    pts_2d = np.asarray(pts_2d, dtype=np.float64)
    poly_2d = np.asarray(poly_2d, dtype=np.float64)
    if pts_2d.ndim != 2 or pts_2d.shape[1] != 2:
        raise ValueError("pts_2d must be (N, 2)")
    if poly_2d.ndim != 2 or poly_2d.shape[1] != 2 or len(poly_2d) < 3:
        return np.zeros(len(pts_2d), dtype=bool)

    x = pts_2d[:, 0]
    y = pts_2d[:, 1]
    inside = np.zeros(len(pts_2d), dtype=bool)
    n = len(poly_2d)
    j = n - 1
    for i in range(n):
        xi, yi = poly_2d[i]
        xj, yj = poly_2d[j]
        cond = (yi > y) != (yj > y)
        x_int = (xj - xi) * (y - yi) / ((yj - yi) + 1e-30) + xi
        inside ^= cond & (x < x_int)
        j = i
    return inside


def _compute_amr_gwn_field_octree(mesh, loop_pts, base_res=16, max_level=3,
                                   refine_ratio=0.1, pad_ratio=0.2,
                                   distance_factor=20.0,
                                   verbose=True):
    """
    真正的 octree AMR GWN 采样：逐层只对活跃体素细分。

    绝对细网格：R = base_res * 2^max_level 单元/轴。
    层级 ℓ 立方体边长 = 2^(max_level-ℓ) 单元。

    distance_factor : float or None
        空间锚定。只在距 loop 小于 distance_factor × loop 中位边长
        的范围内选活跃体素。设为 None 或 <=0 时禁用。
    """
    loop_pts = np.asarray(loop_pts, dtype=np.float64)
    vmin = loop_pts.min(axis=0)
    vmax = loop_pts.max(axis=0)
    ext = vmax - vmin
    pad = float(pad_ratio * float(ext.max()))
    bmin = vmin - pad
    bmax = vmax + pad
    bbox_size = bmax - bmin

    base = int(base_res)
    K = 2 ** int(max_level)
    R_cells = base * K
    dx = bbox_size / R_cells           # (3,)

    # 预计算 loop 顶点的绝对（最细网格）整数索引，用于逐层强制覆盖。
    # 层级 ℓ 的 cell 索引 = (ix // cur_step, iy // cur_step, iz // cur_step)，
    # 其中 cur_step = 2^(max_level - ℓ)。
    loop_idx_fine = np.floor(
        (loop_pts - bmin[None, :]) / dx[None, :]
    ).astype(np.int64)
    loop_idx_fine = np.clip(loop_idx_fine, 0, R_cells - 1)

    # loop 最佳拟合平面：质心 + 2D 基 (u, v) + 平面法向 n。
    # 用于"方案 A + 2D 投影约束"：只保留投影落在 loop 内部的 cross cell，
    # 排除 loop 之外、与网格面平行的过渡带 cell（它们会在补片上
    # 产生大量伪小洞，见 Stage 4.2 中 chi=-46 的根因）。
    loop_centroid = loop_pts.mean(axis=0)
    _rel_loop = loop_pts - loop_centroid[None, :]
    try:
        _, _, vh_loop = np.linalg.svd(_rel_loop, full_matrices=False)
        loop_u = vh_loop[0].copy()
        loop_v = vh_loop[1].copy()
    except Exception:
        loop_u = np.array([1.0, 0.0, 0.0])
        loop_v = np.array([0.0, 1.0, 0.0])
    loop_n = np.cross(loop_u, loop_v)
    _loop_n_norm = float(np.linalg.norm(loop_n))
    if _loop_n_norm > 1e-12:
        loop_n = loop_n / _loop_n_norm

    loop_2d = np.column_stack([
        _rel_loop @ loop_u,
        _rel_loop @ loop_v,
    ])
    _loop_bbox_extent = float(np.max(
        loop_pts.max(axis=0) - loop_pts.min(axis=0)
    ))
    n_plane_tol = 0.5 * max(_loop_bbox_extent, 1e-12)

    # 稀疏 w 缓存
    w_cache = {}

    def _world_from_abs(ix, iy, iz):
        return bmin + np.array([ix, iy, iz], dtype=np.float64) * dx

    def _ensure_sampled(indices):
        need = [idx for idx in indices if idx not in w_cache]
        if not need:
            return
        pts = np.array([_world_from_abs(*idx) for idx in need],
                       dtype=np.float64)
        ws = compute_gwn_on_grid(mesh, pts, progress=False)
        for idx, wv in zip(need, ws):
            w_cache[idx] = float(wv)

    # ---- loop 顶点 KDTree 与"距离锚定"半径 R_max ----
    from scipy.spatial import cKDTree
    _loop_edges = np.linalg.norm(
        loop_pts - np.roll(loop_pts, -1, axis=0), axis=1
    )
    loop_median_edge = float(np.median(_loop_edges))
    loop_tree = cKDTree(loop_pts)

    if distance_factor is not None and float(distance_factor) > 0:
        R_max = float(distance_factor) * max(loop_median_edge, 1e-9)
    else:
        R_max = None

    if verbose:
        R_max_str = f"{R_max:.6f}" if R_max is not None else "inf"
        print(f"  [AMR] loop_median_edge={loop_median_edge:.6f}, "
              f"distance_factor={distance_factor}, R_max={R_max_str}",
              flush=True)

    levels_data = []

    # ---------------- L0 ----------------
    step0 = K
    corner_idx = []
    for i in range(base + 1):
        for j in range(base + 1):
            for k in range(base + 1):
                corner_idx.append((i * K, j * K, k * K))
    _ensure_sampled(corner_idx)

    # 计算全局等值面水平 c* = median(w(loop_pts))。
    # 方案 A 的核心：用几何式的"等值面穿过"判据辅助纯排序式判据，
    # 保证等值面穿过的 cell 始终被细化，形成面连通的薄壳。
    w_loop_direct = compute_gwn_on_grid(mesh, loop_pts, progress=False)
    c_star_auto = float(np.median(w_loop_direct))
    if verbose:
        print(f"  [AMR] c_star (median w@loop) = {c_star_auto:+.6f}",
              flush=True)

    cells_list = []
    corners_list = []
    for i in range(base):
        for j in range(base):
            for k in range(base):
                cells_list.append((i, j, k))
                cv = []
                for di in (0, 1):
                    for dj in (0, 1):
                        for dk in (0, 1):
                            cv.append(w_cache[
                                ((i + di) * K, (j + dj) * K, (k + dk) * K)
                            ])
                corners_list.append(cv)

    cur_cells = np.array(cells_list, dtype=np.int64)
    cur_corners = np.array(corners_list, dtype=np.float64)
    cur_step = int(step0)

    # ---------------- 逐层 ----------------
    for level in range(int(max_level) + 1):
        n = len(cur_cells)
        if n == 0:
            break
        cell_side = cur_step * dx
        side_scalar = float(cell_side.mean())

        c = cur_corners.reshape(n, 2, 2, 2)
        gx = (c[:, 1, :, :].mean(axis=(1, 2))
              - c[:, 0, :, :].mean(axis=(1, 2))) / max(float(cell_side[0]), 1e-15)
        gy = (c[:, :, 1, :].mean(axis=(1, 2))
              - c[:, :, 0, :].mean(axis=(1, 2))) / max(float(cell_side[1]), 1e-15)
        gz = (c[:, :, :, 1].mean(axis=(1, 2))
              - c[:, :, :, 0].mean(axis=(1, 2))) / max(float(cell_side[2]), 1e-15)
        grad_vec = np.stack([gx, gy, gz], axis=1)
        grad_mag = np.linalg.norm(grad_vec, axis=1)
        w_mean = cur_corners.mean(axis=1)

        # cell 中心的世界坐标（无条件计算，供空间锚定与距离约束共用）
        centers_world = bmin[None, :] + (cur_cells + 0.5) * cell_side[None, :]

        # 到 loop 的距离（同时供 near 与 cross 的距离约束使用）
        d_loop, _ = loop_tree.query(centers_world)

        # grad_active 的空间锚定
        if R_max is not None:
            near = d_loop < R_max
        else:
            near = np.ones(n, dtype=bool)

        # 相对判据
        r = float(refine_ratio)
        if r <= 0.0 or not near.any():
            active = np.zeros(n, dtype=bool)
            thresh = float("nan")
        elif r >= 1.0:
            active = near.copy()
            thresh = float("nan")
        else:
            near_grads = grad_mag[near]
            thresh = float(np.percentile(near_grads, 100.0 * (1.0 - r)))
            active = near & (grad_mag >= thresh)
            if not active.any() and near.any():
                masked = np.where(near, grad_mag, -np.inf)
                best = int(np.argmax(masked))
                active = np.zeros(n, dtype=bool)
                active[best] = True

        # —— Stage 4.1b: 强制覆盖 loop 顶点所在 cell ——
        # 保证每个 loop 顶点上方都有 L_max cell，否则补片无法与 loop
        # 连续对接。这是尺度无关的绝对约束，不依赖 |∇w| 排序。
        forced = np.zeros(n, dtype=bool)
        if loop_idx_fine.shape[0] > 0 and n > 0:
            cell_index_map = {
                (int(cc[0]), int(cc[1]), int(cc[2])): idx
                for idx, cc in enumerate(cur_cells)
            }
            for ix, iy, iz in loop_idx_fine:
                ckey = (int(ix) // int(cur_step),
                        int(iy) // int(cur_step),
                        int(iz) // int(cur_step))
                j = cell_index_map.get(ckey)
                if j is not None:
                    forced[j] = True

        # 等值面穿过判据：8 角点跨过 c* 的 cell 一律纳入。
        # 不再叠加距离约束——cap 与 shell 在 3D 中到 loop 的距离量级相同，
        # 用距离无法区分，只会把整块 cap 切碎（见 cross_factor 三档对比）。
        # cap/shell 的语义分离应改由面片法向等几何判据处理。
        w_min_c = cur_corners.min(axis=1)
        w_max_c = cur_corners.max(axis=1)
        cross_raw = (w_min_c < c_star_auto) & (c_star_auto < w_max_c)
        cross = cross_raw

        # 2D 投影量仍计算，仅作诊断打印（不影响 cross 判定）。
        rel_cur = centers_world - loop_centroid[None, :]
        u_coord = rel_cur @ loop_u
        v_coord = rel_cur @ loop_v
        n_coord = rel_cur @ loop_n
        inside_2d = _points_in_polygon_2d(
            np.column_stack([u_coord, v_coord]), loop_2d
        )

        n_active_from_grad = int(active.sum())
        n_forced = int(forced.sum())
        n_cross_raw = int(cross_raw.sum())
        n_cross_only = int((cross & ~active & ~forced).sum())
        n_cross_inside = int((cross_raw & inside_2d).sum())
        active = active | forced | cross
        n_active = int(active.sum())
        n_near = int(near.sum())

        levels_data.append({
            "level": int(level),
            "cells": cur_cells.copy(),
            "cell_step_abs": int(cur_step),
            "cell_side_world": cell_side.copy(),
            "corners_w": cur_corners.copy(),
            "grad_mag": grad_mag.copy(),
            "grad_vec": grad_vec.copy(),
            "w_mean": w_mean.copy(),
            "active": active.copy(),
            "n_active": n_active,
            "n_total": int(n),
            "n_near": n_near,
            "thresh": float(thresh),
            "bbox": (bmin.copy(), bmax.copy()),
        })

        if verbose:
            print(f"  [AMR] L{level}: cells={n}, near={n_near}, "
                  f"grad_active={n_active_from_grad}, "
                  f"cross_raw={n_cross_raw}, "
                  f"cross_added={n_cross_only}, "
                  f"cross_inside={n_cross_inside}, "
                  f"forced_loop={n_forced}, "
                  f"active={n_active} "
                  f"({100.0 * n_active / max(n, 1):.1f}%), "
                  f"cell_side={side_scalar:.6f}, thresh={thresh:.4f}",
                  flush=True)

        if level >= int(max_level):
            break
        if n_active == 0:
            if verbose:
                print(f"  [AMR] L{level}: no active cells, stopping.",
                      flush=True)
            break

        # ---------------- 对活跃体素细分 ----------------
        active_cells = cur_cells[active]
        next_step = int(cur_step) // 2

        new_cells = []
        new_corner_ids = []
        to_sample = set()

        for ci, cj, ck in active_cells:
            bx = int(ci) * int(cur_step)
            by = int(cj) * int(cur_step)
            bz = int(ck) * int(cur_step)
            for di in (0, 1):
                for dj in (0, 1):
                    for dk in (0, 1):
                        new_cells.append((2 * int(ci) + di,
                                          2 * int(cj) + dj,
                                          2 * int(ck) + dk))
                        corner_ids = []
                        for mm in (0, 1):
                            for nn in (0, 1):
                                for pp in (0, 1):
                                    ix = bx + (di + mm) * next_step
                                    iy = by + (dj + nn) * next_step
                                    iz = bz + (dk + pp) * next_step
                                    corner_ids.append((ix, iy, iz))
                                    if (ix, iy, iz) not in w_cache:
                                        to_sample.add((ix, iy, iz))
                        new_corner_ids.append(corner_ids)

        _ensure_sampled(list(to_sample))

        cur_cells = np.array(new_cells, dtype=np.int64)
        cur_corners = np.array(
            [[w_cache[ci] for ci in cc] for cc in new_corner_ids],
            dtype=np.float64,
        )
        cur_step = int(next_step)

    return {
        "levels": levels_data,
        "bbox": (bmin, bmax),
        "dx_fine": dx,
        "n_w_evaluated": int(len(w_cache)),
        "c_star": float(c_star_auto),
    }


def _amr_cells_to_cube_mesh(levels_data, mode="active", stride=1, alpha=40):
    """
    将 AMR 立方体渲染为网格。

    mode = "active": 只显示每层被选为活跃（将被细分）的立方体。
    mode = "leaves": 只显示不再细分的叶子立方体（低层未活跃 + 最高层全部）。
    stride > 1: 对显示的立方体按步长降采样。

    颜色按层：L0 蓝 / L1 绿 / L2 黄 / L3 红。
    """
    base_cube = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    base_cube.apply_translation((0.5, 0.5, 0.5))
    bv = np.asarray(base_cube.vertices, dtype=np.float64)
    bf = np.asarray(base_cube.faces, dtype=np.int64)
    n_v = len(bv)
    n_f = len(bf)

    max_level = max(ld["level"] for ld in levels_data)

    all_v, all_f, all_c = [], [], []
    v_offset = 0

    for ld in levels_data:
        level = ld["level"]
        cells = ld["cells"]
        active = ld["active"]

        if mode == "active":
            keep = active
        elif mode == "leaves":
            if level == max_level:
                keep = np.ones(len(cells), dtype=bool)
            else:
                keep = ~active
        else:
            keep = np.ones(len(cells), dtype=bool)

        if not keep.any():
            continue

        kept = cells[keep]
        if stride > 1:
            kept = kept[::stride]
        if len(kept) == 0:
            continue

        bmin = ld["bbox"][0]
        side = ld["cell_side_world"]

        color = _LEVEL_PALETTE[level % len(_LEVEL_PALETTE)].copy()
        color[3] = int(np.clip(alpha, 0, 255))

        for ci, cj, ck in kept:
            origin = bmin + np.array([ci, cj, ck], dtype=np.float64) * side
            verts = origin[None, :] + bv * side[None, :]
            all_v.append(verts)
            all_f.append(bf + v_offset)
            all_c.append(np.tile(color, (n_f, 1)))
            v_offset += n_v

    if not all_v:
        return None

    mesh = trimesh.Trimesh(
        vertices=np.vstack(all_v),
        faces=np.vstack(all_f),
        process=False,
    )
    mesh.visual.face_colors = np.vstack(all_c).astype(np.uint8)
    return mesh


def _amr_cells_to_point_cloud(levels_data, alpha=180):
    """把 AMR 单元中心渲染为点云，按层着色。"""
    pts_all, cols_all = [], []
    for ld in levels_data:
        cells = ld["cells"]
        if len(cells) == 0:
            continue
        side = ld["cell_side_world"]
        centers = ld["bbox"][0][None, :] + (cells + 0.5) * side[None, :]
        color = _LEVEL_PALETTE[ld["level"] % len(_LEVEL_PALETTE)]
        cols = np.tile(color, (len(centers), 1)).astype(np.uint8)
        cols[:, 3] = int(np.clip(alpha, 0, 255))
        pts_all.append(centers)
        cols_all.append(cols)
    if not pts_all:
        return None
    return trimesh.PointCloud(np.vstack(pts_all), np.vstack(cols_all))


def _amr_cells_to_arrows(levels_data, stride=2, alpha=220,
                         length_scale=1.0, mag_ref_percentile=90.0,
                         min_len_frac=0.2, thin_r_frac=0.02,
                         min_mag_frac=0.001):
    """在 AMR 单元中心生成梯度箭头（每层一个颜色）。"""
    base_arrow = _make_arrow_primitive(
        shaft_radius=1.0, shaft_length=0.7,
        head_radius=1.8, head_length=0.3, sections=6,
    )
    bv = np.asarray(base_arrow.vertices, dtype=np.float64)
    bf = np.asarray(base_arrow.faces, dtype=np.int64)
    n_v = len(bv)
    n_f = len(bf)
    z_axis = np.array([0.0, 0.0, 1.0])

    meshes = []
    total = 0

    for ld in levels_data:
        cells = ld["cells"]
        if len(cells) == 0:
            continue
        side = ld["cell_side_world"]
        bmin = ld["bbox"][0]

        if stride > 1:
            idx = np.arange(0, len(cells), stride)
        else:
            idx = np.arange(len(cells))
        if len(idx) == 0:
            continue

        gv = ld["grad_vec"][idx]
        gm = ld["grad_mag"][idx]
        cc = cells[idx]

        max_mag = float(gm.max()) if len(gm) else 0.0
        if max_mag < 1e-15:
            continue
        keep = gm > min_mag_frac * max_mag
        if not keep.any():
            continue
        gv, gm, cc = gv[keep], gm[keep], cc[keep]
        dirs = gv / gm[:, None]

        ref = float(np.percentile(gm, mag_ref_percentile))
        if ref < 1e-15:
            ref = max_mag
        t = np.maximum(np.clip(gm / ref, 0.0, 1.0), min_len_frac)

        sample_spacing = float(np.mean(side))
        base_max_len = 0.9 * sample_spacing * float(length_scale)
        lengths = base_max_len * t
        r_world = max(thin_r_frac * base_max_len, 1e-12)

        origins = bmin[None, :] + (cc + 0.5) * side[None, :]

        n_arrows = len(origins)
        all_v = np.empty((n_arrows * n_v, 3), dtype=np.float64)
        all_f = np.empty((n_arrows * n_f, 3), dtype=np.int64)
        color = _LEVEL_PALETTE[ld["level"] % len(_LEVEL_PALETTE)].copy()
        color[3] = int(np.clip(alpha, 0, 255))
        all_c = np.empty((n_arrows * n_f, 4), dtype=np.uint8)

        for i in range(n_arrows):
            d = dirs[i]
            c = float(np.dot(z_axis, d))
            if c > 1.0 - 1e-10:
                Rm = np.eye(3)
            elif c < -1.0 + 1e-10:
                Rm = np.diag([1.0, -1.0, -1.0])
            else:
                v = np.cross(z_axis, d)
                sn = float(np.linalg.norm(v))
                vx = np.array([
                    [0.0, -v[2], v[1]],
                    [v[2], 0.0, -v[0]],
                    [-v[1], v[0], 0.0],
                ])
                Rm = np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (sn * sn))

            scale = np.array([r_world, r_world, float(lengths[i])])
            vw = (bv * scale) @ Rm.T + origins[i]

            v0 = i * n_v
            all_v[v0:v0 + n_v] = vw
            f0 = i * n_f
            all_f[f0:f0 + n_f] = bf + v0
            all_c[f0:f0 + n_f] = color

        m = trimesh.Trimesh(vertices=all_v, faces=all_f, process=False)
        m.visual.face_colors = all_c
        meshes.append(m)
        total += n_arrows

    if not meshes:
        return None, {"n_arrows": 0}
    arrow_mesh = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
    return arrow_mesh, {"n_arrows": total}


def _gwn_stage4ab_analyze(source_mesh, loop_pts, field_data, verbose=True):
    """
    Stage 4a + 4b：
      4a — 计算 c* = median(w(loop_pts))，并报告其稳定性指标；
      4b — 按 (w_min < c* < w_max) 与"含 loop 顶点"过滤最细层的叶子，
           报告稀疏采样比率与 loop 覆盖率。

    不生成任何 MC 三角形。
    """
    from scipy.spatial import cKDTree

    loop_pts = np.asarray(loop_pts, dtype=np.float64)
    n_loop = int(loop_pts.shape[0])

    # ---- 4a: c* ----
    # 优先复用 AMR 内部计算出的 c*（方案 A 后已包含在 field_data 中），
    # 未提供时回退到独立计算。
    if "c_star" in field_data:
        c_star = float(field_data["c_star"])
        w_loop = compute_gwn_on_grid(source_mesh, loop_pts, progress=False)
    else:
        w_loop = compute_gwn_on_grid(source_mesh, loop_pts, progress=False)
        c_star = float(np.median(w_loop))
    c_star_std = float(np.std(w_loop))
    c_star_iqr = float(np.percentile(w_loop, 75) - np.percentile(w_loop, 25))

    levels_data = field_data["levels"]
    bmin, bmax = field_data["bbox"]
    bbox_size = bmax - bmin

    w_min_all = float(min(ld["corners_w"].min() for ld in levels_data))
    w_max_all = float(max(ld["corners_w"].max() for ld in levels_data))
    w_span = max(w_max_all - w_min_all, 1e-12)
    c_star_rel_std = c_star_std / w_span

    # ---- 4b: 叶子过滤 ----
    finest = levels_data[-1]
    cells = finest["cells"]
    corners = finest["corners_w"]          # (N, 8)
    cell_side = np.asarray(finest["cell_side_world"], dtype=np.float64)
    n_leaves_total = int(len(cells))

    w_min_cell = corners.min(axis=1)
    w_max_cell = corners.max(axis=1)
    cross_mask = (w_min_cell < c_star) & (c_star < w_max_cell)

    # 每 cell 中心的世界坐标
    centers = bmin[None, :] + (cells + 0.5) * cell_side[None, :]

    # force：loop 顶点所在的最近 cell
    if n_loop > 0:
        tree = cKDTree(centers)
        _, nearest = tree.query(loop_pts)
        forced_idx = np.unique(np.asarray(nearest, dtype=np.int64))
        forced_mask = np.zeros(n_leaves_total, dtype=bool)
        forced_mask[forced_idx] = True
    else:
        forced_mask = np.zeros(n_leaves_total, dtype=bool)

    keep_mask = cross_mask | forced_mask

    n_leaves_cross = int(cross_mask.sum())
    n_leaves_forced = int(forced_mask.sum())
    n_leaves_both = int((cross_mask & forced_mask).sum())
    n_leaves_kept = int(keep_mask.sum())

    # loop 覆盖检查：每个 loop 顶点是否落在某个 L_max cell 内
    if n_loop > 0:
        tree = cKDTree(centers)
        d_loop_to_finest, _ = tree.query(loop_pts)
        cell_half_diag = 0.5 * float(np.sqrt(np.sum(cell_side ** 2)))
        loop_covered = d_loop_to_finest < cell_half_diag * 1.2
        n_loop_covered = int(loop_covered.sum())
    else:
        n_loop_covered = 0
    loop_coverage_ratio = n_loop_covered / max(n_loop, 1)

    # 稀疏度：L_max 分辨率下的等效均匀网格 cell 数
    if float(cell_side.max()) > 0:
        R_target_estimate = int(round(
            float(np.max(bbox_size) / np.max(cell_side))
        ))
    else:
        R_target_estimate = 0
    n_uniform_equiv = R_target_estimate ** 3
    sparsity_factor = n_uniform_equiv / max(n_leaves_kept, 1)

    n_w_evaluated = int(field_data.get("n_w_evaluated", -1))

    return {
        "n_loop": n_loop,
        "c_star": c_star,
        "c_star_std": c_star_std,
        "c_star_iqr": c_star_iqr,
        "w_min": w_min_all,
        "w_max": w_max_all,
        "w_span": w_span,
        "c_star_rel_std": c_star_rel_std,
        "n_leaves_total": n_leaves_total,
        "n_leaves_cross": n_leaves_cross,
        "n_leaves_forced": n_leaves_forced,
        "n_leaves_both": n_leaves_both,
        "n_leaves_kept": n_leaves_kept,
        "loop_coverage_ratio": loop_coverage_ratio,
        "n_loop_covered": n_loop_covered,
        "R_target_estimate": R_target_estimate,
        "n_uniform_equiv": n_uniform_equiv,
        "sparsity_factor": sparsity_factor,
        "n_w_evaluated": n_w_evaluated,
        "keep_mask": keep_mask,
    }


def _print_gwn_stage4ab(stats, verbose=True):
    if not verbose:
        return
    ns = stats
    print("\n=== Stage 4a: c* 稳定性 ===")
    print(f"  c_star            = {ns['c_star']:+.6f}")
    print(f"  c_star_std        = {ns['c_star_std']:.6f}")
    print(f"  c_star_iqr        = {ns['c_star_iqr']:.6f}")
    print(f"  w range (AMR)     = [{ns['w_min']:+.4f}, {ns['w_max']:+.4f}]")
    rel = ns["c_star_rel_std"]
    flag_rel = "OK" if rel < 0.15 else ("WARN" if rel < 0.4 else "FAIL")
    print(f"  c_star_rel_std    = {rel:.4f}  [{flag_rel}]")

    print("\n=== Stage 4b: 稀疏叶子覆盖 ===")
    print(f"  R_target_estimate = {ns['R_target_estimate']}")
    print(f"  n_leaves_total    = {ns['n_leaves_total']}")
    print(f"  n_leaves_cross    = {ns['n_leaves_cross']}   (w_min < c* < w_max)")
    print(f"  n_leaves_forced   = {ns['n_leaves_forced']}   (loop 顶点所在 cell)")
    print(f"  n_leaves_both     = {ns['n_leaves_both']}")
    print(f"  n_leaves_kept     = {ns['n_leaves_kept']}")
    print(f"  n_uniform_equiv   = {ns['n_uniform_equiv']}")
    sp = ns["sparsity_factor"]
    flag_sp = "OK" if sp > 20 else ("WARN" if sp > 5 else "FAIL")
    print(f"  sparsity_factor   = {sp:.1f}  [{flag_sp}]")
    cov = ns["loop_coverage_ratio"]
    flag_cov = "OK" if cov > 0.95 else ("WARN" if cov > 0.7 else "FAIL")
    print(f"  loop_coverage     = {ns['n_loop_covered']} / {ns['n_loop']} "
          f"({100.0 * cov:.1f}%)  [{flag_cov}]")
    print(f"  n_w_evaluated     = {ns['n_w_evaluated']}   (GWN 实际求值次数)")

    verdict = "ok_to_proceed"
    if ns["n_leaves_total"] == 0:
        verdict = "no_leaves_at_finest_level"
    elif ns["n_leaves_kept"] == 0:
        verdict = "no_leaves_kept"
    elif ns["n_leaves_cross"] == 0:
        verdict = "no_cells_cross_c_star"
    elif cov < 0.7:
        verdict = "loop_coverage_too_low"
    print(f"\n  Stage 4.1 verdict = {verdict}")


# ---------------------------------------------------------------------------
# Stage 4.2：稀疏 Marching Cubes 提取
# ---------------------------------------------------------------------------

def _stage4_sparse_mc_extract(field_data, stage4ab,
                              max_dense_cells=25_000_000,
                              verbose=True):
    """
    在 Stage 4.1 保留的叶子上做稀疏 MC 提取 level = c* 的等值面。

    方法：
      1. 用保留叶子的角点值重建成稠密数组（未填充处 = c*）；
      2. 在稠密数组上跑一次 skimage.marching_cubes（高效且数值稳定）；
      3. 按三角形重心是否位于保留立方体内部过滤；
      4. 重映射顶点，输出紧凑的 patch mesh。

    返回 dict：success / reason / patch_mesh / n_triangles / ...
    """
    from skimage import measure as sk_measure

    levels_data = field_data["levels"]
    finest = levels_data[-1]
    bmin, bmax = field_data["bbox"]
    dx = np.asarray(field_data["dx_fine"], dtype=np.float64)

    cells = np.asarray(finest["cells"], dtype=np.int64)          # (N, 3)
    corners = np.asarray(finest["corners_w"], dtype=np.float64)  # (N, 8)
    keep_mask = np.asarray(stage4ab["keep_mask"], dtype=bool)
    c_star = float(stage4ab["c_star"])

    kept_idx = np.where(keep_mask)[0]
    n_kept = int(len(kept_idx))
    if n_kept == 0:
        return {"success": False, "reason": "no_kept_leaves",
                "patch_mesh": None, "n_triangles": 0, "n_vertices": 0,
                "n_leaves_with_triangles": 0, "n_leaves_empty": 0}

    kept_cells = cells[kept_idx]
    ci_min, cj_min, ck_min = kept_cells.min(axis=0)
    ci_max, cj_max, ck_max = kept_cells.max(axis=0)

    nx = int(ci_max - ci_min) + 2
    ny = int(cj_max - cj_min) + 2
    nz = int(ck_max - ck_min) + 2
    if nx * ny * nz > max_dense_cells:
        return {"success": False,
                "reason": f"dense_too_large ({nx}x{ny}x{nz})",
                "patch_mesh": None, "n_triangles": 0, "n_vertices": 0,
                "n_leaves_with_triangles": 0, "n_leaves_empty": n_kept}

    # 稠密数组：未填充处 = c*（正好位于临界面，不会产生假三角形）
    w_dense = np.full((nx, ny, nz), c_star, dtype=np.float64)
    in_kept = np.zeros((nx - 1, ny - 1, nz - 1), dtype=bool)

    # 每个保留叶子的 8 个角点，按 (mm, nn, pp) 顺序：idx = mm*4 + nn*2 + pp
    offsets = [(a, b, c, a * 4 + b * 2 + c)
               for a in (0, 1) for b in (0, 1) for c in (0, 1)]

    for kk in range(n_kept):
        cidx = kept_cells[kk]
        si = int(cidx[0]) - int(ci_min)
        sj = int(cidx[1]) - int(cj_min)
        sk = int(cidx[2]) - int(ck_min)
        if si < 0 or sj < 0 or sk < 0:
            continue
        if si + 1 >= nx or sj + 1 >= ny or sk + 1 >= nz:
            continue
        cv = corners[kept_idx[kk]]
        for a, b, c, idx in offsets:
            w_dense[si + a, sj + b, sk + c] = float(cv[idx])
        in_kept[si, sj, sk] = True

    # MC
    try:
        verts_mc, faces_mc, _, _ = sk_measure.marching_cubes(
            w_dense, level=c_star,
            spacing=(float(dx[0]), float(dx[1]), float(dx[2])),
        )
    except Exception as e:
        return {"success": False, "reason": f"mc_error: {e}",
                "patch_mesh": None, "n_triangles": 0, "n_vertices": 0,
                "n_leaves_with_triangles": 0, "n_leaves_empty": n_kept}

    if len(faces_mc) == 0:
        return {"success": False, "reason": "mc_empty",
                "patch_mesh": None, "n_triangles": 0, "n_vertices": 0,
                "n_leaves_with_triangles": 0, "n_leaves_empty": n_kept}

    offset_world = bmin + np.array([ci_min, cj_min, ck_min],
                                   dtype=np.float64) * dx
    verts_world = verts_mc + offset_world[None, :]

    # 按重心是否在保留立方体内部过滤
    tri_center = verts_world[faces_mc].mean(axis=1)  # (F, 3)
    gi = (tri_center[:, 0] - bmin[0]) / float(dx[0])
    gj = (tri_center[:, 1] - bmin[1]) / float(dx[1])
    gk = (tri_center[:, 2] - bmin[2]) / float(dx[2])
    s_i = np.floor(gi).astype(np.int64) - int(ci_min)
    s_j = np.floor(gj).astype(np.int64) - int(cj_min)
    s_k = np.floor(gk).astype(np.int64) - int(ck_min)

    valid = (
        (s_i >= 0) & (s_i < nx - 1) &
        (s_j >= 0) & (s_j < ny - 1) &
        (s_k >= 0) & (s_k < nz - 1)
    )
    keep = np.zeros(len(faces_mc), dtype=bool)
    if valid.any():
        keep[valid] = in_kept[s_i[valid], s_j[valid], s_k[valid]]

    n_kept_tri = int(keep.sum())
    if n_kept_tri == 0:
        return {"success": False, "reason": "all_triangles_filtered",
                "patch_mesh": None, "n_triangles": 0, "n_vertices": 0,
                "n_leaves_with_triangles": 0, "n_leaves_empty": n_kept}

    faces_kept = faces_mc[keep]

    # 顶点重映射
    used = np.unique(faces_kept.ravel())
    remap = -np.ones(len(verts_world), dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    verts_final = verts_world[used]
    faces_final = remap[faces_kept]

    patch_mesh = trimesh.Trimesh(vertices=verts_final,
                                 faces=faces_final, process=False)
    try:
        patch_mesh.merge_vertices()
    except Exception:
        pass

    # 计算产生三角形的叶子数
    leaf_keys_kept = set(zip(
        (kept_cells[:, 0] - ci_min).tolist(),
        (kept_cells[:, 1] - cj_min).tolist(),
        (kept_cells[:, 2] - ck_min).tolist(),
    ))
    tri_leaf_keys = set(zip(
        s_i[keep].tolist(), s_j[keep].tolist(), s_k[keep].tolist(),
    ))
    n_with_tri = len(leaf_keys_kept & tri_leaf_keys)

    if verbose:
        print(f"  [Stage 4c] 稠密网格 {nx}x{ny}x{nz}, "
              f"保留叶子 {n_kept}, "
              f"有三角形的叶子 {n_with_tri}")

    return {
        "success": True,
        "reason": None,
        "patch_mesh": patch_mesh,
        "n_triangles": n_kept_tri,
        "n_vertices": int(len(verts_final)),
        "n_leaves_with_triangles": n_with_tri,
        "n_leaves_empty": n_kept - n_with_tri,
        "dense_shape": (nx, ny, nz),
    }


def _stage4_topology_and_snap(loop_pts, patch_mesh,
                              bbox_diag=None, verbose=True):
    """
    Stage 4d：patch 的拓扑与吸附可行性体检。
    """
    from scipy.spatial import cKDTree

    out = {
        "n_components": 0,
        "chi_per_component": [],
        "main_component_index": None,
        "main_component_score": None,       # 新增：主分量的对称 Hausdorff 值
        "component_hausdorff": [],          # 新增：每个分量的对称 Hausdorff 值
        "outer_ring_edges": 0,
        "snap_dist_max": float("nan"),
        "snap_dist_mean": float("nan"),
        "snap_dist_p90": float("nan"),
        "snap_dist_rel": float("nan"),
        "snap_collisions": 0,
    }

    if patch_mesh is None or len(patch_mesh.faces) == 0:
        return out

    try:
        comps = patch_mesh.split(only_watertight=False)
    except Exception:
        comps = [patch_mesh]

    out["n_components"] = len(comps)
    chi_per = []
    for c in comps:
        try:
            chi_per.append(int(c.euler_number))
        except Exception:
            chi_per.append(None)
    out["chi_per_component"] = chi_per

    if not comps:
        return out

    def _component_boundary_info(comp):
        """
        计算分量的边界顶点：
          - 只被一个面共享的边的顶点集合；
          - 同时返回 edge_map（用于 outer_ring 计数）；
          - 若分量水密（无边界边），返回全部顶点作为"边界"，
            此时 Hausdorff 退化为全点云比较。
        """
        em = {}
        for f in np.asarray(comp.faces, dtype=np.int64):
            a, b, c = int(f[0]), int(f[1]), int(f[2])
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                em[key] = em.get(key, 0) + 1

        boundary_verts_set = set()
        for (a, b), cnt in em.items():
            if cnt == 1:
                boundary_verts_set.add(a)
                boundary_verts_set.add(b)

        outer_ring_cnt = int(sum(1 for cnt in em.values() if cnt == 1))

        if not boundary_verts_set:
            pts = np.asarray(comp.vertices, dtype=np.float64)
        else:
            idx = np.array(sorted(boundary_verts_set), dtype=np.int64)
            pts = np.asarray(comp.vertices, dtype=np.float64)[idx]

        return pts, outer_ring_cnt

    # 主分量选择：以"边界 ↔ loop"的对称 Hausdorff 距离最小者为 cap-like。
    # 原判据（分量质心与 loop 质心距离最小）会挑到"cap + shell 连成一体"
    # 的袜套状合体分量（其 outer_ring 远大于 loop 边数，见 Stage 4d 报告）。
    # 对称 Hausdorff 与目标"以 loop 为边界的盘"直接对齐：
    #   - 真正的 cap：两侧距离都 ≈ 0；
    #   - 沿网格表面延伸的 shell：boundary → loop 方向较大，被排除。
    loop_tree = cKDTree(loop_pts)
    infos = []
    hausdorffs = []
    for c in comps:
        bpts, outer_ring_cnt = _component_boundary_info(c)
        if len(bpts) == 0:
            infos.append({"boundary_pts": None, "tree": None,
                          "outer_ring": outer_ring_cnt, "d_loop": None})
            hausdorffs.append(np.inf)
            continue
        btree = cKDTree(bpts)
        d_lb, _ = btree.query(loop_pts)         # loop → boundary
        d_bl, _ = loop_tree.query(bpts)         # boundary → loop
        h = float(max(d_lb.max(), d_bl.max()))
        infos.append({"boundary_pts": bpts, "tree": btree,
                      "outer_ring": outer_ring_cnt, "d_loop": d_lb})
        hausdorffs.append(h)

    out["component_hausdorff"] = [float(h) for h in hausdorffs]
    main_idx = int(np.argmin(hausdorffs))
    out["main_component_index"] = main_idx
    out["main_component_score"] = float(hausdorffs[main_idx])
    main = comps[main_idx]
    info = infos[main_idx]
    out["outer_ring_edges"] = int(info["outer_ring"])

    if len(main.vertices) == 0:
        return out

    boundary_pts = info["boundary_pts"]
    if boundary_pts is None or len(boundary_pts) == 0:
        boundary_pts = np.asarray(main.vertices, dtype=np.float64)

    tree = info["tree"] if info["tree"] is not None else cKDTree(boundary_pts)
    d_loop, nn_idx = tree.query(loop_pts)

    out["snap_dist_max"] = float(np.max(d_loop))
    out["snap_dist_mean"] = float(np.mean(d_loop))
    out["snap_dist_p90"] = float(np.percentile(d_loop, 90))
    if bbox_diag is not None and bbox_diag > 0:
        out["snap_dist_rel"] = float(out["snap_dist_max"] / bbox_diag)

    # 碰撞：相邻 loop 顶点映射到同一个 patch 边界顶点
    n_loop = len(loop_pts)
    collisions = 0
    for i in range(n_loop):
        j = (i + 1) % n_loop
        if nn_idx[i] == nn_idx[j]:
            collisions += 1
    out["snap_collisions"] = int(collisions)

    return out


def _print_gwn_stage4cd(mc_stats, topo_stats, verbose=True):
    if not verbose:
        return
    print("\n=== Stage 4c: 稀疏 MC 提取 ===")
    ms = mc_stats
    print(f"  success            = {ms.get('success')}")
    if not ms.get("success"):
        print(f"  reason             = {ms.get('reason')}")
        return
    print(f"  n_triangles        = {ms['n_triangles']}")
    print(f"  n_vertices         = {ms['n_vertices']}")
    print(f"  n_leaves_with_tri  = {ms['n_leaves_with_triangles']}")
    print(f"  n_leaves_empty     = {ms['n_leaves_empty']}")
    flag_ok = "[OK]" if ms['n_leaves_empty'] < 0.2 * (
        ms['n_leaves_empty'] + ms['n_leaves_with_triangles']
    ) else "[WARN]"
    print(f"  empty_frac_flag    = {flag_ok}")

    print("\n=== Stage 4d: 拓扑 + 吸附 ===")
    ts = topo_stats
    print(f"  n_components       = {ts['n_components']}")
    print(f"  chi_per_component  = {ts['chi_per_component']}")
    hs = ts.get("component_hausdorff") or []
    if hs:
        hs_str = ", ".join(f"{h:.4f}" for h in hs[:8])
        extra = "" if len(hs) <= 8 else f", ...(+{len(hs) - 8})"
        print(f"  component_hausdorff = [{hs_str}{extra}]")
    mcs = ts.get("main_component_score")
    if mcs is not None:
        print(f"  main_component_score = {mcs:.6f}")
    print(f"  outer_ring_edges   = {ts['outer_ring_edges']}")

    cov_flag = "OK" if ts['n_components'] == 1 else "WARN"
    print(f"  single_component   = [{cov_flag}]")

    rel = ts.get("snap_dist_rel", float("nan"))
    flag_snap = "OK" if (np.isfinite(rel) and rel < 0.01) else \
                ("WARN" if np.isfinite(rel) and rel < 0.05 else "FAIL")
    print(f"  snap_dist_max      = {ts['snap_dist_max']:.6f}")
    print(f"  snap_dist_mean     = {ts['snap_dist_mean']:.6f}")
    print(f"  snap_dist_p90      = {ts['snap_dist_p90']:.6f}")
    print(f"  snap_dist_rel      = {rel:.6f}  [{flag_snap}]")
    print(f"  snap_collisions    = {ts['snap_collisions']}")

    verdict = "ok_to_proceed"
    if not ms.get("success"):
        verdict = f"mc_{ms.get('reason', 'failed')}"
    elif ts['n_components'] != 1:
        verdict = "patch_multi_component"
    elif ts['snap_collisions'] > 0:
        verdict = "boundary_collapsed"
    elif not np.isfinite(rel) or rel >= 0.05:
        verdict = "snap_too_far"
    print(f"\n  Stage 4.2 verdict = {verdict}")


def _gwn_adaptive_diagnose(mesh, loop_vertices, output_dir=None,
                           base_res=16, max_level=3, refine_ratio=0.1,
                           pad_ratio=0.2, distance_factor=20.0,
                           verbose=True,
                           gwn_mesh=None,
                           arrow_stride=2, arrow_scale=1.0,
                           arrow_min_mag_frac=0.001,
                           cube_mode="active", cube_stride=1,
                           cube_alpha=40,
                           focus_patch=False,
                           stage4=False, stage4_target_res=128):
    loop_vertices = [int(v) for v in loop_vertices]
    n = len(loop_vertices)
    if n < 3:
        return {"point_cloud": None, "arrows": None, "cubes": None,
                "stats": {"error": "loop_too_short"}, "slice_paths": []}

    loop_pts = np.asarray(mesh.vertices[loop_vertices], dtype=np.float64)
    source_mesh = gwn_mesh if gwn_mesh is not None else mesh
    if verbose:
        tag = "组件网格" if gwn_mesh is not None else "全网格"
        print(f"  [GWN-AMR] GWN 计算源: {tag} "
              f"({len(source_mesh.vertices)} 顶点, "
              f"{len(source_mesh.faces)} 面)", flush=True)

    source_mesh, winding_fixed = _ensure_consistent_winding(
        source_mesh, verbose=verbose
    )

    try:
        field_data = _compute_amr_gwn_field_octree(
            source_mesh, loop_pts,
            base_res=int(base_res),
            max_level=int(max_level),
            refine_ratio=float(refine_ratio),
            pad_ratio=float(pad_ratio),
            distance_factor=(
                float(distance_factor) if distance_factor is not None else None
            ),
            verbose=verbose,
        )
    except Exception as e:
        if verbose:
            print(f"  [GWN-AMR] 场计算失败: {e}", flush=True)
        return {"point_cloud": None, "arrows": None, "cubes": None,
                "stats": {"error": str(e)}, "slice_paths": []}

    stage4_stats = None
    if stage4:
        try:
            stage4_stats = _gwn_stage4ab_analyze(
                source_mesh, loop_pts, field_data, verbose=verbose,
            )
            _print_gwn_stage4ab(stage4_stats, verbose=verbose)
        except Exception as e:
            if verbose:
                print(f"  [GWN-AMR] Stage 4.1 分析失败: {e}", flush=True)
                import traceback
                traceback.print_exc()
            stage4_stats = None

    stage4_mc_stats = None
    stage4_topo_stats = None
    stage4_patch_mesh = None

    if stage4:
        try:
            stage4_mc_stats = _stage4_sparse_mc_extract(
                field_data, stage4_stats, verbose=verbose,
            )
            if stage4_mc_stats.get("patch_mesh") is not None:
                stage4_patch_mesh = stage4_mc_stats["patch_mesh"]
                bbox_vec = field_data["bbox"][1] - field_data["bbox"][0]
                bbox_diag = float(np.linalg.norm(bbox_vec))
                stage4_topo_stats = _stage4_topology_and_snap(
                    loop_pts, stage4_patch_mesh,
                    bbox_diag=bbox_diag, verbose=verbose,
                )
                _print_gwn_stage4cd(stage4_mc_stats, stage4_topo_stats,
                                    verbose=verbose)
            else:
                if verbose:
                    print("  [Stage 4c] 未生成 patch mesh")
        except Exception as e:
            if verbose:
                print(f"  [Stage 4.2] 分析失败: {e}", flush=True)
                import traceback
                traceback.print_exc()
            stage4_mc_stats = None
            stage4_topo_stats = None
            stage4_patch_mesh = None

    levels_data = field_data["levels"]

    if focus_patch:
        # 聚焦模式：只保留 patch（下游由调用方叠加），隐藏立方体/点云/箭头
        pc = None
        arrows = None
        arrow_stats = {"n_arrows": 0}
        cubes = None
        if verbose:
            print("  [GWN-AMR] 聚焦模式：已隐藏立方体、点云与梯度箭头",
                  flush=True)
    else:
        pc = None
        try:
            pc = _amr_cells_to_point_cloud(levels_data, alpha=180)
        except Exception as e:
            if verbose:
                print(f"  [GWN-AMR] 点云构建失败: {e}", flush=True)

        arrows = None
        arrow_stats = {"n_arrows": 0}
        try:
            arrows, arrow_stats = _amr_cells_to_arrows(
                levels_data,
                stride=int(arrow_stride),
                length_scale=float(arrow_scale),
                min_mag_frac=float(arrow_min_mag_frac),
            )
        except Exception as e:
            if verbose:
                print(f"  [GWN-AMR] 箭头构建失败: {e}", flush=True)

        cubes = None
        try:
            cubes = _amr_cells_to_cube_mesh(
                levels_data,
                mode=cube_mode,
                stride=int(cube_stride),
                alpha=int(cube_alpha),
            )
        except Exception as e:
            if verbose:
                print(f"  [GWN-AMR] 立方体构建失败: {e}", flush=True)

    stats = {
        "loop_vertex_count": int(n),
        "n_levels": int(len(levels_data)),
        "levels": [
            {
                "level": int(ld["level"]),
                "n_total": int(ld["n_total"]),
                "n_active": int(ld["n_active"]),
                "n_near": int(ld["n_near"]),
                "active_ratio": float(ld["n_active"] / max(ld["n_total"], 1)),
                "cell_side": [float(x) for x in ld["cell_side_world"]],
                "thresh": float(ld["thresh"]),
            }
            for ld in levels_data
        ],
        "winding_fixed": bool(winding_fixed),
        "n_arrows": int(arrow_stats.get("n_arrows", 0)),
    }

    return {
        "point_cloud": pc,
        "arrows": arrows,
        "cubes": cubes,
        "stats": stats,
        "slice_paths": [],
        "stage4_stats": stage4_stats,
        "stage4_mc_stats": stage4_mc_stats,
        "stage4_topo_stats": stage4_topo_stats,
        "stage4_patch_mesh": stage4_patch_mesh,
    }


def _gwn_mc_diagnose(mesh, loop_vertices, output_dir=None,
                     resolution=48, pad_ratio=0.2, verbose=True,
                     gwn_mesh=None, field_stride=2,
                     gradient_stride=6, gradient_scale=1.0,
                     gradient_color_mode="magnitude",
                     gradient_min_mag_frac=0.001):
    """
    Stage 0 诊断：在给定 loop 上计算 GWN 场、MC 等值面，并导出切片 PNG。

    gwn_mesh : trimesh.Trimesh or None
        用于计算 GWN 的网格。若为 None，使用 `mesh`（全网格）。
        传入局部组件 PLY 可大幅减少计算量。
        `loop_vertices` 始终按原始 `mesh` 的索引解释（用于提取 3D 坐标）。

    返回 dict: {"mc_mesh": Trimesh|None, "stats": {...},
               "slice_paths": [...], "field_pc": PointCloud|None,
               "gradient_arrows": Trimesh|None, "gradient_stats": {...}}
    """
    from scipy.spatial import cKDTree
    from skimage import measure as sk_measure

    loop_vertices = [int(v) for v in loop_vertices]
    n = len(loop_vertices)
    if n < 3:
        return {"mc_mesh": None, "stats": {"error": "loop_too_short"},
                "slice_paths": [], "field_pc": None,
                "gradient_arrows": None, "gradient_stats": {"n_arrows": 0}}

    loop_pts = np.asarray(mesh.vertices[loop_vertices], dtype=np.float64)
    loop_centroid = loop_pts.mean(axis=0)

    source_mesh = gwn_mesh if gwn_mesh is not None else mesh
    if verbose:
        tag = "组件网格" if gwn_mesh is not None else "全网格"
        print(f"  [GWN] GWN 计算源: {tag} "
              f"({len(source_mesh.vertices)} 顶点, {len(source_mesh.faces)} 面)")

    # GWN 依赖有向立体角，必须先统一绕序；否则反向面片的贡献会互相抵消。
    source_mesh, winding_fixed = _ensure_consistent_winding(
        source_mesh, verbose=verbose
    )

    # --- 1. 局部 bbox ---
    vmin = loop_pts.min(axis=0)
    vmax = loop_pts.max(axis=0)
    extent = np.maximum(vmax - vmin, 1e-9)
    pad = float(pad_ratio * extent.max())
    bmin = vmin - pad
    bmax = vmax + pad
    bbox_diag = float(np.linalg.norm(bmax - bmin))

    # --- 2. 网格 ---
    nx = ny = nz = int(max(8, resolution))
    gx = np.linspace(bmin[0], bmax[0], nx)
    gy = np.linspace(bmin[1], bmax[1], ny)
    gz = np.linspace(bmin[2], bmax[2], nz)
    dx = float((bmax[0] - bmin[0]) / max(nx - 1, 1))
    dy = float((bmax[1] - bmin[1]) / max(ny - 1, 1))
    dz = float((bmax[2] - bmin[2]) / max(nz - 1, 1))
    voxel_size = float(np.mean([dx, dy, dz]))

    # --- 3. 采样点 ---
    GX, GY, GZ = np.meshgrid(gx, gy, gz, indexing="ij")
    qpts = np.stack([GX.ravel(), GY.ravel(), GZ.ravel()], axis=1)

    edge_lengths = np.linalg.norm(np.roll(loop_pts, -1, axis=0) - loop_pts, axis=1)
    if verbose:
        print(f"  [GWN] bbox_diag={bbox_diag:.6f}, grid={nx}x{ny}x{nz}, "
              f"voxel={voxel_size:.6f}")
        print(f"  [GWN] loop_edges: min={edge_lengths.min():.6e}, "
              f"median={np.median(edge_lengths):.6e}, max={edge_lengths.max():.6e}")

    # --- 4. GWN ---
    w_flat = compute_gwn_on_grid(source_mesh, qpts, progress=verbose)
    w = w_flat.reshape(nx, ny, nz)
    w_min, w_max = float(w.min()), float(w.max())
    if verbose:
        print(f"  [GWN] w range: [{w_min:.4f}, {w_max:.4f}]  "
              f"has 0.5 transition: {bool(w_min < 0.5 < w_max)}")

    # ---- 4a. GWN 梯度场箭头 ----
    gradient_arrows = None
    gradient_stats = {"n_arrows": 0}
    try:
        gradient_arrows, gradient_stats = _gwn_gradient_to_arrows(
            gx, gy, gz, w,
            stride=int(gradient_stride),
            length_scale=float(gradient_scale),
            color_mode=str(gradient_color_mode),
            min_mag_frac=float(gradient_min_mag_frac),
        )
        if verbose:
            if gradient_arrows is not None:
                print(f"  [GWN] 梯度箭头: {gradient_stats['n_arrows']} 个箭头, "
                      f"|∇w|_max={gradient_stats['mag_max']:.4f}, "
                      f"|∇w|_ref={gradient_stats['mag_ref']:.4f}, "
                      f"长度=[{gradient_stats['arrow_len_min']:.4f}, "
                      f"{gradient_stats['arrow_len_max']:.4f}], "
                      f"半径={gradient_stats['shaft_radius_world']:.4f}")
            else:
                print(f"  [GWN] 梯度箭头: 未生成 "
                      f"({gradient_stats.get('reason')})")
    except Exception as e:
        if verbose:
            print(f"  [GWN] 梯度箭头构建失败: {e}")
        gradient_arrows = None

    # ---- 4b. GWN 场点云（即使 MC 失败也能看到场） ----
    field_pc = None
    try:
        field_pc = _gwn_field_to_point_cloud(
            gx, gy, gz, w,
            stride=field_stride,
            vmin=w_min, vmax=w_max,
        )
        if verbose:
            print(f"  [GWN] 场点云: {len(field_pc.vertices)} 个采样点 "
                  f"(stride={field_stride}, 颜色范围 [{w_min:.4f}, {w_max:.4f}])")
    except Exception as e:
        if verbose:
            print(f"  [GWN] 场点云构建失败: {e}")
        field_pc = None

    # --- 5. Marching Cubes ---
    mc_mesh = None
    try:
        verts_mc, faces_mc, _, _ = sk_measure.marching_cubes(
            w, level=0.5, spacing=(dx, dy, dz)
        )
        if len(faces_mc) > 0:
            mc_mesh = trimesh.Trimesh(
                vertices=verts_mc + bmin[None, :],
                faces=faces_mc,
                process=False,
            )
    except Exception as e:
        if verbose:
            print(f"  [GWN] MC failed: {e}")

    snap_max = snap_mean = float("nan")
    chi = None
    n_comp = None
    if mc_mesh is not None and len(mc_mesh.faces) > 0:
        try:
            tree = cKDTree(np.asarray(mc_mesh.vertices))
            dists, _ = tree.query(loop_pts)
            snap_max = float(dists.max())
            snap_mean = float(dists.mean())
        except Exception:
            pass
        try:
            n_comp = len(mc_mesh.split(only_watertight=False))
        except Exception:
            pass
        try:
            chi = int(mc_mesh.euler_number)
        except Exception:
            pass

    # --- 6. 三张正交切片 PNG（质心对齐 + 分层 colormap + 多层等值线 + 点叠） ---
    slice_paths = []
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from matplotlib.colors import LinearSegmentedColormap

            cmap_gwn = LinearSegmentedColormap.from_list(
                "gwn_band",
                [
                    (0.00, "#12335c"),
                    (0.30, "#12335c"),
                    (0.40, "#5fa6d9"),
                    (0.50, "#f7f7f7"),
                    (0.60, "#d37777"),
                    (0.70, "#7a1f1f"),
                    (1.00, "#7a1f1f"),
                ],
                N=512,
            )

            i_c = int(np.argmin(np.abs(gx - loop_centroid[0])))
            j_c = int(np.argmin(np.abs(gy - loop_centroid[1])))
            k_c = int(np.argmin(np.abs(gz - loop_centroid[2])))

            mc_world = mc_mesh.vertices if mc_mesh is not None else np.zeros((0, 3))

            def _render(name, data_xy, xarr, yarr,
                        loop_xy, mc_xy, title):
                fig, ax = plt.subplots(figsize=(6.5, 6.5))
                im = ax.imshow(
                    data_xy.T, cmap=cmap_gwn, vmin=0.0, vmax=1.0,
                    origin="lower", aspect="equal",
                    extent=[xarr[0], xarr[-1], yarr[0], yarr[-1]],
                )
                try:
                    ax.contour(xarr, yarr, data_xy.T,
                                levels=[0.5], colors="k", linewidths=1.6)
                    ax.contour(xarr, yarr, data_xy.T,
                                levels=[0.4, 0.6], colors="k",
                                linewidths=0.7, linestyles="dashed", alpha=0.6)
                except Exception:
                    pass
                if loop_xy is not None and len(loop_xy) > 0:
                    ax.scatter(loop_xy[:, 0], loop_xy[:, 1],
                                s=18, c="crimson", edgecolors="white",
                                linewidths=0.6, zorder=5, label="loop")
                if mc_xy is not None and len(mc_xy) > 0:
                    ax.scatter(mc_xy[:, 0], mc_xy[:, 1],
                                s=8, c="lime", edgecolors="black",
                                linewidths=0.3, alpha=0.85, zorder=4, label="MC")
                ax.set_title(title)
                ax.set_xlabel("axis-0")
                ax.set_ylabel("axis-1")
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                if (loop_xy is not None and len(loop_xy) > 0) or \
                   (mc_xy is not None and len(mc_xy) > 0):
                    ax.legend(loc="upper right", fontsize=8)
                out = output_dir / f"{name}.png"
                fig.savefig(out, dpi=110, bbox_inches="tight")
                plt.close(fig)
                return str(out)

            # z 切片
            m_l = np.abs(loop_pts[:, 2] - gz[k_c]) < 1.5 * voxel_size
            m_m = (np.abs(mc_world[:, 2] - gz[k_c]) < 1.5 * voxel_size
                   if len(mc_world) else np.zeros(0, dtype=bool))
            slice_paths.append(_render(
                "slice_z", w[:, :, k_c], gx, gy,
                loop_pts[m_l][:, :2] if m_l.any() else None,
                mc_world[m_m][:, :2] if (len(mc_world) and m_m.any()) else None,
                f"z = {gz[k_c]:.4f}",
            ))

            # y 切片
            m_l = np.abs(loop_pts[:, 1] - gy[j_c]) < 1.5 * voxel_size
            m_m = (np.abs(mc_world[:, 1] - gy[j_c]) < 1.5 * voxel_size
                   if len(mc_world) else np.zeros(0, dtype=bool))
            slice_paths.append(_render(
                "slice_y", w[:, j_c, :], gx, gz,
                loop_pts[m_l][:, [0, 2]] if m_l.any() else None,
                mc_world[m_m][:, [0, 2]] if (len(mc_world) and m_m.any()) else None,
                f"y = {gy[j_c]:.4f}",
            ))

            # x 切片
            m_l = np.abs(loop_pts[:, 0] - gx[i_c]) < 1.5 * voxel_size
            m_m = (np.abs(mc_world[:, 0] - gx[i_c]) < 1.5 * voxel_size
                   if len(mc_world) else np.zeros(0, dtype=bool))
            slice_paths.append(_render(
                "slice_x", w[i_c, :, :], gy, gz,
                loop_pts[m_l][:, [1, 2]] if m_l.any() else None,
                mc_world[m_m][:, [1, 2]] if (len(mc_world) and m_m.any()) else None,
                f"x = {gx[i_c]:.4f}",
            ))
        except Exception as e:
            import traceback
            if verbose:
                print(f"  [GWN] slice PNG failed: {e}")
                traceback.print_exc()

    # --- 7. stats ---
    stats = {
        "loop_vertex_count": int(n),
        "bbox_diag": bbox_diag,
        "grid_shape": [int(nx), int(ny), int(nz)],
        "voxel_size": voxel_size,
        "loop_edge_min": float(edge_lengths.min()),
        "loop_edge_max": float(edge_lengths.max()),
        "loop_edge_ratio": float(edge_lengths.max() / (edge_lengths.min() + 1e-30)),
        "w_min": w_min,
        "w_max": w_max,
        "w_has_transition": bool(w_min < 0.5 < w_max),
        "w_crossings": count_w_crossings(w, 0.5),
        "mc_vertices": int(len(mc_mesh.vertices)) if mc_mesh else 0,
        "mc_faces": int(len(mc_mesh.faces)) if mc_mesh else 0,
        "mc_components": n_comp,
        "mc_euler": chi,
        "snap_max": snap_max,
        "snap_mean": snap_mean,
        "snap_max_in_voxels": (snap_max / voxel_size)
                              if np.isfinite(snap_max) and voxel_size > 0 else None,
        "winding_fixed": bool(winding_fixed),
    }
    if verbose:
        print("  [GWN] stats:")
        for k, v in stats.items():
            print(f"    {k}: {v}")

    return {
        "mc_mesh": mc_mesh,
        "stats": stats,
        "slice_paths": slice_paths,
        "field_pc": field_pc,
        "gradient_arrows": gradient_arrows,
        "gradient_stats": gradient_stats,
    }


def visualize_boundary_component(mesh, args):
    """
    可视化健康孔洞或未覆盖开放边分量及其局部三角面片。
    默认不显示整个网格，只显示目标边界和指定邻域深度内的面片。
    """
    # 自动查找与输入 PLY 同名的组件包 JSON
    if not args.component_package:
        candidate = Path(args.input_file).with_suffix('.json')
        if candidate.exists():
            args.component_package = str(candidate)
            print(f"自动找到组件包: {candidate}")

    boundary_id = args.boundary_id

    if args.component_package:
        package_path = Path(args.component_package)
        if not package_path.exists():
            raise FileNotFoundError(f"未找到组件包文件: {package_path}")

        with open(package_path, "r", encoding="utf-8") as f:
            package_data = json.load(f)

        comp = package_data.get("component", {})
        effective_boundary_type = package_data.get("boundary_type", args.boundary_type)
        boundary_id = package_data.get("boundary_id", args.boundary_id)

        # 确保必要字段存在
        comp.setdefault("edge_vertex_pairs", [])
        comp.setdefault("vertices", [])
        comp.setdefault("face_ids", [])
        comp.setdefault("endpoints", [])
        comp.setdefault("branch_vertices", [])
        comp.setdefault("candidate_breaks", [])
        comp.setdefault("healthy_hole_vertex_indices", [])
    else:
        comp = load_boundary_component_data(
            args.boundary_data_dir,
            args.boundary_id,
            args.boundary_type,
        )
        effective_boundary_type = args.boundary_type

    # 打印组件诊断信息
    _print_boundary_component_diagnostics(
        mesh, comp, effective_boundary_type, boundary_id,
        args.boundary_neighborhood_depth,
        print_distribution=args.print_neighborhood_distribution
    )

    # 优先使用当前边集导出的顶点，避免 hole_diagnosis.json 中旧索引/异常索引
    focus_indices = comp.get("vertices")

    if not focus_indices:
        focus_indices = comp.get("healthy_hole_vertex_indices", [])

    if not focus_indices:
        focus_indices = comp.get("endpoints", [])

    # 核心取景点集：优先为健康孔洞边界顶点，其次组件顶点/端点
    boundary_camera_points = []
    seifert_camera_points = []

    if focus_indices:
        focus_points = mesh.vertices[np.asarray(focus_indices, dtype=np.int64)]
        boundary_camera_points = focus_points.copy()

    scene = trimesh.Scene()

    # 可选：显示半透明原始网格
    if args.boundary_show_original:
        vis_mesh = mesh.copy()
        # 赋予统一半透明颜色（确保存在 face_colors）
        alpha_uint8 = int(0.3 * 255)
        vis_mesh.visual.face_colors = np.full(
            (len(vis_mesh.faces), 4),
            [200, 200, 200, alpha_uint8],
            dtype=np.uint8,
        )
        # 双面显示原始网格背景
        if args.double_sided:
            vis_mesh = make_double_sided(vis_mesh)
        scene.add_geometry(vis_mesh)

    # 根据邻域深度显示相关三角面片
    if args.boundary_neighborhood_depth > 0:
        face_ids = comp.get("face_ids", [])
        if face_ids:
            expanded_faces = expand_face_neighborhood(
                mesh, face_ids, args.boundary_neighborhood_depth
            )
            if expanded_faces:
                sub = mesh.submesh(
                    [np.array(list(expanded_faces), dtype=np.int64)]
                )[0]

                if effective_boundary_type == "uncovered":
                    sub.visual.face_colors = [255, 165, 0, 255]  # 橙色
                else:
                    sub.visual.face_colors = [144, 238, 144, 255]  # 浅绿

                # 双面显示相关三角面片
                if args.double_sided:
                    sub = make_double_sided(sub)

                scene.add_geometry(sub)

    # 计算默认圆柱半径
    radius = args.boundary_radius
    if radius is None or radius <= 0:
        bounds = mesh.bounds
        diag = np.linalg.norm(bounds[1] - bounds[0])
        radius = max(diag * 0.0005, 1e-6)

    # 绘制边界边
    if effective_boundary_type == "uncovered":
        edge_color = [0, 128, 255, 255]   # 蓝色
    else:
        edge_color = [0, 255, 255, 255]   # 青色

    for v0, v1 in comp["edge_vertex_pairs"]:
        seg = trimesh.creation.cylinder(
            radius=radius,
            segment=[mesh.vertices[v0], mesh.vertices[v1]],
            sections=4,
        )
        seg.visual.face_colors = edge_color
        scene.add_geometry(seg)

    # 绘制最小包络流形边界（若存在）
    enclosing = comp.get("minimal_enclosing_boundary", {})
    if enclosing.get("success"):
        enclosing_vertices = enclosing.get("boundary_vertices", [])
        enclosing_radius = radius * 1.5   # 稍粗，更醒目

        for loop_verts in enclosing_vertices:
            for i in range(len(loop_verts) - 1):
                v0 = loop_verts[i]
                v1 = loop_verts[i + 1]
                seg = trimesh.creation.cylinder(
                    radius=enclosing_radius,
                    segment=[mesh.vertices[v0], mesh.vertices[v1]],
                    sections=6,
                )
                seg.visual.face_colors = [255, 0, 255, 255]  # 洋红色
                scene.add_geometry(seg)

    # 拟合水密包络曲面并显示交线
    if args.fit_watertight_patch:
        print("拟合水密包络曲面...")
        patch_result = fit_watertight_patch_from_component(
            mesh,
            comp,
            method=args.patch_method,
            neighborhood_depth=args.patch_neighborhood_depth,
            poisson_depth=args.patch_poisson_depth,
            density_quantile=args.patch_density_quantile,
            alpha=args.patch_alpha,
            allow_non_genus0=args.allow_non_genus0,
        )
        if patch_result["success"]:
            watertight_mesh = patch_result["watertight_mesh"]
            intersection_vertices = patch_result["intersection_vertices"]
            intersection_edges = patch_result["intersection_edges"]

            # 显示拟合曲面（半透明青色）
            alpha = int(np.clip(args.patch_opacity, 0.0, 1.0) * 255)
            watertight_mesh.visual.face_colors = np.full(
                (len(watertight_mesh.faces), 4),
                [0, 200, 200, alpha],
                dtype=np.uint8,
            )
            if args.double_sided:
                watertight_mesh = make_double_sided(watertight_mesh)
            scene.add_geometry(watertight_mesh)

            # 显示交线（洋红色圆柱）
            for edge in intersection_edges:
                p0 = intersection_vertices[edge[0]]
                p1 = intersection_vertices[edge[1]]
                seg = trimesh.creation.cylinder(
                    radius=radius * 1.2,
                    segment=[p0, p1],
                    sections=5,
                )
                seg.visual.face_colors = [255, 0, 255, 255]
                scene.add_geometry(seg)

            print(f"  拟合成功：交线 {len(intersection_vertices)} 个顶点，"
                  f"{len(intersection_edges)} 条边")
        else:
            print(f"  [WARN] 水密包络拟合失败: {patch_result['message']}")

    # 端点（绿色球）
    for v in comp.get("endpoints", []):
        sphere = trimesh.creation.icosphere(subdivisions=1, radius=radius * 2.0)
        sphere.apply_translation(mesh.vertices[v])
        sphere.visual.face_colors = [0, 255, 0, 255]
        scene.add_geometry(sphere)

    # 分支点（红色球）
    for v in comp.get("branch_vertices", []):
        sphere = trimesh.creation.icosphere(subdivisions=1, radius=radius * 2.0)
        sphere.apply_translation(mesh.vertices[v])
        sphere.visual.face_colors = [255, 0, 0, 255]
        scene.add_geometry(sphere)

    # 候选断裂点对（橙色虚线，用细圆柱表示）
    for cand in comp.get("candidate_breaks", []):
        p0 = mesh.vertices[cand["v0"]]
        p1 = mesh.vertices[cand["v1"]]
        seg = trimesh.creation.cylinder(
            radius=radius * 0.8,
            segment=[p0, p1],
            sections=4,
        )
        seg.visual.face_colors = [255, 165, 0, 255]
        scene.add_geometry(seg)

    # Seifert 曲面
    if getattr(args, 'generate_seifert_surface', False):
        if effective_boundary_type != "healthy":
            print("  警告: --generate-seifert-surface 仅适用于 healthy 孔洞")
        else:
            loop = comp.get("healthy_hole_vertex_indices")
            if not loop:
                # 从 edge_vertex_pairs 恢复环
                edge_pairs = comp.get("edge_vertex_pairs", [])
                if edge_pairs:
                    import warnings
                    # 简化恢复：取所有边的顶点并排序？但这里直接用边构建邻接并遍历
                    # 可以省略，因为健康孔洞 JSON 中应已有 vertex_indices
                    print("  [WARN] 未找到 healthy_hole_vertex_indices")
                else:
                    print("  [WARN] 未找到任何边界信息")
                loop = []
            if loop and len(loop) >= 3:
                print("生成 Seifert 曲面...")
                seifert_result = generate_seifert_surface(
                    mesh,
                    loop,
                    optimize_iterations=args.seifert_optimize_iterations,
                    step_size=args.seifert_step_size,
                    tol=args.seifert_tolerance,
                    verbose=True,
                )
                if not seifert_result["success"]:
                    print(f"  [WARN] {seifert_result['message']}")
                else:
                    seifert_mesh = seifert_result["mesh"]
                    boundary_indices = seifert_result["boundary_indices"]

                    # 仅将 Seifert 顶点用于扩大取景半径，不参与相机中心计算
                    seifert_camera_points = np.asarray(
                        seifert_mesh.vertices, dtype=np.float64
                    ).copy()

                    # 局部填充分析
                    fill_stats = compute_seifert_fill_stats(
                        mesh,
                        comp,
                        seifert_mesh,
                        loop,
                        boundary_indices,
                    )
                    print_seifert_fill_stats(fill_stats)

                    color = np.array(args.seifert_color, dtype=np.uint8)
                    seifert_mesh.visual.face_colors = np.tile(
                        color, (len(seifert_mesh.faces), 1)
                    )
                    if args.double_sided:
                        seifert_mesh = make_double_sided(seifert_mesh)
                    scene.add_geometry(seifert_mesh)
                    print(f"  Seifert 曲面已生成: {len(seifert_mesh.faces)} 个三角面片")
                    if args.seifert_curvature_report:
                        stats = compute_seifert_curvature_stats(
                            seifert_mesh, boundary_indices
                        )
                        print("  Seifert 曲面曲率统计:")
                        for k, v in stats.items():
                            print(f"    {k}: {v:.6f}")
            else:
                print("  [WARN] 未找到有效的健康孔洞边界环")

    # ---- GWN Loop 实验模式：自动抑制 AMR 可视化 ----
    _gwn_loop_experiment_mode = (
        getattr(args, "gwn_loop_signal", False) or
        getattr(args, "gwn_loop_trace", False)
    )
    if _gwn_loop_experiment_mode:
        # 实验模式下隐藏 AMR 立方体/点云/箭头，避免与追踪线叠加冲突
        # （focus_patch 只隐藏这三类，Stage 4 patch 仍由下游叠加，保持可见）
        args.gwn_adaptive_focus = True

    # ---- GWN + MC 诊断（Stage 0 研究用） ----
    if getattr(args, "gwn_diagnose", False):
        loop_for_gwn = comp.get("healthy_hole_vertex_indices") or comp.get("vertices") or []
        if not loop_for_gwn or len(loop_for_gwn) < 3:
            print("  [GWN] 无可用 loop，跳过诊断")
        else:
            # 方案 A：尝试加载组件 PLY 作为 GWN 计算源
            gwn_mesh = None
            gwn_component_ply = getattr(args, "gwn_component_ply", None)
            if gwn_component_ply:
                cpath = Path(gwn_component_ply)
                if cpath.exists():
                    try:
                        gwn_mesh = trimesh.load(str(cpath), force="mesh",
                                                process=False)
                        if not isinstance(gwn_mesh, trimesh.Trimesh):
                            gwn_mesh = gwn_mesh.dump(concatenate=True)
                        print(f"  [GWN] 使用组件 PLY: {cpath} "
                              f"({len(gwn_mesh.vertices)} 顶点, "
                              f"{len(gwn_mesh.faces)} 面)")
                    except Exception as e:
                        print(f"  [GWN] 组件 PLY 加载失败，回退到全网格: {e}")
                        gwn_mesh = None
                else:
                    print(f"  [GWN] 组件 PLY 不存在: {cpath}，回退到全网格")

            diag_dir = (Path(args.boundary_data_dir) / "gwn_diag"
                        / f"{effective_boundary_type}_{boundary_id}")

            if getattr(args, "gwn_adaptive", False):
                # ---- 自适应多分辨率（AMR）路径 ----
                print("\n=== GWN 自适应诊断 (AMR) ===")
                try:
                    diag = _gwn_adaptive_diagnose(
                        mesh, loop_for_gwn,
                        output_dir=diag_dir,
                        base_res=getattr(args, "gwn_adaptive_base_res", 16),
                        max_level=getattr(args, "gwn_adaptive_max_level", 3),
                        refine_ratio=getattr(args, "gwn_adaptive_refine_ratio", 0.1),
                        pad_ratio=getattr(args, "gwn_diagnose_pad_ratio", 0.2),
                        distance_factor=getattr(
                            args, "gwn_adaptive_distance_factor", 20.0
                        ),
                        verbose=True,
                        gwn_mesh=gwn_mesh,
                        arrow_stride=getattr(
                            args, "gwn_adaptive_arrow_stride", 2
                        ),
                        arrow_scale=getattr(args, "gwn_gradient_scale", 1.0),
                        arrow_min_mag_frac=getattr(
                            args, "gwn_gradient_min_mag_frac", 0.001
                        ),
                        cube_mode=getattr(
                            args, "gwn_adaptive_cube_mode", "active"
                        ),
                        cube_stride=getattr(
                            args, "gwn_adaptive_cube_stride", 1
                        ),
                        cube_alpha=getattr(
                            args, "gwn_adaptive_cube_alpha", 40
                        ),
                        focus_patch=getattr(
                            args, "gwn_adaptive_focus", False
                        ),
                        stage4=getattr(args, "gwn_stage4", False),
                        stage4_target_res=getattr(
                            args, "gwn_stage4_target_res", 128
                        ),
                    )

                    cubes = diag.get("cubes")
                    if cubes is not None and len(cubes.faces) > 0:
                        scene.add_geometry(cubes)
                        print(f"  [GWN-AMR] 立方体已叠加: "
                              f"{len(cubes.faces)} 面")

                    pc = diag.get("point_cloud")
                    if pc is not None and len(pc.vertices) > 0:
                        scene.add_geometry(pc)
                        print(f"  [GWN-AMR] 点云已叠加: "
                              f"{len(pc.vertices)} 点")

                    arr = diag.get("arrows")
                    if arr is not None and len(arr.faces) > 0:
                        scene.add_geometry(arr)
                        print(f"  [GWN-AMR] 箭头已叠加: "
                              f"{len(arr.faces)} 面")

                    patch_mesh = diag.get("stage4_patch_mesh")
                    if patch_mesh is not None and len(patch_mesh.faces) > 0:
                        vis_patch = patch_mesh.copy()
                        vis_patch.visual.face_colors = [255, 215, 0, 235]
                        if args.double_sided:
                            vis_patch = make_double_sided(vis_patch)
                        scene.add_geometry(vis_patch)
                        print(f"  [GWN-AMR][Stage4] patch 已叠加: "
                              f"{len(vis_patch.faces)} 面")

                    for sp in diag.get("slice_paths", []):
                        print(f"  [GWN-AMR] slice: {sp}")
                except Exception as e:
                    import traceback
                    print(f"  [GWN-AMR][ERROR] {e}")
                    traceback.print_exc()
            else:
                # ---- 均匀分辨率路径（原有行为，一字不动） ----
                print("\n=== GWN + MC 诊断 ===")
                try:
                    diag = _gwn_mc_diagnose(
                        mesh, loop_for_gwn,
                        output_dir=diag_dir,
                        resolution=getattr(args, "gwn_diagnose_resolution", 48),
                        pad_ratio=getattr(args, "gwn_diagnose_pad_ratio", 0.2),
                        verbose=True,
                        gwn_mesh=gwn_mesh,
                        field_stride=getattr(args, "gwn_field_stride", 4),
                        gradient_stride=getattr(args, "gwn_gradient_stride", 6),
                        gradient_scale=getattr(args, "gwn_gradient_scale", 1.0),
                        gradient_min_mag_frac=getattr(
                            args, "gwn_gradient_min_mag_frac", 0.001
                        ),
                    )

                    # 先加体素采样点云（GWN 场）
                    field_pc = diag.get("field_pc")
                    if field_pc is not None and len(field_pc.vertices) > 0:
                        scene.add_geometry(field_pc)
                        print(f"  [GWN] 场点云已叠加: "
                              f"{len(field_pc.vertices)} 个采样点 "
                              f"(jet: 蓝=min, 红=max)")

                    # 加梯度箭头
                    arrows = diag.get("gradient_arrows")
                    gstats = diag.get("gradient_stats") or {}
                    if arrows is not None and len(arrows.faces) > 0:
                        scene.add_geometry(arrows)
                        print(f"  [GWN] 梯度箭头已叠加: "
                              f"{gstats.get('n_arrows')} 个 "
                              f"(jet: 蓝=|∇w| 小, 红=|∇w| 大)")

                    # 再加 MC 等值面
                    if diag["mc_mesh"] is not None and len(diag["mc_mesh"].faces) > 0:
                        mc_vis = diag["mc_mesh"].copy()
                        mc_vis.visual.face_colors = [255, 80, 80, 170]
                        if args.double_sided:
                            mc_vis = make_double_sided(mc_vis)
                        scene.add_geometry(mc_vis)
                        print(f"  [GWN] MC mesh 已叠加到场景: {len(mc_vis.faces)} 面")
                    for sp in diag["slice_paths"]:
                        print(f"  [GWN] slice: {sp}")
                except Exception as e:
                    import traceback
                    print(f"  [GWN][ERROR] {e}")
                    traceback.print_exc()

    # ---- GWN Loop 信号 + 梯度线追踪实验 ----
    if _gwn_loop_experiment_mode:
        loop_for_exp = (comp.get("healthy_hole_vertex_indices")
                        or comp.get("vertices") or [])
        if not loop_for_exp or len(loop_for_exp) < 3:
            print("  [GWN-EXP] 无可用 loop，跳过实验")
        else:
            _gwn_loop_experiment(
                mesh, loop_for_exp, args, scene,
                effective_boundary_type, boundary_id,
            )

    # ---- GWN MD 补片生长 ----
    if getattr(args, "gwn_patch_md", False):
        loop_for_patch = (comp.get("healthy_hole_vertex_indices")
                          or comp.get("vertices") or [])
        if not loop_for_patch or len(loop_for_patch) < 3:
            print("  [GWN-PATCH] 无可用 loop，跳过补片生长")
        else:
            # GWN 计算源（与 _gwn_loop_experiment 同规则）
            patch_source_mesh = None
            gwn_component_ply = getattr(args, "gwn_component_ply", None)
            if gwn_component_ply:
                cpath = Path(gwn_component_ply)
                if cpath.exists():
                    try:
                        patch_source_mesh = trimesh.load(
                            str(cpath), force="mesh", process=False)
                        if not isinstance(patch_source_mesh,
                                          trimesh.Trimesh):
                            patch_source_mesh = \
                                patch_source_mesh.dump(concatenate=True)
                    except Exception as e:
                        print(f"  [GWN-PATCH] 组件 PLY 加载失败: {e}")

            print("\n=== GWN MD 补片生长 ===")
            result = grow_patch_md(
                mesh, loop_for_patch,
                source_mesh=patch_source_mesh,
                alpha=getattr(args, "gwn_patch_md_alpha", 3.0),
                n_steps=getattr(args, "gwn_patch_md_steps", 200),
                lj_epsilon=getattr(args, "gwn_patch_md_epsilon", 1.0),
                md_n_iter=getattr(args, "gwn_patch_md_iter", 200),
                fuse_ratio=getattr(args, "gwn_patch_md_fuse_ratio", 0.3),
                max_layers=getattr(args, "gwn_patch_md_max_layers", 50),
                verbose=True,
            )
            if result["success"]:
                patch = trimesh.Trimesh(result["vertices"],
                                        result["faces"], process=False)
                print(f"  补片生成: {len(patch.vertices)} 顶点, "
                      f"{len(patch.faces)} 面, {result['n_layers']} 层")

                if getattr(args, "gwn_patch_md_refine", False):
                    n_fixed = len(loop_for_patch)
                    patch.vertices[:] = global_md_refine(
                        patch.vertices, patch.faces, n_fixed,
                        n_iter=getattr(args, "gwn_patch_md_refine_iter",
                                       100),
                    )
                    print("  全局 MD 精修完成")

                patch.visual.face_colors = [255, 215, 0, 235]
                if args.double_sided:
                    patch = make_double_sided(patch)
                scene.add_geometry(patch)
                print("  [GWN-PATCH] 补片已叠加到场景")
            else:
                print("  [GWN-PATCH] 补片生成失败")

    if getattr(args, "debug_scene", False):
        print_scene_debug_info(scene, title="Boundary Component Scene Debug Info")

    if args.output:
        scene.export(args.output)
        print(
            f"边界组件 {boundary_id} 可视化已保存至: {args.output}"
        )

    camera_center = None
    if args.show:
        show_scene = scene

        if len(boundary_camera_points) > 0:
            try:
                boundary_pts = np.asarray(boundary_camera_points, dtype=np.float64)
                camera_center = boundary_pts.mean(axis=0)

                # 将孔洞中心平移到原点，让 viewer 的默认旋转中心固定为原点
                show_scene = scene.copy()
                show_scene.apply_translation(-camera_center)

                if getattr(args, "debug_scene", False):
                    print("  [camera] translated scene center:",
                          f"({camera_center[0]:.6f}, {camera_center[1]:.6f}, {camera_center[2]:.6f})")
                    print("  [camera] using origin-centered scene for viewer")

            except Exception as e:
                print(f"[WARN] 场景中心平移失败: {e}")

        os.environ['TRIMESH_DEFAULT_VIEWER'] = 'vedo'
        _show_scene_with_camera_info(
            show_scene,
            args,
            scene_translation=(-camera_center if camera_center is not None else None),
        )


# ===========================================================================
# GWN 梯度线 + MD 力平衡的孔洞补片生长（原 gwnpatch 模块，内联于此）
# ===========================================================================

def make_gwn_fns(source_mesh, eps_grad):
    """返回 (w_fn, grad_fn)，均支持 (N,3) 批量输入。"""
    def w_fn(pts):
        return compute_gwn_on_grid(
            source_mesh, np.asarray(pts, dtype=np.float64), progress=False)

    def grad_fn(pts):
        pts = np.asarray(pts, dtype=np.float64)
        n = len(pts)
        eye = np.eye(3) * eps_grad                    # (3,3)
        # 构造 (3N,3)：先是所有点的 +x 偏移，再 +y，再 +z
        tiled = np.tile(pts, (3, 1))                  # (3N,3)
        offs = np.repeat(eye, n, axis=0)              # (3N,3)
        batch = np.vstack([tiled + offs, tiled - offs])  # (6N,3)
        w = w_fn(batch)
        wp = w[:3 * n].reshape(3, n)
        wm = w[3 * n:].reshape(3, n)
        return ((wp - wm) / (2.0 * eps_grad)).T       # (N,3)

    return w_fn, grad_fn


class GradientLineBatch:
    """
    n_lines 条双向 GWN 梯度线，每方向统一 n_steps 步。

    每条线的有效序列按"负方向最远端 → 采样点 → 正方向最远端"存储，
    采样点对应的归一化弧长记录在 s_start。

    数组:
        points : (n_lines, 2*n_steps+1, 3)
        w_vals : (n_lines, 2*n_steps+1)
        n_valid: (n_lines,)   有效点数（某方向提前终止时 < 2*n_steps+1）
        lengths: (n_lines,)   实际总弧长
        s_start: (n_lines,)   采样点的归一化弧长（MD 的初始参数）
    """

    def __init__(self, n_lines, n_steps):
        self.n_lines = n_lines
        self.n_steps = n_steps
        cap = 2 * n_steps + 1
        self.points = np.zeros((n_lines, cap, 3))
        self.w_vals = np.zeros((n_lines, cap))
        self.n_valid = np.zeros(n_lines, dtype=np.int64)
        self.lengths = np.zeros(n_lines)
        self.s_start = np.full(n_lines, 0.5)

    def set_line(self, idx, neg_pts, neg_w, start_pt, start_w,
                 pos_pts, pos_w):
        seq_pts = np.vstack([neg_pts, start_pt[None, :], pos_pts])
        seq_w = np.concatenate([neg_w, [start_w], pos_w])
        m = len(seq_pts)
        self.points[idx, :m] = seq_pts
        self.w_vals[idx, :m] = seq_w
        self.n_valid[idx] = m
        if m > 1:
            seg = np.linalg.norm(np.diff(seq_pts, axis=0), axis=1)
            t_cum = np.concatenate([[0.0], np.cumsum(seg)])
            self.lengths[idx] = t_cum[-1]
            s0 = t_cum[len(neg_pts)]
            self.s_start[idx] = s0 / max(t_cum[-1], 1e-30)
        else:
            self.lengths[idx] = 0.0
            self.s_start[idx] = 0.0

    def query(self, idx, s):
        """s ∈ [0,1] → (point, w, tangent)"""
        m = int(self.n_valid[idx])
        if m == 0:
            return np.zeros(3), 0.0, np.array([1.0, 0.0, 0.0])
        pts = self.points[idx, :m]
        wvs = self.w_vals[idx, :m]
        if m == 1 or self.lengths[idx] < 1e-15:
            return pts[0].copy(), float(wvs[0]), np.array([1.0, 0.0, 0.0])

        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        t_cum = np.concatenate([[0.0], np.cumsum(seg)])
        t_target = float(np.clip(s, 0.0, 1.0)) * t_cum[-1]

        j = int(np.clip(np.searchsorted(t_cum, t_target), 1, m - 1))
        t0, t1 = t_cum[j - 1], t_cum[j]
        a = (t_target - t0) / max(t1 - t0, 1e-30)
        point = (1 - a) * pts[j - 1] + a * pts[j]
        w = float((1 - a) * wvs[j - 1] + a * wvs[j])
        tangent = pts[j] - pts[j - 1]
        tangent = tangent / max(np.linalg.norm(tangent), 1e-30)
        return point, w, tangent

    def batch_query(self, s_array):
        """返回 (points (n,3), w (n,), tangents (n,3))"""
        n = len(s_array)
        pts = np.zeros((n, 3))
        ws = np.zeros(n)
        tans = np.zeros((n, 3))
        for i in range(n):
            p, w, t = self.query(i, s_array[i])
            pts[i], ws[i], tans[i] = p, w, t
        return pts, ws, tans


def outer_points_from_mesh(mesh, loop_vertices):
    """第一层：loop 顶点关联面片中非 loop 顶点的坐标列表。"""
    loop_set = set(int(v) for v in loop_vertices)
    result = []
    for v in loop_vertices:
        pts = []
        for f in mesh.vertex_faces[int(v)]:
            if f < 0:
                break
            for u in mesh.faces[f]:
                if int(u) not in loop_set:
                    pts.append(mesh.vertices[int(u)])
        result.append(np.array(pts) if pts else None)
    return result


def compute_inner_directions(pts, outer_pts_list, grad_hats, centroid=None):
    """
    内侧方向 = -(外侧方向投影到 ⊥∇w 平面)，单位化。
    退化时回退到指向质心的方向（同样投影）。
    """
    n = len(pts)
    if centroid is None:
        centroid = pts.mean(axis=0)
    inner = np.zeros((n, 3))
    for i in range(n):
        g = grad_hats[i]
        op = outer_pts_list[i]
        if op is None or len(op) == 0:
            d = centroid - pts[i]
        else:
            d = pts[i] - np.mean(op, axis=0)     # 外侧的反方向
        d = d - np.dot(d, g) * g                  # 投影到采样平面
        nn = np.linalg.norm(d)
        if nn < 1e-12:
            ref = np.array([1.0, 0, 0]) if abs(g[0]) < 0.9 \
                else np.array([0, 1.0, 0])
            d = np.cross(g, ref)
            nn = np.linalg.norm(d)
        inner[i] = d / max(nn, 1e-30)
    return inner


def compute_local_deltas(loop_pts, neighbor_range=3, alpha=3.0,
                         curvature_damping=True, min_ratio=0.5):
    """局部边长自适应偏移量，高曲率区衰减。"""
    n = len(loop_pts)
    edges = np.linalg.norm(np.roll(loop_pts, -1, axis=0) - loop_pts, axis=1)
    deltas = np.zeros(n)
    for i in range(n):
        local = edges[[(i + k) % n
                       for k in range(-neighbor_range, neighbor_range)]]
        med = float(np.median(local))
        d = alpha * med
        if curvature_damping:
            v1 = loop_pts[(i - 1) % n] - loop_pts[i]
            v2 = loop_pts[(i + 1) % n] - loop_pts[i]
            cos_a = np.dot(v1, v2) / max(
                np.linalg.norm(v1) * np.linalg.norm(v2), 1e-30)
            ext_angle = np.pi - np.arccos(np.clip(cos_a, -1.0, 1.0))
            if ext_angle > np.pi / 3:
                d *= 0.7
        deltas[i] = max(d, min_ratio * med)
    return deltas


def trace_gradient_lines_batch(samples, w_fn, grad_fn, step_size, n_steps,
                               min_grad=1e-12, verbose=False):
    """所有线同步逐方向追踪，alive 掩码处理提前终止。"""
    n = len(samples)
    batch = GradientLineBatch(n, n_steps)
    results = {}

    for sign in (-1.0, 1.0):
        pos = np.asarray(samples, dtype=np.float64).copy()
        paths = np.zeros((n, n_steps, 3))
        ws = np.zeros((n, n_steps))
        done = np.zeros(n, dtype=np.int64)
        alive = np.ones(n, dtype=bool)
        for step in range(n_steps):
            idxs = np.where(alive)[0]
            if len(idxs) == 0:
                break
            g = grad_fn(pos[idxs])
            gn = np.linalg.norm(g, axis=1)
            good = gn > min_grad
            if not np.all(good):
                alive[idxs[~good]] = False
                idxs, g, gn = idxs[good], g[good], gn[good]
            if len(idxs) == 0:
                continue
            pos[idxs] += sign * step_size * g / gn[:, None]
            paths[idxs, step] = pos[idxs]
            ws[idxs, step] = w_fn(pos[idxs])
            done[idxs] = step + 1
        results[sign] = (paths, ws, done)
        if verbose:
            print(f"    追踪 [{sign:+.0f}] 完成, "
                  f"存活 {int(alive.sum())}/{n}", flush=True)

    w_start = w_fn(samples)
    neg_paths, neg_ws, neg_done = results[-1.0]
    pos_paths, pos_ws, pos_done = results[1.0]
    for i in range(n):
        dn, dp = int(neg_done[i]), int(pos_done[i])
        batch.set_line(
            i,
            neg_paths[i, :dn][::-1], neg_ws[i, :dn][::-1],
            samples[i], float(w_start[i]),
            pos_paths[i, :dp], pos_ws[i, :dp],
        )
    return batch


def md_relax_layer(batch, s_init, lj_epsilon=1.0, sigma=None,
                   n_iter=200, tol_dist=None, verbose=True):
    """
    单层 MD 弛豫（纯 LJ，运动约束在梯度线上）。
    s_init: (n,) 初始归一化弧长（通常传 batch.s_start）
    返回:   (n,) 弛豫后的归一化弧长
    """
    from scipy.spatial import cKDTree

    n = batch.n_lines
    s = np.clip(np.asarray(s_init, dtype=np.float64), 0.0, 1.0)
    lengths = np.maximum(batch.lengths, 1e-12)

    pos, _, _ = batch.batch_query(s)
    if sigma is None:
        tree = cKDTree(pos)
        d, _ = tree.query(pos, k=2)
        sigma = 0.8 * float(np.median(d[:, 1]))
    if tol_dist is None:
        tol_dist = 1e-4 * sigma

    dt = 0.05 * sigma
    if verbose:
        print(f"  [MD-layer] n={n}, sigma={sigma:.6f}, tol={tol_dist:.2e}",
              flush=True)

    for it in range(n_iter):
        pos, _, tangents = batch.batch_query(s)
        tree = cKDTree(pos)
        pairs = tree.query_pairs(2.5 * sigma, output_type='ndarray')

        F = np.zeros(n)
        if len(pairs) > 0:
            ii, jj = pairs[:, 0], pairs[:, 1]
            rv = pos[ii] - pos[jj]
            r = np.maximum(np.linalg.norm(rv, axis=1), 0.3 * sigma)
            sr = sigma / r
            fmag = 24.0 * lj_epsilon * (2.0 * sr**12 - sr**6) / r
            fv = fmag[:, None] * rv / r[:, None]
            np.add.at(F, ii, np.sum(fv * tangents[ii], axis=1))
            np.add.at(F, jj, np.sum(-fv * tangents[jj], axis=1))

        dx = dt * F
        max_dx = float(np.max(np.abs(dx))) if n else 0.0
        scale = min(1.0, 0.1 * sigma / max_dx) if max_dx > 0 else 1.0
        s = np.clip(s + (dx * scale) / lengths, 0.0, 1.0)

        if verbose and (it + 1) % 50 == 0:
            print(f"    iter {it+1}: max|dx|={max_dx * scale:.3e}",
                  flush=True)
        if max_dx * scale < tol_dist:
            if verbose:
                print(f"  [MD-layer] 收敛于 iter {it+1}", flush=True)
            break
    return s


def fuse_closed_loop_vertices(pts, threshold):
    """保序融合：空间距离 < threshold 的相邻（沿闭链序）顶点合并为均值。"""
    pts = [p.copy() for p in pts]
    while len(pts) > 3:
        m = len(pts)
        merged = False
        for k in range(m):
            k2 = (k + 1) % m
            if np.linalg.norm(pts[k] - pts[k2]) < threshold:
                pts[k] = 0.5 * (pts[k] + pts[k2])
                del pts[k2]
                merged = True
                break
        if not merged:
            break
    return np.array(pts)


def stitch_contours(a, b):
    """
    缝合两个同向绕行的有序闭链（顶点数可不同）。
    双指针贪心，每步选较短的前进对角线。

    返回:
      faces  : (F,3) 相对于 np.vstack([a, b]) 的索引
      b_to_a : list[nb]，每个 b 顶点连接的 a 顶点索引集合
    """
    na, nb = len(a), len(b)
    D = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    i0, j0 = np.unravel_index(int(np.argmin(D)), D.shape)

    def A(i):
        return (i + i0) % na

    def B(j):
        return na + (j + j0) % nb

    faces = []
    b_to_a = [set() for _ in range(nb)]
    ia = ib = 0
    while ia < na or ib < nb:
        can_a, can_b = ia < na, ib < nb
        if can_a and can_b:
            da = np.linalg.norm(a[(ia + 1) % na] - b[ib % nb])
            db = np.linalg.norm(a[ia % na] - b[(ib + 1) % nb])
            adv_a = da <= db
        else:
            adv_a = can_a
        if adv_a:
            faces.append((A(ia), A(ia + 1), B(ib)))
            b_to_a[(ib + j0) % nb] |= {A(ia), A(ia + 1)}
            ia += 1
        else:
            faces.append((A(ia), B(ib), B(ib + 1)))
            b_to_a[(ib + j0) % nb].add(A(ia))
            b_to_a[(ib + 1 + j0) % nb].add(A(ia))
            ib += 1
    return np.array(faces, dtype=np.int64), b_to_a


def grow_patch_md(mesh, loop_vertices, source_mesh=None,
                  alpha=3.0, neighbor_range=3,
                  n_steps=200, step_size=None,
                  lj_epsilon=1.0, md_n_iter=200,
                  fuse_ratio=0.3, cap_diameter_factor=4.0,
                  max_layers=50, verbose=True):
    """
    逐层生长补片。

    返回 dict: vertices, faces, n_layers, layer_sizes, success
    """
    loop_vertices = [int(v) for v in loop_vertices]
    if source_mesh is None:
        source_mesh = mesh

    cur = np.asarray(mesh.vertices[loop_vertices], dtype=np.float64)
    med_edge = float(np.median(np.linalg.norm(
        np.roll(cur, -1, axis=0) - cur, axis=1)))
    if step_size is None:
        step_size = 0.1 * med_edge
    eps_grad = 0.1 * step_size

    w_fn, grad_fn = make_gwn_fns(source_mesh, eps_grad)

    outer = outer_points_from_mesh(mesh, loop_vertices)

    layers = [cur]
    all_faces = []
    layer_offsets = [0]

    for layer_idx in range(max_layers):
        n = len(cur)
        if verbose:
            print(f"\n=== 层 {layer_idx} → {layer_idx + 1}: "
                  f"当前顶点 {n} ===", flush=True)

        # ①② 梯度 & 内侧方向
        grads = grad_fn(cur)
        grad_hats = grads / np.maximum(
            np.linalg.norm(grads, axis=1, keepdims=True), 1e-30)
        inner = compute_inner_directions(cur, outer, grad_hats)

        # ③ 采样点
        deltas = compute_local_deltas(cur, neighbor_range=neighbor_range,
                                      alpha=alpha)
        samples = cur + deltas[:, None] * inner

        # ④ 追踪
        if verbose:
            print(f"  追踪梯度线: {n} 条 × 2 方向 × {n_steps} 步",
                  flush=True)
        batch = trace_gradient_lines_batch(
            samples, w_fn, grad_fn, step_size, n_steps, verbose=verbose)

        # ⑤ 单层 MD
        s_opt = md_relax_layer(batch, batch.s_start,
                               lj_epsilon=lj_epsilon, n_iter=md_n_iter,
                               verbose=verbose)
        new_pts, _, _ = batch.batch_query(s_opt)

        # ⑥ 融合
        new_edges = np.linalg.norm(
            np.roll(new_pts, -1, axis=0) - new_pts, axis=1)
        fuse_th = fuse_ratio * float(np.median(new_edges))
        new_pts = fuse_closed_loop_vertices(new_pts, fuse_th)
        if verbose:
            print(f"  融合: {n} → {len(new_pts)} 顶点 "
                  f"(阈值={fuse_th:.6f})", flush=True)

        # ⑦ 收拢判定
        diameter = float(np.linalg.norm(
            new_pts.max(axis=0) - new_pts.min(axis=0)))
        if len(new_pts) <= 3 or diameter < cap_diameter_factor * med_edge:
            offset = layer_offsets[-1]
            center = cur.mean(axis=0)
            m = len(cur)
            for k in range(m):
                all_faces.append((offset + k,
                                  offset + (k + 1) % m,
                                  offset + m))
            layers.append(center[None, :])
            if verbose:
                print(f"  孔洞收拢（直径={diameter:.4f}），扇形封口",
                      flush=True)
            break

        # 缝合 cur ↔ new_pts
        off_cur = layer_offsets[-1]
        off_new = off_cur + len(cur)
        faces, b_to_a = stitch_contours(cur, new_pts)
        faces_global = np.where(faces < len(cur),
                                faces + off_cur,
                                faces - len(cur) + off_new)
        all_faces.extend(faces_global.tolist())

        # 下一层的外侧点 = 与之相连的 cur 层顶点
        outer = [np.array([cur[j] for j in sorted(ids)]) if ids else None
                 for ids in b_to_a]

        layers.append(new_pts)
        layer_offsets.append(off_new)
        cur = new_pts
    else:
        if verbose:
            print(f"  [WARN] 达到最大层数 {max_layers}，未收拢", flush=True)

    vertices = np.vstack(layers)
    faces = np.array(all_faces, dtype=np.int64)
    return {
        "vertices": vertices,
        "faces": faces,
        "n_layers": len(layers),
        "layer_sizes": [len(l) for l in layers],
        "success": len(faces) > 0,
    }


def global_md_refine(vertices, faces, n_fixed, lj_epsilon=1.0,
                     sigma=None, n_iter=100, dt=0.05, verbose=True):
    """
    全局 MD 精修：前 n_fixed 个顶点（原始 loop）固定，其余自由。
    邻居 = 三角化边集。无梯度线约束。
    """
    edges = set()
    for f in faces:
        for u, v in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            edges.add((min(int(u), int(v)), max(int(u), int(v))))
    edges = np.array(sorted(edges), dtype=np.int64)

    pos = np.asarray(vertices, dtype=np.float64).copy()
    if sigma is None:
        el = np.linalg.norm(pos[edges[:, 0]] - pos[edges[:, 1]], axis=1)
        sigma = float(np.median(el)) / 1.12

    if verbose:
        print(f"\n[MD-global] {len(pos)} 顶点, {len(edges)} 边, "
              f"sigma={sigma:.6f}", flush=True)

    for it in range(n_iter):
        rv = pos[edges[:, 0]] - pos[edges[:, 1]]
        r = np.maximum(np.linalg.norm(rv, axis=1), 0.3 * sigma)
        sr = sigma / r
        fmag = 24.0 * lj_epsilon * (2.0 * sr**12 - sr**6) / r
        fv = fmag[:, None] * rv / r[:, None]
        F = np.zeros_like(pos)
        np.add.at(F, edges[:, 0], fv)
        np.add.at(F, edges[:, 1], -fv)
        F[:n_fixed] = 0.0

        dx = dt * F
        max_dx = float(np.max(np.linalg.norm(dx, axis=1)))
        scale = min(1.0, 0.1 * sigma / max_dx) if max_dx > 0 else 1.0
        pos += dx * scale
        if verbose and (it + 1) % 50 == 0:
            print(f"  iter {it+1}: max|dx|={max_dx * scale:.3e}", flush=True)
    return pos


def _sample_hole_interior_points(loop_pts, target_count):
    """
    在 loop 最佳拟合平面内、多边形内部均匀采样约 target_count 个点。

    返回 (pts3d, (centroid, u, v))；退化时 pts3d 为 None。
    """
    loop_pts = np.asarray(loop_pts, dtype=np.float64)
    centroid = loop_pts.mean(axis=0)
    rel = loop_pts - centroid[None, :]
    try:
        _, _, vh = np.linalg.svd(rel, full_matrices=False)
        u = vh[0].copy()
        v = vh[1].copy()
    except Exception:
        u = np.array([1.0, 0.0, 0.0])
        v = np.array([0.0, 1.0, 0.0])

    poly2d = np.column_stack([rel @ u, rel @ v])
    x = poly2d[:, 0]
    y = poly2d[:, 1]
    # shoelace 面积
    area = 0.5 * float(np.abs(np.dot(x, np.roll(y, -1))
                              - np.dot(y, np.roll(x, -1))))
    if area < 1e-15:
        return None, (centroid, u, v)

    target = max(int(target_count), 4)
    spacing = float(np.sqrt(area / target))
    if spacing < 1e-12:
        return None, (centroid, u, v)

    xs = np.arange(x.min() + 0.5 * spacing, x.max(), spacing)
    ys = np.arange(y.min() + 0.5 * spacing, y.max(), spacing)
    if len(xs) == 0 or len(ys) == 0:
        return None, (centroid, u, v)

    GX, GY = np.meshgrid(xs, ys)
    cand = np.column_stack([GX.ravel(), GY.ravel()])
    inside = _points_in_polygon_2d(cand, poly2d)
    pts2d = cand[inside]
    if len(pts2d) == 0:
        return None, (centroid, u, v)

    pts3d = (centroid[None, :]
             + pts2d[:, 0:1] * u[None, :]
             + pts2d[:, 1:2] * v[None, :])
    return pts3d, (centroid, u, v)


def _gwn_loop_experiment(mesh, loop_vertices, args, scene,
                         boundary_type, boundary_id):
    """
    实验：GWN 沿 loop 的信号 + 沿梯度线的剖面。

    输出：
      - loop_gwn_signal.png（w(s)、|∇w|(s)、rolling σ(w) 三行子图）
      - gradient_trace_w.png / gradient_trace_gmag.png
        （每个采样顶点一张小图，蓝=+∇w 方向，红=-∇w 方向）
      - 3D 叠加：追踪线点云，按 w 值着色（蓝=w≈-1，红=w≈0）
    """
    loop_vertices = [int(v) for v in loop_vertices]
    n = len(loop_vertices)
    loop_pts = np.asarray(mesh.vertices[loop_vertices], dtype=np.float64)

    output_dir = (Path(args.boundary_data_dir) / "gwn_loop_exp"
                  / f"{boundary_type}_{boundary_id}")
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- GWN 计算源（与 AMR 路径同规则：可用组件 PLY 加速） ----
    gwn_mesh = None
    gwn_component_ply = getattr(args, "gwn_component_ply", None)
    if gwn_component_ply:
        cpath = Path(gwn_component_ply)
        if cpath.exists():
            try:
                gwn_mesh = trimesh.load(str(cpath), force="mesh", process=False)
                if not isinstance(gwn_mesh, trimesh.Trimesh):
                    gwn_mesh = gwn_mesh.dump(concatenate=True)
                print(f"  [GWN-EXP] 使用组件 PLY: {cpath}")
            except Exception as e:
                print(f"  [GWN-EXP] 组件 PLY 加载失败，回退到全网格: {e}")

    source_mesh = gwn_mesh if gwn_mesh is not None else mesh
    print(f"  [GWN-EXP] GWN 计算源: {len(source_mesh.vertices)} 顶点, "
          f"{len(source_mesh.faces)} 面")

    source_mesh, _ = _ensure_consistent_winding(source_mesh, verbose=True)

    # ---- 几何常数 ----
    edges = np.roll(loop_pts, -1, axis=0) - loop_pts
    edge_lens = np.linalg.norm(edges, axis=1)
    med_edge = float(np.median(edge_lens))
    eps_grad = max(med_edge * 0.1, 1e-9)

    def _eval_w_and_grad(pts):
        """同时求 w 和 ∇w（中心差分）。pts: (N, 3)"""
        pts = np.asarray(pts, dtype=np.float64)
        w = compute_gwn_on_grid(source_mesh, pts, progress=False)
        grad = np.zeros((len(pts), 3), dtype=np.float64)
        for axis in range(3):
            off = np.zeros(3)
            off[axis] = eps_grad
            wp = compute_gwn_on_grid(source_mesh, pts + off[None, :],
                                     progress=False)
            wm = compute_gwn_on_grid(source_mesh, pts - off[None, :],
                                     progress=False)
            grad[:, axis] = (wp - wm) / (2.0 * eps_grad)
        return w, grad

    # ---- Part 1: Loop 信号 ----
    if getattr(args, "gwn_loop_signal", False):
        print("\n=== Loop GWN 信号 ===")

        w_loop, grad_loop = _eval_w_and_grad(loop_pts)
        grad_mag_loop = np.linalg.norm(grad_loop, axis=1)
        s = np.concatenate([[0.0], np.cumsum(edge_lens[:-1])])

        print(f"  w(loop): min={w_loop.min():.4f}, max={w_loop.max():.4f}, "
              f"median={np.median(w_loop):.4f}, std={w_loop.std():.4f}, "
              f"iqr={np.percentile(w_loop, 75) - np.percentile(w_loop, 25):.4f}")
        print(f"  |∇w|(loop): min={grad_mag_loop.min():.4f}, "
              f"max={grad_mag_loop.max():.4f}, "
              f"median={np.median(grad_mag_loop):.4f}")

        win_frac = 0.05
        win_size = max(3, int(n * win_frac))
        half = win_size // 2
        w_rolling_std = np.zeros(n)
        for i in range(n):
            lo = max(0, i - half)
            hi = min(n, i + half + 1)
            w_rolling_std[i] = np.std(w_loop[lo:hi])

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
        axes[0].plot(s, w_loop, 'b.-', markersize=2, linewidth=0.8)
        axes[0].axhline(np.median(w_loop), color='r', linestyle='--',
                        label=f'median={np.median(w_loop):.4f}')
        axes[0].set_ylabel('w')
        axes[0].set_title('GWN along loop')
        axes[0].legend()

        axes[1].plot(s, grad_mag_loop, 'g.-', markersize=2, linewidth=0.8)
        axes[1].set_ylabel('|∇w|')
        axes[1].set_title('|∇w| along loop')

        axes[2].plot(s, w_rolling_std, 'm.-', markersize=2, linewidth=0.8)
        axes[2].set_ylabel('σ(w) rolling')
        axes[2].set_xlabel('arc length s')
        axes[2].set_title(f'Rolling std (window={win_frac*100:.0f}% loop)')

        fig.tight_layout()
        out_path = output_dir / "loop_gwn_signal.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"  信号图已保存: {out_path}")

        # ---- 3D 叠加：loop 边按 w 值着色（jet：蓝=min，红=max） ----
        w_lo = float(w_loop.min())
        w_hi = float(w_loop.max())
        w_span = max(w_hi - w_lo, 1e-12)
        # 必须粗于 visualize_boundary_component 中的默认边界圆柱
        # （其半径 = bounds_diag * 0.0005），否则彩色管会被包在里面看不见
        _bounds = mesh.bounds
        _diag = float(np.linalg.norm(_bounds[1] - _bounds[0]))
        edge_radius = max(_diag * 0.0008, med_edge * 0.2, 1e-6)
        for i in range(n):
            j = (i + 1) % n
            t = float(np.clip((0.5 * (w_loop[i] + w_loop[j]) - w_lo) / w_span,
                              0.0, 1.0))
            rr = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
            gg = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
            bb = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
            seg = trimesh.creation.cylinder(
                radius=edge_radius,
                segment=[loop_pts[i], loop_pts[j]],
                sections=4,
            )
            seg.visual.face_colors = np.array(
                [rr * 255, gg * 255, bb * 255, 255], dtype=np.uint8)
            scene.add_geometry(seg)
        print(f"  loop 已按 w 值叠加着色: 蓝={w_lo:.4f} → 红={w_hi:.4f} "
              f"(半径={edge_radius:.6f})")

    # ---- Part 2: 梯度线追踪（孔洞内部采样，向量化） ----
    if getattr(args, "gwn_loop_trace", False):
        print("\n=== 梯度线追踪（孔洞内部采样） ===")

        sample_num = int(getattr(args, "gwn_loop_trace_sample_num", 64))
        starts, _plane = _sample_hole_interior_points(loop_pts, sample_num)
        if starts is None or len(starts) == 0:
            print("  [WARN] 孔洞内部采样失败，回退为 loop 顶点采样")
            n_fb = min(int(getattr(args, "gwn_loop_trace_num", 24)), n)
            starts = loop_pts[np.linspace(0, n - 1, n_fb, dtype=int)].copy()
        n_trace = len(starts)

        n_steps = int(getattr(args, "gwn_loop_trace_steps", 400))
        trace_length = getattr(args, "gwn_loop_trace_length", None)
        if trace_length is None or trace_length <= 0:
            trace_length = med_edge * 40.0
        step_arg = getattr(args, "gwn_loop_trace_step_size", None)
        if step_arg is not None and step_arg > 0:
            n_steps = max(int(np.ceil(trace_length / step_arg)), 8)
        step_size = trace_length / n_steps

        print(f"  孔洞内采样 {n_trace} 个点, 每线 {n_steps} 步, "
              f"步长={step_size:.6f}, 总长={trace_length:.4f}")

        trace_data = {}
        for direction_name, sign in [("+", 1.0), ("-", -1.0)]:
            pos = starts.copy()                                   # (T, 3)
            path = np.zeros((n_trace, n_steps + 1, 3), dtype=np.float64)
            w_line = np.zeros((n_trace, n_steps + 1), dtype=np.float64)
            gmag_line = np.zeros((n_trace, n_steps + 1), dtype=np.float64)

            path[:, 0, :] = pos
            w0, grad = _eval_w_and_grad(pos)
            w_line[:, 0] = w0
            gmag_line[:, 0] = np.linalg.norm(grad, axis=1)

            report_every = max(1, n_steps // 5)
            for step in range(n_steps):
                gnorm = np.maximum(
                    np.linalg.norm(grad, axis=1, keepdims=True), 1e-15
                )
                pos = pos + sign * step_size * grad / gnorm
                path[:, step + 1, :] = pos
                w_s, grad = _eval_w_and_grad(pos)
                w_line[:, step + 1] = w_s
                gmag_line[:, step + 1] = np.linalg.norm(grad, axis=1)
                if (step + 1) % report_every == 0:
                    print(f"    [{direction_name}] {step + 1}/{n_steps} 步",
                          flush=True)

            step_dists = np.linalg.norm(np.diff(path, axis=1), axis=2)
            dists = np.concatenate(
                [np.zeros((n_trace, 1)), np.cumsum(step_dists, axis=1)],
                axis=1,
            )
            if sign < 0:
                dists = -dists

            trace_data[direction_name] = (path, w_line, gmag_line, dists)

        # ---- 剖面图 ----
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n_cols = 6 if n_trace > 16 else 4
        n_rows = (n_trace + n_cols - 1) // n_cols
        fig_w, axes_w = plt.subplots(n_rows, n_cols,
                                     figsize=(3 * n_cols, 2.4 * n_rows),
                                     squeeze=False)
        fig_g, axes_g = plt.subplots(n_rows, n_cols,
                                     figsize=(3 * n_cols, 2.4 * n_rows),
                                     squeeze=False)

        for ti in range(n_trace):
            row, col = ti // n_cols, ti % n_cols

            _, wp, gp, dp = trace_data["+"]
            _, wn, gn, dn = trace_data["-"]

            axes_w[row][col].plot(dp[ti], wp[ti], color='tab:blue',
                                  linewidth=0.8)
            axes_w[row][col].plot(dn[ti], wn[ti], color='tab:red',
                                  linewidth=0.8)
            axes_w[row][col].set_title(f's{ti}', fontsize=8)
            axes_w[row][col].tick_params(labelsize=6)

            axes_g[row][col].plot(dp[ti], gp[ti], color='tab:blue',
                                  linewidth=0.8)
            axes_g[row][col].plot(dn[ti], gn[ti], color='tab:red',
                                  linewidth=0.8)
            axes_g[row][col].set_title(f's{ti}', fontsize=8)
            axes_g[row][col].tick_params(labelsize=6)

        for row in range(n_rows):
            for col in range(n_cols):
                ti = row * n_cols + col
                if ti >= n_trace:
                    axes_w[row][col].set_visible(False)
                    axes_g[row][col].set_visible(False)

        fig_w.suptitle('w along gradient lines from interior samples '
                       '(blue=+∇w, red=-∇w)', fontsize=12)
        fig_w.tight_layout()
        out_w = output_dir / "gradient_trace_w.png"
        fig_w.savefig(out_w, dpi=120)
        plt.close(fig_w)

        fig_g.suptitle('|∇w| along gradient lines from interior samples',
                       fontsize=12)
        fig_g.tight_layout()
        out_g = output_dir / "gradient_trace_gmag.png"
        fig_g.savefig(out_g, dpi=120)
        plt.close(fig_g)

        print(f"  w 剖面图已保存: {out_w}")
        print(f"  |∇w| 剖面图已保存: {out_g}")

        # ---- 3D 叠加（合并两个方向） ----
        all_pts_list = []
        all_cols_list = []
        for direction_name in ("+", "-"):
            path, w_line, _, _ = trace_data[direction_name]
            pts_flat = path.reshape(-1, 3)
            w_flat = w_line.reshape(-1)
            t = np.clip(w_flat + 1.0, 0.0, 1.0)
            colors = np.zeros((len(pts_flat), 4), dtype=np.uint8)
            colors[:, 0] = (255 * t).astype(np.uint8)
            colors[:, 2] = (255 * (1.0 - t)).astype(np.uint8)
            colors[:, 3] = 200
            all_pts_list.append(pts_flat)
            all_cols_list.append(colors)

        all_pts = np.vstack(all_pts_list)
        all_cols = np.vstack(all_cols_list)
        pc = trimesh.PointCloud(all_pts, all_cols)
        scene.add_geometry(pc)
        print(f"  追踪点云已叠加: {len(all_pts)} 点")

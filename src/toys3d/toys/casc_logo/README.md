# Emblem Geometry Redraw — 5 Rings + 4 Triangles

把一个徽标的几何构造整理成可复现的 SVG 重绘 CLI：

- **五个同心圆**：独立配置圆心、半径、线宽和颜色；
- **四个三角面**：`A/N/Q/L/R` 五个控制点定义，配线性渐变（渐变参数来自一次性的离线拟合，已固化）；
- **只保留几何图形**：不渲染、不分发 "CASC" 字母或英文全称，也不附带含字母的原始位图；
- 输出蓝色/白色 SVG、PNG 预览、深色底白版、几何构造图与参数报告；
- 可选输出 EMF，方便插入 PowerPoint。

> 这是依据参考图**重绘的几何构造**，不是官方矢量母版；几何参数与渐变颜色为近似测量/拟合结果。

![几何构造图](out/steps/01_geometry_diagram.png)

## 快速运行

生成器只用 Python 标准库（≥3.10），无需 pip 安装：

```bash
cd src/toys3d/toys/casc_logo

# 全量：SVG + PNG 预览 + 构造图 + 报告（PNG 需要 rsvg-convert）
python3 casc_logo_redraw.py --output out

# 只要 SVG 与报告
python3 casc_logo_redraw.py --output out --svg-only

# 额外导出 EMF（需要 libreoffice/soffice）
python3 casc_logo_redraw.py --output out --emit-emf
```

外部 CLI（可选）：

| 工具 | 用途 | 缺失时 |
|---|---|---|
| `rsvg-convert` | SVG → PNG 预览 | 跳过 PNG，仅写 SVG 并警告 |
| `libreoffice` / `soffice` | SVG → EMF | `--emit-emf` 报错退出 |

## 输出

```
out/
├── emblem_blue.svg / emblem_white.svg      # 矢量主文件（仅几何）
├── emblem_blue.png / emblem_white.png      # 1004×900 预览
├── white_on_dark.png                       # 深色底白版
├── steps/01_geometry_diagram.svg|.png      # 同心圆 + 4 三角面 + 控制点标注
├── emf/emblem_blue.emf / emblem_white.emf  # --emit-emf 时生成
└── report.json                             # 几何/渐变/输出清单
```

![蓝色版](out/emblem_blue.png)

## 配置（`casc_logo_config.json`）

| 键 | 含义 |
|---|---|
| `canvas` | 画布尺寸（默认 1004×900，与几何坐标同尺度） |
| `points` | 控制点 `A/N/Q/L/R` 的二维坐标 |
| `rings` | 圆心、5 个半径、线宽、颜色 |
| `faces` | 4 个三角面：三个控制点 + 使用的渐变 id + 白版不透明度 |
| `gradients` | 每个面的 `x1,y1 → x2,y2` 方向与 3 个色标（含拟合 RMSE，仅记录） |
| `dark_background` | 深色底白版的背景色 |

改几何：只动 `points`/`rings`；改配色：动 `gradients[*].stops`；改构图：动 `faces`。
所有输出（含构造图）都从这两个文件生成，无隐藏常量。

## 与 v1 的差异

v1 曾把 "CASC" 字母与英文全称转成矢量路径一并输出（`casc_english_*.svg/png`、带字母的原始位图）。
v2 按公开仓库要求**只保留几何图形**：

- 删除 `casc_text` / `layout`（文字）配置与全部文字输出；
- 删除 `assets/` 下含字母的原始位图（运行时也不再需要输入图）；
- 渐变颜色改为配置常量（v1 的一次性拟合结果），生成器不再依赖参考图；
- 输出改为 `emblem_blue/white`、`white_on_dark`、几何构造图与报告。

## 注意

- 几何造型来自参考图的重绘，**不构成任何官方矢量母版**；对外使用请遵守相应商标/标识规范。
- 输出中不包含字母元素；如需文字请自行在本仓库之外排版。

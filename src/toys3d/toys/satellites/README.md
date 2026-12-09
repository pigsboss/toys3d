# Satellites — 五型卫星程序化建模（toys3d toy）

把「光学详查 / SAR 全天候 / 高光谱 / GEO 高通量通信 / 商业热红外」五类卫星做成**配置驱动、可复现**的
Blender 程序化模型生成器。每个模型由总线、载荷、太阳翼、天线、热控、推进等零件拼装而成，
单位米、`+Z = 对地（nadir）`，无外部贴图依赖。

> 本目录是 `toys3d` 的 toy 子项目，源自内部卫星三维模型工程的可复现部分
> （TRELLIS.2 图生3D 块模 + 工程依据 + 参数化重建；本仓库不包含项目敏感数据）。
> 这里保留可复现的**参数化重建**脚本、AI 块模参考与概念图输入。
> 模型是**视觉工程 proxy，不是 CAD/合同数据**。

## 对地指向（显式要求）

所有模型在 `satellites_config.json` 的 `earth_pointing` 字段声明，并在 3D 场景/GLB 中加入青色 **NADIR +Z** 箭头与十字标记：

| 类型 | 对地指向元件 | 要求 |
|---|---|---|
| optical | 光学镜头光轴（aperture boresight） | 必须指向 **+Z（nadir）** |
| sar | SAR 平板相控阵法线（planar array normal） | 必须指向 **+Z（nadir）**；波束电扫 |
| hyperspectral | 高光谱望远镜光轴（telescope boresight） | 必须指向 **+Z（nadir）** |
| geo | 通信大天线主波束（reflector boresight） | 主波束 **+Z（nadir）**；允许小幅机械/电扫 |
| ir | 红外望远镜/探测器光轴（IR aperture boresight） | 必须指向 **+Z（nadir）** |

> 模型坐标约定：`+Z = 对地/nadir`，`+X` 为光学/高光谱/IR 太阳翼展开方向（SAR 为 ±Y）。


> **三翼变体**：`../satellites_three_wing/`（六棱柱、侧面—底面棱铰链、三翼 +30°，两型光学/高光谱）。

![五型接触表](out/contact_sheet.jpg)

## 快速运行

需要 **Blender 5.3+**（脚本在 Blender 内置 Python 中运行，不依赖 pip 包）：

```bash
cd src/toys3d/toys/satellites

# 全量五型：模型 + 20 张视角渲染 + 三型 lineup
/opt/blender-bin-5.3.0/blender -b -noaudio -P build_satellites.py -- --lineup

# 单型、只出模型不渲染
/opt/blender-bin-5.3.0/blender -b -noaudio -P build_satellites.py -- --preset geo --no-render

# 只渲染 hero 视角；并额外导出 STL（给 toys3d.meshinspect / meshrepair 当测试网格）
/opt/blender-bin-5.3.0/blender -b -noaudio -P build_satellites.py -- \
    --preset optical --views hero --export glb,blend,stl
```

`blender -b -noaudio -P build_satellites.py -- --help` 查看全部参数。

## 命令行参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--preset` | `all` | `all` 或逗号组合：`optical,sar,hyperspectral,geo,ir` |
| `--config` | `satellites_config.json` | 预设与调色板配置 |
| `--out` | `./out` | 输出目录 |
| `--no-render` | 关 | 跳过渲染（只出 GLB/STL/BLEND，约 2–4 s） |
| `--views` | 配置内 | 逗号组合：`hero,front,side,top` |
| `--export` | `glb,blend` | 逗号组合：`glb,blend,stl` |
| `--lineup` | 关 | 额外渲染三型 LEO 同场 lineup |
| `--no-ai-ref` | 关 | 不导入隐藏的 TRELLIS 块模参考 |

## 配置（`satellites_config.json`）

```jsonc
{
  "palette": { "body": "kapton", "reflector": "mli_white", ... },   // 角色 -> 材质名
  "render":  { "resolution": [960, 720], "samples": 32, "views": [...] },
  "presets": {
    "optical": { "bus": {"radius": 1.05, "height": 2.30},
                 "aperture": {"radius": 0.56, "height": 0.90},
                 "wings": {"length": 3.8, "width": 1.05, "panels": 2}, ... },
    "sar":            { "bus": {"size": [1.9, 1.9, 2.7]},
                        "array": {"size": [3.9, 2.6, 0.12], "z": 1.95}, ... },
    "hyperspectral":  { "bus": {"size": [1.55, 1.45, 2.10]},
                        "telescope": {"radius": 0.34, "length": 0.95}, ... },
    "geo":            { "bus": {"size": [2.20, 2.40, 3.00]},
                        "antennas": {"reflectors": [ ... 4 副 ... ]}, ... }
  }
}
```

常用改法：

- **改尺寸**：直接改 `presets.<type>` 里的米制数字（总线、口径、翼长/宽/板数、阵面、反射面半径）；
- **改配色**：改 `palette` 的角色映射（如 `"body": "mli_white"` 可把本体从金色 Kapton MLI 换回白色）；
- **改渲染**：改 `render.resolution / samples / views / format`（默认 JPEG，便于入库）；
- **加一型**：在 `build_satellites.py` 写一个 `build_xxx(cfg)`，在 `BUILDERS` 注册，并在
  `satellites_config.json → presets` 添加同名配置即可。

## 输出

```
out/
├── sat_optical.glb / sat_sar.glb / sat_hyperspectral.glb / sat_geo.glb / sat_ir.glb   # Y-up、米制、材质内嵌
├── renders/final_<preset>_<view>.jpg    # hero / front / side / top
├── lineup_three.jpg                     # 三型 LEO 同场（--lineup）
└── stl/sat_<preset>.stl                 # --export stl 时生成（.gitignore 已忽略 *.stl）
```

`.glb` 可直接导入 Unity / Unreal / three.js / PowerPoint 3D；`.blend` 为可编辑场景（模型 + 演播室灯光相机）。
默认不提交 `out/*.blend`（可随时重生成），提交 GLB 与渲染图。

## 与 toys3d 其余模块的关系

- **网格诊断/修复**：加 `--export stl` 导出的 STL 可喂给 `toys3d.meshinspect` / `meshrepair` /
  `meshclean` 做诊断与修复实验。注意：模型是**多个闭合零件的装配体**（不是单一流形壳），
  直接做水密性统计会得到多组件/自交结果，这正好可作为“多壳装配网格”的测试样本；
- **几何算法**：`toys3d.geometrics` 的拓扑编码可用于检查各零件网格的健康度；
- 本脚本**不 import toys3d 的 bpy 辅助函数**（`toys3d.base` 依赖当前 Blender 上下文），
  保持单文件可独立运行；需要复用时手工调用即可。

## 测试

```bash
cd ~/Projects/toys3d
pytest src/toys3d/tests/test_satellites.py -v
```

测试校验：配置 schema、`out/` 下 5 个 GLB 的 glTF 结构（meshes/materials/nodes）、对地指向标记与渲染图存在性。
修改配置或重建后重跑测试即可。

## 商业热红外（IR）模型

`ir` preset 为 ~100–150 kg 级商业热红外 microsat 包络（HotSat-1 / FOREST-2 / constellr HiVE 公开资料参考）：

- 紧凑箱式 bus，nadir-facing IR 望远镜/窗口、低温制冷机与侧向辐射器；
- 2 翼太阳板，S 波段天线，星敏感器；
- 参考指标：MWIR/TIR（3–5 µm / 8–12 µm），GSD 3.5–200 m，幅宽 4–410 km，质量 8–130 kg，功率 20–300 W；
- 具体标定以任务/载荷实测为准，模型是视觉 proxy。

## 资产来源

| 资产 | 来源 |
|---|---|
| `assets/inputs/sat_*.png` | 项目概念图（去背景白底 1024²），用于 TRELLIS.2 图生3D |
| `assets/trellis/trellis_*_blockout.glb` | TRELLIS.2 阶段A 块模（3–6 s/个），仅作隐藏参考（`AI_BLOCKOUT_REF`） |
| `out/*.glb`、`out/renders/` | 本脚本由 `satellites_config.json` 生成 |

完整工程依据（口径衍射极限、SAR 分辨率、GEO 公开平台参数、材质设计等）见内部工程项目的
`02_建模流程与工程依据` 文档；本 toy 只保留可复现代码与资产。

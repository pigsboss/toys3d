# satellites_three_wing — 六棱柱三翼卫星（toys3d toy）

两型程序化卫星 proxy：**光学三翼**、**高光谱三翼**。两型 bus 均为**六棱柱**，太阳翼安装在**侧面—底面棱**上，
三组翼整体绕本体中轴旋转 **+30°**（根部面中心 30/150/270°，不是六棱柱顶点），每条翼只绕底棱转动，**单自由度**。

![contact sheet](out/contact_sheet.jpg)

> 视觉工程 proxy，**不是 CAD/合同数据**。尺寸/铰链细节为概念表达。

## 运行

需要 **Blender 5.x**（脚本在 Blender 内置 Python 中运行）：

```bash
cd src/toys3d/toys/satellites_three_wing
/opt/blender-bin-5.3.0/blender -b -noaudio -P build_three_wing_satellites.py -- --no-ai-ref
```

输出（`out/`）：

```
sat_optical.glb / sat_hyperspectral.glb   # Y-up、米制、材质内嵌
renders/final_<type>_<view>.jpg            # hero/front/side/top
renders/three_wing_lineup.jpg              # 双星同框
contact_sheet.jpg                          # 8 视角 + lineup
```

`.blend` 不提交（`.gitignore`），可随时重生成。当前已提交 GLB、渲染图、contact sheet。

## 模型规格

| 项目 | 光学 | 高光谱 |
|---|---|---|
| Bus | 六棱柱，半径 1.05 m、高 2.30 m | 六棱柱，半径 0.92 m、高 1.75 m |
| 载荷 | 大口径遮光罩/主镜 | 小口径光谱仪望远镜 + 低温辐射器 |
| 太阳翼 | 3 翼×2 板，展开长约 2.9 m | 3 翼×2 板，展开长约 2.15 m |
| 翼根 | 面中心 30/150/270° | 面中心 30/150/270° |
| 铰链 | 底面棱固定 rail + 沿棱 pin + 双耳 clevis + 双根臂 + 翼根梁 | 同左 |

## 参考来源

- 光学：北京三号官方三维图（三翼），内部素材库 `PPT终版_v3/参考资料/sat_refs/beijing3_official_render.png`；
- 高光谱：H1 / 吉林一号红外（素材库参考为双翼）；第三翼为三翼设计延伸；
- 两型均为概念/汇报级 proxy，不是对真实卫星的工程复刻。

## 测试

```bash
cd ~/Projects/toys3d
pytest src/toys3d/tests/test_three_wing_satellites.py -v
```

测试检查：GLB 结构、3 个 `BOTTOM_RAIL`/`BOTTOM_HINGE_PIN`、6 个 `BOTTOM_CLEVIS`、6 块太阳板、渲染图与 contact sheet 存在。

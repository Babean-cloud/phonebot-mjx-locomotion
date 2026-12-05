# PhoneBot 质量与惯量初估

零位模型总质量 **1.722 kg**，CAD 世界坐标重心为 **(-0.1, -21.4, -79.6) mm**。
这些数值尚未实测。论文的 1.8 kg 用作对照，未用于补齐差额。
只把 PLA 实体质量系数从 50% 改到 90%，整体估算从 1.586 kg 到 1.858 kg。这只反映这一项假设的敏感性。

| 部件 | 质量 (g) | 来源或假设 |
|---|---:|---|
| XL430 | 743.6 | 13 × 57.2 g，ROBOTIS；按 13 个 CAD 壳体包络估算重心和惯量 |
| Phone | 180.0 | nova 7 标称 180 g，按 CAD 位置建均匀盒 |
| Battery | 137.0 | Zeee 3S 2200 mAh Shorty 标称 137 g，按 CAD 位置建均匀盒 |
| U2D2 | 9.0 | ROBOTIS 标称 9 g，惯量用 CAD 包络估算 |
| Power hub | 17.0 | 暂估 17 g，采用 CAD 包络 |
| DC converter | 15.0 | 暂估 15 g，采用 CAD 包络 |
| SBC | 12.0 | 暂估 12 g，采用 CAD 板件占位几何 |
| PLA | 475.4 | STL 实体体积 × 1.24 g/cm³ × 70% 实体质量系数；不是 70% 填充设置 |
| Fasteners | 102.2 | 按 CAD 螺丝、垫圈、铜嵌件和隔柱几何，用钢或黄铜的近似密度 |
| Thrust bearing | 7.7 | 按轴承内部 CAD 零件几何和钢的近似密度 |
| Idler hardware | 22.8 | 从 CAD 估计随动轴承件，盖子按塑料、其余近似钢 |

目前未计没有明确几何或质量数据的线缆、扎带和手机壳。打印件按 CAD 的 4 个 IdlerServoBracket 计算，BOM 的采购行写了 2 个。重心和惯量用均匀体积分布近似，各零件通过安装变换和平行轴定理合成。待打印设置明确后以切片单件克数替换 PLA 估算。

| 固连后的刚体 | 质量 (g) | 舵机壳体数 | 零位重心 XYZ (mm) |
|---|---:|---:|---|
| root | 235.2 | 3 | -0.0, -7.0, -17.5 |
| hipbracket_1 | 39.1 | 0 | -62.1, -11.9, -41.4 |
| none_285 | 138.2 | 2 | -52.7, -5.2, -79.3 |
| upperleglink | 89.6 | 1 | -52.2, -33.4, -156.5 |
| lowerleglink | 23.4 | 0 | -52.6, -17.3, -203.5 |
| none_258 | 138.2 | 2 | -52.7, -40.4, -251.2 |
| foot | 58.9 | 0 | -52.5, -32.2, -286.4 |
| hipbracket | 39.1 | 0 | 62.1, -11.4, -41.4 |
| none_183 | 138.2 | 2 | 52.7, -5.2, -79.3 |
| upperleglink_1 | 89.6 | 1 | 52.2, -33.4, -156.5 |
| lowerleglink_1 | 23.4 | 0 | 52.4, -17.3, -203.5 |
| none_156 | 138.2 | 2 | 52.7, -40.4, -251.2 |
| foot_1 | 58.9 | 0 | 52.5, -32.2, -286.4 |
| torsobase | 511.8 | 0 | -0.4, -21.6, 64.3 |

来源：
- [PhoneBot 论文 §III](https://arxiv.org/html/2610.08737v1#S3) 和项目 BOM。
- [ROBOTIS XL430](https://emanual.robotis.com/docs/en/dxl/x/xl430-w250/#specifications)、[ROBOTIS U2D2](https://emanual.robotis.com/docs/en/parts/interface/u2d2/#specifications)。
- [Zeee 电池](https://zeeebattery.com/collections/zeee-lipo-limited-time-offer-20/products/zeee-3s-lipo-battery-2200mah-11-1v-50c)、[华为 nova 7](https://consumer.huawei.com/th/offer/lazada/nova7/specs/)。

生成命令：`python build_mass_estimate.py`。输入为修正后的 URDF、STL 和碰撞检查版 MJCF。

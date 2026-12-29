# 26 OpenSCENARIO 导入（v2.3）

## 为什么先做这个

客户不会为了验我们而改工具链。他们手里是 `.xosc`——CARLA、esmini、51WORLD 都能导出的行业事实标准。
所以问题不是"你支不支持 OpenSCENARIO"，是**"我这 200 个文件，你能复现几个"**。

这个模块回答的就是这一句，并且顺手把不能复现的原因逐条写出来。

## 只有一件事是真的：不静默忽略

解析器写得再全也追不上标准版本。所以这里采用**白名单遍历**：

- 认识的元素（结构容器 + 已解析语义）放行；
- 其余一律记为 `unsupported`，进报告。

好处是升级安全：客户用了 1.3 版的新元素，结果是报告里多一行提示，而不是场景悄悄跑错。
这一条不是设计洁癖——仿真工具最常见的翻车方式，就是把不认识的东西当不存在，
报告漂漂亮亮，轨迹跟人家对不上。

## 支持范围

| 类别 | 已映射 | 说明 |
| --- | --- | --- |
| 文件头 | `FileHeader` rev/author/description | 进场景描述 |
| 道路 | `RoadNetwork/LogicFile@filepath` | 只按路径猜 road 类型（highway/urban），**不解析 xodr** |
| 参与者 | `ScenarioObject/Vehicle` + `BoundingBox` + `Performance` | 长宽、最高速、最大减速度 |
| 初始状态 | `TeleportAction/WorldPosition`、`SpeedAction/AbsoluteTargetSpeed` | 位置、航向、初速 |
| 动作 | `SpeedAction`（绝对/相对）、`LaneChangeAction`、`LongitudinalDistanceAction` | 转成 decel/decel_at 或 lane_change_at |
| 触发 | `SimulationTimeCondition`、`RelativeDistanceCondition` | 动作时刻与场景时长 |
| 停止 | `StopTrigger` / `StoryboardStopTrigger` | 取最大值当 duration |

映射细节里两个坑，已写成测试：

1. `SpeedActionDynamics` 的时长在 **`value` 属性**上，不在 `duration` 上。读错就退化成"用 Performance 的最大减速度"，数值看起来合理，其实不是文件里写的那个 5.0。
2. Action 内部通常**没有** `EntityRef`，动作归属来自 `ManeuverGroup/Actors`。按 Action 找 owner 会让同一条动作算到每个参与者头上——自车也被判成"在制动"。

## 不支持的（会被数出来）

`Trajectory` / `Polyline` / `Vertex`、`Pedestrian`、`MiscObject`、`FollowTrajectoryAction`、
`Environment` / `Weather` / `TimeOfDay`、控制器指派、`Clothoid` / `Nurbs` 几何等。

这些不是"以后再说"，是有实质后果的：

- 轨迹类没映射 → 轨迹不会与原文件一致，**结论不能直接对比**；
- 行人/其他参与者没映射 → 参与者数量不足，交互类结论不成立；
- 天气/环境没映射 → 一律按晴天沥青处理，**雾雨场景结论不可用**（这条直接碰到本项目的雾天分层）。

## 三级判定（由缺失项算出来，不看文件声明）

| 等级 | 含义 | 判据 |
| --- | --- | --- |
| full | 可完整复现 | 有自车初速、有至少一个其他参与者、动作与时长都取到 |
| partial | 部分复现 | 主体能跑，但缺项已列在 reasons 里 |
| not_reproducible | 无法复现 | 缺自车初速，或只有自车 |

样例实测（`scenarios/xosc/` 三个文件）：

```
文件 3 个：可完整复现 2 / 部分复现 0 / 无法复现 1
  [full]             acc_lead_brake.xosc   未映射 0 处 → 前车 s0=62、5.0 m/s²、t=3s、12s
  [full]             urban_cutin.xosc      未映射 0 处 → 切入 t=2s、历时 1.3s
  [not_reproducible] pedestrian_traj.xosc  未映射 12 处 → 行人+轨迹+雾，参与者只剩自车
```

## 转换后能直接跑

```bash
python3 -m sim_evidence.cli xosc --file scenarios/xosc/acc_lead_brake.xosc \
        --write scenarios/imported/acc.json
```

写入后立刻用场景层校验（`load_scenario`），不过就报错——"看起来对"不算对。
实测把 9 个场景（8 个原生 + 1 个导入）一起跑，导入场景 3/3 通过，说明协议、动作、判定链路都通了。

一句要注意的话：**导入的场景不会自动进条款覆盖结论**。它跑得出数，但没登记到条款映射里，
报告里会以 `SCENARIO_ORPHAN` 提示"它跑了，但不进入任何覆盖结论"。这是有意为之——
覆盖结论必须由人确认映射，不能因为文件能解析就自动算数。

## 商业上这一层的用法

对着客户说这句话就够了：

> 把你们那 200 个 `.xosc` 发我，一小时内给你一张表：多少能完整复现、多少只能部分、
> 不能的那些卡在哪个元素上。

多数团队没算过这个比例——他们以为"我们用的是标准格式"，所以"当然能复现"。
表出来之后，通常有一批卡在 `Trajectory` 和天气上，而这两类恰好最影响结论。
这就是体检报告里最有说服力的一页，也是私有化部署时最先被要求补的功能。

## 已知边界

- 不解析 `.xodr` 地图：道路几何一律按直线处理，曲率类结论不适用于导入场景；
- 不做单位与坐标系换算（OpenDRIVE 局部坐标 vs 我们的大地坐标以原点重合为前提）；
- 只认单车动力学动作，不处理控制器闭环（ACC/AEB 算法本体）——那属于被测系统，不该由场景定义。

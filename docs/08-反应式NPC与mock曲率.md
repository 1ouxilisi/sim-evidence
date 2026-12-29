# 08 · 反应式 NPC 与 mock 曲率几何

M3 收尾两件事：让 NPC 会"回嘴"，让 mock 也能跑弯道。前者解决博弈场景结论不可信的问题，后者解决同一批弯道用例在两种引擎下没法对话的问题。

## 一、为什么非要这两件事

弯道投影做完之后，工具还有两个洞：

1. **NPC 是死的**。脚本化 NPC 按固定轨迹走，前车不会因为你贴太近而减速，旁车不会因为你占位而放弃加塞。用它跑"加塞博弈""汇入博弈"，结论只能说明"如果对方完全按剧本演，我们没撞"——评审一问就穿。
2. **两种引擎说的不是同一种语言**。CARLA 里有真实弯道，mock 是直线一维模型。同一个 `mountain_curve_slow` 在 mock 里永远是直线，在 CARLA 里是 R=120 m 的弧。两个引擎的结论没法互相印证，mock 就退化成"只能跑通流程"的摆设。

## 二、反应式 NPC：默认交给 Traffic Manager

### 接法

CARLA 的 Traffic Manager 是独立于 world 的交通行为服务，通过 `client.get_trafficmanager(port)` 拿到。接入要点：

```python
tm = client.get_trafficmanager(tm_port)   # 默认 8000
tm.set_synchronous_mode(True)             # 必须！否则 TM 按自己的步长跑，和 world.tick 不同步
for npc in npcs:
    npc.set_autopilot(True, tm.get_port())
    tm.vehicle_percentage_speed_difference(npc, pct)   # 按场景车速配，不是按限速跑
    tm.ignore_lights_percentage(npc, 100.0)            # 场景里没有信号灯逻辑，别被红灯拦停
    tm.auto_lane_change(npc, False)                    # 关掉自由变道，避免 NPC 自己跑出剧本
```

四行配置没有一行是可省的：

- `set_synchronous_mode(True)` 漏掉，TM 与 `world.tick()` 各跑各的，帧对不上，指标全废；
- `vehicle_percentage_speed_difference` 不配，NPC 按道路限速跑（城市 50 km/h），而场景里写的是 10.5 m/s（37.8 km/h），前车会越跑越远，跟车场景退化成"空旷路"；
- `ignore_lights_percentage(100)` 不配，Town05 的红灯会把 NPC 拦在原地；
- `auto_lane_change(False)` 不配，NPC 会自由变道跑出本车道，横向判据失效。

### 模式开关

模式由场景决定，不由代码写死：

```json
"road": { "npc_mode": "autopilot" }
```

- 不写：跟随 adapter 的 `use_tm`（默认 `True`，即反应式）；
- `"autopilot"`：强制 TM；
- `"scripted"`：强制脚本化固定轨迹，用于复现和回归。

**回退是显式的**：`_activate_tm` 里任何一步抛异常（老版本 CARLA 没有 TM、端口被占、actor 已销毁），都返回 `scripted` 并继续跑，`adapter.last_npc_mode` 记下真实生效的模式。理由很实际——合规场景里，"我以为跑的是反应式，其实是脚本化"是最坏的一类错误：报告结论会看起来更好看，但根本不成立。宁可降级并留痕。

### 已验证 / 未验证

替身（`tests/stub_carla.py`）里 TM 只记录调用，`Actor.set_autopilot` 后保持巡航速度。测试覆盖了四件事：

| 测试 | 防的是什么 |
| --- | --- |
| `test_autopilot_by_default` | TM 被调用、同步模式打开、速度按场景配、关自由变道 |
| `test_scripted_mode_skips_tm` | `use_tm=False` 时完全不碰 TM（脚本化路径不被污染） |
| `test_undeclared_scenario_defaults_to_tm` | 未声明 `npc_mode` 的场景走默认而非静默跳过 |
| `test_tm_failure_falls_back` | TM 抛异常时降级到 scripted，不静默失败 |

**没验证的**：真实 TM 的行为参数。TM 默认跟车时距、变道激进程度、对自车减速的反应延迟，都是 CARLA 侧的固定策略，我只配了速度差与红绿灯两项。替身跑通只能证明调用序列对，不能证明 NPC 的行为符合预期。实机联调第一件事就是拍一段 TM 跟车录像，量它实际的稳态时距，再决定要不要用 `set_desired_speed` + 自定义 `MotionPlanStage` 去覆盖默认策略。

## 三、mock 的曲率几何

### 做法：动力学不动，几何补上

关键判断是**不要为了弯道去改动力学**。跟车、制动、TTC 这些判据本来就定义在沿路里程 s 上，弯道不改变它们的形式；弯道改变的是"车在世界里的位置"。

所以 mock 保持一维 s 制，额外积分一份位姿：

```python
ds = ego_s - prev_s
ego_yaw += curvature * ds
ego_x += cos(ego_yaw) * ds
ego_y += sin(ego_yaw) * ds
```

恒定曲率下这就是圆弧的参数化，三步积分和解析解等价（误差随步长二阶收敛，`dt=0.05` 时 100 m 内累计误差 < 0.05 m）。

帧里新增 `ego_x / ego_y / ego_yaw`、`lead_x / lead_y`；指标里新增 `curvature`、`distance`。

### 自检

`tools/mock_curve_check.py` 把 mock 的轨迹和"按曲率推算的期望圆弧"画在一张图上：

- 曲率 0.0083 1/m → R = 120.5 m；
- 跑 97.0 m 后航向转过 46.1°，末帧位姿 (86.8, 37.2)；
- 轨迹点与期望圆心的距离稳定在 120.5 ± 2 m 内（测试断言，不是眼看）。

单元测试锁了四条：帧里有位姿、路径点落在圆上、航向角 = 曲率 × 里程、加了曲率之后仍然确定性。

### 一个必须说清的边界

mock 的曲率是**单段恒定值**。真实山路的曲率是连续变化的（缓和曲线、进弯出弯），单段圆弧只能近似"稳态过弯"这一段。多段曲率将来按"场景拆段"处理，不在一维模型里做样条——那会把 mock 变成一个不可信的小号 CARLA，反而失去"对照基线"的价值。

对横向附着的影响也没建模：弯道上极限制动距离会变长，但 mock 里制动距离与直线完全一致。所以**弯道场景在 mock 下的通过率偏乐观**，这一点必须写在报告里，不能只写在文档里。

## 四、两份结论怎么一起用

现在同一批弯道用例，两个引擎给出的东西不同：

| | mock | carla |
| --- | --- | --- |
| 纵向判据 | 准确（s 制本来就对） | 准确（路线投影 s 差） |
| 横向判据 | 车道号差，恒为 0 或 ±3.5 m | 车道号差 |
| 世界位姿 | 单段圆弧近似 | 真实地图 |
| NPC 行为 | 固定或简单跟车 | Traffic Manager 反应式 |
| 用途 | 快速回归、CI、给客户演示链路 | 出正式结论 |

**结论不可互换**，这是设计上的硬边界，不是临时限制。报告页头、`manifest` 里的引擎字段、`verify` 的比对口径（frames vs metrics 5%）三处都在提醒这件事。

## 五、下一步

1. 真实 CARLA 联调：TM 行为标定、Town05 弯道与 stub 地图的位姿对齐、单条耗时实测（决定并发收益）。
2. 失败归因：现在失败只标规则，不标原因（感知漏检 / 规划保守 / 控制饱和），归因做出来，报告才从"体检单"变成"诊断书"。
3. 条款映射工作台：把 `clauses.json` 从手写 JSON 变成可编辑、可版本化、可 diff 的对象。

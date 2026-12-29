# 06 M2：接入 CARLA 与并发调度

## 1. 这次交付了什么

| 能力 | 落点 | 状态 |
| --- | --- | --- |
| CARLA 执行适配 | `adapters/carla_adapter.py` | 完成，可用替身全链路验证 |
| 引擎注册与按名创建 | `adapters/registry.py` | 完成 |
| 并发调度（进程隔离 / 重试 / 超时熔断 / 续跑） | `scheduler.py` | 完成 |
| 用例级 manifest | `evidence.build_manifest` + `manifests/` | 完成 |
| run_id 与并发度解耦 | `evidence.run_signature` | 完成 |
| 两种复算口径 | `evidence.verify` | 完成 |
| 压测命令 | `cli bench` | 完成 |

## 2. 接 CARLA 的真实步骤

```bash
# 1) 服务端（0.9.15 与客户端版本必须一致）
./CarlaUE4.sh -quality-level=Low -world-port=2000

# 2) 客户端
pip install carla==0.9.15
# 或 export PYTHONPATH=$CARLA_ROOT/PythonAPI/carla/dist/carla-0.9.15-py3.x-linux-x86_64.egg

# 3) 跑一批
python3 -m sim_evidence.cli run --adapter carla --host 127.0.0.1 --port 2000 \
        --map Town05 --workers 4 --n 20
```

版本不一致是最高频的失败原因：客户端和服务端的协议版本对不上时，报错信息通常很含糊，直接表现为连接超时。

## 3. adapter 的边界与替换点

adapter 只做三件事：把场景摆出来（spawn + 初始位姿）、每帧给出控制指令、把观测整理成 `metrics`。

两个钩子留给客户算法栈：

| 钩子 | 默认实现 | 替换成什么 |
| --- | --- | --- |
| `perception` | 真值位置投影（不是感知） | 客户的感知输出（目标列表：纵向距离、横向偏移、速度） |
| `controller` | IDM 纵向控制 | 客户的规划控制输出（加速度或直接控制量） |

必须明说：默认的 perception 是**真值**。用它跑出来的通过率不代表感知系统的能力，报告里也不能这么写。要么换真感知，要么在报告里注明"基于真值目标，不覆盖感知误差"。

## 4. NPC 是脚本化的，不是反应式交通

当前 NPC 按场景配置的初速、减速时刻、换道时刻被驱动，走固定轨迹。好处是同一场景每次的相对几何一致，差异能干净地归因到自车算法；坏处是不会对自车做出反应（比如自车急刹，NPC 不会跟着刹）。

M3 再接 Traffic Manager 或行为树，把"交互"加进来。在那之前，涉及双方博弈的场景（加塞博弈、汇入博弈）结论要保守看。

## 5. 坐标系约定

内部统一"左为正"。CARLA 的 `get_right_vector()` 指向车辆右侧，所以取负号后再参与计算。这一条如果不写死，会遇到"mock 里 lane=1 是左车道、CARLA 里跑到右边"的经典坑，而且症状是场景看着对、指标全错。

## 6. 两种复算口径，不能混用

| 引擎 | 结果里是否有 `frames_digest` | verify 口径 | 判据 |
| --- | --- | --- | --- |
| mock（运动学） | 有 | `frames` | 轨迹数值哈希必须逐条一致 |
| carla | 无 | `metrics` | min_gap / ttc / max_decel / max_jerk / final_speed 相对误差 ≤ 5%，collision 必须一致 |

CARLA 服务端是浮点并行物理，帧级不一致是常态。硬要求哈希一致，等于要求它做到它做不到的事，最后只会让"复算"这件事失去可信度。容差是可配置的（`verify --tol`），但要写进合同附件，不能临时改。

## 7. 并发调度怎么做的

三个约束对应三个设计：

1. **引擎连接不进跨进程边界**。CARLA 客户端不是进程安全的，主进程只传纯数据（场景 dict + 用例 dict），每个 worker 在 `_worker_init` 里自己建连接。
2. **单条卡死不能拖垮整批**。某条超时即判定该池不可信：废弃整池、重建、未开始的任务重新排队。已完成的结果在 checkpoint 里，不会丢。
3. **结果与并发度无关**。无论几个 worker，最终结果按 case_id 排序落盘；`run_id` 由用例集合、阈值、引擎、版本算出，不含 workers / 时间。所以 1 个 worker 和 16 个 worker 跑出来是同一个 run、同一份 results.jsonl。

断点续跑：`--resume <run_dir>` 读取已有结果，跳过已完成的 case_id 继续跑。车厂内网跑几十万条用例，中途断一次不可能从头再来。

## 8. 压测数据（实测，本机 8 核）

用 `slowmock`（在运动学模型上叠加每例 50 ms，模拟真实引擎的单条成本）跑 200 条用例：

| workers | 耗时 | 吞吐 | 相对串行 |
| --- | --- | --- | --- |
| 1 | 10.44 s | 19.2 例/s | 1.00x |
| 2 | 5.50 s | 36.4 例/s | 1.90x |
| 4 | 2.97 s | 67.5 例/s | 3.52x |
| 8 | 1.90 s | 105.2 例/s | 5.49x |

同时必须说清一个反直觉结果：**用内置运动学模型（单条约 1.5 ms）时，并发反而更慢**，因为进程启动开销（约 0.15 s/worker）远大于计算本身，实测 2 worker 只有 0.75x。这不是调度器的问题，是任务粒度的问题。结论：并发只对"单条耗时可观"的引擎有意义，CARLA 单条约 5—20 s（1200 帧 × 同步步进），收益接近线性。

容量测算公式，可以直接给客户：

```
总耗时 ≈ 用例数 × 单条耗时 / min(workers, 物理核数) + 进程启动开销
例：50 万条 × 8 s / 8 = 138 小时 ≈ 6 天（不含重跑）
```

这个数字通常会让客户重新考虑用例集大小——这本身就是诊断的价值。

## 9. 已知问题

| 问题 | 影响 | 计划 |
| --- | --- | --- |
| 地图按 spawn_points[0] 出生，不按 OpenDRIVE 投影 | 弯道、匝道场景几何不准 | M3 接路线引擎，按 s/lane 投影到地图 |
| NPC 不参与交互 | 博弈类场景结论偏乐观 | M3 接 Traffic Manager |
| 同一 worker 内串行跑用例，无连接复用池 | 用例间有 spawn/destroy 开销 | M2.1 加 actor 池 |
| 超时依赖线程池结果超时，无法真正中断 C 扩展内的阻塞 | 极端情况需整池重建 | 已实现整池重建，可接受 |
| 没有多机分布式调度 | 单机核数上限 | M4，按需 |

## 10. 验收自查

```bash
python3 -m unittest discover -s . -p "test_*.py"   # 30 个测试
python3 -m sim_evidence.cli run --n 20 --workers 4
python3 -m sim_evidence.cli verify output/<run_id> # 80/80 一致
python3 -m sim_evidence.cli bench --adapter slowmock --n 50 --workers 1,2,4,8
```

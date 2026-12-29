# sim-evidence｜仿真试验合规证据链工具（v7.13）

把"我们跑了仿真"变成"我们能证明跑过、跑够了、结论可复算"。

面向 2027 年两套强制国标（GB 47955—2026 于 2027-01-01 实施、GB 44721—2026 于 2027-07-01 实施）带来的验证需求：车企和 Tier1 必须在评审、准入、第三方检测面前回答三个问题——**用什么版本跑的、能不能重跑出同样结果、换个人能不能复现**。这个工具就做这三件事。

零第三方依赖，纯 Python 标准库，一条命令跑通全链路。

> **核查服务**：按 GB/T 47025 附录 F.4.4 判一份仿真报告的证据链完整性，出可复算性分级。实测三份公开测评报告，27 条结论里 0 条能被第三方完整复算。→ [核查服务说明](核查服务.md)｜[三份公开报告复核](m1/public/公开报告复核-2026批次.md)

> **干净克隆验证**：2026-12-07 从本仓库 clone 到空目录（Linux / Python 3.12.11），三条命令全部通过——554 passed 4 skipped、18 条用例 306 个字段 0 不一致、独立校验 108 项 0 不一致。不是「作者机器上能跑」，是「从仓库拿下来能跑」。

## 一条命令自检

```bash
python3 tools/selfcheck.py
```

四项判定，约 90 秒：依赖（从入口可达的模块里 0 个第三方库）、测试（554 passed）、复算（18/18 条用例、306 个字段）、独立校验（108 项）。脚本本身不 import 项目任何代码，站在访客位置跑——它不证明项目"对"，只回答"你算出来的数和报告里的一致吗"。

## 30 秒跑起来

```bash
cd sim-evidence
python3 -m sim_evidence.cli run --n 20 --workers 4        # 生成用例、并发执行、判定、出报告
python3 -m sim_evidence.cli verify output/<run_id>         # 重放校验，验证结论可复算
python3 -m sim_evidence.cli bench --adapter slowmock       # 并发压测
python3 -m sim_evidence.cli audit                          # 参数敏感性自检（查假参数）
python3 -m sim_evidence.cli explain output/<run_id>         # 导出失败归因清单（整改单）
python3 -m sim_evidence.cli credibility --n 30              # 可信度自查（附录 A 可执行部分）
python3 -m sim_evidence.cli crosscheck --mode all --n 10    # 跨实现交叉验证（步长 / 感知）
python3 -m sim_evidence.cli preflight --adapter mock         # 现场预检（六项 + 容量换算）
python3 -m sim_evidence.cli crosscheck --mode steps --auto-lag --b-t-shift 0.15   # 时间对齐演练
python3 -m sim_evidence.cli register --n 2 --b-pose-yaw 1.0 --b-pose-dx 0.5      # 轨迹配准演练
python3 -m sim_evidence.cli tolerance --run output/<run_id>                    # 判据口径重判（不重跑仿真）
python3 -m sim_evidence.cli reliability --run output/<run_id>                  # 可靠性样本量（跑够了吗）
python3 -m sim_evidence.cli realdata --log data/samples/real_highway_brake.csv  # 实车数据开环比对
python3 -m sim_evidence.cli bundle build --run output/<run_id> --out dist/evidence.zip  # 证据包
python3 -m sim_evidence.cli bundle verify dist/evidence.zip                    # 只靠包本身复核
python3 -m sim_evidence.cli intake --data data/samples/vendor_results.csv      # 外部数据体检（A/B/C 分级）
python3 -m sim_evidence.cli vla-compare --n 30                                  # 版本对比：差值带区间 + 边界区验证
python3 -m sim_evidence.cli vla-rare --n 200                                     # 稀有事件：每千局 + 精确上界 + 等效判定
python3 -m sim_evidence.cli vla-knee --n 300                                     # 速度–撞率曲线：拐点 + 按 θ 反推样本量
python3 -m sim_evidence.cli vla-zone --theta 0.005                                # 速度分区验收：哪段能签字
python3 -m sim_evidence.cli vla-zone-brief --pdf --client "某检测机构"            # 分区一页纸（A4）
python3 -m sim_evidence.cli vla-zone-text --client "某检测机构"                   # 报告措辞（含防火墙）
python3 -m sim_evidence.cli vla-zone-text --check "本轮零碰撞"                     # 只查措辞，命中返回 1
python3 -m sim_evidence.cli vla-spec --spec rules/client_spec.json                # 客户口径包：θ 分段重判
python3 -m sim_evidence.cli vla-zone-text --spec rules/client_spec.json           # 按客户口径出措辞
python3 -m sim_evidence.cli vla-zone-brief --spec rules/client_spec.json \
        --pdf --client "客户甲"                                                   # 口径版一页纸（用实测机时）
python3 -m sim_evidence.cli vla-spec-register --spec rules/client_spec.json \
        --effective 2026-12-05                                                    # 口径包版本化登记
python3 -m sim_evidence.cli vla-spec-list                                          # 口径注册表
python3 -m sim_evidence.cli vla-spec-timeline --from 2026-06 --to 2026-12           # 口径沿革回放（含今日口径对照）
python3 -m sim_evidence.cli vla-carla-doctor --html output/carla_doctor/doctor.html  # CARLA 真机体检（八项）
bash deploy/autodl/carla.sh setup|start|smoke|stop|cost                           # AutoDL 一键：装/起/跑/停/记账
python3 -m sim_evidence.cli vla-zone-brief --spec rules/client_spec.json \
        --prev-zone output/zone/zone.json --prev-label "供方默认 θ=0.5%" --pdf       # 带上一版对比
python3 -m sim_evidence.cli xosc --dir scenarios/xosc                          # OpenSCENARIO 映射体检
python3 -m sim_evidence.cli run --adapter sil --n 3                            # 闭环跑（雷达+AEB+动力学）
python3 -m sim_evidence.cli sil --n 3                                          # 开环 vs 闭环对照
python3 -m sim_evidence.cli embodied --n 30                                   # 具身判据（成功率/末端安全距离）
python3 -m sim_evidence.cli embodied --chunks data/samples/vla_actions.jsonl   # 离线回放真策略日志
python3 -m sim_evidence.cli coexist                                            # 冲突判据（车/行人/舱内臂）
python3 -m sim_evidence.cli brief --run output/coexist --client "X机构" --pdf    # 客户版一页纸
python3 -m sim_evidence.cli tradeoff --run output/embodied                       # 撞 vs 擦：定价与支配关系
python3 -m sim_evidence.cli vla-sweep                                            # 目标可达性：能不能又安全又不慢
python3 -m sim_evidence.cli xosc --file a.xosc --write scenarios/imported/a.json # 转成可跑场景

# 真机开跑（在租来的 GPU 机器上，先无卡下载，再切 GPU）
bash deploy/carla-quickstart.sh --check-only                                  # 体检 + 报预算
python3 -m sim_evidence.cli clause gap --html output/compliance_gap.html --md   # 标准差距表
```

输出：

```
run_id     : 484180d7941d96ce
引擎/并发   : mock / 4 worker
执行用例    : 160（通过 100 / 失败 60 / 异常 0，通过率 62.5%）
重复执行    : 每例 3 次，3 次全过才计通过；结论不一致 0 条
失败归因    : 感知时延 4 / 场景激进度 6 / 舒适阈值口径 17 / 场景/阈值极限 32
场景分类    : 标准 70/100（70.0%） · 泛化 30/60（50.0%）
报告        : output/484180d7941d96ce/report.html
```

注意"标准 / 泛化"两组分开统计：能见度低于 1000 m 的场景按 GB/T 47025 §5.3.4 只能算泛化场景，不混进标准集（见 `docs/14`）。

接 CARLA 只换一个参数：

```bash
python3 -m sim_evidence.cli run --adapter carla --host 127.0.0.1 --port 2000 --map Town05 --workers 4
```

## 真机上跑的是什么

两件事已经从"能跑"推进到"能自证"，各自在报告里有一节对着数据说话：

**目标车是物理车。** `road.npc_mode="physics"` 时，目标车由 `VehicleControl` 真驱动（前视点跟踪 + PI 控速，转向按附着极限限幅），会加油、会刹、会侧倾。报告"目标车物理自证"一节给出横向跟踪误差、单帧位移、车速区间——运动学回放这三个数分别是 0、恒等于 v·dt、恒定值，物理车的数不会这么整齐，评审据此就能判真假。

**被测对象可以是外部进程。** 加 `--ads-host/--ads-port`，每帧观测经 TCP 发给客户自己的算法，控制量回来再驱动自车。连不上直接报错，不静默退回内置 IDM。报告"被测对象（客户 ADS 在环）"一节给出服务端自报的身份、参与帧数、往返延迟、超时/非法/断线的帧数。

```bash
# 目标车物理驱动 + 客户 ADS 在环，三次重复
/root/autodl-tmp/py310/bin/python -m sim_evidence.cli run \
  --scenarios scenarios/carla/gb47025_f4_case04_physics.json \
  --clauses rules/clauses_f4_case04.json \
  --n 1 --repeat 3 --adapter carla --host 127.0.0.1 --port 2000 \
  --map Town05 --spawn 21 --ads-host 127.0.0.1 --ads-port 9009 \
  --out output/ads_v2
```

条款这边，能判的从 1 条扩到 8 条（F.4.4 a/b/c、6.2 a/b/c/d/e）外加 4.3 e/f) 两项记录。其中 6.2 c) 的 CARLA 侧投影层已实现并单测，但未在真机上跑过；且几何是人工标注的：

| 条款 | 判据 | 关键点 |
|---|---|---|
| 6.2 a) 不骑轧实线 | 车轮外沿到车道边界余量 | 必须用外沿不用质心；实线按 `lane_change` 分侧判 |
| 6.2 b) 按限速行驶 | 实测最高车速 vs 限速 | CARLA 无 speed_limit 属性，从 OpenDRIVE 解析，55 mph 要换算 |
| 6.2 c) 不违反导向标线 | 车体四角 vs 导流区；车道方向冲突 | 只判"压进导流区"和"做了反向动作"，不推断意图；几何人工标注 |
| F.4.4 c) 不停车 20 s 以上 | 最长连续停车时长 | 用最长段，不用终点速度 |
| 4.3 e) 车轮外沿距车道线 | 全程最小值 | 记录项，合规由 6.2 a) 判 |
| F.4.4 b) 不请求介入 / 不执行 MRC | 被测系统上报 status 字段 | 自报口径，覆盖率 ≥95% 才出结论，不足判“判不了” |
| 6.2 e) 按规定使用灯光 | 该亮制动灯时是否自报点亮 | 只判制动灯子项，结论里写明不等同 6.2 e) 全过 |
| 6.2 d) 不与基础设施碰撞 | 车体轮廓到 props 的最小间隙 | AABB 保守下界；没布置判“不涉及”，没生成判“判不了” |
| 4.3 f) 外轮廓距基础设施 | 与 6.2 d) 共用数据 | 记录项，只判有没有记 |

判据必须能翻面，否则是装饰。同一份 ADS 在限速 60 的路段判"已覆盖"，改到限速 30 就判"不满足"——这一对用例是这套条款映射唯一值得看的证据：

```bash
# 限速 60（场景规定）→ 6.2 b) 满足
--scenarios scenarios/carla/gb47025_f4_case04_physics.json --out output/clause_v4
# 限速 30 → 6.2 b) 不满足，整局判失败
--scenarios scenarios/carla/gb47025_f4_case04_physics_limit30.json --out output/clause_limit30_v4
```

判不了的仍如实标 `not_evaluable`：只剩 6.2 c) 导向标线一条缺口（缺箭头语义，不是缺几何）。F.4.4 b) 与 6.2 e) 走的是被测系统自报（协议可选字段 `status` / `lights`），
没报就判“判不了”，不拿沉默当合格。代价是这两条只能是“它说它没有”——真实 CAN 上有没有触发接管，仍要实车或 HIL 旁路读。

翻面验证：`python ads/demo_ads_server.py --fault intervention` 让它在 6 s 起自报介入请求，F.4.4 b) 立刻判不满足；
`--fault brake_light` 让它在减速时不报制动灯，6.2 e) 立刻判不满足。两组各只打掉自己那一条。

跑在环时**必须声明被测对象**（`--ads-id "acme-ads/3.0"`）。不声明的话，签名里只有引擎名，
同一个场景跑两个不同的 ADS 会拿到同一个 run_id 而结论相反——这个坑实测撞过：
两组故障注入共用 `42c8ead00dfbe97c`。不声明时签名与历史逐字节一致（旧证据仍可按原 id 复现），
但报告第五节会直接写一条"本次 run_id 不区分被测对象，引用时须同时给 run_id + 名称 + 版本"。

客户侧只需实现一个 `decide(obs) -> ctrl`，`ads/demo_ads_server.py` 是 105 行的完整参考。协议是 TCP + 单行 JSON（`gb47025-sil/1`），同步一问一答，控制在 tick 前到位——异步会让"这帧控制量来自哪帧观测"变成需要论证的问题，同步下它是恒等式。

## 它到底解决什么

一条用例跑出"通过"没有意义，能被追问才有意义。工具把评审现场最常被问的三件事变成可验证的对象：

| 评审会上的问题 | 工具里的对应物 |
| --- | --- |
| 这条结论用什么场景、什么参数、什么版本跑的？ | `manifest.json`：场景文件哈希、参数、阈值、工具版本、运行环境 |
| 三个月后重跑，结果一样吗？ | `run_id` 内容寻址 + `frames_digest` 轨迹哈希 + `verify` 重放校验 |
| 覆盖度够不够，对应哪条要求？ | 条款—场景—规则三层映射 + 覆盖矩阵（报告第一节） |

## 架构：六层，越往上越接近客户愿意付钱的东西

| 层 | 模块 | 职责 |
| --- | --- | --- |
| 场景资产层 | `scenario.py` | 加载、校验、哈希、标签索引；场景带来源（事故/接管/路测/构造），来源即证据 |
| 用例生成层 | `generator.py` | 参数化 + 域随机化，把 1 个场景滚动成 N 条用例；同 seed 必得同用例集，并强制摸到区间边界 |
| 执行适配层 | `adapters/` | 统一 adapter 契约；内置运动学模型用于无引擎环境跑通，CARLA 已接入，接别家引擎只加一个文件 |
| 判定与评分层 | `judge.py` | 规则判定，阈值外置可配置；每条规则独立给阈值、实测值、结论 |
| 证据链层 | `evidence.py` | 用例级 manifest + run_id 内容寻址 + 两种复算口径（frames / metrics） |
| 调度层 | `scheduler.py` | 多进程并发、失败重试、超时熔断、断点续跑，结果与并发度无关 |
| 报告层 | `report.py` | 条款覆盖矩阵、逐用例判定、证据块，单文件 HTML，可直接发给客户 |

## 目录

```
sim-evidence/
├── sim_evidence/           # 代码（六层，一个模块对应一层）
│   ├── models.py           # 场景/用例/判定数据结构
│   ├── scenario.py         # 场景资产：加载、校验、哈希、覆盖度
│   ├── generator.py        # 用例生成：参数化 + 域随机化
│   ├── adapters/
│   │   ├── base.py         # 执行适配器契约（Protocol）
│   │   ├── mock_sim.py     # 内置纵向 IDM + 横向切入模型（确定性）
│   │   ├── carla_adapter.py# CARLA 闭环执行（同步模式、物理驱动目标车、可外接客户 ADS）
│   │   ├── ads_link.py     # 客户 ADS 在环链路（TCP+NDJSON、超时降级、帧级计数）
│   │   ├── road.py         # 路线投影：s/lane → 世界位姿，弯道纵向距离
│   │   └── registry.py     # 按名字创建引擎实例（mock/carla/slowmock）
│   ├── scheduler.py        # 并发调度：重试、超时熔断、断点续跑
│   ├── judge.py            # 内部阈值判定 R1—R5，阈值外置
│   ├── clausejudge.py      # 条款四态判定：通过 / 不通过 / 不适用 / 判不了
│   ├── clauses.py          # 条款映射：校验、语义 diff、版本快照
│   ├── clause_ui.py        # 条款工作台：单文件 HTML，客户双击就能改
│   ├── attribution.py      # 失败归因：反事实重跑，定位主因
│   ├── sensitivity.py      # 参数敏感性自检：抓"生成了但不影响结果"的假参数
│   ├── evidence.py         # manifest / run_id / 轨迹哈希 / verify
│   ├── report.py           # HTML 报告
│   ├── pipeline.py         # 全链路编排
│   └── cli.py              # 命令行
├── scenarios/              # 场景资产（6 个，含西南非标工况）
├── rules/
│   ├── clauses.json        # 条款—场景—规则映射（示意，非官方解读）
│   ├── versions/           # 条款版本快照（clause save 生成）
│   └── thresholds.json     # 判定阈值，客户可改、可版本化
├── deploy/                 # 私有化部署：镜像入口、审阅台、健康检查、离线安装
│   ├── review_server.py    # 只读审阅前端（标准库，带 token 与穿越防护）
│   ├── entrypoint.sh       # 一个镜像四种用法：run / verify / review / selfcheck
│   ├── healthcheck.py      # 容器健康检查（不依赖 curl）
│   └── offline-install.sh  # 离线交付：save + sha256 / load
├── Dockerfile              # python:3.12-slim，零 pip 安装，非 root 运行
├── docker-compose.yml      # 只读根文件系统、cap_drop ALL、只绑 127.0.0.1
├── tools/curve_check.py    # 弯道摆位对比图（直线偏移 vs 路线投影）
├── tools/mock_curve_check.py # mock 曲率自检图（轨迹 vs 期望圆弧）
├── tests/                  # 482 个测试（pytest），含 CARLA 替身、ADS 链路替身
├── docs/                   # 需求、架构、场景规范、交付与报价
└── output/<run_id>/        # manifest / results / summary / report
```

## 命令行

```bash
python3 -m sim_evidence.cli run --n 50 --seed 20261204 --workers 8   # 每场景 50 条，8 进程
python3 -m sim_evidence.cli run --adapter carla --workers 4          # 接 CARLA
python3 -m sim_evidence.cli run --resume output/<run_id>             # 断点续跑
python3 -m sim_evidence.cli run --no-attribute                       # 关掉失败归因（CARLA 下默认关）
python3 -m sim_evidence.cli audit                                    # 参数敏感性自检
python3 -m sim_evidence.cli explain output/<run_id> [--primary planning]  # 整改单
python3 -m sim_evidence.cli clause validate                          # 条款映射校核（run 前自动执行）
python3 -m sim_evidence.cli clause export --run output/<run_id>       # 生成条款工作台 HTML
python3 -m sim_evidence.cli clause save --note "..." && clause diff   # 存版本 / 看语义差异
python3 -m sim_evidence.cli clause-check output/<run_id> --scenario scenarios/<场景>.json
                                                                    # 这次 run 能不能当某条款的证据（四态）
python3 -m sim_evidence.cli verify output/<run_id>                   # 重放校验（不一致返回非零）
python3 -m sim_evidence.cli bench --adapter slowmock --n 50 --workers 1,2,4,8
python3 -m sim_evidence.cli scenarios                                # 列出场景库
python3 -m sim_evidence.cli coverage                                 # 按标签统计覆盖度
python3 -m unittest discover -s . -p "test_*.py" -v                  # 92 个测试
```

## 判定规则

阈值全部在 `rules/thresholds.json`，改完立即生效，不需要改代码。这一点对合规场景很关键：阈值是双方约定的对象，不是埋在产品里的黑盒。

| 规则 | 判什么 | 默认阈值 | 为什么要有 |
| --- | --- | --- | --- |
| R1 | 是否接触 | 最小净距 > 0.2 m | 底线，不能碰 |
| R2 | TTC 余量 | ≥ 1.5 s | 衡量预判，不是等到贴脸才刹 |
| R3 | 制动强度 | ≤ 6.5 m/s² | 过猛既不舒服，也暴露规划不合理 |
| R4 | 加加速度 | ≤ 20 m/s³ | 防止点刹式抖动（0.5 s 滑窗，抑制离散毛刺） |
| R5 | 最小风险策略 | 场景内停车 | 只在 `mrm` 标签场景启用 |

## 私有化部署：一个镜像进内网

```bash
cp deploy/config.env.example .env      # 改 token
docker compose up -d                   # 审阅台，默认只绑 127.0.0.1:8080
docker compose exec app run --n 20 --workers 4
docker run --rm sim-evidence:6.0.0 selfcheck   # 装完先自检：条款校核→敏感性→跑批→复算
```

镜像基于 `python:3.12-slim`，**没有任何 pip install**——内网每多一个依赖就多一次安全审批，而工具本身只用标准库。离线交付走 `deploy/offline-install.sh save|load`，带 sha256 校验，因为镜像在 U 盘搬运中损坏不会报错，只会在评审当天起不来。

审阅台是只读的：没有任何写接口（证据产品最怕结论被改），默认只听环回，**没 token 时拒绝绑定非环回地址**，`/healthz` 不吃鉴权（否则编排层拿到 401 会反复重启容器），静态文件做 resolve 后子路径校验防穿越。

容器侧加固落在 compose 里而不是文档里：非 root（10001）、`read_only: true`、`cap_drop: ALL`、`no-new-privileges`、pids/mem 上限、日志轮转。

### 真机镜像：让客户自己跑出证据

上面那个 3.12 镜像只跑 mock，**不含 CARLA**。要跑真机用第二个：

```bash
docker compose -f docker-compose.carla.yml up -d carla    # carlasim/carla:0.9.15，首次约 8 GB
docker compose -f docker-compose.carla.yml run --rm app   # 自检：等端口 → 起 ADS → 冒烟 12 s → 打结论
```

三个刻意的设计，改之前先看 `docs/70`：

1. **base 是 `python:3.10`，不是 3.12**。carla 的官方 wheel 只发到 cp310，3.12 上 `pip install carla==0.9.15` 找不到包。为此把三处 PEP 701 写法（f-string 内嵌同类引号）改成了 3.10 可编译的形式，3.10 与 3.12 现在都能跑同一套代码、同一场景跑出同一个 run_id。
2. **carla 不声明 `gpus`**。`-nullrhi` 关渲染但物理照跑，一台 8 核 CPU 的云主机就能出真机证据；要录像再开显卡。
3. **`shm_size: 2gb`**。UE4 在默认 64 MB `/dev/shm` 上加载地图会崩，报错是一句与内存无关的 shader 错，查一天都不一定查到。

## 英文说明与许可

`README.en.md` 是给海外同行/开源社区看的版本——中文文档对他们是硬门槛。两份内容不完全对称：英文版更强调"为什么值得看一眼"和三条具体待反馈的问题。

许可为 **PolyForm Noncommercial 1.0.0**：可 clone、可 build、可评估、可改，商用需单独授权。全文见 `LICENSE`，第三方与条款引用声明见 `NOTICE`。公开前的清理与发布步骤见 `docs/71`。

## 条款映射：可编辑、可校验、可回滚

条款映射是这套工具里唯一没有标准答案的部分——一条标准要求拆成几条可测条款、每条挂哪些场景，由客户和检测机构定。所以它是数据，且必须能改、能查错、能回滚。

三种形态各管一段：**CLI** 给工程侧（批量改、接 CI、跑之前守门）、**单文件 HTML** 给客户（不装东西、双击即改、导出 JSON）、**版本快照** 给审计（谁在何时因为什么改了哪条）。

校验规则里有一条是刻意的：**场景没被任何条款覆盖只是提醒，不是错误**。因为"新加的场景还没写条款"是正常中间态，把中间态判成错误，人就会学会忽略报错。反过来，引用不存在的场景/规则、条款没挂场景——一律 error，且 `run` 会直接拒绝执行：覆盖矩阵空着但报告照样出，是最容易流到客户手里的错误交付物。

`clause diff` 是语义 diff：按条款 ID 对齐，只报新增/删除/标题/依据/场景集合/规则集合的变化。顺序和缩进不算改动，否则每次保存都是一堆假变更。

## 失败归因：不猜，改一个变量再跑一遍

判定只说"哪条没过"，归因说"该改什么"。每条失败用例做四次反事实重跑，每次只改一个因子：

| 因子 | 反事实改动 | 若通过说明 |
| --- | --- | --- |
| 感知时延 | 传感器时延置 0 | 瓶颈在感知链路 |
| 执行能力 | a_max / b_comfort ×1.5 | 顶到车辆边界 |
| 规划策略 | 跟车时距 +0.5 s、最小间距 +1.0 m | 策略贴边 |
| 场景激进度 | 切入提前 1 s / 前车减速度 ×0.6 | 场景比常规交通狠 |

单因子全灭时再试两两组合（真实瓶颈常是耦合的：感知慢 100 ms ＋ 规划贴边 0.3 s，单独改哪个都不够）。

定位到主因后，沿该因子的可调量做**二分搜索给建议值**：不是"规划太贴"，而是"跟车时距 ≥ 1.83 s"；舒适阈值类则给"R3 阈值需 ≥ 8.44 m/s²（当前 6.5）"。建议值有闭环测试保证说真话：按建议值（留 5% 余量）重跑必须通过。

当前 120 条用例：场景/阈值极限 9、舒适阈值口径 9、场景激进度 5、感知时延 1。**没有一条归到执行能力**，说明这套 mock 的瓶颈不在车，在场景设定与阈值口径。`explain` 命令把这份结果导成整改单。

配合 `audit` 命令做参数敏感性自检：每个采样参数扰动一次，轨迹哈希必须变，否则就是"生成了却没人用"的假参数。这条检查抓出过真 bug——`cutin_time` 曾被生成进 16 条用例却从未被引擎读取。

## 并发调度：三个约束换三个设计

1. **引擎连接不跨进程**：CARLA 客户端不是进程安全的，每个 worker 在自己的进程里初始化一次连接，主进程只传纯数据。
2. **单条卡死不拖垮整批**：某条超时即整池废弃重建，未开始的任务重新排队，已完成结果在 checkpoint 里。
3. **结果与并发度无关**：`run_id` 由用例集合、阈值、引擎、版本决定，不含 workers 与时间；结果按 case_id 排序落盘，1 个 worker 与 16 个 worker 产出逐字节一致。

实测（`slowmock` 每例 50 ms，200 条用例）：1 worker 10.44 s，2 → 5.50 s（1.90x），4 → 2.97 s（3.52x），8 → 1.90 s（5.49x）。

反直觉但必须说：内置运动学模型单条只有约 1.5 ms，并发反而更慢（进程启动开销 0.15 s/worker，2 worker 实测 0.75x）。并发只对单条耗时可观的引擎有意义——CARLA 单条 5—20 s，收益接近线性。

## 可复算性的实现方式

`run_id` 由 `场景文件哈希 + 用例参数 + 判定阈值 + 引擎版本 + 适配器名` 计算，**不包含时间与环境信息**，所以同输入必得同 id。执行结果对轨迹数值单独取哈希，落在 `results.jsonl` 的 `frames_digest` 字段。

`verify` 只读 `manifest.json` 与原始场景重新跑一遍，逐条比对。两种口径不能混用：

- **frames 口径**（mock）：轨迹数值哈希必须逐条一致；
- **metrics 口径**（CARLA）：浮点并行物理做不到帧级一致，按指标相对误差 ≤ 5% 比对，collision 必须一致。

任何一条不一致就返回非零退出码——这是"证据失效"的机器判定，不靠人看。

### 再往下走一步：从帧复算，不要引擎

`verify` 要引擎。检测机构既没有 CARLA，也不会为一个数花半小时。所以加了一条更便宜的路：

```bash
python -m sim_evidence.cli run --scenarios scenarios/marking \
       --clauses rules/clauses_marking.json --n 1 --keep-frames --out /tmp/try
python -m sim_evidence.cli recheck /tmp/try/<run_id> --scenarios scenarios
```

`--keep-frames` 把逐帧记录写到 `frames/<case>.jsonl`（18 条用例 1.1 MB）。`recheck` **不跑仿真**，只拿这些帧把指标重推一遍，逐字段和 `results.jsonl` 比。任何一台装了 Python 的机器，几秒钟。

它证明的是"报告里的数是从这些帧算出来的"，**不证明帧本身是真的**——后者要靠引擎指纹和真机重跑。这个区别写在输出里，不用读文档才知道。

第一次对拍就抓到两个实现错误（jerk 基准帧错一位、滤波初值不一致），两个都在复算侧、报告侧是对的。只有一套实现时这两种错永远发现不了。

哪些结论根本没法用这种方式验，`sim-evidence evidence` 会列出来：自报量（介入、灯态）只能复述，配置量只能核对，两者都不算"已验证"。

## 接真实仿真引擎

adapter 契约只有一句：`run(scenario, case) -> {"frames": [...], "metrics": {...}}`，且必须是确定性的。接 CARLA 时只需实现一个 `CarlaAdapter`，上层判定、证据、报告全部不动。

要接自己的仿真平台，先看 `docs/79-接任何引擎.md`：frames 的 14 个字段哪个关键、metrics 的 5 个判定硬依赖键、条款层读哪些键名，以及五个实际踩过的坑（时间戳相位、单位、末段速度、加速度滤波、`collision` 用布尔）。**要改两处不是一处**——注册表加分支，外加 `--adapter` 的 choices，它分布在 6 条子命令上。

内置的 `mock_sim` 不是玩具：它让整条证据链在没有 GPU、没有车厂环境、没有商业 license 的机器上就能跑通和演示，也可以作为接真引擎后的对照基线——同样的用例、同样的判定，两边结论差异要用它来解释。

## 现状与边界（别把它当成已完成的产品）

已经能跑通、能交付的：全链路、证据链、报告、规则库、场景资产格式、测试。

明确还没做的，也是下一阶段的活：

1. **条款映射是示意**。`rules/clauses.json` 里的编号与要求摘要用于演示工具能力，不构成对标准的官方解读；正式使用必须按标准原文逐条重映射，并由具备资质的机构确认。
2. **CARLA 已在真机上整轮跑通**。2026-12-05 在 AutoDL 的 RTX 6000D 上：服务端 0.9.15、十二项体检全绿、
   `carla.sh smoke` 预检→真跑→回填整轮通过（240 条异常 0），实测 **1.25–1.29 s/局**（`docs/61`、`docs/62`）。
   纯 tick 循环只要 0.404 s/局，差的那 3 倍是每局搭台拆台的开销。仍未验证：多 worker 并发、`--repeat 3`、离屏渲染截图。
3. **反应式 NPC 已上真机，但没标定**。TM 接管在真机上能跑通（含摘接管后批量销毁，见 `docs/62`），但 `vehicle_percentage_speed_difference` 那几个参数仍只有替身级覆盖，真实 TM 的跟车时距、变道倾向需要成体系的对比实验才能写进对外报告。
4. **mock 的曲率是单段恒定值**。按 `road.curvature` 积分航向，能画真实圆弧路径，但进弯出弯、变半径（缓和曲线）还不支持；多段曲率要拆成多个场景段。
5. **建议值是单参数临界值，不是最优配置**。它只保证这一条用例过，不保证整套通过率最大；二分还假设其他参数不变，耦合场景下锚点一换临界值就动。参数扫描 + 帕累托前沿没做。
6. **镜像未在真实 docker 上构建过**。构建逻辑、入口脚本、审阅台、健康检查都有测试，但 `docker build` 与离线 save/load 往返还没有实机验证；第一次在有 docker 的机器上跑 `offline-install.sh save` 时，重点看镜像内 `selfcheck` 与 `/data` 属主。
   真机镜像（`deploy/Dockerfile.carla`）同样没构建过，但容器外那一半是真验证的：干净 3.10（`-S`，无 site-packages、无额外系统库）下 `import carla`、`Client().get_client_version()`、`import sim_evidence.adapters.carla_adapter` 全部成功；`ldd` 显示 wheel 的未解析依赖为 0（图像库已打包进 `carla.libs/`，其余只有 libc/libm 这类基础库）。因此那层 `apt install libgl1` 已删除——实测不需要。未验证的只剩容器这一层：`CarlaUE4.sh` 实际路径、`/dev/tcp` 探活、容器间主机名。本机 `dockerd` 能起但拉镜像时报 `unshare: operation not permitted`，sandbox 不给用户命名空间（详见 `docs/70` 第五节）。
7. **没有分布式调度与多用户权限**。单机多进程；审阅台一个 token 共用，没有"谁能看哪次运行"。

## 路线图

| 阶段 | 周期 | 内容 | 交付物 |
| --- | --- | --- | --- |
| M1 | 已完成 | 六层链路、证据链、报告、16 项测试 | 可运行仓库 |
| M2（当前） | 已完成 | CARLA adapter、并发调度、重试/超时/续跑、用例级 manifest、压测命令、30 项测试 | 双引擎可切换版本 |
| M3 | 已完成 | 路线投影、mock 曲率几何、TM 反应式 NPC | 弯道可信、反应式交通可用 |
| M4 | 已完成 | 失败归因（反事实）、参数敏感性自检 `audit`、假参数修复 | 报告从体检单变诊断书 |
| M5 | 已完成 | 归因建议值（二分临界点）、两两组合归因、`explain` 整改单 | 报告可直接当整改依据 |
| M6 | 已完成 | 条款映射工作台（CLI + 单文件 HTML + 版本快照 + 语义 diff）、`run` 守门 | 客户可自行维护条款集 |
| M7 | 已完成 | Docker 镜像、compose 加固、只读审阅台、离线安装、`selfcheck` | 可进内网部署 |
| M8（当前） | 已完成 | 标准原文核对、条款集重做（17 条带条文）、差距登记 `clause gap`、三次重复 `--repeat 3` | 知道哪条做到了、哪条没做 |

## 场景资产说明

`scenarios/` 里四个场景不是随手编的，选择标准是"东部数据稀缺、西南真实存在"：

- `urban_cutin_rain`：雨天相邻车道切入（城市主干道，湿滑路面）
- `highway_lead_brake`：高速前车急减速至停车
- `mountain_fog_stop`：山区团雾 + 连续弯道 + 静止故障车（触发最小风险策略）
- `port_truck_cutin`：口岸货车队列，12 米大车低速并入（遮挡久、速度差大）
- `mountain_curve_slow`：山区弯道（R≈120 m）+ 雾天 60 m 能见度 + 前车 18 km/h（验证弯道上的投影与跟车）
- `urban_follow_autopilot`：城市主干道反应式跟车，NPC 由 Traffic Manager 接管（验证工具在会"回嘴"的交通里仍能判定）

后两个是这套资产真正的差异化：这类工况在公开数据集里几乎采不到，而它们是边境与山区车主的日常。

## 证据与代码的对应关系（重要）

仓库里三个真机 run——`4577e9e11e81e8c8`（基础设施）、`702241319cb99c78`（缺件对照）、`3851a912563c88f8`（在环基线）——都由代码指纹 `826930375059` 产生。

v7.x 修了参数有效性：`friction` 开始真写进轮胎、`sensor_delay` 开始真滞后观测、`cutin_duration` 真正进参数空间。这三处都会改变结果，指纹因此变为 `a09af7370c82`（v7.12 统一版本号后为 `d03dbc013e0d`）。

v7.13 修了两处“缺口被沉默填上”的问题：帧里缺 `ego_v` 时不再抛 KeyError，缺 `gap` 时 F.4.4 a) 不再被判成 pass 而是 `not_evaluable`。两处都只在不正常的输入上改变行为，同一批 18 条用例的通过数与字段值一字未变，**当前指纹 `0272fe416678`**。

**这意味着用当前代码 `verify` 上面三个 run 会对不上。** 不是证据被伪造，是判据变了。重跑需要 CARLA 实例，尚未执行——这一条写在这里，而不是等你发现。

## 参数有效性

`scenarios/` 里的参数不是"有字段就算生效"。每个参数在 mock 与 CARLA 两个适配器下**怎么生效**都登记在 `sim_evidence/param_audit.py`，报告第四节会展开这张表；带着失效参数跑批时，报告会直接警告并否定相应的敏感性结论。细节见 `docs/72-参数有效性.md`。

## 相关写作

这个工具背后有几篇公开写作，写的是设计判断和失手，不是宣传：

- [把 L3 说成 L1，是仿真验证里最常见的夸大](https://juejin.cn/post/7715804550075465747)（[知乎版](https://zhuanlan.zhihu.com/p/2113228634626511813)）——报告里"通过"这个词，到底在什么条件下才成立。
- [我把自己的追溯矩阵拿出来验了一遍，它漏了一条](https://juejin.cn/post/7716008849086873643)（[知乎版](https://zhuanlan.zhihu.com/p/2113252593371829189)）——用消融法检验 `CLAUSE_EVIDENCE`，包含我第一次跑出 22 组假阳性的复盘，以及"可判 21 字段 vs 可复算 306 字段"这个落差。
- [我本可以把评测基线做到 100%，但我退回到了 0.85](https://juejin.cn/post/7715389914183827475)——为什么不把基线调到全绿。

共同点是：这几篇里的结论，都可以被上面那条 `selfcheck` 命令推翻。

## 如何引用

仓库根目录有 `CITATION.cff`。在报告、评审材料或文章里引用时，请把版本号与代码指纹一起写——**`v7.13.0`（指纹 `0272fe416678`）**。判据在 v7.x 之间变过，只写版本号，别人复现不出你引用的那个结论。

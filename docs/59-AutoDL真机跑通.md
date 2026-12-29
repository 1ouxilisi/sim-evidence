# 59 · 用 AutoDL 把 CARLA 真跑起来

> v5.6.0 · `carladoctor`（八项体检）、`deploy/autodl/carla.sh`（装/起/跑/停/记账）、`policy.measured_sec_per_run` 兜底

## 一、先把这台 vm 的事实摆出来

`vla-carla-doctor` 在本机跑出来是这样：

| 项 | 结果 |
|---|---|
| Python 3.12.11 | 注意（官方 wheel 到 3.10） |
| carla 客户端 | 不通过（没装） |
| 2000 端口 | 不通过（没服务） |
| 显卡 / 驱动 | 不通过（无 `/dev/dri`，无 nvidia-smi） |
| libvulkan | 通过 |
| 磁盘 / 内存 | 通过 / 注意（7 GB） |

结论一行：**先修 3 项，第一条：carla 客户端。** 这台机器永远修不好第 4 项，
所以它只能写代码，不能跑 CARLA。这不是缺陷，是事实——早说清比晚说清便宜。

## 二、为什么是 AutoDL

三个特性刚好对上这件事：

1. **无卡模式**约 ¥0.1/时，只有 CPU。下载 5 GB、解压 20 GB、装 wheel 全在这上面做，几乎不花钱
2. **数据盘 `/root/autodl-tmp`**：快、大、关机保留。装到 `/root` 会把系统盘撑爆——这是最常见的翻车点
3. **关机即停费**：跑完 `stop` 立刻关机，不留空转

一轮完整验证（下载 + 起服务 + 跑 30 条）≈ 20~30 分钟 GPU 时间，按 2 元/时算 **1 元左右**。

## 三、六条命令

```bash
bash deploy/autodl/carla.sh doctor          # 只体检
bash deploy/autodl/carla.sh setup           # 无卡模式：下载 + 解压 + 装客户端
# 关机 → 切 GPU 模式开机
bash deploy/autodl/carla.sh start           # 起服务（有卡 -RenderOffScreen，无卡 -nullrhi）
bash deploy/autodl/carla.sh smoke --n 30    # 预检 + 跑 30 条 + 回填实测耗时
bash deploy/autodl/carla.sh stop            # 停，然后立刻关机
bash deploy/autodl/carla.sh cost            # 这次花了多久、约多少钱
```

每条都能加 `--dry-run`，只打印命令不动系统。

## 四、体检的八项和对应的坑

| 检查 | 不通过时该敲什么 |
|---|---|
| Python ≤3.11 | `conda create -n carla python=3.10 -y` |
| carla 客户端版本 | `pip install carla==0.9.15`（补丁号也必须一致） |
| 2000 端口 | `bash deploy/autodl/carla.sh start` |
| 显卡 ≥6 GB | 显存小就只能 `-quality-level=Low` 或 `-nullrhi` |
| 驱动 ≥525 | 换 CUDA 12.x 镜像 |
| libvulkan1 | `apt-get install -y libvulkan1 vulkan-tools` |
| 磁盘 ≥25 GB | `export CARLA_HOME=/root/autodl-tmp/carla` |
| 内存 ≥8 GB | 选 ≥12 GB 规格 |

八项里只有后两项是"钱能解决"的，前六项是"知道就不会踩"的。
第一次接真机通常重试 2~3 次，栽的几乎总是**版本号**和**libvulkan**。

## 五、跑通之后，成本表会自己变

`smoke` 的最后一步把真机单局耗时写进 `output/carla_smoke/perf.json`。
`policy.measured_sec_per_run` 会先看 `zone.json.perf`，没有就找这个文件：

- 现在报告里印的是本机 **0.889 ms/局**，"补 719 局"= 639 毫秒
- 真机若是 30 s/局，同一句变成 **6.0 机时**

一块钱的验证，换掉的是一个三万倍的量级错误。

## 六、诚实的边界

- 这套脚本**还没在真实 AutoDL 实例上跑过**（本机无卡）。`bash -n` 和 `--dry-run` 保证了语法与命令序列，不保证 CARLA 那侧的行为
- `-nullrhi` 模式只跑物理与逻辑，不出图；感知/视觉类场景必须真的上卡
- 体检只回答"能不能起"，不回答"结论可不可信"——后者是 `preflight` 和可信度自查
- AutoDL 驱动版本随镜像变，`nvidia-smi` 那两项的数值要以实际实例为准

## 七、下一步

1. 真机跑通后，把 `sec_per_run` 实测值写进 docs/53 那份机时表，替换估算
2. 把 `carla.sh smoke` 的结果（帧数、碰撞数、耗时）做成一页"真机首跑报告"
3. 支持 CARLA recorder 日志回放，这样客户给的数据能直接进流水线

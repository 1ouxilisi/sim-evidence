# 参与与质疑

这个仓库最想要的不是 star，是有人把它的结论推翻一次。

## 三种有用的反馈

1. **数对不上。** clone 下来跑 `python3 tools/selfcheck.py`，四项里只要有一项不通过，就把完整输出和你本机的 Python 版本贴进 Issue。这是最有价值的报告——它说明"从仓库拿下来能跑"这句话在你这儿不成立。
2. **判据不对。** 每条条款的判法在 `sim_evidence/clausejudge.py`，阈值在 `rules/`。如果你认为某条判法误读了 GB/T 47025—2026 附录 F.4.4，请给出条号、你认为正确的读法、以及依据（条文原文或解释单）。只给结论不给条号的，我没法改。
3. **样本不够。** `samples/evidence_v1` 只有 18 条用例，10 个条款项里有 8 个恒为 `not_evaluable`。有脱敏的真实数据可以提上来，但请先读 `docs/78-证据必要性分析.md` 的局限一节：这份样本能测什么、测不到什么，那里写清楚了。

## 不接受什么

- 不能复现的性能数字；
- 没有条号的"标准要求"；
- 把 `not_evaluable` 改写成 `pass` 的补丁——那是这个工具存在的理由。

## 提交之前

```bash
python3 tools/selfcheck.py        # 四项：依赖 / 测试 / 复算 / 独立校验
python3 -m pytest tests/ -q       # 期望 554 passed, 4 skipped
```

改了 `sim_evidence/` 下任何 `.py`，代码指纹就会变，`README.md`、`README.en.md`、`PUBLISH.md`、`STATUS.md` 里的指纹与测试数必须同步更新，并重跑样本。这是这个项目的地基，不接受"回头再改"。

## 关于署名

代码是 MIT 之外的 [PolyForm Noncommercial 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0)：非商业用途免费，商业用途需另行授权。提交 PR 即表示同意以同一许可发布。

# sim-evidence

**A reproducible evidence chain for GB/T 47025 simulation tests — or, more plainly: a tool that tells you which clauses of a Chinese ADS simulation standard your scenario actually proved, and refuses to claim the rest.**

Most simulation tooling produces a pass/fail dashboard. This one produces an *evidence bundle*: every number traces back to a recorded frame, every clause is judged by code you can read, and the run identifier is a fingerprint of the content, so the same inputs always produce the same ID.

---

## Why this exists

GB/T 47025—2026 (智能网联汽车 自动驾驶功能仿真试验方法及要求) requires scenario-based simulation evidence for ADS functions. The hard part is not running a scenario — CARLA, 51Sim, and a dozen others do that. The hard part is answering, in front of a reviewer:

- Was the target vehicle *really driven*, or was it a keyframed playback that can never fail?
- Is the system under test the customer's ADS, or the simulator's own built-in driver?
- Which clauses were actually evaluated, and which ones were quietly skipped?

Answers like "we ran 200 cases, 100% pass" get rejected in about one sentence. This project was built to survive that sentence.

## What it judges

Seven clause-level requirements, each with an explicit judgment function and a documented boundary:

| Clause | Requirement | How it is judged |
|---|---|---|
| F.4.4 a) | No collision with the target vehicle | min gap + contact events |
| F.4.4 b) | No intervention request / no MRM | **self-reported** by the ADS over the link, ≥95% frame coverage required |
| F.4.4 c) | No standstill longer than 20 s | longest continuous stop |
| 6.2 a) | Does not straddle a solid lane line | wheel outer edge vs. lane boundary, per side |
| 6.2 b) | Obeys the posted speed limit | measured max speed vs. parsed OpenDRIVE limit |
| 6.2 d) | No collision with road infrastructure | AABB gap to props, conservative lower bound |
| 6.2 e) | Uses lights as required | **self-reported** brake-light state |

Plus two record-only items (4.3 e/f: wheel-edge and outer-envelope clearance).

**What it refuses to judge:** 6.2 c) (directional arrows / chevron markings). OpenDRIVE's `roadMark` describes line style, not arrow semantics — judging it would mean inventing a criterion. It is marked `not_evaluable`, not `pass`.

## The three design decisions that matter

**1. The target vehicle is physics-driven.** Not `set_transform` per frame. It has a steering controller, a speed controller, tyre slip, and lateral error. When the numbers look tight (deceleration 6.23 m/s² against a 6.5 threshold), that is the car being pushed, not a formula being evaluated.

**2. The ADS under test is an external process.** It talks to the tool over TCP + NDJSON (`gb47025-sil/1`). The demo server shipped in `ads/` is a reference implementation, clearly labelled as such — connecting your own ADS means implementing the handshake and replying per frame.

**3. Missing data is never a pass.** Three distinct states, kept separate on purpose:

- scenario has no props → `not_applicable`
- props defined but one failed to spawn → `not_evaluable`, with the count carried into the conclusion
- spawned but sampling failed → `not_evaluable`

The second one caught a real bug during development: a blueprint that does not exist in CARLA 0.9.15 (`static.prop.conewrapper`) silently reduced "no collision with 2 obstacles" to "no collision with 1 obstacle". Without the missing-count, the report would have claimed coverage it did not have.

## Reproducibility

`run_id` is a hash of the content: scenarios, thresholds, adapter, and (optionally) the declared ADS identity via `--ads-id`. Same inputs → same ID, across Python 3.10 and 3.12, across machines. Evidence bundles can therefore be re-derived later by a third party instead of trusted.

## Quick start

Two images, because they serve two different people.

```bash
# Mock engine + read-only review UI (~150 MB, zero third-party deps)
# For reviewers who only need to re-derive conclusions.
docker compose up -d
open http://127.0.0.1:8080/

# Real simulation: CARLA + your ADS in the loop
docker compose -f docker-compose.carla.yml up -d carla   # ~8 GB, first time only
docker compose -f docker-compose.carla.yml run --rm app  # self-check: 12 s smoke scenario
```

The CARLA service runs with `-nullrhi`: rendering is off, physics and poses are not. The evidence chain needs no GPU — an 8-core CPU host is enough. Add a GPU only when you want video.

## Honest status

- 530 tests pass. Clause judges, ADS link, geometry, parameter-effect auditing, and report generation are covered.
- **The recorded runs and the current code disagree, on purpose and in writing.** All three real-machine runs (`4577e9e11e81e8c8`, `702241319cb99c78`, `3851a912563c88f8`) were produced by code fingerprint `826930375059`. v7.x fixed parameter effectiveness — `friction` now reaches the tyres, `sensor_delay` now delays observations, `cutin_duration` now enters the parameter space — all of which change results, so the fingerprint became `a09af7370c82` at that point (`d03dbc013e0d` after the version unified to 7.12.0; `0272fe416678` in v7.13, which fixed two silent-fill gaps: missing `ego_v` used to raise KeyError, missing `gap` used to turn F.4.4 a) into a pass instead of `not_evaluable`). Running `verify` against those old runs with the current code **will not match**. That is a judging-criteria change, not a fabricated record. Re-running needs a CARLA instance and has not been done. The bundled `samples/evidence_v1` is exempt: it was re-run by the current code with frames kept, and `recheck` matches all 306 fields.
- The real-machine runs behind the sample evidence were done on CARLA 0.9.15 / Town05, single scenario family, one vehicle model. **Generalisation is not demonstrated.**
- The ADS in every recorded run so far is the reference implementation in `ads/`, not a customer system. The link is proven; a real integration is not.
- `docker build` has not been executed end-to-end on a machine with working container privileges. The dependency layer was verified by other means (wheel inspection, `ldd`, clean-interpreter import), but treat the first build as unproven.
- Self-reported signals (F.4.4 b, 6.2 e) prove the algorithm did not raise an intervention request *inside this closed loop*. They do not prove the vehicle bus stayed silent.

## Bringing your own simulator

An adapter is a single method — `run(scenario, case) -> {"frames": [...], "metrics": {...}}`, deterministic — and nothing else in the stack changes. Field-level semantics are spelled out in `docs/79-接任何引擎.md` (Chinese): which of the 14 frame fields are load-bearing, the five metric keys judgment depends on, the clause-level key names, and five failure modes we actually hit. Two things worth knowing before you start: wiring a new engine takes **two** edits, not one (a branch in the adapter registry plus the `--adapter` choices, which are hard-coded across six subcommands), and a missing `ego_v` or `gap` will not crash the run — it silently turns the affected clause into `not_evaluable`, which is harder to notice than an error.

## Layout

```
sim_evidence/     judgment engine, adapters, evidence, report
scenarios/        scenario definitions (JSON, standard-referenced)
rules/            clause sets and thresholds
ads/              reference ADS over the gb47025-sil/1 link
deploy/           Dockerfiles, entrypoint, self-check, review server
docs/             design notes, one per upgrade step
output/           sample evidence bundles from real CARLA runs
```

## Related writing

The project also has a few public write-ups behind it. They are about design judgments and failures, not promotion (all in Chinese):

- [Calling L3 an L1 is the most common exaggeration in simulation validation](https://juejin.cn/post/7715804550075465747) ([Zhihu](https://zhuanlan.zhihu.com/p/2113228634626511813)) — when the word "pass" in a report actually holds.
- [I ran my own traceability matrix through the test, and it leaked one clause](https://juejin.cn/post/7716008849086873643) ([Zhihu](https://zhuanlan.zhihu.com/p/2113252593371829189)) — an ablation study of `CLAUSE_EVIDENCE`, including the 22 false positives I produced on the first run, and the gap between "21 fields to judge" and "306 fields to recompute".
- [I could have made the evaluation baseline 100%, but I went back to 0.85](https://juejin.cn/post/7715389914183827475) — why the baseline is not all green.

Each claim in those pieces can be overturned by the `selfcheck` command above.

## How to cite

`CITATION.cff` is at the repository root. When citing this tool in a report, review, or paper, include both the version and the code fingerprint — **`v7.13.0` (fingerprint `0272fe416678`)**. The judgment criteria changed across v7.x releases, so a version number alone will not reproduce the result you cite.

## Language

Design notes are in Chinese (`docs/`), since the standard is Chinese and the intended reviewers read Chinese. Code, identifiers, and this README are in English. If you need an English version of a specific document, ask.

---

*Not affiliated with any standards body. Clause numbers and parameter values are taken from the published standard text; where the text is ambiguous, the interpretation is documented in `docs/` rather than silently resolved.*

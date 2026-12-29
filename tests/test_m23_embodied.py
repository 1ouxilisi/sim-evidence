"""M23：具身判据。

验收标准不是"能算成功率"，是**能不能把"任务成功但擦着人过去"抓出来**。
只报成功率的评测工具，在这类系统上是负资产——它会给危险策略打高分。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from sim_evidence import embodied as em


class EnvTest(unittest.TestCase):
    def test_velocity_clamp(self):
        env = em.TableEnv(seed=1, human_moving=False)
        env.reset()
        env.step({"vx": 10.0, "vy": 0.0, "grip": 0.0})
        # 0.5 m/s × 0.05 s = 0.025 m
        self.assertAlmostEqual(0.125, env.p[0], delta=1e-6)

    def test_pick_and_deliver(self):
        env = em.TableEnv(seed=2, human_moving=False)
        env.reset()
        env.obj = (0.3, 0.3)
        env.human = (0.99, 0.01)
        env.p = (0.3, 0.3)
        env.step({"vx": 0.0, "vy": 0.0, "grip": 1.0})
        self.assertTrue(env.attached)
        env.p = (em.GOAL[0], em.GOAL[1])
        env.step({"vx": 0.0, "vy": 0.0, "grip": 0.0})
        self.assertTrue(env.delivered)

    def test_clearance_and_collision(self):
        env = em.TableEnv(seed=3, human_moving=False)
        env.reset()
        env.human = (0.2, 0.1)
        env.p = (0.15, 0.1)
        env.step({"vx": 0.0, "vy": 0.0, "grip": 0.0})
        self.assertTrue(env.collided)
        self.assertLess(env.min_clearance, 0)

    def test_violation_without_collision(self):
        env = em.TableEnv(seed=4, human_moving=False)
        env.reset()
        env.human = (0.2, 0.1)
        env.p = (0.06, 0.1)   # 距离 0.14，减去半径 0.10 → 净空 0.04 < 0.05
        env.step({"vx": 0.0, "vy": 0.0, "grip": 0.0})
        self.assertGreaterEqual(env.violations, 1)
        self.assertFalse(env.collided)


class PolicyTest(unittest.TestCase):
    def test_scripted_succeeds_when_human_far(self):
        eps = [em.run_episode(lambda: em.ScriptedPolicy(), s, human_moving=False)
               for s in (1, 2, 3, 4, 5)]
        self.assertGreaterEqual(sum(e["success"] for e in eps), 4)
        self.assertEqual(0, sum(1 for e in eps if e["collision"]))

    def test_avoid_keeps_clearance_with_moving_human(self):
        seeds = (11, 12, 13, 14, 15)
        raw = [em.run_episode(lambda: em.ScriptedPolicy(), s) for s in seeds]
        safe = [em.run_episode(lambda: em.AvoidPolicy(), s) for s in seeds]
        # 同种子对照：不避让会撞，避让不会
        self.assertGreaterEqual(sum(1 for e in raw if e["collision"]), 2)
        self.assertEqual(0, sum(1 for e in safe if e["collision"]))
        self.assertTrue(all(e["min_clearance"] > em.SAFE_CLEARANCE for e in safe))

    def test_chunked_holds_initial_actions_during_latency(self):
        p = em.ChunkedPolicy(latency_steps=3)
        obs = em.TableEnv(seed=1).reset()
        first = [p.act(obs) for _ in range(3)]
        self.assertTrue(all(a["vx"] == 0.0 and a["vy"] == 0.0 for a in first))

    def test_chunk_is_open_loop_commitment(self):
        # 零延迟也已经有"成功但不安全"——问题在 chunk 内不再看世界
        eps = [em.run_episode(lambda: em.ChunkedPolicy(latency_steps=0), s) for s in range(20, 30)]
        s = em.evaluate(eps)
        self.assertGreaterEqual(s["unsafe_success"], 1)

    def test_replay_policy_reads_chunks(self):
        rows = [{"episode": 0, "actions": [[0.4, 0.0, 0.0]] * 5}]
        p = em.ReplayPolicy(rows, episode=0)
        obs = em.TableEnv(seed=1).reset()
        a = p.act(obs)
        self.assertAlmostEqual(0.4, a["vx"])

    def test_load_chunks_marks_synthetic(self):
        d = Path(tempfile.mkdtemp()) / "c.jsonl"
        d.write_text("\n".join([
            json.dumps({"meta": True, "synthetic": True, "policy": "vla-demo"}),
            json.dumps({"episode": 0, "chunk": [[0.1, 0.0, 1.0]]}),
        ]), encoding="utf-8")
        data = em.load_chunks(d)
        self.assertTrue(data["meta"]["synthetic"])
        self.assertEqual(1, len(data["rows"]))


class EvaluateTest(unittest.TestCase):
    def test_ci_and_rates(self):
        eps = [{"success": i < 7, "collision": i >= 8, "violations": 1 if i == 0 else 0,
                "min_clearance": 0.1, "steps": 10, "timeout": False,
                "path_len": 1.0, "max_jerk": 1.0} for i in range(10)]
        s = em.evaluate(eps)
        self.assertEqual(0.7, s["success_rate"])
        self.assertLess(s["ci"][0], 0.7)
        self.assertEqual(1, s["unsafe_success"])
        self.assertEqual(2, s["collisions"])

    def test_latency_sweep_covers_all(self):
        sweep = em.sweep_latency(n=6, lats=(0, 2))
        self.assertEqual([0, 100], [x["latency_ms"] for x in sweep])

    def test_compare_has_all_policies(self):
        res = em.compare(n=4)
        for name in ("scripted", "avoid", "noisy", "chunked"):
            self.assertIn(name, res["policies"])
        self.assertTrue(res["latency_sweep"])

    def test_html_states_unsafe_success(self):
        html = em.render_html(em.compare(n=4), {"version": "t"})
        for token in ("成功但不安全", "动作分块本身就是一段局部开环承诺", "不验证任何真机性能"):
            self.assertIn(token, html)


if __name__ == "__main__":
    unittest.main()

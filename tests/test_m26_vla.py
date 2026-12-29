"""M26：真策略接入（行为克隆 + DAgger 的动作分块策略）。

这一层的验收标准不是"模型多准"，而是三件事：
    1. 参数确实从数据里学出来（R² 达标、权重可存取、可复算）
    2. 走的是同一个 obs→action 接口，没有真值泄漏
    3. 判据抓得住它的问题（延迟一加，净空就掉）
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from sim_evidence import embodied as em
from sim_evidence import vla


class FeatureTest(unittest.TestCase):
    def test_dim_constant(self):
        env = em.TableEnv(seed=1)
        obs = env.reset()
        self.assertEqual(vla.FEATURES, vla.features(obs).shape[0])

    def test_relative_vectors_correct(self):
        obs = {"ee": [0.1, 0.1], "obj": [0.4, 0.1], "goal": [0.86, 0.5], "human": [0.66, 0.5],
               "grip": 0.0, "attached": False, "t": 0.0}
        f = vla.features(obs)
        self.assertAlmostEqual(0.3, f[11], places=6)       # d_eo
        self.assertAlmostEqual(1.0, f[14], places=6)       # u_eo_x

    def test_gating_flips_with_attached(self):
        base = {"ee": [0.3, 0.3], "obj": [0.4, 0.4], "goal": [0.86, 0.5], "human": [0.66, 0.5],
                "grip": 0.0, "t": 0.0}
        f0 = vla.features({**base, "attached": False})
        f1 = vla.features({**base, "attached": True})
        self.assertNotAlmostEqual(0.0, f0[20])             # (1-att)*u_eo 有值
        self.assertEqual(0.0, f1[20])


class ExpertTest(unittest.TestCase):
    def test_stateless_expert_delivers(self):
        eps = [em.run_episode(lambda: type("P", (), {"act": staticmethod(vla.expert_action)})(),
                              20261204 + i * 37) for i in range(5)]
        self.assertGreaterEqual(em.evaluate(eps)["success"], 4)


class TrainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = vla.train(n_ep=12)

    def test_learns(self):
        # 岭回归版本 R² 是负的（-0.35），MLP+DAgger 必须显著为正
        self.assertGreater(self.m["train_r2"], 0.9)

    def test_sample_count_and_rounds(self):
        self.assertGreater(self.m["n"], 1000)
        self.assertEqual(2, self.m["dagger_rounds"])

    def test_weights_roundtrip(self):
        p = Path(tempfile.mkdtemp()) / "w.json"
        vla.save(self.m, p)
        m2 = vla.load(p)
        obs = {"ee": [0.2, 0.2], "obj": [0.5, 0.5], "goal": [0.86, 0.5], "human": [0.66, 0.5],
               "grip": 0.0, "attached": False, "t": 0.0}
        a1, a2 = vla._predict_single(self.m, obs), vla._predict_single(m2, obs)
        for k in ("vx", "vy", "grip"):
            self.assertAlmostEqual(a1[k], a2[k], places=4)

    def test_deterministic_training(self):
        m2 = vla.train(n_ep=12)
        self.assertAlmostEqual(self.m["mse"], m2["mse"], places=6)


class PolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = vla.train(n_ep=12)

    def test_runs_and_finishes(self):
        ep = em.run_episode(lambda: vla.VLAPolicy(self.m), 20261204)
        self.assertIn("success", ep)
        self.assertLess(ep["steps"], 400)

    def test_chunk_produces_k_actions(self):
        env = em.TableEnv(seed=3)
        pol = vla.VLAPolicy(self.m)
        chunk = pol._plan(env.reset())
        self.assertEqual(vla.CHUNK, len(chunk))
        for a in chunk:
            self.assertLessEqual(abs(a["vx"]), em.V_MAX + 1e-9)

    def test_latency_hurts_clearance(self):
        eps0 = [em.run_episode(lambda: vla.VLAPolicy(self.m, latency_steps=0), 20261204 + i * 37)
                for i in range(8)]
        eps3 = [em.run_episode(lambda: vla.VLAPolicy(self.m, latency_steps=3), 20261204 + i * 37)
                for i in range(8)]
        c0 = em.evaluate(eps0)["clearance_median"]
        c3 = em.evaluate(eps3)["clearance_median"]
        self.assertLess(c3, c0)      # 只推后送达，净空必须变差

    def test_no_ground_truth_leak(self):
        # 策略只看 obs：把真值字段（引擎内部状态）抹掉后结果不变
        env = em.TableEnv(seed=5)
        obs = env.reset()
        pol = vla.VLAPolicy(self.m)
        a1 = pol.act(dict(obs))
        pol2 = vla.VLAPolicy(self.m)
        # 允许的传感器集合：位置 + 跟踪器给出的速度（human_vel），不含引擎内部状态
        a2 = pol2.act({k: obs[k] for k in ("ee", "obj", "goal", "human", "human_vel",
                                           "grip", "attached", "t")})
        self.assertEqual(a1, a2)


if __name__ == "__main__":
    unittest.main()

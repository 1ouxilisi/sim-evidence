"""M56：销毁顺序——真机上这条不修，整个进程会 abort。

0.9.15 实测：NPC 被 Traffic Manager 接管后直接 `destroy()`，Python 侧 try/except
拦不住 C++ 抛的 `trying to operate on a destroyed actor`，进程 core dump。
正确顺序是「先 set_autopilot(False) → TM 退出同步 → 批量 DestroyActor」。
"""
import unittest
from pathlib import Path

from sim_evidence.adapters import carla_adapter as ca


class _Log(list):
    pass


class FakeActor:
    def __init__(self, aid, log):
        self.id = aid
        self._log = log
        self.destroyed = False

    def set_autopilot(self, enabled, tm_port=None):
        self._log.append(("autopilot", self.id, bool(enabled)))

    def destroy(self):
        self.destroyed = True
        self._log.append(("destroy", self.id))


class FakeTM:
    def __init__(self, log):
        self._log = log

    def set_synchronous_mode(self, value):
        self._log.append(("tm_sync", bool(value)))


class FakeClient:
    def __init__(self, log):
        self._log = log

    def apply_batch(self, commands):
        self._log.append(("batch", tuple(c.actor_id for c in commands)))

    def get_trafficmanager(self, port):
        self._log.append(("get_tm", port))
        return FakeTM(self._log)


class FakeCarla:
    class command:                     # noqa: N801 - 模拟 carla.command
        class DestroyActor:            # noqa: N801
            def __init__(self, actor_id):
                self.actor_id = actor_id


def make_adapter(log, tm_active=True):
    ad = ca.CarlaAdapter.__new__(ca.CarlaAdapter)   # 不走 __init__，不 import carla
    ad._carla = FakeCarla
    ad._client = FakeClient(log)
    ad._tm_port = 8000
    ad._tm_active = tm_active
    return ad


class ReleaseTest(unittest.TestCase):
    def test_autopilot_off_before_destroy(self):
        log = _Log()
        ad = make_adapter(log)
        ego = FakeActor(1, log)
        npc = FakeActor(2, log)
        ad._release([ego, npc], [(object(), npc, 0.0)])
        kinds = [c[0] for c in log]
        self.assertIn("autopilot", kinds)
        self.assertIn("tm_sync", kinds)
        self.assertIn("batch", kinds)
        # NPC 必须先摘接管，再销毁；顺序反了就是真机上的那个 abort
        self.assertLess(kinds.index("autopilot"), kinds.index("batch"))
        self.assertLess(kinds.index("tm_sync"), kinds.index("batch"))
        self.assertEqual(log[kinds.index("autopilot")][1:], (2, False))
        self.assertEqual(log[kinds.index("batch")][1], (1, 2))
        self.assertFalse(ad._tm_active)

    def test_no_tm_skips_autopilot_step(self):
        log = _Log()
        ad = make_adapter(log, tm_active=False)
        ego = FakeActor(7, log)
        ad._release([ego], [])
        kinds = [c[0] for c in log]
        self.assertNotIn("autopilot", kinds)
        self.assertNotIn("tm_sync", kinds)
        self.assertEqual(log[kinds.index("batch")][1], (7,))

    def test_falls_back_to_plain_destroy_when_batch_fails(self):
        class BadClient(FakeClient):
            def apply_batch(self, commands):
                raise RuntimeError("no batch")

        log = _Log()
        ad = make_adapter(log, tm_active=False)
        ad._client = BadClient(log)
        a = FakeActor(11, log)
        ad._release([a], [])
        self.assertTrue(a.destroyed)


class ScriptGuardTest(unittest.TestCase):
    """真机上单局耗时被高估 8 倍：perf 用了 --n（每场景条数）当总数。"""

    def test_perf_uses_actual_case_count(self):
        sh = (Path(__file__).parent / "deploy" / "autodl" / "carla.sh").read_text(encoding="utf-8")
        self.assertIn('sm.get("ok"', sh)          # 实际执行条数来自 run 的 summary
        self.assertIn("T_RUN", sh)                # 耗时来自真跑阶段的墙钟
        self.assertNotIn("per_case_s", sh)        # 旧口径：把预检估值当实测写进 perf
        self.assertIn("每场景", sh)                # --n 的语义要在提示里说清


if __name__ == "__main__":
    unittest.main()

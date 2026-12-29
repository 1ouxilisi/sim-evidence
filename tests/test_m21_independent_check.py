"""独立校验器必须真的独立：不 import 本项目、能抓篡改。

这组测试的意义不在覆盖率，而在一条主张：**别人不必相信我们的实现**。
所以它必须作为一个独立进程跑起来，而不是被当成包内函数 import 进来。
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "tools" / "independent_check.py"


def run_script(run_dir, *extra):
    return subprocess.run([sys.executable, str(SCRIPT), str(run_dir), *extra],
                          capture_output=True, text=True, timeout=300)


class IndependentCheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sim_evidence import pipeline

        cls._tmp = tempfile.TemporaryDirectory()
        out = pipeline.run_suite(
            scenario_root=str(ROOT / "scenarios" / "marking"),
            n_per_scenario=1, out_dir=cls._tmp.name, workers=1, retries=1,
            adapter_name="mock", keep_frames=True,
            clauses_path=str(ROOT / "rules" / "clauses_marking.json"),
        )
        cls.run_dir = Path(out["run_dir"])

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_passes_on_untouched_run(self):
        r = run_script(self.run_dir)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("不一致 0 项", r.stdout)
        self.assertIn("全部一致", r.stdout)
        self.assertIn("有记录", r.stdout)

    def test_detects_frame_tampering(self):
        """改一帧的轨迹量、不动报告：指标会偏，帧哈希也会对不上。两道都要报。"""
        import shutil
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d) / "run"
            shutil.copytree(self.run_dir, dst)
            rows = [json.loads(x) for x in (dst / "results.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            ff = next(r["frames_file"] for r in rows if r.get("frames_file"))
            fp = dst / ff
            frames = [json.loads(x) for x in fp.read_text(encoding="utf-8").splitlines() if x.strip()]
            # 改轨迹量（ego_v）而不是派生量（gap）：哈希口径只覆盖 t/ego_s/ego_v/
            # lead_s/lead_v/a，gap 变了哈希不会变，只能靠指标复算抓。
            for f in frames:
                if f.get("ego_v") is not None:
                    f["ego_v"] = float(f["ego_v"]) + 1.0
            fp.write_text("\n".join(json.dumps(f, ensure_ascii=False) for f in frames) + "\n",
                          encoding="utf-8")

            r = run_script(dst)
            self.assertEqual(r.returncode, 1, r.stdout)
            self.assertIn("哈希不符", r.stdout)

    def test_detects_result_tampering(self):
        """改报告里的数、不动帧：复算必须抓到。"""
        import shutil
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d) / "run"
            shutil.copytree(self.run_dir, dst)
            rp = dst / "results.jsonl"
            rows = [json.loads(x) for x in rp.read_text(encoding="utf-8").splitlines() if x.strip()]
            for r in rows:
                if r.get("status") == "ok" and (r.get("metrics") or {}).get("min_gap") is not None:
                    r["metrics"]["min_gap"] = 99.0
                    break
            rp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                          encoding="utf-8")

            r = run_script(dst)
            self.assertEqual(r.returncode, 1, r.stdout)
            self.assertIn("min_gap", r.stdout)


if __name__ == "__main__":
    unittest.main()

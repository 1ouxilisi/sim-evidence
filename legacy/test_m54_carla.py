"""M54：真机体检——无卡机器上也要能把"装没装对"判清楚。"""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from sim_evidence import carladoctor as cd
from sim_evidence import policy as pol


def mk(gpu="Tesla T4, 15360, 535.104",
       vk="1", disk_kb=60 * 1024 * 1024, mem="Mem:  15  2  1  0  1",
       py="Python 3.10.13", client=("1", "0.9.15"), port=True,
       cores="8", pkg=("/root/autodl-tmp/carla/CarlaUE4.sh\n"
                       "/root/autodl-tmp/carla/CarlaUE4/Binaries/Linux\n"
                       "/root/autodl-tmp/carla/Engine/Binaries/Linux")):
    def runner(cmd, timeout=8.0):
        c = cmd if isinstance(cmd, str) else " ".join(cmd)
        if "-V" in c:
            return py
        if "nvidia-smi" in c:
            return gpu
        if "libvulkan" in c:
            return vk
        if c.startswith("df"):
            return ("Filesystem 1024-blocks Used Available Capacity Mounted on\n"
                    f"/dev/sda 100000000 1000 {disk_kb} 1% /root/autodl-tmp")
        if "free -g" in c:
            return mem
        if c.startswith("nproc"):
            return cores
        if "CarlaUE4/Binaries" in c:
            return pkg
        return ""

    def tcp(host, p, timeout=1.0):
        return port

    def probe(py_):
        ok, ver = client
        return {"ok": ok == "1", "version": ver} if ok == "1" else {"ok": False, "error": "No module named 'carla'"}

    return runner, tcp, probe


def run(**kw):
    r, t, p = mk(**kw)
    return cd.check(port=2000, home="/root/autodl-tmp/carla", runner=r, tcp=t, client_probe=p)


class DoctorTest(unittest.TestCase):
    def test_all_green(self):
        rep = run()
        self.assertEqual(rep["fails"], 0)
        self.assertIn("能起", rep["verdict"])

    def test_py312_warns(self):
        rep = run(py="Python 3.12.11")
        row = [c for c in rep["checks"] if c["id"] == "py"][0]
        self.assertEqual(row["status"], cd.WARN)
        self.assertIn("python=3.10", row["fix"])

    def test_client_missing_or_wrong_version(self):
        rep = run(client=("0", ""))
        row = [c for c in rep["checks"] if c["id"] == "client"][0]
        self.assertEqual(row["status"], cd.FAIL)
        self.assertIn("pip install carla==0.9.15", row["fix"])

        rep2 = run(client=("1", "0.9.14"))
        row2 = [c for c in rep2["checks"] if c["id"] == "client"][0]
        self.assertEqual(row2["status"], cd.FAIL)   # 差一个补丁号也算错

    def test_port_down(self):
        rep = run(port=False)
        self.assertEqual([c for c in rep["checks"] if c["id"] == "port"][0]["status"], cd.FAIL)
        self.assertIn("carla.sh start", rep["boss"]["fix"])

    def test_no_gpu(self):
        rep = run(gpu="")
        self.assertEqual([c for c in rep["checks"] if c["id"] == "gpu"][0]["status"], cd.FAIL)
        self.assertIn("GPU 模式", [c for c in rep["checks"] if c["id"] == "gpu"][0]["fix"])

    def test_small_vram(self):
        rep = run(gpu="GeForce GTX 1060, 4096, 535.104")
        self.assertEqual([c for c in rep["checks"] if c["id"] == "gpu"][0]["status"], cd.WARN)

    def test_old_driver(self):
        rep = run(gpu="Tesla T4, 15360, 470.82")
        self.assertEqual([c for c in rep["checks"] if c["id"] == "driver"][0]["status"], cd.WARN)

    def test_no_vulkan(self):
        rep = run(vk="0")
        row = [c for c in rep["checks"] if c["id"] == "vulkan"][0]
        self.assertEqual(row["status"], cd.FAIL)
        self.assertIn("libvulkan1", row["fix"])

    def test_disk_small(self):
        rep = run(disk_kb=10 * 1024 * 1024)
        row = [c for c in rep["checks"] if c["id"] == "disk"][0]
        self.assertEqual(row["status"], cd.FAIL)
        self.assertIn("autodl-tmp", row["fix"])

    def test_mem_small(self):
        rep = run(mem="Mem:  7  2  1  0  1")
        self.assertEqual([c for c in rep["checks"] if c["id"] == "mem"][0]["status"], cd.WARN)


class RealBoxTest(unittest.TestCase):
    """M58：这三条都是真机上撞出来的假阴性，不是猜想。"""

    def test_gpu_line_with_mib_suffix(self):
        # 真机 nvidia-smi 输出带 " MiB"，旧正则只认 "数字,数字" 会判成无卡
        rep = run(gpu="NVIDIA RTX 6000D, 85851 MiB, 595.71.05")
        row = [c for c in rep["checks"] if c["id"] == "gpu"][0]
        self.assertEqual(row["status"], cd.PASS)
        self.assertIn("85851", row["detail"])
        self.assertEqual([c for c in rep["checks"] if c["id"] == "driver"][0]["status"], cd.PASS)

    def test_client_version_falls_back_to_metadata(self):
        # 0.9.15 的 wheel 没有 __version__；probe 用 metadata 补上了就不该 FAIL
        r, t, _ = mk(client=("1", "0.9.15"))
        probe = lambda py: {"ok": True, "version": "0.9.15", "source": "metadata"}
        rep = cd.check(port=2000, home="", runner=r, tcp=t, client_probe=probe)
        row = [c for c in rep["checks"] if c["id"] == "client"][0]
        self.assertEqual(row["status"], cd.PASS)
        self.assertIn("metadata", row["detail"])

    def test_client_version_unknown_warns_not_fails(self):
        r, t, _ = mk()
        probe = lambda py: {"ok": True, "version": "", "source": "none"}
        rep = cd.check(port=2000, home="", runner=r, tcp=t, client_probe=probe)
        self.assertEqual([c for c in rep["checks"] if c["id"] == "client"][0]["status"], cd.WARN)

    def test_disk_after_unpack_uses_runtime_floor(self):
        # 真机 23.2 GB 可用被判 FAIL，但 19 GB 已经解压完，不该按 25 GB 卡
        d = Path(tempfile.mkdtemp())
        (d / "CarlaUE4.sh").write_text("#!/bin/sh\n")
        r, t, p = mk(disk_kb=23 * 1024 * 1024)
        rep = cd.check(port=2000, home=str(d), runner=r, tcp=t, client_probe=p)
        row = [c for c in rep["checks"] if c["id"] == "disk"][0]
        self.assertEqual(row["status"], cd.PASS)
        self.assertIn("已解压", row["detail"])

    def test_pkg_structure_missing_binaries(self):
        # --strip-components=1 解压后 CarlaUE4/Binaries 会被吃掉
        r, t, p = mk(pkg="/root/autodl-tmp/carla/CarlaUE4.sh\n"
                         "/root/autodl-tmp/carla/Engine/Binaries/Linux")
        rep = cd.check(port=2000, home="/root/autodl-tmp/carla",
                       runner=r, tcp=t, client_probe=p)
        row = [c for c in rep["checks"] if c["id"] == "pkg"][0]
        self.assertEqual(row["status"], cd.FAIL)
        self.assertIn("strip-components", row["fix"])

    def test_single_core_warns(self):
        rep = run(cores="1")
        self.assertEqual([c for c in rep["checks"] if c["id"] == "cores"][0]["status"], cd.WARN)


class PerfTest(unittest.TestCase):
    def test_write_and_read_back(self):
        d = Path(tempfile.mkdtemp())
        p = d / "output" / "carla_smoke" / "perf.json"
        cd.write_perf(p, 0.031, runs=30, elapsed_s=0.93)
        self.assertAlmostEqual(json.loads(p.read_text())["sec_per_run"], 0.031)
        got = pol.measured_sec_per_run({}, search=(str(p),))
        self.assertAlmostEqual(got, 0.031)
        # zone 自己的 perf 优先
        self.assertAlmostEqual(pol.measured_sec_per_run({"perf": {"sec_per_run": 0.000889}},
                                                        search=(str(p),)), 0.000889)

    def test_missing_perf_is_none(self):
        self.assertIsNone(pol.measured_sec_per_run({}, search=("/nope/perf.json",)))


class PageTest(unittest.TestCase):
    def test_html(self):
        rep = run()
        h = cd.render_html(rep, version="5.6.0")
        self.assertIn("这台机器能不能起 CARLA", h)
        self.assertIn("5.6.0", h)
        self.assertIn("项检查", h)

    def test_text(self):
        rep = run(vk="0")
        t = cd.render_text(rep)
        self.assertIn("libvulkan1", t)
        self.assertIn("先修", t)


class ScriptTest(unittest.TestCase):
    def test_bash_syntax(self):
        root = Path(__file__).resolve().parent
        for f in (root / "deploy/autodl/carla.sh", root / "deploy/carla-quickstart.sh"):
            r = subprocess.run(["bash", "-n", str(f)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{f}: {r.stderr}")

    def test_dry_run_setup(self):
        root = Path(__file__).resolve().parent
        r = subprocess.run(["bash", "deploy/autodl/carla.sh", "setup", "--dry-run"],
                           cwd=root, capture_output=True, text=True, timeout=60)
        self.assertIn("[dry] curl", r.stdout)
        self.assertIn("无卡模式", r.stdout)
        self.assertIn("conda", r.stdout)   # 3.12 那台机器要提示建 3.10 环境


if __name__ == "__main__":
    unittest.main()

"""M55：真机踩到的三个坑，回灌成检查项和默认值。

坑一 GitHub release 的 0.9.15 没有资产（404），真源在 backblaze；
坑二 PyPI 直连会挂住不报错，必须国内源；
坑三 conda 在 0.5 核机器上解依赖能卡十分钟，uv 秒成。
"""
import subprocess
import unittest
from pathlib import Path

from sim_evidence import carladoctor as cd


def mk(pypi="200", dl="200", cores="8",
       pkg="/c/CarlaUE4.sh\n/c/CarlaUE4/Binaries/Linux\n/c/Engine/Binaries/Linux"):
    def runner(cmd, timeout=8.0):
        c = cmd if isinstance(cmd, str) else " ".join(cmd)
        if "-V" in c:
            return "Python 3.10.13"
        if "nvidia-smi" in c:
            return "Tesla T4, 15360, 535.104"
        if "libvulkan" in c:
            return "1"
        if c.startswith("df"):
            return ("Filesystem 1024-blocks Used Available Capacity Mounted\n"
                    "/dev/sda 100000000 1000 60000000 1% /root\n")
        if "free -g" in c:
            return "Mem:  15  2  1  0  1"
        if "pypi.tuna" in c:
            return pypi
        if "backblazeb2" in c:
            return dl
        if c.startswith("nproc"):
            return cores
        if "CarlaUE4/Binaries" in c:
            return pkg
        return ""

    return runner


def run(**kw):
    return cd.check(port=2000, home="/c", runner=mk(**kw),
                    tcp=lambda h, p, timeout=1.0: True,
                    client_probe=lambda py: {"ok": True, "version": "0.9.15"})


class NetCheckTest(unittest.TestCase):
    def test_ten_checks(self):
        rep = run()
        self.assertEqual(len(rep["checks"]), 12)   # v5.8: 加包结构、核数
        self.assertEqual(rep["fails"], 0)

    def test_pypi_unreachable_warns_not_fails(self):
        rep = run(pypi="000")
        row = [c for c in rep["checks"] if c["id"] == "pypi"][0]
        self.assertEqual(row["status"], cd.WARN)
        self.assertIn("tuna", row["fix"])

    def test_download_unreachable(self):
        rep = run(dl="403")
        row = [c for c in rep["checks"] if c["id"] == "download"][0]
        self.assertEqual(row["status"], cd.WARN)
        self.assertIn("CARLA_URL", row["fix"])

    def test_url_is_backblaze_not_github(self):
        """0.9.15 的 github release 没有资产，这个常量不许倒退。"""
        self.assertIn("backblazeb2", cd.CARLA_TAR_URL)
        self.assertNotIn("github.com", cd.CARLA_TAR_URL)
        self.assertIn("CARLA_%s.tar.gz", cd.CARLA_TAR_URL)

    def test_html_lists_all_checks(self):
        h = cd.render_html(run())
        self.assertIn("12 项检查", h)
        self.assertIn("安装包源", h)


class ScriptDefaultsTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parent

    def test_dry_setup_uses_backblaze_and_aria2(self):
        r = subprocess.run(["bash", "deploy/autodl/carla.sh", "setup", "--dry-run"],
                           cwd=self.root, capture_output=True, text=True, timeout=60)
        out = r.stdout
        self.assertIn("backblazeb2", out)
        self.assertIn("aria2c", out)
        self.assertNotIn("releases/download", out)

    def test_pip_mirror_and_uv(self):
        r = subprocess.run(["bash", "deploy/autodl/carla.sh", "setup", "--dry-run"],
                           cwd=self.root, capture_output=True, text=True, timeout=60)
        out = r.stdout
        self.assertIn("pypi.tuna.tsinghua.edu.cn", out)
        self.assertIn("uv python install 3.10", out)


if __name__ == "__main__":
    unittest.main()

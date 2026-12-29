"""P0 tests for scripts/check_environment.py (stdlib unittest, no GPU/torch needed).

Run: python3 -m unittest discover -s tests -v
"""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import check_environment as ce  # noqa: E402


def _fake_env(**overrides):
    env = {
        "nvidia_smi": {
            "available": True,
            "driver_version": "550.54",
            "gpus": [{"name": "NVIDIA A100 80GB PCIe", "memory_total": "81920 MiB",
                      "memory_used": "0 MiB", "driver_version": "550.54", "compute_capability": "8.0"}],
        },
        "nvcc": {"available": True, "toolkit_release": "12.4"},
        "gcc": {"available": True, "version": "gcc (Ubuntu) 11.4"},
        "python": {"version": "3.10.14", "is_310": True},
        "tools": {
            "git": {"ok": True}, "conda": {"ok": True}, "mamba": {"ok": False},
            "git_lfs": {"ok": True}, "blender": {"ok": False},
        },
        "torch": {"importable": False, "cuda_available": None, "device_name": None, "version": None},
        "disk": {"free_bytes": 200 * 10**9},
        "memory": {"total_kib": 64_000_000},
    }
    env.update(overrides)
    return env


class TestEvaluate(unittest.TestCase):
    def test_healthy_gpu_server_has_no_blockers(self):
        blockers, warnings = ce.evaluate(_fake_env())
        self.assertEqual(blockers, [])
        # torch absent pre-install is a warning, not a blocker
        self.assertTrue(any("PyTorch not installed" in w for w in warnings))

    def test_missing_gpu_is_blocker(self):
        env = _fake_env(nvidia_smi={"available": False, "gpus": []})
        blockers, _ = ce.evaluate(env)
        self.assertTrue(any("GPU" in b for b in blockers))

    def test_missing_nvcc_is_blocker(self):
        env = _fake_env(nvcc={"available": False})
        blockers, _ = ce.evaluate(env)
        self.assertTrue(any("nvcc" in b for b in blockers))

    def test_torch_without_cuda_is_blocker(self):
        env = _fake_env(torch={"importable": True, "cuda_available": False})
        blockers, _ = ce.evaluate(env)
        self.assertTrue(any("cuda.is_available" in b for b in blockers))

    def test_wrong_python_is_warning_not_blocker(self):
        env = copy.deepcopy(_fake_env())
        env["python"] = {"version": "3.11.2", "is_310": False}
        blockers, warnings = ce.evaluate(env)
        self.assertEqual(blockers, [])
        self.assertTrue(any("3.10" in w for w in warnings))


class TestCollect(unittest.TestCase):
    def test_collect_returns_required_keys_without_crashing(self):
        env = ce.collect_environment()
        for key in ("os", "cpu", "memory", "disk", "python", "gcc", "nvcc", "nvidia_smi", "tools", "torch"):
            self.assertIn(key, env)
        self.assertIn("collected_at_utc", env)

    def test_render_markdown_mentions_verdict(self):
        env = _fake_env()
        blockers, warnings = ce.evaluate(env)
        md = ce.render_markdown(env, blockers, warnings)
        self.assertIn("A100", md)
        self.assertIn("READY", md)


if __name__ == "__main__":
    unittest.main()

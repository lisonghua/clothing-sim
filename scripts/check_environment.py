#!/usr/bin/env python3
"""P0 environment diagnostic for the SwiftTailor POC (stdlib only).

Collects the evidence required by the task brief (OS, GPU, driver, CUDA
Toolkit/nvcc, GCC, Python, CPU, memory, disk, conda/git/git-lfs/blender,
and -- when importable -- PyTorch/CUDA state) and writes a Markdown report
plus a JSON evidence file. It never installs anything and never crashes on
a missing tool: missing tools are recorded as findings.

Exit codes:
  0  GPU + driver + nvcc present (ready to attempt the official install)
  2  blocked: at least one blocker (see ``blockers`` in the JSON output)

Usage (on the GPU server, inside or outside the conda env):
    python3 scripts/check_environment.py
    python3 scripts/check_environment.py --out-dir reports --prefix P0_environment_report

Note: torch is only *probed* if already installed; this script does not
require it. On a fresh server ``torch`` will be reported as absent, which
is expected before install and is a warning, not a blocker for stage P0
task 1 (system-environment diagnosis).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def _run(cmd, timeout=20):
    """Run a command, returning (ok, combined_output). Never raises."""
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
        out = (proc.stdout or "") + (proc.stderr or "")
        return proc.returncode == 0, out.strip()
    except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired, OSError) as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _first_line(text):
    return text.splitlines()[0].strip() if text.strip() else ""


def _meminfo():
    info = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ":" in line:
                key, _, rest = line.partition(":")
                parts = rest.split()
                if parts:
                    try:
                        info[key.strip()] = int(parts[0])  # KiB
                    except ValueError:
                        pass
    except OSError:
        pass
    return info


def _cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[-1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _os_release():
    data = {}
    try:
        for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
            if "=" in line:
                k, _, v = line.partition("=")
                data[k.strip()] = v.strip().strip('"')
    except OSError:
        pass
    return data


def _nvidia_smi():
    """Parse driver version + per-GPU name/memory from nvidia-smi."""
    result = {"available": False, "driver_version": None, "gpus": [], "raw_excerpt": ""}
    ok, out = _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version,compute_cap", "--format=csv,noheader"])
    result["raw_excerpt"] = out[:2000]
    if ok and out:
        result["available"] = True
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                result["gpus"].append(
                    {
                        "name": parts[0],
                        "memory_total": parts[1] if len(parts) > 1 else None,
                        "memory_used": parts[2] if len(parts) > 2 else None,
                        "driver_version": parts[3] if len(parts) > 3 else None,
                        "compute_capability": parts[4] if len(parts) > 4 else None,
                    }
                )
        if result["gpus"]:
            result["driver_version"] = result["gpus"][0]["driver_version"]
    else:
        # Fallback: human-readable header carries the driver version.
        ok2, out2 = _run(["nvidia-smi"])
        result["raw_excerpt"] = out2[:2000]
        result["available"] = ok2
        m = re.search(r"Driver Version:\s*([0-9.]+)", out2)
        if m:
            result["driver_version"] = m.group(1)
    return result


def _torch_probe():
    probe = {
        "importable": False,
        "version": None,
        "cuda_available": None,
        "cuda_version": None,
        "device_count": None,
        "device_name": None,
        "error": None,
    }
    try:
        import torch  # type: ignore

        probe["importable"] = True
        probe["version"] = getattr(torch, "__version__", None)
        probe["cuda_available"] = bool(torch.cuda.is_available())
        probe["cuda_version"] = getattr(torch.version, "cuda", None)
        if probe["cuda_available"]:
            probe["device_count"] = int(torch.cuda.device_count())
            probe["device_name"] = torch.cuda.get_device_name(0)
    except Exception as exc:  # ImportError or a broken CUDA build
        probe["error"] = f"{type(exc).__name__}: {exc}"
    return probe


def collect_environment(cwd=None):
    """Collect all P0 task-1 evidence. Pure stdlib; safe on any Linux box."""
    cwd = Path(cwd or os.getcwd())
    gcc_ok, gcc_out = _run(["gcc", "--version"])
    gpp_ok, gpp_out = _run(["g++", "--version"])
    nvcc_ok, nvcc_out = _run(["nvcc", "--version"])
    disk = shutil.disk_usage(cwd)
    mem = _meminfo()
    osr = _os_release()

    def tool_version(cmd, args, lines=1):
        path = shutil.which(cmd)
        if path is None:
            return {"path": None, "ok": False, "version": "not found in PATH"}
        ok, out = _run([cmd, *args])
        return {"path": path, "ok": ok, "version": "\n".join(out.splitlines()[:lines]) if ok else out[:500]}

    # nvcc "release X.Y" line is the toolkit version.
    nvcc_release = None
    m = re.search(r"release\s+([0-9.]+)", nvcc_out)
    if m:
        nvcc_release = m.group(1)

    return {
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "os": {
            "pretty_name": osr.get("PRETTY_NAME"),
            "id": osr.get("ID"),
            "version_id": osr.get("VERSION_ID"),
            "kernel": platform.release(),
            "machine": platform.machine(),
            "system": platform.system(),
        },
        "cpu": {"logical_cores": os.cpu_count(), "model": _cpu_model()},
        "memory": {
            "total_kib": mem.get("MemTotal"),
            "available_kib": mem.get("MemAvailable"),
            "swap_total_kib": mem.get("SwapTotal"),
        },
        "disk": {
            "path": str(cwd),
            "total_bytes": disk.total,
            "free_bytes": disk.free,
            "used_percent": round(100.0 * disk.used / disk.total, 1) if disk.total else None,
        },
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "is_310": sys.version_info[:2] == (3, 10),
        },
        "gcc": {"available": gcc_ok, "version": _first_line(gcc_out)},
        "gpp": {"available": gpp_ok, "version": _first_line(gpp_out)},
        "nvcc": {"available": nvcc_ok, "toolkit_release": nvcc_release, "output": nvcc_out[:1000]},
        "nvidia_smi": _nvidia_smi(),
        "tools": {
            "git": tool_version("git", ["--version"]),
            "conda": tool_version("conda", ["--version"]),
            "mamba": tool_version("mamba", ["--version"]),
            "git_lfs": tool_version("git-lfs", ["version"]) if shutil.which("git-lfs") else {"path": None, "ok": False, "version": "not installed"},
            "blender": tool_version("blender", ["--version"]) if shutil.which("blender") else {"path": None, "ok": False, "version": "not installed"},
        },
        "torch": _torch_probe(),
        "dev_nvidia_present": Path("/dev/nvidia0").exists() or Path("/dev/nvidiactl").exists(),
    }


def evaluate(env):
    """Return (blockers, warnings) following the official INSTALL.md prereqs.

    Blockers stop the install (per brief: no GPU/driver/nvcc -> diagnose only).
    A missing torch is a warning pre-install, not a blocker.
    """
    blockers, warnings = [], []
    gpu = env.get("nvidia_smi") or {}
    if not gpu.get("available") or not gpu.get("gpus"):
        blockers.append("No usable NVIDIA GPU detected (nvidia-smi missing or reports no GPU). Official install requires an NVIDIA GPU with CUDA support (tested on H100/A100).")
    if not (env.get("nvcc") or {}).get("available"):
        blockers.append("nvcc not found: CUDA Toolkit (11.5+) is required system-wide for the PyTorch3D/Warp builds per INSTALL.md; torch cu124 wheels alone do not provide nvcc.")
    if not (env.get("gcc") or {}).get("available"):
        blockers.append("GCC not found (official prerequisite: GCC 7.2+).")
    if not (env.get("python") or {}).get("is_310"):
        warnings.append(f"Current interpreter is Python {(env.get('python') or {}).get('version')}, not 3.10. Create the dedicated conda env `swifttailor` (python=3.10) instead of installing into the system Python.")
    tools = env.get("tools") or {}
    if not (tools.get("conda") or {}).get("ok") and not (tools.get("mamba") or {}).get("ok"):
        warnings.append("Neither conda nor mamba found in PATH; needed to create the isolated python=3.10 environment.")
    if not (tools.get("git") or {}).get("ok"):
        blockers.append("git not found (needed to clone garment-gen / GarmentCode).")
    if not (tools.get("git_lfs") or {}).get("ok"):
        warnings.append("git-lfs not installed; required only for the optional NVIDIA Warp fork clone (INSTALL.md step 7).")
    torch = env.get("torch") or {}
    if not torch.get("importable"):
        warnings.append("PyTorch not installed yet (expected before install). Verify after install with: python -c \"import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))\"")
    elif not torch.get("cuda_available"):
        blockers.append("PyTorch is importable but torch.cuda.is_available() is False (wrong wheel / driver mismatch).")
    disk_free_gb = ((env.get("disk") or {}).get("free_bytes") or 0) / 1e9
    if disk_free_gb < 40:
        warnings.append(f"Free disk is {disk_free_gb:.1f} GB; PyTorch cu124 + PyTorch3D build + weights + datasets need substantial headroom -- prefer >=100 GB free on the GPU server.")
    mem_total_gb = ((env.get("memory") or {}).get("total_kib") or 0) / 1e6
    if 0 < mem_total_gb < 16:
        warnings.append(f"System RAM is {mem_total_gb:.1f} GB (<16 GB); PyTorch3D source build and model loading may be slow/OOM. Prefer >=32 GB RAM on the GPU server.")
    return blockers, warnings


def _fmt_bytes_kib(kib):
    if kib is None:
        return "unknown"
    return f"{kib / 1e6:.2f} GB ({kib} KiB)"


def render_markdown(env, blockers, warnings):
    gpu = env.get("nvidia_smi") or {}
    gpus = gpu.get("gpus") or []
    os_info, cpu_info = env.get("os") or {}, env.get("cpu") or {}
    mem_info, disk_info = env.get("memory") or {}, env.get("disk") or {}
    py_info, tools = env.get("python") or {}, env.get("tools") or {}
    torch_info = env.get("torch") or {}
    nvcc_info, gcc_info = env.get("nvcc") or {}, env.get("gcc") or {}

    def _tool(name):
        return (tools.get(name) or {}).get("version") or "unknown"

    lines = [
        "# P0 Environment Report (auto-generated by scripts/check_environment.py)",
        "",
        f"- Collected (UTC): {env.get('collected_at_utc', 'unknown')}",
        f"- Hostname: {env.get('hostname', 'unknown')}",
        f"- Verdict: **{'BLOCKED -- do not install yet' if blockers else 'READY for official install attempt'}**",
        "",
        "## System",
        "",
        f"- OS: {os_info.get('pretty_name')} (kernel {os_info.get('kernel')}, {os_info.get('machine')})",
        f"- CPU: {cpu_info.get('model')} x{cpu_info.get('logical_cores')} logical cores",
        f"- Memory total: {_fmt_bytes_kib(mem_info.get('total_kib'))}; available: {_fmt_bytes_kib(mem_info.get('available_kib'))}",
        f"- Disk free at {disk_info.get('path')}: {(disk_info.get('free_bytes') or 0) / 1e9:.1f} GB of {(disk_info.get('total_bytes') or 0) / 1e9:.1f} GB",
        f"- Python: {py_info.get('version')} ({py_info.get('executable')})" + ("" if py_info.get("is_310") else " -- NOT 3.10"),
        f"- GCC: {gcc_info.get('version') or 'NOT FOUND'}",
        f"- nvcc: {'CUDA toolkit ' + str(nvcc_info.get('toolkit_release')) if nvcc_info.get('available') else 'NOT FOUND'}",
        "",
        "## GPU",
        "",
        f"- nvidia-smi available: {gpu.get('available')}; driver: {gpu.get('driver_version') or 'unknown'}; /dev/nvidia*: {env.get('dev_nvidia_present')}",
    ]
    if gpus:
        for i, g in enumerate(gpus):
            lines.append(f"- GPU {i}: {g['name']} | VRAM total {g['memory_total']} | used {g['memory_used']} | compute cap {g['compute_capability']}")
    else:
        lines.append("- GPU: none detected")
    lines += [
        "",
        "## Tools & PyTorch",
        "",
        f"- git: {_tool('git')}",
        f"- conda: {_tool('conda')}",
        f"- git-lfs: {_tool('git_lfs')}",
        f"- blender: {_tool('blender')}",
        f"- torch importable: {torch_info.get('importable')}, version: {torch_info.get('version')}, CUDA available: {torch_info.get('cuda_available')}, device: {torch_info.get('device_name')}",
        "",
        "## Blockers",
        "",
    ]
    lines += [f"- {b}" for b in blockers] or ["- (none)"]
    lines += ["", "## Warnings", ""]
    lines += [f"- {w}" for w in warnings] or ["- (none)"]
    lines += ["", "## Raw nvidia-smi excerpt", "", "```", gpu.get("raw_excerpt") or "(empty)", "```", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", default="reports", help="Directory for report outputs (default: reports)")
    parser.add_argument("--prefix", default="P0_environment_report", help="Output file prefix (default: P0_environment_report)")
    args = parser.parse_args(argv)

    env = collect_environment()
    blockers, warnings = evaluate(env)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{args.prefix}.md"
    json_path = out_dir / f"{args.prefix}.json"
    payload = {"environment": env, "blockers": blockers, "warnings": warnings, "ready_for_install": not blockers}
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(env, blockers, warnings), encoding="utf-8")
    print(f"Wrote {md_path}")
    print(f"Wrote {json_path}")
    print(f"Verdict: {'BLOCKED' if blockers else 'READY'} ({len(blockers)} blockers, {len(warnings)} warnings)")
    for b in blockers:
        print(f"  BLOCKER: {b}")
    return 2 if blockers else 0


if __name__ == "__main__":
    raise SystemExit(main())

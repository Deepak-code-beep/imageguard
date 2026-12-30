"""Windows desktop setup. Only hardware summaries are saved, locally."""

import json
import os
import platform
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".imageguard-env"
PY = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
REPORT = ROOT / "PC_Compatibility.json"
CIM = r"""
$ErrorActionPreference='Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$proc = Get-CimInstance Win32_Processor | Select-Object -First 1
$system = Get-CimInstance Win32_ComputerSystem
$os = Get-CimInstance Win32_OperatingSystem
[ordered]@{
  Windows=$os.Caption
  Build=$os.BuildNumber
  Processor=$proc.Name
  Cores=$proc.NumberOfCores
  Threads=$proc.NumberOfLogicalProcessors
  RAM_GiB=[math]::Round($system.TotalPhysicalMemory / 1GB,1)
  Available_RAM_GiB=[math]::Round($os.FreePhysicalMemory / 1MB,1)
  Display_adapters=@(Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,Status)
} | ConvertTo-Json -Depth 4 -Compress
"""


def scan():
    info = dict(
        platform=platform.system(),
        architecture=platform.machine(),
        python=platform.python_version(),
        threads=os.cpu_count(),
        free_disk_GiB=round(shutil.disk_usage(ROOT).free / 2**30, 1),
    )
    if os.name == "nt":
        try:
            r = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", CIM],
                check=True,
                timeout=25,
                capture_output=True,
            )
            info.update(json.loads(r.stdout.decode("utf-8-sig")))
        except (OSError, subprocess.SubprocessError, ValueError):
            info["hardware_note"] = (
                "Windows hardware inventory unavailable. Continuing with CPU checks."
            )
    return info


def run(*args):
    subprocess.run([str(PY), *args], cwd=ROOT, check=True)


def main():
    os.chdir(ROOT)
    if sys.maxsize < 2**32 or sys.version_info[:2] not in ((3, 11), (3, 12)):
        raise SystemExit("Use Python 3.11 or 3.12 x64.")
    info = scan()
    REPORT.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2), flush=True)
    if "--scan-only" in sys.argv:
        return
    if not PY.exists():
        print(
            "Creating a separate Python environment in the extracted folder.",
            flush=True,
        )
        venv.create(ENV, with_pip=True)
    check = "import torch, flask, numpy, PIL; from app import create_app"
    if subprocess.run([str(PY), "-c", check], capture_output=True).returncode:
        print(
            "Downloading local inference dependencies. This can take several minutes.",
            flush=True,
        )
        run(
            "-m",
            "pip",
            "install",
            "torch==2.6.0",
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
        )
        run("-m", "pip", "install", "-r", "requirements-desktop.txt")
    run("-c", check)
    run("launch.py", "--diagnose")


if __name__ == "__main__":
    main()

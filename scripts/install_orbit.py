"""Entry point for the GitHub Release installer zipapp."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

from orbit_update.launcher import configure_output, install


def start_menu_shortcut(root):
    if os.name != "nt":
        return
    # Pass paths as environment values so spaces and non-ASCII names are preserved.
    env = os.environ.copy()
    env["ORBIT_SHORTCUT_TARGET"] = str(root / "Start.cmd")
    command = """
$ErrorActionPreference = 'Stop'
$programs = [Environment]::GetFolderPath('Programs')
$link = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $programs 'Orbit Studio.lnk'))
$link.TargetPath = $env:ORBIT_SHORTCUT_TARGET
$link.WorkingDirectory = Split-Path -LiteralPath $env:ORBIT_SHORTCUT_TARGET
$link.Save()
"""
    subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                   check=True, env=env)


def main():
    configure_output()
    default_root = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share")) / "OrbitStudio"
    parser = argparse.ArgumentParser(description="GitHub Release에서 Orbit Studio를 설치합니다.")
    parser.add_argument("--install-dir", type=Path, default=default_root, help="설치 폴더")
    parser.add_argument("--no-start", action="store_true", help="설치 후 바로 실행하지 않습니다.")
    parser.add_argument("--no-shortcut", action="store_true", help="Windows 시작 메뉴 바로 가기를 생략합니다.")
    args = parser.parse_args()
    root = args.install_dir.resolve()
    try:
        if sys.version_info[:2] != (3, 13) or sys.maxsize <= 2**32:
            raise RuntimeError("64비트 Python 3.13으로 설치기를 실행하세요. Windows 명령은 py -3.13 Install-OrbitStudio.pyz 입니다.")
        with ZipFile(sys.argv[0]) as installer:
            release = json.loads(installer.read("bootstrap.json"))
        print(f"Orbit Studio {release['tag']} 설치 폴더: {root}", flush=True)
        install(root, release["repository"], release["tag"])
        if not args.no_shortcut:
            try:
                start_menu_shortcut(root)
            except (OSError, subprocess.CalledProcessError):
                print(f"시작 메뉴 바로 가기를 만들 수 없습니다. {root / 'Start.cmd'}에서 실행하세요.")
        print(f"설치가 완료되었습니다. 실행 파일: {root / 'Start.cmd'}", flush=True)
        if not args.no_start:
            return subprocess.call([sys.executable, "-I", "-X", "utf8", str(root / "start.py")])
        return 0
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"Orbit Studio 설치 오류: {exc}", file=sys.stderr)
        if sys.stdin.isatty() and not args.no_start:
            input("Enter 키를 누르면 닫힙니다.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

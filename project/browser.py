from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import webbrowser


def _is_wsl() -> bool:
    if os.environ.get("WSL_DISTRO_NAME"):
        return True

    proc_version = Path("/proc/version")
    if not proc_version.exists():
        return False

    try:
        return "microsoft" in proc_version.read_text(encoding="utf-8").lower()
    except OSError:
        return False


def _run_open_command(args: list[str]) -> bool:
    try:
        result = subprocess.run(
            args,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return False

    return result.returncode == 0


def open_url_in_browser(url: str) -> bool:
    if _is_wsl():
        wslview = shutil.which("wslview")
        if wslview is not None and _run_open_command([wslview, url]):
            return True

        powershell = shutil.which("powershell.exe")
        if powershell is not None:
            escaped_url = url.replace("'", "''")
            if _run_open_command(
                [
                    powershell,
                    "-NoProfile",
                    "-Command",
                    f"Start-Process '{escaped_url}'",
                ],
            ):
                return True

        cmd = shutil.which("cmd.exe")
        if cmd is not None and _run_open_command([cmd, "/C", "start", "", url]):
            return True

    xdg_open = shutil.which("xdg-open")
    if xdg_open is not None and _run_open_command([xdg_open, url]):
        return True

    gio = shutil.which("gio")
    if gio is not None and _run_open_command([gio, "open", url]):
        return True

    try:
        return bool(webbrowser.open(url, new=2))
    except webbrowser.Error:
        return False

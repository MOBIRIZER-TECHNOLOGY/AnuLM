"""Where the phone tools live: adb, the JDK for Gradle, the Python with ExecuTorch.

check_all.py and phone_run.py import these. Each path can be set with an environment
variable; without one, the usual places are tried, in this order:

  ANULM_ADB     adb executable. Else ANDROID_HOME or ANDROID_SDK_ROOT + platform-tools/adb(.exe),
                else adb on PATH, else ~/Android/Sdk/platform-tools/adb(.exe) if it exists, else
                plain "adb" (so a failure names the missing tool).
  ANULM_ET_PY   the Python interpreter that has ExecuTorch 1.5.1 and its torch 2.14 CPU (see
                mobile/README.md "Build and run"); the planner's PC model path needs it. Else the
                interpreter running the script, which is right only if it is that venv.
  ANULM_JDK17   JDK 17 home for Gradle. Else JAVA_HOME, else ~/Android/jdk17 if it exists, else
                Gradle's own lookup (JAVA_HOME is left unset).

On Windows, gradle_env() also points the JDK's tmpdir at ~/Android/tmp (created on demand):
Gradle otherwise fails with "Unable to establish loopback connection" on this kind of PC.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

WINDOWS = sys.platform == "win32"
EXE = ".exe" if WINDOWS else ""


def find_adb() -> str:
    """The adb to run; see the module docstring for the order."""
    if os.environ.get("ANULM_ADB"):
        return os.environ["ANULM_ADB"]
    for var in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        sdk = os.environ.get(var)
        if sdk:
            p = Path(sdk) / "platform-tools" / f"adb{EXE}"
            if p.exists():
                return str(p)
    found = shutil.which("adb")
    if found:
        return found
    default = Path.home() / "Android" / "Sdk" / "platform-tools" / f"adb{EXE}"
    if default.exists():
        return str(default)
    return "adb"


def find_et_python() -> Path:
    """The Python with ExecuTorch 1.5.1: ANULM_ET_PY, else this interpreter."""
    return Path(os.environ.get("ANULM_ET_PY") or sys.executable)


def find_jdk17() -> Path | None:
    """JDK 17 home for Gradle, or None to leave the choice to Gradle."""
    for var in ("ANULM_JDK17", "JAVA_HOME"):
        if os.environ.get(var):
            return Path(os.environ[var])
    default = Path.home() / "Android" / "jdk17"
    return default if default.exists() else None


def gradle_env() -> dict[str, str]:
    """Extra environment for a gradlew call: JAVA_HOME, and on Windows the loopback workaround."""
    env: dict[str, str] = {}
    jdk = find_jdk17()
    if jdk:
        env["JAVA_HOME"] = str(jdk)
    if WINDOWS:
        tmp = Path.home() / "Android" / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        env["JAVA_TOOL_OPTIONS"] = f"-Djdk.net.unixdomain.tmpdir={tmp} -Djava.io.tmpdir={tmp}"
    return env


if __name__ == "__main__":
    print("adb      ", find_adb())
    print("ET python", find_et_python())
    print("JDK 17   ", find_jdk17() or "(not set; Gradle decides)")
    print("gradle   ", gradle_env())

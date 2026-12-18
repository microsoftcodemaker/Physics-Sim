# PyInstaller spec for Physics Sim.  Build with:  python scripts\build_exe.py
# It makes a folder build (dist\Physics Sim\Physics Sim.exe plus _internal\),
# which starts fast and is the layout an MSIX package wraps.
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs

ROOT = Path(SPECPATH).parent  # noqa: F821  (SPECPATH is set by PyInstaller)
GENERATED = ROOT / "build" / "packaging"  # icon and version file, made by build_exe.py
NAME = "Physics Sim"

a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "launch.py")],
    pathex=[str(ROOT / "src")],
    # mujoco.dll and the plugin DLLs MuJoCo loads at import (there is no hook for MuJoCo)
    binaries=collect_dynamic_libs("mujoco"),
    datas=[
        (str(ROOT / "src" / "physics_sim" / "assets"), "physics_sim/assets"),
        (str(ROOT / "examples"), "examples"),
    ],
    # Optional extras that other packages import if present; the app uses none of them.
    # (Not matplotlib: pyvista.plotting imports it for its colour maps, and the exe then
    # fails at start-up with "No module named 'matplotlib'".)
    excludes=["tkinter", "IPython", "jupyter_client", "ipykernel",
              "trame", "pytest", "PyQt5", "PyQt6", "PySide2", "coacd",
              "mujoco.usd", "mujoco.studio", "mujoco.sysid", "mujoco.rendering"],
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=NAME,
    console=False,  # a windowed app: no console window behind it
    icon=str(GENERATED / "physics_sim.ico"),
    version=str(GENERATED / "version_info.txt"),
    upx=False,  # UPX-packed DLLs trip antivirus scanners and Store checks
)
coll = COLLECT(exe, a.binaries, a.datas, name=NAME, upx=False)  # noqa: F821

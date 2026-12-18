"""Build the standalone Windows app:  python scripts\\build_exe.py [--zip] [--no-test]

Makes dist\\Physics Sim\\ holding Physics Sim.exe and its _internal\\ folder: copy or zip
the whole folder; it runs without Python. That folder is also what an MSIX package
(Visual Studio's Windows Application Packaging Project) wraps.

Steps: draw the exe icon from the app logo, write the exe's version info from
pyproject.toml, run PyInstaller with packaging\\physics_sim.spec, then start the built
exe outside this Python environment, run the workshop demo for a moment and check
it reports back (--no-test skips that). --zip also writes
dist\\Physics-Sim-<version>-win64.zip.
"""

from __future__ import annotations

import argparse
import ast
import io
import os
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / "build" / "packaging"
DIST = ROOT / "dist"
NAME = "Physics Sim"
APP_DIR = DIST / NAME
EXE = APP_DIR / f"{NAME}.exe"
WORK = ROOT / "build" / "pyinstaller"


def version() -> str:
    with open(ROOT / "pyproject.toml", "rb") as f:
        return tomllib.load(f)["project"]["version"]


def four_part(v: str) -> tuple[int, int, int, int]:
    """Windows and MSIX versions have four numbers: 0.1.0 -> (0, 1, 0, 0)."""
    parts = [int("".join(c for c in p if c.isdigit()) or 0) for p in v.split(".")[:4]]
    return tuple(parts + [0] * (4 - len(parts)))  # type: ignore[return-value]


def render_logo(size: int):
    """The app's SVG logo as a Pillow image of size x size pixels."""
    from PIL import Image
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice, Qt
    from PySide6.QtGui import QGuiApplication, QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer

    _ = QGuiApplication.instance() or QGuiApplication([])
    image = QImage(size, size, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    QSvgRenderer(str(ROOT / "src" / "physics_sim" / "assets" / "logo.svg")).render(painter)
    painter.end()
    data = QByteArray()
    buf = QBuffer(data)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buf, "PNG")
    return Image.open(io.BytesIO(bytes(data))).convert("RGBA")


def write_icon_and_version(v: str) -> None:
    GENERATED.mkdir(parents=True, exist_ok=True)
    big = render_logo(256)
    big.save(GENERATED / "physics_sim.ico",
             sizes=[(s, s) for s in (16, 20, 24, 32, 40, 48, 64, 128, 256)])
    # a large logo for Visual Studio's MSIX asset generator (Package.appxmanifest >
    # Visual Assets > Asset Generator wants one source image of 400 px or more)
    DIST.mkdir(exist_ok=True)
    render_logo(1024).save(DIST / "Physics-Sim-logo-1024.png")
    nums = four_part(v)
    dotted = ".".join(map(str, nums))
    (GENERATED / "version_info.txt").write_text(f"""VSVersionInfo(
  ffi=FixedFileInfo(filevers={nums}, prodvers={nums}, mask=0x3f, flags=0x0,
                    OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[
    StringFileInfo([StringTable('040904B0', [
      StringStruct('FileDescription', '{NAME}'),
      StringStruct('FileVersion', '{dotted}'),
      StringStruct('InternalName', '{NAME}'),
      StringStruct('OriginalFilename', '{NAME}.exe'),
      StringStruct('ProductName', '{NAME}'),
      StringStruct('ProductVersion', '{dotted}')])]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
""", encoding="utf-8")


def build() -> None:
    import PyInstaller.__main__

    PyInstaller.__main__.run([
        str(ROOT / "packaging" / "physics_sim.spec"),
        "--noconfirm",
        "--clean",
        "--log-level", "WARN",
        "--distpath", str(DIST),
        "--workpath", str(WORK),
    ])


def bundled_distributions() -> list:
    """The installed packages with at least one file in the bundle: a file copied into
    _internal\\ or a module in PyInstaller's archive (its PYZ table of contents)."""
    from importlib import metadata

    internal = APP_DIR / "_internal"
    toc = ast.literal_eval((WORK / "physics_sim" / "PYZ-00.toc").read_text(encoding="utf-8"))
    modules = {entry[0] for entry in toc[1]}

    def bundled(f) -> bool:
        rel = f.as_posix()
        if rel.endswith(".py"):
            return rel[:-3].replace("/", ".").removesuffix(".__init__") in modules
        return not rel.startswith("..") and (internal / rel).is_file()

    found = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name not in found and any(bundled(f) for f in dist.files or []):
            found[name] = dist
    return sorted(found.values(), key=lambda d: d.metadata["Name"].lower())


def write_notices() -> int:
    """Copy the licence files of every package in the bundle, Python's own, and any in
    packaging\\licenses\\ into dist\\Physics Sim\\licenses\\ (the LGPL asks for Qt's to ship
    with the app; wheels keep them in metadata PyInstaller leaves out). Returns how many
    packages it lists."""
    out = APP_DIR / "licenses"
    shutil.rmtree(out, ignore_errors=True)
    (out / "python").mkdir(parents=True)
    shutil.copy(Path(sys.base_prefix) / "LICENSE.txt", out / "python" / "LICENSE.txt")
    lines = [f"{NAME} bundles the software below. Each package's licence files are in the",
             "folder of the same name here.", "",
             f"Python {sys.version.split()[0]}  (PSF-2.0)  folder: python"]
    dists = bundled_distributions()
    for dist in dists:
        name = dist.metadata["Name"]
        files = [f for f in dist.files or []
                 if any(k in f.name.upper() for k in ("LICEN", "COPYING", "NOTICE"))
                 or "/licenses/" in f.as_posix().lower() or "/sboms/" in f.as_posix().lower()]
        for f in files:
            rel = f.as_posix()
            # keep the path under licenses/ or sboms/, so same-named files don't collide
            for marker in ("/licenses/", "/sboms/"):
                if marker in rel.lower():
                    rel = rel[rel.lower().index(marker) + 1:]
                    break
            else:
                rel = f.name
            target = out / name / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f.locate(), target)
        terms = (dist.metadata.get("License-Expression") or dist.metadata.get("License")
                 or "see its files").splitlines()[0][:80]
        lines.append(f"{name} {dist.version}  ({terms})"
                     + (f"  folder: {name}" if files else "  (no licence file in its wheel)"))
    extra = ROOT / "packaging" / "licenses"
    if extra.is_dir():
        shutil.copytree(extra, out / "extra", dirs_exist_ok=True)
        lines += ["", "Full licence texts the wheels refer to but don't include: folder extra"]
    (out / "THIRD_PARTY_NOTICES.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(dists)


def clean_env() -> dict[str, str]:
    """This environment without any trace of Python, so the exe must use only its own
    files."""
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("PYTHON", "VIRTUAL_ENV", "CONDA", "QT_", "PYVISTA"))}
    python_dirs = (str(Path(sys.prefix)).lower(), str(Path(sys.base_prefix)).lower())
    env["PATH"] = os.pathsep.join(
        p for p in env.get("PATH", "").split(os.pathsep)
        if p and not p.lower().startswith(python_dirs) and "python" not in p.lower())
    return env


def smoke_test() -> bool:
    """Start the built exe on the workshop demo from an unrelated folder, with no Python
    on the PATH; it runs a moment, saves a screenshot and reports (see app._smoke_test)."""
    scene = APP_DIR / "_internal" / "examples" / "workshop.json"
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "smoke.txt"
        env = clean_env()
        env["PHYSICS_SIM_SMOKE_TEST"] = str(report)
        start = time.perf_counter()
        proc = subprocess.Popen([str(EXE), str(scene)], cwd=tmp, env=env)
        try:
            code = proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            proc.kill()
            print("test: the exe did not finish within 90 s (an error dialog at start-up?)")
            return False
        took = time.perf_counter() - start
        line = report.read_text(encoding="utf-8") if report.exists() else "(no report)"
        shot = report.with_suffix(".png")
        if shot.exists():
            shutil.copy(shot, DIST / "smoke_test.png")
        print(f"test: exit code {code}, {took:.1f} s, {line}")
        return code == 0 and line.startswith("ok")


def folder_size(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 2**20


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zip", action="store_true", help="also zip the app folder")
    ap.add_argument("--no-test", action="store_true", help="skip starting the built exe")
    ap.add_argument("--test-only", action="store_true",
                    help="don't build: only start and check the exe built before")
    args = ap.parse_args()
    if sys.platform != "win32":
        print("This builds the Windows app; run it on Windows.")
        return 1
    v = version()
    if args.test_only:
        return 0 if smoke_test() else 1
    write_icon_and_version(v)
    build()
    print(f"licences of {write_notices()} packages copied to {APP_DIR / 'licenses'}")
    print(f"built {EXE}  ({folder_size(APP_DIR):.0f} MB folder)")
    if not args.no_test and not smoke_test():
        print("the built exe failed its test")
        return 1
    if args.zip:
        archive = shutil.make_archive(str(DIST / f"Physics-Sim-{v}-win64"), "zip",
                                      root_dir=DIST, base_dir=NAME)
        print(f"zipped {archive}  ({Path(archive).stat().st_size / 2**20:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

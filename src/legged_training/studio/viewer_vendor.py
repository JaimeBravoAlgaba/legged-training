"""Install pinned browser dependencies once; no Node or CDN at runtime."""
from __future__ import annotations
import base64
import hashlib
import io
import json
import shutil
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen
from legged_training.settings import ROOT

VERSIONS = {"three": "0.164.1", "urdf-loader": "0.12.6"}

def vendor_root():
    return ROOT / ".studio" / "robot-viewer" / "vendor"

def installed():
    root = vendor_root()
    try:
        return (json.loads((root / "versions.json").read_text()) == VERSIONS
                and (root / "three/build/three.module.js").is_file()
                and (root / "urdf-loader/src/URDFLoader.js").is_file())
    except (OSError, ValueError):
        return False

def install():
    if installed():
        return
    root = vendor_root()
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as temp:
        target = Path(temp) / "vendor"
        for package, version in VERSIONS.items():
            with urlopen(f"https://registry.npmjs.org/{package}/{version}", timeout=60) as response:
                dist = json.load(response)["dist"]
            with urlopen(f"https://registry.npmjs.org/{package}/-/{package}-{version}.tgz", timeout=120) as response:
                data = response.read()
            integrity = "sha512-" + base64.b64encode(hashlib.sha512(data).digest()).decode()
            if integrity != dist["integrity"]:
                raise ValueError("Integridad incorrecta de " + package)
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
                for member in archive:
                    path = Path(member.name)
                    if not member.isfile() or not path.parts or path.parts[0] != "package" or ".." in path.parts:
                        continue
                    rel = Path(*path.parts[1:])
                    if not (rel.as_posix().startswith(("build/", "examples/jsm/", "src/")) or rel.name in {"LICENSE", "LICENSE.md"}):
                        continue
                    dst = target / package / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(member) as source, dst.open("wb") as out:
                        shutil.copyfileobj(source, out)
        (target / "versions.json").write_text(json.dumps(VERSIONS))
        if root.exists():
            shutil.rmtree(root)
        target.rename(root)

if __name__ == "__main__":
    import sys
    if "--check" in sys.argv:
        raise SystemExit(0 if installed() else 1)
    install()
    print("Viewer dependencies installed:", VERSIONS)

"""Generate a kinematic URDF from a canonical Xacro without ROS runtime dependencies.

The Xacro sources in legged-robot-description-cpp are authoritative. Generated
files live in the training cache, never overwrite the physical source repo.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

from .settings import ROOT, SettingsError


def xacro_urdf(spec: dict, sources: Path) -> Path:
    repo = sources / spec["description_repo"]
    source = repo / spec["xacro"]
    if not source.is_file():
        raise SettingsError(f"Missing canonical Xacro: {source}")
    command = shutil.which("xacro")
    if not command:
        raise SettingsError(
            "Soberano requires the 'xacro' executable. In Conda: "
            "python -m pip install xacro (or install ros-humble-xacro "
            "and source /opt/ros/humble/setup.bash)."
        )
    package = spec.get("xacro_package", "soberano_description")
    package_dir = source.parent
    inputs = sorted(package_dir.glob("*.xacro"))
    digest = hashlib.sha256()
    for path in inputs:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    digest.update(str(package).encode())
    cache = ROOT / "assets" / "cache" / spec["name"] / "description" / digest.hexdigest()[:16]
    result = cache / "robot.urdf"
    if result.is_file():
        return result
    with tempfile.TemporaryDirectory(prefix="legged-xacro-") as tmp:
        temp = Path(tmp)
        xacro_dir = temp / "xacro"
        xacro_dir.mkdir()
        for path in inputs:
            data = path.read_text(encoding="utf-8").replace(
                f"$(find {package})", str(temp)
            )
            (xacro_dir / path.name).write_text(data, encoding="utf-8")
        try:
            run = subprocess.run(
                [command, str(xacro_dir / source.name)],
                check=True, capture_output=True, text=True, timeout=90,
            )
        except (subprocess.SubprocessError, OSError) as exc:
            detail = getattr(exc, "stderr", "")
            raise SettingsError(
                f"Failed to expand {source}: {str(detail).strip() or exc}"
            ) from exc
    try:
        root = ET.fromstring(run.stdout)
    except ET.ParseError as exc:
        raise SettingsError(f"Invalid generated URDF from {source}: {exc}") from exc
    joints = [j for j in root.findall("joint") if j.get("type") in
              ("revolute", "continuous", "prismatic")]
    if len(joints) != 12:
        raise SettingsError(f"{source}: expected 12 actuated joints, got {len(joints)}")
    cache.mkdir(parents=True, exist_ok=True)
    result.write_text(run.stdout, encoding="utf-8")
    return result


def urdf_model_mass(path: Path) -> float:
    """Sum original per-link masses; no physical values are invented."""
    root = ET.parse(path).getroot()
    total = 0.0
    for link in root.findall("link"):
        mass = link.find("./inertial/mass")
        if mass is not None:
            total += float(mass.attrib["value"])
    if not 0 < total < 10000:
        raise SettingsError(f"Invalid total URDF mass: {total}")
    return total


def make_collision_proxy_urdf(source: Path, destination: Path) -> None:
    """Use original collision primitives for visuals; preserve inertials/physics.

    Used where original DAE meshes are not installed. A proxy is a real
    primitive collision geometry, not a reconstructed visual/CAD mesh.
    """
    import copy

    tree = ET.parse(source)
    for link in tree.getroot().findall("link"):
        for visual in list(link.findall("visual")):
            if visual.find("./geometry/mesh") is None:
                continue
            link.remove(visual)
            collision = link.find("collision")
            if collision is None:
                continue
            proxy = ET.Element("visual")
            origin = collision.find("origin")
            geometry = collision.find("geometry")
            if origin is not None:
                proxy.append(copy.deepcopy(origin))
            if geometry is not None:
                proxy.append(copy.deepcopy(geometry))
            color = ET.SubElement(ET.SubElement(proxy, "material", name="collision_proxy"), "color")
            color.set("rgba", "0.38 0.51 0.63 1")
            link.append(proxy)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tree.write(destination, encoding="unicode", xml_declaration=True)

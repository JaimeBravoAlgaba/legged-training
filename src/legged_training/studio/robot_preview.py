"""Read-only, browser-facing URDF previews. Never import Isaac or expose a repo."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import struct
from collections import OrderedDict
from pathlib import Path
from threading import RLock
from urllib.parse import unquote, urlsplit, quote
from xml.etree import ElementTree as ET

from .config_store import ConfigStore
from .environment import EnvironmentService
from legged_training.robot_sources import xacro_urdf
from legged_training.settings import ROOT

PREFIX = "/robot-preview"
MESHES = {".dae", ".stl", ".obj", ".gltf", ".glb"}
TEXTURES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tga", ".dds", ".bin"}
ACTUATED = {"revolute", "continuous", "prismatic"}
SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
RELEVANT = ("name", "description_repo", "urdf", "xacro", "xacro_package",
            "mesh_packages", "semantics", "initial_joint_angles", "preview_joint_angles")

def preview_signature(spec):
    return json.dumps({k: spec.get(k) for k in RELEVANT}, sort_keys=True)

def inside(root: Path, path: Path) -> Path:
    root, path = root.resolve(), path.resolve()
    if not path.is_relative_to(root):
        raise ValueError("Ruta fuera del repositorio de descripción")
    return path

def relative(root, value):
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError("Se requiere una ruta relativa al repositorio")
    return inside(root, root / value)

def initial_positions(tree, spec, warnings):
    """Match the training runner's *_hip/thigh/calf_joint convention; allow explicit names."""
    initial = spec.get("initial_joint_angles") or {}
    explicit = spec.get("preview_joint_angles") or {}
    values = {}
    joints = [j for j in tree.findall("joint") if j.get("type") in ACTUATED]
    for joint in joints:
        name = joint.attrib["name"]
        match = re.search(r"_(hip|thigh|calf)_joint$", name)
        value = explicit.get(name, initial.get(match.group(1)) if match else None)
        if value is None:
            warnings.append("Sin posición inicial para " + name + "; se usa cero dentro de límites")
            value = 0
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("Posición inicial no finita: " + name)
        limit = joint.find("limit")
        if joint.get("type") != "continuous" and limit is not None:
            bounded = max(float(limit.get("lower", "-inf")), min(float(limit.get("upper", "inf")), value))
            if bounded != value:
                warnings.append("Posición inicial limitada: " + name)
            value = bounded
        values[name] = value
    return values

class PreviewService:
    def __init__(self, root=ROOT, sources=None):
        self.root = Path(root).resolve()
        self.sources = Path(sources or EnvironmentService(self.root).cpp_sources()).resolve()
        self.store = ConfigStore(self.root)
        self._assets = OrderedDict()
        self._lock = RLock()

    def prepare(self, name):
        spec = self.store.validate(self.store.read("robots", name))
        if not isinstance(spec, dict):
            raise ValueError("El YAML del robot debe ser un mapa")
        repo_name = spec.get("description_repo", "")
        if not isinstance(repo_name, str) or not SAFE.fullmatch(repo_name) or repo_name in {".", ".."}:
            raise ValueError("description_repo inválido")
        repo = relative(self.sources, repo_name)
        if not repo.is_dir():
            raise ValueError("No está instalado el repositorio de descripción: " + repo_name)
        source = relative(repo, spec.get("xacro") or spec.get("urdf"))
        if not source.is_file():
            raise ValueError("No existe la descripción: " + str(source.relative_to(repo)))
        packages = {}
        for package, directory in (spec.get("mesh_packages") or {}).items():
            if not SAFE.fullmatch(package):
                raise ValueError("Nombre de paquete inválido")
            packages[package] = relative(repo, directory)
        if spec.get("xacro"):
            package = spec.get("xacro_package", "soberano_description")
            if not SAFE.fullmatch(package):
                raise ValueError("xacro_package inválido")
            packages.setdefault(package, source.parent.parent)
            # The trusted canonical Xacro is expanded by the same helper as training.
            for file in source.parent.glob("*.xacro"):
                inside(repo, file)
            urdf = xacro_urdf({**spec, "name": name}, self.sources)
            base = source.parent.parent
        else:
            urdf, base = source, source.parent
            if spec.get("xacro_package"):
                packages.setdefault(spec["xacro_package"], base)
        tree = ET.parse(urdf).getroot()
        if tree.tag != "robot":
            raise ValueError("Descripción URDF inválida")
        warnings, missing, assets = [], set(), {}
        inspected = set()
        joints = initial_positions(tree, spec, warnings)
        masses = [float(m.get("value")) for m in tree.findall("./link/inertial/mass")]
        mass = sum(masses) if masses else None
        if mass is not None and (not math.isfinite(mass) or mass <= 0):
            mass = None

        def resolve(uri, directory):
            if uri.startswith("package://"):
                pkg, sep, path = uri[10:].partition("/")
                if not sep or pkg not in packages:
                    raise ValueError("Paquete no configurado: " + pkg)
                result = relative(packages[pkg], unquote(path))
            else:
                parsed = urlsplit(uri)
                if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment:
                    raise ValueError("Solo se permiten recursos locales relativos")
                path = Path(unquote(parsed.path))
                if path.is_absolute():
                    raise ValueError("Ruta absoluta no permitida")
                result = inside(repo, directory / path)
            return inside(repo, result)

        def register(path, extensions):
            path = inside(repo, path)
            if path.suffix.lower() not in extensions or not path.is_file():
                raise ValueError("Recurso ausente o formato no soportado")
            key = path.relative_to(repo).as_posix()
            assets[key] = path
            return "package://preview/" + quote(key, safe="/")

        def dependencies(path):
            if path in inspected:
                return
            inspected.add(path)
            refs = []
            if path.suffix.lower() == ".dae":
                try:
                    dae = ET.parse(path).getroot()
                    refs = [e.text.strip() for e in dae.findall(".//{*}library_images/{*}image/{*}init_from")
                            if e.text and e.text.strip()]
                except (OSError, ET.ParseError):
                    warnings.append("No se pudieron inspeccionar las texturas de " + path.name)
            elif path.suffix.lower() in {".gltf", ".glb"}:
                try:
                    if path.suffix.lower() == ".glb":
                        with path.open("rb") as stream:
                            header = stream.read(20)
                            size, kind = struct.unpack("<II", header[12:20])
                            if kind != 0x4E4F534A or size > 20_000_000:
                                raise ValueError("GLB inválido")
                            content = json.loads(stream.read(size))
                    else:
                        content = json.loads(path.read_text())
                    refs = [entry["uri"] for key in ("images", "buffers")
                            for entry in content.get(key, []) if "uri" in entry]
                except (OSError, ValueError, KeyError, struct.error):
                    warnings.append("No se pudieron inspeccionar las dependencias de " + path.name)
            for ref in refs:
                if ref.startswith("data:"):
                    continue
                try:
                    register(resolve(ref, path.parent), TEXTURES)
                except (ValueError, OSError):
                    missing.add(ref)

        def rewrite_mesh(node):
            mesh = node.find("./geometry/mesh")
            if mesh is None:
                return True
            uri = mesh.get("filename", "")
            try:
                path = resolve(uri, base)
                mesh.set("filename", register(path, MESHES))
                dependencies(path)
                return True
            except (ValueError, OSError):
                missing.add(uri)
                return False

        # Keep visual and collision origins, transforms and scales untouched.
        visual = copy.deepcopy(tree)
        collisions = copy.deepcopy(tree)
        for link in collisions.findall("link"):
            for element in list(link.findall("visual")):
                link.remove(element)
            for element in list(link.findall("collision")):
                geom = copy.deepcopy(element)
                geom.tag = "visual"
                if rewrite_mesh(geom):
                    link.append(geom)
                link.remove(element)
        for link, proxy in zip(visual.findall("link"), collisions.findall("link")):
            fallback = False
            for element in list(link.findall("visual")):
                if not rewrite_mesh(element):
                    link.remove(element)
                    fallback = True
            if fallback:
                for element in proxy.findall("visual"):
                    link.append(copy.deepcopy(element))
            for element in list(link.findall("collision")):
                link.remove(element)
        for model in (visual, collisions):
            for material in model.findall(".//material"):
                for texture in list(material.findall("texture")):
                    uri = texture.get("filename", "")
                    try:
                        texture.set("filename", register(resolve(uri, base), TEXTURES))
                    except (ValueError, OSError):
                        missing.add(uri)
                        material.remove(texture)

        # Content identity changes with YAML, expanded URDF or resource mtimes.
        payload = {"name": str(spec.get("name", name)), "joints": joints, "mass": mass,
                   "visual": ET.tostring(visual, encoding="unicode"),
                   "collisions": ET.tostring(collisions, encoding="unicode"),
                   "warnings": warnings, "missing": sorted(missing)}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode())
        for key, path in sorted(assets.items()):
            stat = path.stat()
            digest.update(f"{key}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        token = digest.hexdigest()[:32]
        with self._lock:
            self._assets[token] = (repo, assets)
            self._assets.move_to_end(token)
            while len(self._assets) > 64:
                self._assets.popitem(last=False)
        payload["asset_base"] = f"{PREFIX}/assets/{token}/"
        return payload

    def asset(self, token, key):
        with self._lock:
            record = self._assets.get(token)
            if record is None or key not in record[1]:
                raise FileNotFoundError(key)
            repo, files = record
            path = files[key]
        if inside(repo, path) != path or not path.is_file():
            raise FileNotFoundError(key)
        return path

def register_routes():
    from nicegui import app
    from fastapi import HTTPException
    from fastapi.responses import FileResponse, JSONResponse
    from .viewer_vendor import vendor_root
    service = PreviewService()
    static = Path(__file__).parent / "static" / "robot_viewer"
    app.add_static_files(PREFIX + "/static", str(static))

    @app.get(PREFIX + "/manifest/{name}")
    def manifest(name: str):
        try:
            return JSONResponse(service.prepare(name), headers={"Cache-Control": "no-store"})
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)

    @app.get(PREFIX + "/assets/{token}/{key:path}")
    def asset(token: str, key: str):
        try:
            path = service.asset(token, key)
            return FileResponse(path, headers={"Cache-Control": "private, max-age=86400",
                                               "X-Content-Type-Options": "nosniff"})
        except (ValueError, OSError):
            raise HTTPException(404)

    @app.get(PREFIX + "/vendor/{key:path}")
    def vendor(key: str):
        root = vendor_root()
        try:
            if not key.startswith(("three/build/", "three/examples/jsm/", "urdf-loader/src/")):
                raise ValueError("Unsupported module")
            path = relative(root, key)
            if path.suffix not in {".js", ".mjs"} or not path.is_file():
                raise ValueError("Missing viewer dependency")
            return FileResponse(path, media_type="text/javascript",
                                headers={"Cache-Control": "private, max-age=86400"})
        except (ValueError, OSError):
            raise HTTPException(404)

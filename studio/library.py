"""Reusable asset library.

assets/
  characters/<name>/<name>.blend + asset.json + preview.png
  props/<name>/...
  sets/<name>/...

save() writes one self-contained .blend per asset (it opens on its own in Blender, already lit)
and marks its collection for Blender's Asset Browser. load() drops the same asset, rig, fur and
expressions included, into any film.
"""
import datetime
import json

import bpy

from .core import ROOT, log

LIB = ROOT / "assets"
KINDS = {"characters": "CH_", "props": "PR_", "sets": "SE_"}


def folder(kind, name):
    return LIB / kind / name


def find(name):
    for kind in KINDS:
        p = folder(kind, name) / "asset.json"
        if p.exists():
            return kind, json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"No asset called '{name}'. Available: {', '.join(sorted(names()))}")


def names():
    return {p.parent.name: p.parent.parent.name for p in LIB.glob("*/*/asset.json")}


def save(kind, name, coll, **meta):
    """Save the current file as the asset's .blend and record what it offers."""
    d = folder(kind, name)
    d.mkdir(parents=True, exist_ok=True)
    coll.name = KINDS[kind] + name
    coll.asset_mark()
    coll.asset_data.description = meta.get("about", "")
    coll.asset_data.author = "3D Cartoon Studio"
    for tag in meta.get("tags", []):
        coll.asset_data.tags.new(tag, skip_if_exists=True)
    for lib in ("texts",):
        for x in list(getattr(bpy.data, lib)):
            getattr(bpy.data, lib).remove(x)
    if kind == "characters":
        from .actor import open_eyes
        open_eyes(coll, name)
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    path = d / f"{name}.blend"
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    info = dict(name=name, kind=kind, collection=coll.name, file=path.name,
                updated=datetime.date.today().isoformat(), **meta)
    f, new = d / "asset.json", json.dumps(info, ensure_ascii=False, indent=2)
    if not f.exists() or json.loads(f.read_text(encoding="utf-8")) | {"updated": 0} != json.loads(new) | {"updated": 0}:
        f.write_text(new, encoding="utf-8")                               # modelled again and nothing new: the file stays as it is, so that a later `git pull` goes through
    log(f"saved asset {kind}/{name} ({path.stat().st_size / 1e6:.1f} MB)")
    return path


def load(name, scene=None, link=False):
    """Bring an asset into the current file. Returns (collection, info)."""
    kind, info = find(name)
    path = folder(kind, name) / info["file"]
    with bpy.data.libraries.load(str(path), link=link) as (src, dst):
        if info["collection"] not in src.collections:
            raise RuntimeError(f"{path} has no collection {info['collection']}")
        dst.collections = [info["collection"]]
        if info.get("world"):
            dst.worlds = [info["world"]]
    coll = dst.collections[0]
    if info.get("world"):
        (scene or bpy.context.scene).world = dst.worlds[0]
    (scene or bpy.context.scene).collection.children.link(coll)
    if coll.asset_data:
        coll.asset_clear()
    log(f"loaded {kind}/{name}")
    return coll, info

"""Labeled skill files (BRIEF section 4, rule 4): a JSON header line, then the 4,840-byte skill
block exactly as the firmware keeps it at 0x3000.

Two independent refusals guard a mismatch:
  1. the host (`load`) refuses before anything reaches the machine: wrong format or version,
     another computer build (build id / ELF), another world bank, another world, another name,
     a header that disagrees with the block, or a block whose sha256 differs;
  2. the firmware (`load_skill(name, world_id)`) re-checks magic, version, build id, bank hash,
     checksum, name and world on the block the host staged at 0x4400, and refuses in text.
verify_ref.py tests both layers, including blocks that skip the host check.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mirror as M
import worlds as WL

FORMAT = "dreamputer-e3-skill"
FORMAT_VERSION = 1


class SkillMismatch(Exception):
    pass


def header_for(block: bytes, name: str, world: WL.World, build: dict) -> dict:
    k = M.Skill.from_bytes(block)
    return {"format": FORMAT, "format_version": FORMAT_VERSION, "name": name,
            "world_id": world.wid, "world_sha256": WL.world_hash(world),
            "target": "QwenPU RV32IM+Zba (chipformer ref.py / compiled chip layers)",
            "build_id": build["build_id"], "elf_sha256": build["sha256"],
            "bank_hash": build["bank_hash"], "skill_version": k.version,
            "budget": k.budget, "dreams": k.dreams, "seed": k.seed,
            "bytes": len(block), "block_sha256": hashlib.sha256(block).hexdigest(),
            "credit": "runs on QwenPU/Qwenputer by Divyansh Agrawal (MIT)"}


def save(path: str | Path, block: bytes, name: str, world: WL.World, build: dict) -> dict:
    k = M.Skill.from_bytes(block)
    if k.magic != M.SKILL_MAGIC or k.world_id != world.wid:
        raise SkillMismatch("block holds no skill for this world")
    if k.name_hash != M.name_hash(name):
        raise SkillMismatch("block was not saved under this name (call save_skill first)")
    h = header_for(block, name, world, build)
    Path(path).write_bytes(json.dumps(h, sort_keys=True).encode() + b"\n" + block)
    return h


def read(path: str | Path) -> tuple[dict, bytes]:
    raw = Path(path).read_bytes()
    nl = raw.index(b"\n")
    return json.loads(raw[:nl]), raw[nl + 1:]


def load(path: str | Path, name: str, world: WL.World, build: dict) -> bytes:
    """The block, after every host-side check; raises SkillMismatch otherwise."""
    h, block = read(path)
    checks = [
        (h.get("format") == FORMAT, "not a Dreamputer E3 skill file"),
        (h.get("format_version") == FORMAT_VERSION, f"format version {h.get('format_version')}"),
        (h.get("build_id") == build["build_id"] and h.get("elf_sha256") == build["sha256"],
         f"made by computer build {h.get('build_id')}, this is {build['build_id']}"),
        (h.get("bank_hash") == build["bank_hash"], "made with another world bank"),
        (h.get("name") == name, f"file holds skill {h.get('name')!r}, not {name!r}"),
        (h.get("world_id") == world.wid and h.get("world_sha256") == WL.world_hash(world),
         f"skill is for world {h.get('world_id')}, not {world.wid}"),
        (len(block) == M.SKILL_BYTES and hashlib.sha256(block).hexdigest() == h.get("block_sha256"),
         "block does not match its header (corrupted)"),
    ]
    for ok, why in checks:
        if not ok:
            raise SkillMismatch(why)
    k = M.Skill.from_bytes(block)
    if k.world_id != world.wid or k.build_id != int(build["build_id"], 16):
        raise SkillMismatch("block's own label disagrees with the header")
    return block

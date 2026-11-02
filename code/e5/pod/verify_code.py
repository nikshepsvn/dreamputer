"""Check that the code on the pod is exactly the git tree of the commit in COMMIT.

The host uploads `git archive HEAD code/e5` plus `git ls-tree -r HEAD code/e5` (TREE). Each
file's git blob id, sha1("blob <len>\\0" + bytes), is recomputed here and compared, so a pod
job runs only on committed code. Exits 1 on any difference.

  python -I code/e5/pod/verify_code.py TREE
"""
import hashlib
import sys
from pathlib import Path


def blob_id(p: Path) -> str:
    b = p.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def main() -> None:
    bad, n = [], 0
    for line in Path(sys.argv[1]).read_text().splitlines():
        meta, path = line.split("\t", 1)
        mode, kind, sha = meta.split()
        if kind != "blob":
            continue
        n += 1
        p = Path(path)
        if not p.exists() or blob_id(p) != sha:
            bad.append(path)
    print(f"verify_code: {n} files, {len(bad)} differ" + (f": {bad}" if bad else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

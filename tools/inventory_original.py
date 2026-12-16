"""Create a LOCAL inventory of explicitly selected research source files.

Never executes, edits, copies, uploads or commits research files. The manifest
itself may reveal sensitive filenames or hashes: keep it private and review it.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ALLOWED={".py",".r",".sh",".m",".jl",".ipynb"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("files",nargs="+",help="Explicit relative source filenames; no recursive scan")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    root=a.root.expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("root must be a directory")
    dest=a.output.expanduser().resolve()
    # Prevent saving the potentially sensitive manifest anywhere inside a Git worktree.
    if any((d/".git").exists() for d in [dest.parent,*dest.parent.parents]):
        raise ValueError("choose a private destination outside Git worktrees")
    if dest.suffix.lower()!=".json":
        raise ValueError("manifest must be a JSON file")
    rows=[]
    for item in sorted(set(a.files)):
        relative=Path(item)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("use explicit paths relative to root")
        source=(root/relative).resolve(strict=True)
        if not source.is_relative_to(root) or not source.is_file() or source.suffix.lower() not in ALLOWED:
            raise ValueError("not an allowed source file inside root")
        h=hashlib.sha256()
        size=0
        with source.open("rb") as f:
            for chunk in iter(lambda:f.read(1024*1024),b""):
                size+=len(chunk);h.update(chunk)
        rows.append({"relative_path":str(source.relative_to(root)),"bytes":size,"sha256":h.hexdigest(),
                     "release_status":"UNREVIEWED_DO_NOT_PUBLISH"})
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("x",encoding="utf-8") as f:
        json.dump({"purpose":"private source inventory only","python":sys.version,"files":rows},f,indent=2)
        f.write("\n")
    print(f"Inventory created: {len(rows)} source files. Keep private.")


if __name__=="__main__":
    main()

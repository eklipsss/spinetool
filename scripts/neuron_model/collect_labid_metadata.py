"""Collect only the acquisition metadata of the LabID source stacks into a small folder for transfer to another machine.

    python scripts/neuron_model/collect_labid_metadata.py --labid-root datasets/labid --out data/interim/neuron-model/labid_metadata_transfer

For every group (default Ab, Wt, Ab+9009, Wt+9009) copies ``<group>/<sources>/<N>/MetaData/`` (Leica ``*_Properties.xml`` etc.,
~100 KB per image) into ``<out>/<group>/<sources>/<N>/MetaData/`` with the same folder names, without the ``*.tif`` stacks.
``<sources>`` is the group's ``Исходники`` folder whatever its letter case. On the target machine merge ``<out>/<group>/<sources>``
into the group folder next to ``output/``; ``labid_acquisition_metadata.py`` (chain AL, step AL4) reads only these files.
An existing ``--out`` is not overwritten. Prints per group the number of images and of images without MetaData.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = "исходники"


def sources_dir(group_dir: Path):
    for p in group_dir.iterdir():
        if p.is_dir() and p.name.casefold() == SOURCE_DIR:
            return p
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labid-root", type=Path, default=REPO_ROOT / "datasets/labid")
    ap.add_argument("--groups", nargs="+", default=["Ab", "Wt", "Ab+9009", "Wt+9009"])
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data/interim/neuron-model/labid_metadata_transfer")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists: choose another --out")
    total_files = total_bytes = 0
    for group in args.groups:
        src_root = sources_dir(args.labid_root / group) if (args.labid_root / group).is_dir() else None
        if src_root is None:
            print(f"{group}: no source folder ({SOURCE_DIR}) in {args.labid_root / group}")
            continue
        images = sorted((p for p in src_root.iterdir() if p.is_dir()), key=lambda p: (len(p.name), p.name))
        missing = []
        for img in images:
            meta = img / "MetaData"
            if not meta.is_dir():
                missing.append(img.name)
                continue
            dst = args.out / group / src_root.name / img.name / "MetaData"
            shutil.copytree(meta, dst)
            files = [f for f in dst.rglob("*") if f.is_file()]
            total_files += len(files)
            total_bytes += sum(f.stat().st_size for f in files)
        n_xml = len(list((args.out / group).rglob("*_Properties.xml"))) if (args.out / group).exists() else 0
        print(f"{group}: {len(images)} images, {len(images) - len(missing)} with MetaData ({n_xml} Properties.xml)"
              + (f"; without MetaData: {', '.join(missing)}" if missing else ""))
    print(f"-> {args.out} ({total_files} files, {total_bytes / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

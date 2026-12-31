import sys
from pathlib import Path

import numpy as np
import yaml

from src.utility import ROOT, list_meshes

from .preview import save_preview
from .render import render

PROJECT = ROOT.parent


def main(limit=None):
    cfg = yaml.safe_load((PROJECT / "config" / "config.yaml").read_text())["render"]
    out_root = PROJECT / cfg["out_dir"]

    train_paths, test_paths = list_meshes(ROOT)
    paths = (train_paths + test_paths)[:limit]

    for i, path in enumerate(paths, 1):
        out_dir = out_root / Path(path).stem
        out_dir.mkdir(parents=True, exist_ok=True)

        data = render(path, cfg)
        np.savez_compressed(out_dir / "views.npz", **data)
        save_preview(data, out_dir / "preview.png")

        print(f"[{i}/{len(paths)}] {out_dir.name}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)

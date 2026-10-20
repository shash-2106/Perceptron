#!/usr/bin/env python3
"""
Packages the preprocessed IDD-AW dataset into a lightweight, high-performance zip archive.
Resizes PNGs to 640x640 JPEG for rapid cloud training on Google Colab (from 19GB down to ~120MB).
"""

import os
import shutil
import zipfile
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

def process_img(args):
    in_path, out_path = args
    try:
        with Image.open(in_path) as im:
            im = im.convert("RGB")
            im_resized = im.resize((640, 640), Image.Resampling.BILINEAR)
            im_resized.save(out_path, format="JPEG", quality=85, optimize=True)
        return True
    except Exception as e:
        print(f"Error processing {in_path}: {e}")
        return False

def main():
    src_dir = Path("data/processed/idd_aw")
    export_dir = Path("data/export_iddaw")
    out_zip = Path("iddaw_yolo.zip")

    print("=" * 60)
    print(" Exporting Optimized 640x640 YOLO Package for Google Colab")
    print("=" * 60)

    # 1. Setup directories
    for split in ["train", "val"]:
        (export_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (export_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    # 2. Copy YOLO label files
    print("Copying normalized label files...")
    for split in ["train", "val"]:
        lbl_files = list((src_dir / "labels" / split).glob("*.txt"))
        for f in lbl_files:
            shutil.copy2(f, export_dir / "labels" / split / f.name)
        print(f"  [✓] {split}: {len(lbl_files)} label files copied.")

    # 3. Queue image resizing tasks
    tasks = []
    for split in ["train", "val"]:
        img_files = sorted(list((src_dir / "images" / split).glob("*.png")))
        for f in img_files:
            out_f = export_dir / "images" / split / (f.stem + ".jpg")
            tasks.append((f, out_f))

    print(f"\nResizing {len(tasks)} images to 640x640 JPEG using 8 threads...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(process_img, tasks))

    print(f"  [✓] Successfully converted: {sum(results)} / {len(tasks)} images.")

    # 4. Zip into iddaw_yolo.zip
    print(f"\nCompressing into {out_zip}...")
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zipf:
        for root, _, files in os.walk(export_dir):
            for file in files:
                full_p = Path(root) / file
                rel_p = Path("data/processed/idd_aw") / full_p.relative_to(export_dir)
                zipf.write(full_p, arcname=str(rel_p))

    # Cleanup temporary staging dir
    shutil.rmtree(export_dir)

    size_mb = out_zip.stat().st_size / (1024 * 1024)
    print("=" * 60)
    print(f"[✓] Package Ready: {out_zip} ({size_mb:.1f} MB)")
    print("=" * 60)

if __name__ == "__main__":
    main()

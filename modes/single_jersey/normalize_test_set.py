#!/usr/bin/env python3
"""Normalize the jersey-number test set into a deterministic ImageFolder layout.

Source layout: <label>/<arbitrary-name>.<jpg|png>
Output layout: <out>/<label>/<label>__<index>.<ext> plus labels.txt and
manifest.csv. Image bytes are copied unchanged so quantization/accuracy
comparisons are not affected by re-encoding.
"""
import csv
import os
import shutil
import sys

from PIL import Image

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_source")
OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "test_normalized")
OUTPUT_UPPER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "test")
# The jersey model consumes the upper body; keep the top 60% of each
# full-body crop at the original resolution (no resize).
UPPER_BODY_RATIO = 0.6
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def label_space():
    labels = ["-1"]
    labels += [str(i) for i in range(100)]
    labels += [f"{i:02d}" for i in range(10)]
    return labels


def main():
    if not os.path.isdir(SOURCE):
        print(f"missing source: {SOURCE}", file=sys.stderr)
        return 1
    for path in (OUTPUT, OUTPUT_UPPER):
        if os.path.exists(path):
            shutil.rmtree(path)
        os.makedirs(path)

    labels = label_space()
    with open(os.path.join(OUTPUT, "labels.txt"), "w", encoding="utf-8") as out:
        out.write("\n".join(labels) + "\n")

    manifest = []
    missing = [label for label in labels
               if not os.path.isdir(os.path.join(SOURCE, label))]
    extras = sorted(name for name in os.listdir(SOURCE)
                    if os.path.isdir(os.path.join(SOURCE, name))
                    and name not in labels)

    for label in labels:
        src_dir = os.path.join(SOURCE, label)
        if not os.path.isdir(src_dir):
            continue
        dst_dir = os.path.join(OUTPUT, label)
        os.makedirs(dst_dir)
        files = sorted(name for name in os.listdir(src_dir)
                       if os.path.splitext(name)[1].lower() in IMAGE_EXTS
                       and os.path.isfile(os.path.join(src_dir, name)))
        for index, name in enumerate(files):
            src = os.path.join(src_dir, name)
            ext = os.path.splitext(name)[1].lower()
            if ext == ".jpeg":
                ext = ".jpg"
            dst_name = f"{label}__{index:03d}{ext}"
            dst = os.path.join(dst_dir, dst_name)
            with Image.open(src) as image:
                width, height = image.size
                mode = image.mode
                image.verify()
            shutil.copyfile(src, dst)
            # Keep only the upper body at the original resolution; the NPU
            # backend performs its own letterbox to 128x128.
            dst_upper_dir = os.path.join(OUTPUT_UPPER, label)
            os.makedirs(dst_upper_dir, exist_ok=True)
            with Image.open(src) as image:
                rgb = image.convert("RGB")
                crop_height = max(1, int(round(rgb.height * UPPER_BODY_RATIO)))
                upper = rgb.crop((0, 0, rgb.width, crop_height))
                upper.save(
                    os.path.join(dst_upper_dir,
                                 f"{label}__{index:03d}.png"))
            manifest.append({
                "label": label,
                "file": os.path.join(label, dst_name),
                "source": os.path.relpath(src, SOURCE),
                "width": width,
                "height": height,
                "mode": mode,
                "format": ext.lstrip("."),
            })

    with open(os.path.join(OUTPUT, "manifest.csv"), "w", newline="",
              encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=[
            "label", "file", "source", "width", "height", "mode", "format"])
        writer.writeheader()
        writer.writerows(manifest)

    counts = {}
    for row in manifest:
        counts[row["label"]] = counts.get(row["label"], 0) + 1
    with open(os.path.join(OUTPUT, "normalization_report.txt"), "w",
              encoding="utf-8") as out:
        out.write(f"source: {SOURCE}\n")
        out.write(f"output: {OUTPUT}\n")
        out.write(f"output_test: {OUTPUT_UPPER} (top "
                  f"{int(UPPER_BODY_RATIO * 100)}% of each crop, no resize)\n")
        out.write(f"classes: {len(counts)} / {len(labels)}\n")
        out.write(f"images: {len(manifest)}\n")
        out.write(f"missing classes: {', '.join(missing) if missing else '-'}\n")
        out.write(f"unknown class dirs: {', '.join(extras) if extras else '-'}\n")
        out.write("images per class:\n")
        for label in labels:
            if label in counts:
                out.write(f"  {label}: {counts[label]}\n")

    print(f"normalized {len(manifest)} images, {len(counts)} classes")
    print(f"upper-body variant: {OUTPUT_UPPER} (top 60%, no resize)")
    print(f"missing: {missing}")
    print(f"unknown dirs: {extras}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

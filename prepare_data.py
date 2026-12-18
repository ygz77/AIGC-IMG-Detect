"""课程数据检查与分层分组划分。运行 python prepare_data.py，依赖 Pillow。"""
import argparse
import csv
import hashlib
import io
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
from project_paths import COURSE, SAMPLE
SEED = 42
PARTS = ("train", "val")


def read_csv(path, labeled):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != (["id", "label"] if labeled else ["id"]):
            raise ValueError(f"{path}: 表头错误")
        for row in reader:
            key = row["id"]
            if None in row or not re.fullmatch(r"[a-zA-Z0-9_-]+", key or "") or key in rows:
                raise ValueError(f"{path}:{reader.line_num} 非法行或重复 id {key}")
            if labeled and row["label"] not in ("0", "1"):
                raise ValueError(f"{path}:{reader.line_num} 标签错误")
            rows[key] = row.get("label")
    if not rows:
        raise ValueError(f"{path} 为空")
    return rows


def pixel_hash(path):
    data = path.read_bytes()
    with Image.open(io.BytesIO(data), formats=["PNG"]) as im:
        if im.size != (32, 32) or im.mode != "RGB" or data[24:26] != bytes([8, 2]):
            raise ValueError("要求 32×32 8-bit RGB PNG")
        im.verify()
    with Image.open(io.BytesIO(data)) as im:
        return hashlib.sha256(im.tobytes()).hexdigest()


def inspect_images(directory, rows, errors):
    groups = defaultdict(list)
    for i, key in enumerate(rows, 1):
        if i % 5000 == 0:
            print(f"检查 {directory.name}: {i}/{len(rows)}", flush=True)
        path = directory / "images" / (key + ".png")
        try:
            groups[pixel_hash(path)].append(key)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            errors.append([str(path), str(exc)])
    return groups


def partition(rows, groups):
    rng = random.Random(SEED)
    assignments = {}
    for label in ("0", "1"):
        batches = [ids for ids in groups.values() if rows[ids[0]] == label]
        rng.shuffle(batches)
        # 先安排大组，再用单张图片补足各类别配额。
        batches.sort(key=len, reverse=True)
        n = sum(map(len, batches))
        # 保留原 8:1:1 的分配顺序，将第 1、3 份合并为训练集。
        # 直接改为两份随机分配会改变已有验证集的图片。
        remaining = [round(n * .8), round(n * .1)]
        remaining.append(n - sum(remaining))
        for ids in batches:
            i = max(range(3), key=remaining.__getitem__)
            remaining[i] -= len(ids)
            for key in ids:
                assignments[key] = "val" if i == 1 else "train"
    return assignments


def export_folders(source, rows, assignments):
    base = ROOT / "Dataset"
    for part in PARTS:
        (base / part / "images").mkdir(parents=True, exist_ok=True)

    def copy_image(key):
        name = key + ".png"
        target = base / assignments[key] / "images" / name
        data = (source / "images" / name).read_bytes()
        try:
            with target.open("xb") as f:
                f.write(data)
        except FileExistsError:
            if target.read_bytes() != data:
                raise ValueError(f"已有文件内容不同：{target}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, _ in enumerate(pool.map(copy_image, rows), 1):
            if i % 10000 == 0:
                print(f"复制图片: {i}/{len(rows)}", flush=True)
    for part in PARTS:
        folder = base / part
        keys = [k for k in rows if assignments[k] == part]
        if {p.name for p in (folder / "images").glob("*.png")} != {k + ".png" for k in keys}:
            raise ValueError(f"{folder} 图片与划分不一致")
        with (folder / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "label"])
            writer.writerows((k, rows[k]) for k in keys)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=COURSE / "train")
    parser.add_argument("--test", type=Path, default=COURSE / "test")
    parser.add_argument("--sample", type=Path, default=SAMPLE)
    args = parser.parse_args()
    train = read_csv(args.train / "metadata.csv", True)
    test = read_csv(args.test / "metadata.csv", False)
    sample = read_csv(args.sample, True)
    if sample.keys() != test.keys() or len(train) != 100000 or len(test) != 20000:
        raise ValueError("样本数量与课程 README 不符或样例与测试 id 不匹配")

    errors = []
    groups = inspect_images(args.train, train, errors)
    official = inspect_images(args.test, test, errors)
    conflicts = [ids for ids in groups.values() if len({train[k] for k in ids}) > 1]
    report = dict(seed=SEED, train_labels=Counter(train.values()), test_size=len(test),
                  sample_order_matches=list(sample) == list(test), bad_images=errors,
                  conflicting_groups=conflicts)
    for name, index in (("train", groups), ("test", official)):
        report[name + "_duplicate_groups"] = [ids for ids in index.values() if len(ids) > 1]

    out = ROOT / "splits"
    out.mkdir(exist_ok=True)
    audit = out / "audit.json"
    if errors or conflicts:
        audit.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        raise ValueError(f"坏图 {len(errors)}，冲突组 {len(conflicts)}，请核查 {audit}")

    save_split(args.train, train, groups, report)


def save_split(source, train, groups, report):
    out = ROOT / "splits"
    audit = out / "audit.json"
    assignments = partition(train, groups)
    export_folders(source, train, assignments)
    report["split_labels"] = {
        part: Counter(train[k] for k, v in assignments.items() if v == part)
        for part in PARTS
    }
    with (out / "split.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label", "split"])
        writer.writerows((k, label, assignments[k]) for k, label in train.items())
    audit.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report["split_labels"])


if __name__ == "__main__":
    main()

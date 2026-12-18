"""使用三个基模型和已保存的六维双视图融合参数直接生成 Kaggle CSV。"""
import json
import argparse
import csv
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

from dataset import read_rgb
from device import select_device
from model import MODELS

from project_paths import ROOT, COURSE, sample_path


def read_ids(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != columns:
            raise ValueError(f"{path}: expected columns {columns}")
        ids = [row["id"] for row in reader]
    if not ids or not all(ids) or len(ids) != len(set(ids)):
        raise ValueError(f"{path}: empty or duplicate IDs")
    return ids


def load_model(path, device, name="efficientnet_b0"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = yaml.safe_load(checkpoint["config_yaml"])
    if cfg["model"]["name"] != name:
        raise ValueError(f"{path} 与指定模型 {name} 不匹配")
    # 整个网络均来自课程 checkpoint，无需另行下载 ImageNet 权重。
    cfg["model"]["pretrained"] = False
    setup = MODELS[name](cfg)
    setup.model.load_state_dict(checkpoint["model"], strict=True)
    print(f"{name} | {device} | epoch {checkpoint['epoch']} | val acc {checkpoint['val_acc']:.4%}", flush=True)
    return setup.model.to(device).eval(), setup.eval_transform


def batches(ids, folder, transform, size, workers, cache=None, suffix=".png"):
    def decode(key):
        return transform(cache[key] if cache is not None else read_rgb(folder / (key + suffix)))

    # 有限预取，保持模板顺序，避免一次把所有放大后的图片放进内存。
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for start in range(0, len(ids), size):
            pending.append([pool.submit(decode, key) for key in ids[start:start + size]])
            if len(pending) >= 3:
                yield torch.stack([task.result() for task in pending.popleft()])
        while pending:
            yield torch.stack([task.result() for task in pending.popleft()])


@torch.inference_mode()
def predict_dual_view(ids, folder, args, device):
    # 训练融合器时的列顺序为 B0、Conv、Small，每个模型按原图、水平翻转排列。
    names = ("efficientnet_b0", "convnext_tiny", "vit_small")
    params = json.loads((args.fusion / "023loss.json").read_text(encoding="utf8"))
    weights = torch.tensor(params["coef"], dtype=torch.float64)
    if params["models"] != ["B0", "Conv", "Small"] or weights.shape != (2 * len(names),):
        raise ValueError("需要 B0、ConvNeXt、ViT-Small 的六个双视图融合系数")
    score = torch.full((len(ids),), params["bias"], dtype=torch.float64)
    for i, name in enumerate(names):
        model, transform = load_model(args.fusion / f"{name}_best.pt", device, name)
        transform(read_rgb(folder / (ids[0] + ".png")))
        offset = 0
        with tqdm(total=len(ids), desc=name, unit="img", mininterval=5) as bar:
            for x in batches(ids, folder, transform, args.batch_size, args.workers):
                x = x.to(device)
                logits = model(torch.cat([x, x.flip(3)]))
                delta = (logits[:, 1] - logits[:, 0]).reshape(2, -1).cpu().double()
                score[offset:offset+len(x)] += weights[2*i:2*i+2] @ delta
                offset += len(x)
                bar.update(len(x))
        del model
    if not torch.isfinite(score).all():
        raise ValueError("Non-finite fusion scores")
    return (score > 0).long()


@torch.inference_mode()
def predict_single(ids, folder, args, device):
    path = args.checkpoint or args.fusion / f"{args.model}_best.pt"
    model, transform = load_model(path, device, args.model)
    transform(read_rgb(folder / (ids[0] + ".png")))
    result = []
    for x in tqdm(batches(ids, folder, transform, args.batch_size, args.workers),
                  total=(len(ids) + args.batch_size - 1) // args.batch_size):
        logits = model(x.to(device))
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite logits")
        result.append(logits.argmax(1).cpu())
    return torch.cat(result)


def predict(args):
    ids = read_ids(sample_path(args.course), ["id", "label"])
    test = args.course / "test"
    if set(ids) != set(read_ids(test / "metadata.csv", ["id"])):
        raise ValueError("模板与官方测试集 ID 不一致")
    if args.fusion and args.fusion.resolve() in args.output.resolve().parents:
        raise ValueError("不能覆盖融合模型目录")
    if args.output.suffix.lower() != ".csv" or args.output.resolve() in {
        sample_path(args.course).resolve(), (test / "metadata.csv").resolve()
    }:
        raise ValueError("Choose a separate CSV output path")
    device = select_device(args.device)
    torch.set_num_threads(4 if device.type == "cpu" else 1)
    infer = predict_single if args.model else predict_dual_view
    labels = infer(ids, test / "images", args, device).tolist()
    if len(labels) != len(ids) or not set(labels) <= {0, 1}:
        raise ValueError("预测数量或标签错误")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    tmp = args.output.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label"])
        writer.writerows(zip(ids, labels))
    tmp.replace(args.output)
    print(args.output, Counter(labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--model", choices=list(MODELS), help="Single model, original images only")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--fusion", type=Path)
    parser.add_argument("--course", type=Path, default=COURSE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 1:
        parser.error("batch-size 和 workers 必须为正整数")
    with args.config.open(encoding="utf-8-sig") as f:
        config = yaml.safe_load(f)
    args.device = config["device"]
    if args.checkpoint and not args.model:
        parser.error("--checkpoint requires --model")
    args.fusion = args.fusion or ROOT / config["prediction_fusion"]
    args.output = args.output or ROOT / (f"{args.model}.csv" if args.model else "regenerated.csv")
    predict(args)


if __name__ == "__main__":
    main()

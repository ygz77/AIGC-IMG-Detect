"""直接运行即按 config.yaml 开始完整训练。"""
import argparse
import codecs
import os
import platform
import random
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Ascend ARM images need sklearn's OpenMP runtime loaded before torch_npu.
if platform.machine() == "aarch64" and __name__ in ("__main__", "__mp_main__"):
    import sklearn

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from engine import ROOT, fit
from device import select_device
from model import MODELS


def select_config(config, name):
    """合并公共设置和当前模型参数，兼容日志中的单模型配置。"""
    if "models" not in config:
        if name and name != config["model"]["name"]:
            raise ValueError("所选模型与单模型配置不一致")
        return config

    name = name or config["active_model"]
    if name not in config["models"]:
        raise ValueError(f"config.yaml 中没有 {name} 的参数区")
    profile = config["models"][name]
    if not profile:
        raise ValueError(f"{name} 是预留位置，尚未配置或接入训练")
    return {
        "device": config.get("device", "auto"),
        "model": {**profile["model"], "name": name},
        "training": {**config["common"]["training"], **profile["training"]},
        "optimizer": profile["optimizer"].copy(),
        "data": {**config["common"]["data"], **profile["data"]},
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    # VS Code 交互窗口会在内核进程的参数中附带连接文件。
    if argv is None and ("ipykernel" in sys.modules or Path(sys.argv[0]).stem == "ipykernel_launcher"):
        parser.add_argument("-f", "--f", dest="kernel_file", help=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--model", choices=list(MODELS))
    parser.add_argument("--npu-index", type=int, default=0)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args(argv)
    vars(args).pop("kernel_file", None)
    with args.config.open(encoding="utf-8-sig") as f:
        cfg = yaml.safe_load(f)

    try:
        cfg = select_config(cfg, args.model)
    except (KeyError, ValueError) as exc:
        parser.error(f"配置错误：{exc}")
    args.model = cfg["model"]["name"]
    if args.model not in MODELS:
        parser.error(f"{args.model} 仅预留了参数，尚未接入训练。当前可用：{', '.join(MODELS)}")
    training = cfg["training"]
    fields = {"batch_size", "epochs", "workers", "seed", "patience", "amp", "warmup"}
    optional = {"cosine_min_lr", "label_smoothing"}
    if args.model == "vit_small":
        optional.update({"monitor", "pin_memory"})
    invalid = (set(training) ^ fields) - optional
    if invalid:
        parser.error(f"请检查 training 配置项 {invalid}")
    if not 0 <= training.get("label_smoothing", 0.0) < 1:
        parser.error("label_smoothing 应在 [0, 1) 范围内")
    if training.get("cosine_min_lr") is not None:
        if not 0 <= training["cosine_min_lr"] <= float(cfg["optimizer"]["lr"]):
            parser.error("cosine_min_lr 应在 0 和 lr 之间")
    for key in ("batch_size", "epochs", "workers"):
        if getattr(args, key) is not None:
            training[key] = getattr(args, key)
    for key in fields - {"amp"}:
        minimum = 1 if key in ("batch_size", "epochs") else 0
        if type(training[key]) is not int or training[key] < minimum:
            parser.error(f"training.{key} 必须为不小于 {minimum} 的整数")
    if type(training["amp"]) is not bool or training["warmup"] >= training["epochs"]:
        parser.error("amp 必须为 true 或 false，warmup 必须小于 epochs")
    args.label_smoothing = 0.0
    args.cosine_min_lr = None
    args.pin_memory = False
    args.monitor = "accuracy"
    vars(args).update(training)
    if args.monitor not in ("accuracy", "real_f1") or type(args.pin_memory) is not bool:
        parser.error("monitor 应为 accuracy 或 real_f1，pin_memory 应为 true 或 false")
    args.config = str(args.config)
    return args, cfg


def train_one(args, cfg, run=None):
    device = select_device(cfg.get("device", "auto"), getattr(args, "npu_index", 0))
    random.seed(args.seed)
    np.random.seed(args.seed % 2**32)
    torch.manual_seed(args.seed)
    setup = MODELS[args.model](cfg)
    model = setup.model.to(device)
    optimizer = setup.optimizer(model.parameters())
    print(args.model, device, sum(p.numel() for p in model.parameters()), "parameters")
    run = run or "train_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_dir = ROOT / "logs" / args.model / run
    print("TensorBoard:", log_dir, flush=True)
    with SummaryWriter(str(log_dir), flush_secs=5) as tb:
        with (log_dir / "config.yaml").open("w", encoding="utf8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        return fit(args, setup, optimizer, device, tb)


def run_from_kernel():
    """Run the file on disk without inheriting a notebook's cached project modules."""
    kernel = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    kernel.add_argument("-f", "--f")
    _, cli = kernel.parse_known_args()
    command = [sys.executable, "-u", str(ROOT / "train.py"), *cli]
    print("Starting fresh Python process:", command, flush=True)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    env = dict(os.environ, AIGC_TRAIN_CHILD="1", PYTHONIOENCODING="utf-8")
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          start_new_session=os.name == "posix") as child:
        try:
            while True:
                chunk = child.stdout.read1(8192)
                if not chunk:
                    break
                sys.stdout.write(decoder.decode(chunk))
                sys.stdout.flush()
            code = child.wait()
        except BaseException:
            if child.poll() is None:
                if os.name == "posix":
                    os.killpg(child.pid, signal.SIGTERM)
                else:
                    child.terminate()
            raise
        if code:
            raise subprocess.CalledProcessError(code, command)


def main():
    if os.environ.get("AIGC_TRAIN_CHILD") != "1" and (
        "ipykernel" in sys.modules or Path(sys.argv[0]).stem == "ipykernel_launcher"
    ):
        return run_from_kernel()
    args, cfg = parse_args()
    train_one(args, cfg)


if __name__ == "__main__":
    main()

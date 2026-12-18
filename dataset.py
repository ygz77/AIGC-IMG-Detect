import csv
from project_paths import DATASET

import cv2
import numpy as np
from torch.utils.data import Dataset



def read_rgb(path):
    # 用 pathlib 打开 Windows 中文路径，OpenCV 负责解码和通道转换。
    encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    bgr = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED) if encoded.size else None
    if bgr is None or bgr.shape != (32, 32, 3) or bgr.dtype != np.uint8:
        raise ValueError(f"需要 32×32 的 8 位三通道图片：{path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class CourseImages(Dataset):
    def __init__(self, part, transform):
        self.folder = DATASET / part
        with (self.folder / "metadata.csv").open(encoding="utf-8-sig") as f:
            self.rows = [(r["id"], int(r["label"])) for r in csv.DictReader(f)]
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        key, y = self.rows[index]
        image = read_rgb(self.folder / "images" / (key + ".png"))
        return self.transform(image), y

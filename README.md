# 提交结果
利用原模型 checkpoints/b0_convnext_vit_small复现提交结果

    python predict.py --fusion checkpoints/b0_convnext_vit_small --output submission.csv

生成的项目根目录的 submission.csv 是正式提交文件。模型权重保存在 checkpoints/b0_convnext_vit_small 下。
测试图片位于 Dataset/AIGC-IMG/test/images，提交模板为 Dataset/sample_submission.csv。

-------------------------------------------------------
## 从训练开始复现

以下命令均在项目根目录执行。已有 Dataset/train 和 Dataset/val 时跳过数据划分。若从原始数据开始，将训练数据放入 Dataset/AIGC-IMG/train，测试数据放入 Dataset/AIGC-IMG/test，两个目录下均需 images 和 metadata.csv，然后运行 python prepare_data.py。该脚本按像素分组生成 9:1 划分。

    python train.py --model efficientnet_b0
    python train.py --model convnext_tiny
    python train.py --model vit_small

首次训练需要联网下载预训练权重。config.yaml 中 ViT-Small 的本机批大小为 8，复用服务器批大小可追加 --batch-size 128。原始训练参数以 logs 下各次训练的 config.yaml 为准。早期 B0 训练发生在合并内部测试集之前，当前 9:1 划分重训与原始训练有差异。训练的随机性及硬件差异也可能影响结果。

各模型的日志保存在 logs/模型名/运行名，含配置、逐轮 CSV 和 TensorBoard 事件。执行 python dashboard.py 后打开 http://127.0.0.1:6006 。每次训练在 checkpoints/模型名/运行名 保存最佳权重。两个卷积模型按验证准确率选取，ViT-Small 按真实类 F1 选取。

## 单模型预测

    python predict.py --model efficientnet_b0
    python predict.py --model convnext_tiny
    python predict.py --model vit_small

默认使用随附权重和原图，输出对应模型名的 CSV。可追加 --checkpoint 指定本次训练得到的最佳 pt 文件。

## 用新训练的模型重新拟合

### 1. 准备三个最佳检查点

在项目根目录新建 `checkpoints/retrained/`。从各模型的 `checkpoints/<模型名>/<运行名>/` 中复制本次训练保存的最佳权重，保留原文件名。三个文件放在同一层目录下。

    checkpoints/retrained/
    ├── efficientnet_b0_best.pt
    ├── convnext_tiny_best.pt
    └── vit_small_best.pt

### 2. 在验证集上拟合融合器

    python fit_pair.py checkpoints/retrained

脚本读取 `Dataset/val/metadata.csv` 中的标签和 `Dataset/val/images/` 中的图片，固定三个基模型的权重。每个模型分别对原图和水平翻转图计算生成类与真实类的 logit 差值，按 B0、ConvNeXt、ViT 的顺序组成六维特征，每个模型的原图分数在前。

逻辑回归使用 `C=0.01`，拟合得到的六个系数和偏置保存在 `checkpoints/retrained/023loss.json`。如果该文件已经存在，脚本会停止以防覆盖。更换任一基模型后，请将三个权重复制到新目录并重新拟合。

### 3. 生成测试集预测文件

    python predict.py --fusion checkpoints/retrained --output retrained.csv

预测时保持相同的特征顺序。融合分数大于 0 时输出 1（生成），否则输出 0（真实）。结果按 `Dataset/sample_submission.csv` 的 ID 顺序写入项目根目录的 `retrained.csv`，不会覆盖原提交文件。
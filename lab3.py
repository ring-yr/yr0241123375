"""实验三 全连接网络与卷积神经网络分类
姓名：________  学号：________  班级：________  日期：________
补全带编号的 TODO，保留编号注释。运行方法见对应实验说明。
"""
import ast
import os
import re
import sys
import warnings
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from lab_utils import arguments, start, standardize, tensor_loader, fit

import matplotlib
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


class IrisMLP(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        # TODO L3-01：构建 4→hidden→3 的网络，中间使用 ReLU
        self.fc1 = nn.Linear(4, hidden)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden, 3)
        # END TODO L3-01

    def forward(self, x):
        # TODO L3-02：返回三分类 logits，形状 [B,3]
        return self.fc2(self.relu(self.fc1(x)))
        # END TODO L3-02


class SmallCNN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # TODO L3-03：创建 channels→16 的 3×3 卷积，padding=1
        self.conv1 = nn.Conv2d(channels, 16, kernel_size=3, padding=1)
        # END TODO L3-03
        # TODO L3-04：创建 16→32 的 3×3 卷积，padding=1
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        # END TODO L3-04
        self.pool = nn.MaxPool2d(2)
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))
        # TODO L3-05：创建展平后 32×4×4 到 10 类的线性层
        self.fc = nn.Linear(32 * 4 * 4, 10)
        # END TODO L3-05

    def forward(self, x):
        # TODO L3-06：两次执行卷积、ReLU、2×2 最大池化
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        # END TODO L3-06
        # TODO L3-07：自适应池化后保留批次维展平，并输出 logits
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)
        # END TODO L3-07


def iris_loaders(args):
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    data = load_iris()
    x = torch.tensor(data.data, dtype=torch.float32)
    y = torch.tensor(data.target, dtype=torch.long)
    a, rest = train_test_split(list(range(150)), test_size=.4,
                               stratify=data.target, random_state=args.seed)
    b, c = train_test_split(rest, test_size=.5,
                            stratify=data.target[rest], random_state=args.seed)
    train_x, val_x, test_x = standardize(x[a], x[b], x[c])
    return (tensor_loader(train_x, y[a], args.batch_size, True, args.seed),
            tensor_loader(val_x, y[b], args.batch_size),
            tensor_loader(test_x, y[c], args.batch_size))


def image_loaders(args):
    from torchvision import datasets, transforms
    channels, size = (1, 28) if args.dataset == "mnist" else (3, 32)
    # TODO L3-08：转为张量，再用各通道 mean=0.5、std=0.5 做固定归一化
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5] * channels, [0.5] * channels),
    ])
    # END TODO L3-08
    if args.smoke:
        # 只检验形状和训练链路，不下载数据；结果不能当成真实数据集性能。
        train = datasets.FakeData(64, (channels, size, size), 10, transform, random_offset=0)
        val = datasets.FakeData(32, (channels, size, size), 10, transform, random_offset=1000)
        test = datasets.FakeData(32, (channels, size, size), 10, transform, random_offset=2000)
    else:
        cls = datasets.MNIST if args.dataset == "mnist" else datasets.CIFAR10
        full = cls(args.data_root, train=True, download=args.download, transform=transform)
        test = cls(args.data_root, train=False, download=args.download, transform=transform)
        ids = torch.randperm(len(full), generator=torch.Generator().manual_seed(args.seed))
        nval = 5000
        val = Subset(full, ids[:nval].tolist())
        train_ids = ids[nval:]
        if args.train_limit:
            train_ids = train_ids[:args.train_limit]
        train = Subset(full, train_ids.tolist())
    g = torch.Generator().manual_seed(args.seed)
    return (DataLoader(train, args.batch_size, shuffle=True, generator=g, num_workers=0),
            DataLoader(val, args.batch_size, num_workers=0),
            DataLoader(test, args.batch_size, num_workers=0))


class Tee:
    """同时输出到控制台并缓存文本，用于解析每个 epoch 日志"""
    def __init__(self, stream):
        self.stream = stream
        self.buffer = []

    def write(self, data):
        self.stream.write(data)
        self.buffer.append(data)

    def flush(self):
        self.stream.flush()


def unique_out_path(base):
    """生成不冲突的输出目录，防止 FileExistsError"""
    if not os.path.exists(base):
        return base
    i = 1
    while os.path.exists(f"{base}_{i}"):
        i += 1
    return f"{base}_{i}"


def parse_epoch_records(text):
    records = []
    matches = re.findall(r"\{[^{}]*'epoch'[^{}]*\}", text, flags=re.S)
    for m in matches:
        try:
            records.append(ast.literal_eval(m))
        except Exception:
            pass
    records.sort(key=lambda d: d.get("epoch", 0))
    return records


def save_curves(log_text, out_dir, metrics=None):
    os.makedirs(out_dir, exist_ok=True)
    records = parse_epoch_records(log_text)

    epochs = []
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    for r in records:
        epochs.append(r.get("epoch", len(epochs) + 1))
        if "train_loss" in r:
            train_losses.append(r["train_loss"])
        if "val_loss" in r:
            val_losses.append(r["val_loss"])
        for k, v in r.items():
            if "train" in k and "acc" in k.lower() and v is not None:
                train_accs.append(v)
                break
        for k, v in r.items():
            if "val" in k and "acc" in k.lower() and v is not None:
                val_accs.append(v)
                break

    saved = []

    # 损失曲线
    if train_losses or val_losses:
        fig, ax = plt.subplots(figsize=(8, 5))
        if train_losses:
            ax.plot(epochs[:len(train_losses)], train_losses, label="Train Loss", marker="o")
        if val_losses:
            ax.plot(epochs[:len(val_losses)], val_losses, label="Val Loss", marker="s")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Classification Loss Curve")
        ax.legend()
        ax.grid(True, alpha=0.3)
        p = os.path.join(out_dir, "loss_curve.png")
        fig.savefig(p, dpi=150, bbox_inches="tight")
        saved.append(p)

    # 准确率曲线
    if train_accs or val_accs:
        fig, ax = plt.subplots(figsize=(8, 5))
        if train_accs:
            ax.plot(epochs[:len(train_accs)], train_accs, label="Train Accuracy", marker="o")
        if val_accs:
            ax.plot(epochs[:len(val_accs)], val_accs, label="Val Accuracy", marker="s")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_title("Classification Accuracy Curve")
        ax.legend()
        ax.grid(True, alpha=0.3)
        p = os.path.join(out_dir, "accuracy_curve.png")
        fig.savefig(p, dpi=150, bbox_inches="tight")
        saved.append(p)

    if saved:
        print("\n图像已保存：")
        for p in saved:
            print(" -", os.path.abspath(p))

        # 避免 IDLE 下 Agg 后端弹窗警告
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*non-interactive.*")
            try:
                backend = matplotlib.get_backend().lower()
                if backend not in ("agg", "pdf", "ps", "svg"):
                    plt.show()
            except Exception:
                pass
        plt.close("all")


def main():
    parser = arguments(3, 5)
    parser.set_defaults(lr=.001)
    parser.add_argument("--dataset", choices=["iris", "mnist", "cifar10"], default="iris")
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--train-limit", type=int, default=5000, help="图像训练集上限；0 表示全部")
    args = parser.parse_args()
    if args.hidden < 1 or args.train_limit < 0:
        parser.error("hidden 必须为正数；train-limit 不能为负")
    if args.smoke:
        args.epochs = 1

    # 自动避免输出目录冲突
    if not getattr(args, "out", None) or os.path.exists(args.out):
        base = getattr(args, "out", None) or f"outputs/lab3_{args.dataset}"
        args.out = unique_out_path(base)

    out, device = start(args)
    if args.dataset == "iris":
        loaders = iris_loaders(args)
        model = IrisMLP(args.hidden).to(device)
    else:
        loaders = image_loaders(args)
        model = SmallCNN(1 if args.dataset == "mnist" else 3).to(device)

    # TODO L3-09：选择接收多分类 logits 和整数标签的损失函数
    criterion = nn.CrossEntropyLoss()
    # END TODO L3-09

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    tee = Tee(sys.stdout)
    sys.stdout = tee
    try:
        metrics = fit(model, *loaders, criterion, optimizer, args, out, device)
    finally:
        sys.stdout = tee.stream

    print(metrics)

    # 自动保存曲线
    save_curves("".join(tee.buffer), out, metrics)


if __name__ == "__main__":
    main()

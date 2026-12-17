"""实验二 多元线性回归与逻辑回归
姓名：________  学号：________  班级：________  日期：________
补全带编号的 TODO，保留编号注释。运行方法见对应实验说明。
"""
import ast
import os
import re
import sys
import time
import torch
from torch import nn

import matplotlib
try:
    matplotlib.use("TkAgg", force=True)
except Exception:
    pass
import matplotlib.pyplot as plt

from lab_utils import arguments, start, standardize, tensor_loader, fit

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


class RegressionModel(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO L2-01
        self.linear = nn.Linear(3, 1)
        # END TODO L2-01

    def forward(self, x):
        # TODO L2-02
        return self.linear(x).squeeze(-1)
        # END TODO L2-02


class LogisticModel(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO L2-03
        self.linear = nn.Linear(3, 1)
        # END TODO L2-03

    def forward(self, x):
        # TODO L2-04
        return self.linear(x).squeeze(-1)
        # END TODO L2-04


def train_step(model, x, y, optimizer, criterion):
    # TODO L2-05
    optimizer.zero_grad()
    pred = model(x)
    loss = criterion(pred, y)
    # END TODO L2-05
    # TODO L2-06
    loss.backward()
    optimizer.step()
    # END TODO L2-06
    return loss.item()


class Tee:
    def __init__(self, stream):
        self.stream = stream
        self.buffer = []

    def write(self, data):
        self.stream.write(data)
        self.buffer.append(data)

    def flush(self):
        self.stream.flush()


def unique_out_path(base="outputs/lab2_baseline"):
    """生成一个尚不存在的目录名，避免 start(args) 报 FileExistsError"""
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


def collect_test_predictions(model, loader, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            out = model(xb).detach().cpu()
            ys.append(yb.detach().cpu())
            ps.append(out)
    return torch.cat(ys).numpy().reshape(-1), torch.cat(ps).numpy().reshape(-1)


def generate_plots(log_text, out_dir, task, model, test_loader, device):
    os.makedirs(out_dir, exist_ok=True)
    records = parse_epoch_records(log_text)

    epochs, train_losses, val_losses = [], [], []
    train_accs, val_accs = [], []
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
            ax.plot(epochs[:len(train_losses)], train_losses, label="Train Loss")
        if val_losses:
            ax.plot(epochs[:len(val_losses)], val_losses, label="Val Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(f"{task} Loss Curve")
        ax.legend()
        ax.grid(True, alpha=0.3)
        p = os.path.join(out_dir, "loss_curve.png")
        fig.savefig(p, dpi=150, bbox_inches="tight")
        saved.append(p)

    # 准确率曲线
    if task == "binary" and (train_accs or val_accs):
        fig, ax = plt.subplots(figsize=(8, 5))
        if train_accs:
            ax.plot(epochs[:len(train_accs)], train_accs, label="Train Accuracy")
        if val_accs:
            ax.plot(epochs[:len(val_accs)], val_accs, label="Val Accuracy")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_title("Binary Accuracy Curve")
        ax.legend()
        ax.grid(True, alpha=0.3)
        p = os.path.join(out_dir, "accuracy_curve.png")
        fig.savefig(p, dpi=150, bbox_inches="tight")
        saved.append(p)

    # 测试集预测图
    y_true, y_pred = collect_test_predictions(model, test_loader, device)
    fig, ax = plt.subplots(figsize=(7, 5))
    if task == "regression":
        ax.scatter(y_true, y_pred, alpha=0.6)
        lo = min(y_true.min(), y_pred.min())
        hi = max(y_true.max(), y_pred.max())
        ax.plot([lo, hi], [lo, hi], "r--", label="Ideal")
        ax.set_xlabel("True y")
        ax.set_ylabel("Predicted y")
        ax.set_title("Regression Test Prediction")
        ax.legend()
        ax.grid(True, alpha=0.3)
        p = os.path.join(out_dir, "prediction_scatter.png")
    else:
        probs = torch.sigmoid(torch.tensor(y_pred)).numpy()
        ax.hist(probs[y_true == 0], bins=20, alpha=0.6, density=True, label="Class 0")
        ax.hist(probs[y_true == 1], bins=20, alpha=0.6, density=True, label="Class 1")
        ax.set_xlabel("Predicted Probability")
        ax.set_ylabel("Density")
        ax.set_title("Binary Test Probability Hist")
        ax.legend()
        ax.grid(True, alpha=0.3)
        p = os.path.join(out_dir, "prediction_prob_hist.png")

    fig.savefig(p, dpi=150, bbox_inches="tight")
    saved.append(p)

    print("\n图像已保存：")
    for s in saved:
        print(" -", os.path.abspath(s))

    plt.show()
    plt.close("all")


def main():
    parser = arguments(2, 30)
    parser.add_argument("--task", choices=["regression", "binary"], default="regression")
    args = parser.parse_args()

    # 自动生成不冲突的输出目录（未手动传 --out 时）
    if not getattr(args, "out", None) or os.path.exists(args.out):
        base = getattr(args, "out", None) or f"outputs/lab2_{args.task}"
        args.out = unique_out_path(base)

    if args.smoke:
        args.epochs = 2

    out, device = start(args)

    x = torch.randn(1000, 3) * torch.tensor([1., 5., .2])
    if args.task == "regression":
        y = x @ torch.tensor([2., -.5, 4.]) + 1 + .2 * torch.randn(1000)
        model = RegressionModel().to(device)
        # TODO L2-07
        criterion = nn.MSELoss()
        # END TODO L2-07
    else:
        y = (x @ torch.tensor([1.5, -.4, 3.]) + .8 * torch.randn(1000) > 0).float()
        model = LogisticModel().to(device)
        # TODO L2-08
        criterion = nn.BCEWithLogitsLoss()
        # END TODO L2-08

    indices = torch.randperm(1000)
    a, b, c = indices[:600], indices[600:800], indices[800:]
    train_x, val_x, test_x = standardize(x[a], x[b], x[c])
    if args.smoke:
        train_x, a = train_x[:64], a[:64]

    train = tensor_loader(train_x, y[a], args.batch_size, True, args.seed)
    val = tensor_loader(val_x, y[b], args.batch_size)
    test = tensor_loader(test_x, y[c], args.batch_size)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)

    tee = Tee(sys.stdout)
    sys.stdout = tee
    try:
        metrics = fit(model, train, val, test, criterion, optimizer, args, out, device,
                      task=args.task, step=train_step)
    finally:
        sys.stdout = tee.stream

    print(metrics)
    generate_plots("".join(tee.buffer), out, args.task, model, test, device)


if __name__ == "__main__":
    main()

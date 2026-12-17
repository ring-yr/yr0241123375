"""实验四 RNN 与 LSTM 字符级文本生成
姓名：________  学号：________  班级：________  日期：________
补全带编号的 TODO，保留编号注释。运行方法见对应实验说明。
"""
from pathlib import Path
import ast
import math
import re
import sys
import torch
from torch import nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

from lab_utils import arguments, start, tensor_loader, fit, write_json


def windows(ids, seq_len):
    xs, ys = [], []
    for i in range(0, len(ids) - seq_len, seq_len):
        # TODO L4-01：输入取连续 seq_len 个字符，目标整体右移一位
        xs.append(ids[i:i + seq_len])
        ys.append(ids[i + 1:i + seq_len + 1])
        # END TODO L4-01
    if not xs:
        raise ValueError("序列过短，请减小 seq-len 或增加语料")
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


class CharModel(nn.Module):
    def __init__(self, vocab_size, hidden, layers, kind):
        super().__init__()
        # TODO L4-02：将字符编号映射成 32 维向量
        self.embed = nn.Embedding(vocab_size, 32)
        # END TODO L4-02
        if kind == "rnn":
            # TODO L4-03：构建 nn.RNN，输入 32 维，指定 hidden、layers 和 batch_first
            self.rnn = nn.RNN(32, hidden, num_layers=layers, batch_first=True)
            # END TODO L4-03
        else:
            # TODO L4-04：构建参数对应的 nn.LSTM
        # END TODO L4-02
        if kind == "rnn":
            # TODO L4-03：构建 nn.RNN，输入 32 维，指定 hidden、layers 和 batch_first
            self.rnn = nn.RNN(32, hidden, num_layers=layers, batch_first=True)
            # END TODO L4-03
        else:
            # TODO L4-04：构建参数对应的 nn.LSTM
            self.rnn = nn.LSTM(32, hidden, num_layers=layers, batch_first=True)
            # END TODO L4-04
            self.rnn = nn.LSTM(32, hidden, num_layers=layers, batch_first=True)
            # END TODO L4-04
        # TODO L4-05：将 hidden 维输出投影到词表大小
        self.fc = nn.Linear(hidden, vocab_size)
        # END TODO L4-05

    def tokens(self, ids, state=None):
        # TODO L4-06：嵌入后送入循环层，返回每步 logits [B,T,V] 和新状态
        x = self.embed(ids)
        out, state = self.rnn(x, state)
        logits = self.fc(out)
        return logits, state
        # END TODO L4-06

    def forward(self, ids):
        logits, _ = self.tokens(ids)
        # TODO L4-07：变为交叉熵要求的 [B,V,T]
        return logits.transpose(1, 2)
        # END TODO L4-07


def train_step(model, x, y, optimizer, criterion):
    optimizer.zero_grad()
    # TODO L4-08：计算所有时间步的交叉熵并反向传播
    logits = model(x)          # [B, V, T]
    loss = criterion(logits, y)  # y: [B, T]
    loss.backward()
    # END TODO L4-08
    # TODO L4-09：在更新前将梯度范数裁剪到 1.0
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    # END TODO L4-09
    optimizer.step()
    return loss.item()


@torch.no_grad()
def generate(model, prompt, stoi, itos, length, temperature, device):
    model.eval()
    ids = torch.tensor([[stoi.get(c, 0) for c in prompt]], device=device)
    state, result = None, prompt
    for _ in range(length):
        logits, state = model.tokens(ids, state)
        # TODO L4-10：取末时间步 logits，按 temperature 缩放并 softmax 后抽样
        last_logits = logits[:, -1, :] / temperature
        probs = torch.softmax(last_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        result += itos[next_id.item()]
        ids = next_id
        # END TODO L4-10
    return result


class Tee:
    def __init__(self, stream):
        self.stream = stream
        self.buffer = []

    def write(self, data):
        self.stream.write(data)
        self.buffer.append(data)

    def flush(self):
        self.stream.flush()


def unique_out_path(base):
    if not Path(base).exists():
        return str(base)
    i = 1
    while Path(f"{base}_{i}").exists():
        i += 1
    return f"{base}_{i}"


def save_loss_curve(log_text, out_dir):
    records = []
    for m in re.findall(r"\{[^{}]*'epoch'[^{}]*\}", log_text, flags=re.S):
        try:
            records.append(ast.literal_eval(m))
        except Exception:
            pass
    if not records:
        return
    records.sort(key=lambda d: d.get("epoch", 0))

    epochs = [r.get("epoch", i + 1) for i, r in enumerate(records)]
    train_losses = [r.get("train_loss") for r in records]
    val_losses = [r.get("val_loss") for r in records]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, label="Train Loss", marker="o")
    ax.plot(epochs, val_losses, label="Val Loss", marker="s")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("RNN/LSTM Language Model Loss Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "loss_curve.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n图像已保存：\n - {path.resolve()}")


def main():
    parser = arguments(4, 10)
    parser.set_defaults(lr=.003)
    parser.add_argument("--model", choices=["rnn", "lstm"], default="lstm")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=.8)
    parser.add_argument("--prompt", default="今天")
    parser.add_argument("--corpus", default=str(Path(__file__).with_name("corpus.txt")))
    args = parser.parse_args()
    if min(args.hidden, args.layers, args.seq_len, args.temperature) <= 0 or not args.prompt:
        parser.error("hidden、layers、seq-len、temperature 必须为正，prompt 不能为空")
    if args.smoke:
        args.epochs = 1

    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        default_text = (
            "今天天气晴朗，微风轻轻吹过校园的树梢。\n"
            "我们沿着湖边慢慢散步，讨论着今天学到的知识。\n"
            "远处的钟声响起，提醒大家按时回到教室继续学习。\n"
            "阳光照在书页上，时间仿佛也变得安静而温柔。\n"
            "傍晚时分，天边的云彩被夕阳染成了金黄色。\n"
        ) * 20
        corpus_path.write_text(default_text, encoding="utf-8")
        print(f"未找到语料文件，已自动生成默认语料：{corpus_path}")

    # 自动避开已有输出目录
    default_out = getattr(args, "out", None) or "outputs/lab4_baseline"
    args.out = unique_out_path(default_out)

    out, device = start(args)

    lines = corpus_path.read_text(encoding="utf-8").splitlines(keepends=True)
    n = len(lines)
    parts = [
        "".join(lines[:int(.7 * n)]),
        "".join(lines[int(.7 * n):int(.85 * n)]),
        "".join(lines[int(.85 * n):]),
    ]
    itos = ["<unk>"] + sorted(set(parts[0]))
    stoi = {c: i for i, c in enumerate(itos)}
    write_json(out / "vocab.json", itos)

    loaders = []
    for i, text in enumerate(parts):
        x, y = windows([stoi.get(c, 0) for c in text], args.seq_len)
        if args.smoke:
            x, y = x[:32], y[:32]
        loaders.append(tensor_loader(x, y, args.batch_size, i == 0, args.seed))

    model = CharModel(len(itos), args.hidden, args.layers, args.model).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    tee = Tee(sys.stdout)
    sys.stdout = tee
    try:
        metrics = fit(
            model, *loaders, criterion, optimizer, args, out, device,
            task="sequence", step=train_step
        )
    finally:
        sys.stdout = tee.stream

    print(metrics)
    save_loss_curve("".join(tee.buffer), out)

    metrics["test_perplexity"] = math.exp(metrics["test_loss"])
    metrics["unknown_rates"] = [
        sum(c not in stoi for c in text) / max(len(text), 1) for text in parts
    ]
    write_json(out / "metrics.json", metrics)

    samples = []
    for j in range(3):
        torch.manual_seed(args.seed + j)
        text = generate(model, args.prompt, stoi, itos, 100, args.temperature, device)
        samples.append(f"样例 {j+1}，采样 seed={args.seed+j}\n{text}")
    (out / "generated.txt").write_text("\n\n".join(samples), encoding="utf-8")
    print(f"\n生成结果已保存：\n - {(out / 'generated.txt').resolve()}")


if __name__ == "__main__":
    main()

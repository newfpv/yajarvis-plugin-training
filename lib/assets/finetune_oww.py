"""Дообучение классификатора openWakeWord с неизменным слоем признаков YaJarvis."""
import math
import os
import random
import struct
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Reader:
    def __init__(self, path, signatures):
        with open(path, "rb") as f:
            self.raw = f.read()
        if self.raw[:4] not in signatures:
            sys.exit(f"Неизвестный формат {path}")
        self.compact = self.raw[:4] == signatures[1]
        self.at = 4

    def dims(self, n):
        dims = struct.unpack_from("<" + "I" * n, self.raw, self.at)
        self.at += n * 4
        return dims

    def tensor(self, *shape, weights=False):
        compact = weights and self.compact
        scale = self.tensor(shape[0], 1) if compact else None
        a = np.frombuffer(self.raw, "<i2" if compact else "<f4", math.prod(shape), self.at)
        self.at += a.nbytes
        t = torch.from_numpy(a.copy())
        if compact:
            t = t.view(shape[0], -1) * scale
        return t.view(shape)


class Features:
    def __init__(self, path, device):
        r = Reader(path, (b"OWW1", b"OWW2"))
        self.floor = r.tensor(1).item()
        self.window = r.tensor(512).to(device)
        self.mel = r.tensor(257, 32).to(device)
        self.layers = []
        if r.dims(1) != (20,):
            sys.exit("Неверная сеть признаков openWakeWord")
        for _ in range(20):
            shape = r.dims(4)
            w = r.tensor(*shape, weights=True)
            b = r.tensor(shape[0])
            self.layers.append((w.to(device), b.to(device)))

    @torch.no_grad()
    def windows(self, samples, seq, context=32000):
        # 80 ms chunks, each with a separate 80 dB floor. As in Oww::embeddings,
        # start with clean state and skip the first four spectrogram frames.
        x = torch.as_tensor(samples, device=self.window.device) * 32768
        x = F.pad(x, (480 + context, 1280))
        frames = x.unfold(0, 1760, 1280).unfold(1, 512, 160)
        spec = torch.fft.rfft(frames * self.window)
        mel = ((spec.abs().square() @ self.mel).clamp_min(self.floor)).log10()
        mel = torch.maximum(mel, mel.amax((1, 2), keepdim=True) - 8) + 2
        h = mel.reshape(-1, 32)[4:].unsqueeze(0).unsqueeze(0)
        # Fully convolutional, one vector of 96 values per eight mel frames.
        for index, (w, b) in enumerate(self.layers, 1):
            h = F.conv2d(h, w, b, padding=(0, w.shape[-1] // 2))
            if index != 20:
                h = F.leaky_relu(h, 0.2).clamp_min(-0.4)
            if index in (3, 7, 11, 15, 19):
                h = F.max_pool2d(h, (1 if index in (7, 15) else 2, 2))
        values = h[0, :, :, 0].T
        if len(values) < seq:
            return None
        return values.unfold(0, seq, 1).transpose(1, 2).reshape(-1, seq * 96)


def train(args, src, device, groups):
    r = Reader(src, (b"OWWH", b"OWH2"))
    seq, emb, hidden = r.dims(3)
    if not (1 <= seq <= 40 and emb == 96 and 1 <= hidden <= 256):
        sys.exit("Неверные размеры классификатора openWakeWord")
    thresholds = r.tensor(10)
    threshold = thresholds[max(1, min(10, args.sens)) - 1].clamp(1e-4, 1 - 1e-4)
    boundary = torch.logit(threshold).item()
    layers = []
    for ni, no in [(seq * emb, hidden), (hidden, hidden), (hidden, 1)]:
        layer = nn.Linear(ni, no)
        with torch.no_grad():
            layer.weight.copy_(r.tensor(no, ni, weights=len(layers) < 2))
            layer.bias.copy_(r.tensor(no))
        layers.append(layer)
    model = nn.Sequential(layers[0], nn.ReLU(), layers[1], nn.ReLU(), layers[2]).to(device)
    features = Features(os.path.join(args.dir, "oww.bin"), device)
    # Cache only the embeddings. Each label refers to an entire clip, so train
    # against the strongest match in the clip, including for false triggers.
    training, validation = [], []
    for group in groups:
        rows = [w for x in group if (w := features.windows(x, seq)) is not None]
        validation.append(rows[::6] if not args.all and len(rows) >= 6 else [])
        training.append([w for i, w in enumerate(rows) if not validation[-1] or i % 6])
    pos, false, bg = training
    if not pos or not (false or bg):
        sys.exit("Нужны подтверждённые обращения и ложные срабатывания или фон")

    @torch.no_grad()
    def report(label):
        scores = [sum(model(x).max().item() >= boundary for x in group) for group in validation]
        if any(validation):
            print(f"{label} на отложенных записях — обращений {scores[0]}/{len(validation[0])}, "
                  f"ложных {sum(scores[1:])}/{sum(map(len, validation[1:]))}")

    report("До")
    ref = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    for step in range(args.steps):
        batch, labels = [], []
        for _ in range(args.batch):
            target = random.random() < 0.5
            negatives = false if false and (not bg or random.random() < 0.75) else bg
            batch.append(random.choice(pos if target else negatives))
            labels.append(float(target))
        logits = model(torch.cat(batch)).flatten().split(list(map(len, batch)))
        peaks = torch.stack([x.max() for x in logits]) - boundary
        loss = F.binary_cross_entropy_with_logits(peaks, torch.tensor(labels, device=device))
        loss += args.keep * sum((p - base).square().sum() for p, base in zip(model.parameters(), ref))
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
    report("После")
    # Write full precision OWWH even when the source used scaled int16.
    out = args.out or os.path.join(args.dir, "wake_new.bin")
    tensors = [thresholds, *model.parameters()]
    if not all(torch.isfinite(t).all() for t in tensors):
        sys.exit("Ошибка обучения — веса модели не сохранены")
    with open(out, "wb") as f:
        f.write(b"OWWH" + struct.pack("<III", seq, emb, hidden))
        for tensor in tensors:
            f.write(tensor.detach().cpu().numpy().astype("<f4").tobytes())
    print(f"Готово — {out}. Загрузите модель под исходным именем фразы и проверьте перед включением.")

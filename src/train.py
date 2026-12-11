import csv
import functools
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.expanduser("~/BeamPilot-data")
MODEL_OUT = os.path.join(ROOT, "models", "lanenet.pt")

EPOCHS = 14
BATCH_SIZE = 48
LEARNING_RATE = 1e-4
VAL_SPLIT = 0.15

MIN_SPEED = 0.0
MIN_BRIGHTNESS = 10
LEAD_FRAMES = 30
SPEED_SCALE = 30.0
SPEED_NOISE = 0.05

RECOVERY_SPEED = True
RECOVERY_PREVIEW = 1.5
RECOVERY_WHEELBASE = 2.7
RECOVERY_MAX_WHEEL = 0.55
RECOVERY_CLIP = (0.01, 0.20)

RECOVERY_CORRECTION = 0.09


print = functools.partial(__builtins__.print
                          if hasattr(__builtins__, "print")
                          else __builtins__["print"], flush=True)


def load():
    path = f"{DATA_DIR}/log.csv"
    if not os.path.exists(path):
        raise SystemExit(f"No recording at {path}. Run: python3 src/beampilot.py record ai")
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("The recording is empty.")
    print(f"Loaded {len(rows)} recorded frames")
    return rows


def build_labels(rows):
    speed = np.array([abs(float(r["wheelspeed"])) for r in rows])

    cams = np.array([r.get("cam", "front") for r in rows])

    offset = np.select([cams == "left", cams == "right"], [-0.9, 0.9], 0.0)

    if RECOVERY_SPEED and "steering" in rows[0]:
        st = np.array([float(r["steering"]) for r in rows])
        look = np.maximum(np.abs(speed), 2.0) * RECOVERY_PREVIEW
        corr = (2.0 * RECOVERY_WHEELBASE * np.abs(offset) / look ** 2
                / RECOVERY_MAX_WHEEL)
        corr = np.clip(corr, *RECOVERY_CLIP) * -np.sign(offset)
        st = st + corr
        side = offset != 0
        print(f"  recovery correction is speed-dependent: "
              f"{np.abs(corr[side]).max():.3f} slowest, "
              f"{np.abs(corr[side]).min():.3f} fastest "
              f"(was a flat 0.180)")
    elif RECOVERY_CORRECTION is not None and "steering" in rows[0]:
        st = np.array([float(r["steering"]) for r in rows])
        st += np.select([cams == "left", cams == "right"],
                        [RECOVERY_CORRECTION, -RECOVERY_CORRECTION], 0.0)
        print(f"  recovery correction rebuilt at {RECOVERY_CORRECTION}")
    else:
        key = "steer_label" if "steer_label" in rows[0] else "steering"
        st = np.array([float(r[key]) for r in rows])

    def lead_avg(seq_all):
        out = np.empty_like(seq_all)
        for name in np.unique(cams):
            m = np.where(cams == name)[0]
            seq = seq_all[m]
            pad = np.concatenate([seq, np.repeat(seq[-1], LEAD_FRAMES)])
            out[m] = np.convolve(pad, np.ones(LEAD_FRAMES) / LEAD_FRAMES,
                                 mode="valid")[:len(seq)]
        return out

    lead = lead_avg(st)
    th = lead_avg(np.array([float(r["throttle"]) for r in rows]))
    br = lead_avg(np.array([float(r["brake"]) for r in rows]))
    if len(np.unique(cams)) > 1:
        print(f"  cameras: {', '.join(np.unique(cams))}")

    usable = speed >= MIN_SPEED
    labels = np.stack([np.clip(lead, -1, 1),
                       np.clip(th, 0, 1),
                       np.clip(br, 0, 1)], axis=1)
    print(f"  {usable.sum()} usable frames")
    print(f"  steering std {labels[usable, 0].std():.3f}, "
          f"{100 * (np.abs(labels[usable, 0]) > 0.05).mean():.0f}% turning")
    print(f"  throttle mean {labels[usable, 1].mean():.2f}   "
          f"brake mean {labels[usable, 2].mean():.3f}   "
          f"{100 * (labels[usable, 2] > 0.05).mean():.0f}% braking")
    print(f"  speed input {speed[usable].mean():.1f} m/s mean, "
          f"{speed[usable].min():.1f} - {speed[usable].max():.1f} range")
    if (speed < 1.0).mean() < 0.01:
        print("  !! Almost no slow frames - it will not learn to stop.")
    if usable.sum() < 5000:
        print("  !! Under 5000 frames. Expect a weak model.")
    return labels, usable, speed


def build_model(torch, nn, torchvision):
    net = torchvision.models.resnet18(
        weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Identity()

    class Driver(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone
            self.speed_fc = nn.Sequential(nn.Linear(1, 32), nn.ReLU())
            self.head = nn.Sequential(
                nn.Dropout(0.3), nn.Linear(512 + 32, 128), nn.ReLU(),
                nn.Linear(128, 3))
            self.register_buffer("mean",
                                 torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std",
                                 torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, x, speed):
            feat = self.backbone((x - self.mean) / self.std)
            spd = self.speed_fc(speed.view(-1, 1) / SPEED_SCALE)
            return self.head(torch.cat([feat, spd], dim=1))

    return Driver(net)


def main():
    try:
        import torch
        import torch.nn as nn
        import torchvision
    except ImportError:
        raise SystemExit(
            "Training needs PyTorch and torchvision:\n"
            "    python3 -m pip install --user torch torchvision")

    rows = load()
    labels, usable, speeds = build_labels(rows)
    idx = np.where(usable)[0]
    if len(idx) < 50:
        raise SystemExit("Not enough usable frames to train on.")

    print("\nLoading images...")
    imgs, targets, spd_in = [], [], []
    for count, i in enumerate(idx):
        img = cv2.imread(f"{DATA_DIR}/frames/{rows[i]['frame']}.jpg")
        if img is None or img.mean() < MIN_BRIGHTNESS:
            continue
        imgs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        targets.append(labels[i])
        spd_in.append(speeds[i])
        if count % 5000 == 0 and count:
            print(f"  {count}/{len(idx)}")

    X = np.stack(imgs)
    y = torch.from_numpy(np.array(targets, np.float32))
    V = torch.from_numpy(np.array(spd_in, np.float32))
    print(f"Loaded {len(X)} images, {X.nbytes / 1e9:.1f} GB")

    cut = int(len(X) * (1 - VAL_SPLIT))
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    Xva = torch.from_numpy(X[cut:].astype(np.float32) / 255.0)
    Xva = Xva.permute(0, 3, 1, 2).to(device)
    yva = y[cut:].to(device)
    Vva = V[cut:].to(device)
    base = [float(((yva[:, k] - yva[:, k].mean()) ** 2).mean()) for k in range(3)]
    print(f"train {cut}   validate {len(Xva)} (held out from the end)")
    print(f"Training on {device}")
    print(f"baselines - steer {base[0]:.4f}  throttle {base[1]:.4f}  "
          f"brake {base[2]:.4f}\n")

    torch.manual_seed(0)
    model = build_model(torch, nn, torchvision).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    best = float("inf")
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = np.random.permutation(cut)
        total = 0.0
        for b in range(0, cut, BATCH_SIZE):
            j = order[b:b + BATCH_SIZE]
            xb = torch.from_numpy(X[j].astype(np.float32) / 255.0)
            xb = xb.permute(0, 3, 1, 2).to(device)
            yb = y[j].to(device)
            vb = V[j].to(device)

            flip = torch.rand(len(xb), device=device) < 0.5
            if flip.any():
                xb, yb = xb.clone(), yb.clone()
                xb[flip] = torch.flip(xb[flip], dims=[3])
                yb[flip, 0] = -yb[flip, 0]
                xb = xb.contiguous()

            if SPEED_NOISE > 0:
                vb = vb * (1.0 + SPEED_NOISE * torch.randn_like(vb))

            opt.zero_grad()
            loss = loss_fn(model(xb, vb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(j)

        model.eval()
        with torch.no_grad():
            per = np.zeros(3)
            for b in range(0, len(Xva), BATCH_SIZE):
                pred = model(Xva[b:b + BATCH_SIZE], Vva[b:b + BATCH_SIZE])
                err = ((pred - yva[b:b + BATCH_SIZE]) ** 2).mean(0)
                per += err.cpu().numpy() * len(pred)
            per /= len(Xva)
            vloss = float((per / np.array(base)).mean())

        mark = ""
        if vloss < best:
            best = vloss
            model.eval().cpu()
            torch.jit.save(
                torch.jit.trace(model, (torch.zeros(1, 3, *X.shape[1:3]),
                                        torch.zeros(1))), MODEL_OUT)
            best_per = per.copy()
            model.to(device)
            mark = "  <- saved"
        print(f"epoch {epoch:2d}/{EPOCHS}  train {total / cut:.5f}  "
              f"steer {100 * (1 - per[0] / base[0]):+3.0f}%  "
              f"throttle {100 * (1 - per[1] / base[1]):+3.0f}%  "
              f"brake {100 * (1 - per[2] / base[2]):+3.0f}%{mark}")

    gain = 100 * (1 - best)
    print(f"\nbest epoch:  steer {100 * (1 - best_per[0] / base[0]):+.0f}%   "
          f"throttle {100 * (1 - best_per[1] / base[1]):+.0f}%   "
          f"brake {100 * (1 - best_per[2] / base[2]):+.0f}%")
    print(f"overall {gain:+.0f}% better than doing nothing")
    if gain > 15:
        print("Good - worth driving.")
    elif gain > 5:
        print("Weak but real. More varied roads would help.")
    else:
        print("!! Learned nothing useful. Record more varied driving.")
    print(f"\nSaved {MODEL_OUT}")
    print("Run 'python3 src/beampilot.py' - it picks the model up automatically.")


if __name__ == "__main__":
    main()

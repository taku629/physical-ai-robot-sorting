#!/usr/bin/env python3
"""AI vision + planar robot-arm sorting demo for Physical AI Advanced 2.

A synthetic camera observes colored objects on a tray. A small MLP trained on
randomized RGB observations classifies object colors; a two-link arm then picks
and places each item in the matching bin. The animation is a kinematic teaching
simulation, not a physics-accurate ROS/Gazebo model.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT, FPS = 1280, 720, 20
WORLD_W, WORLD_H = 900, 500
BASE = np.array([440.0, 260.0])
LINK_1, LINK_2 = 122.0, 105.0
COLORS = {
    0: (222, 76, 72),   # red
    1: (71, 184, 111),  # green
    2: (74, 128, 219),  # blue
}
LABELS = {0: "赤", 1: "緑", 2: "青"}
BIN_POS = {0: (610.0, 150.0), 1: (610.0, 370.0), 2: (610.0, 260.0)}
BIN_SCREEN = {0: (759, 493), 1: (759, 255), 2: (759, 374)}
OBJECT_POS = [
    (325, 165), (285, 235), (350, 270), (315, 360), (390, 205),
    (365, 325), (270, 315), (395, 365), (250, 190),
]
OBJECT_CLASSES = [2, 0, 1, 2, 1, 0, 2, 0, 1]


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


@dataclass
class MLPColorClassifier:
    """Small two-hidden-layer classifier trained on domain-randomized RGB."""
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    w3: np.ndarray
    b3: np.ndarray

    def predict_proba(self, rgb: np.ndarray) -> np.ndarray:
        x = np.asarray(rgb, dtype=np.float32).reshape(-1, 3) / 255.0
        h1 = np.maximum(0.0, x @ self.w1 + self.b1)
        h2 = np.maximum(0.0, h1 @ self.w2 + self.b2)
        return softmax(h2 @ self.w3 + self.b3)


def _synthetic_rgb_data(seed: int, n_per_class: int = 1500) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    prototypes = np.array([COLORS[i] for i in range(3)], dtype=np.float32)
    all_x, all_y = [], []
    for cls, prototype in enumerate(prototypes):
        brightness = rng.uniform(0.58, 1.28, size=(n_per_class, 1))
        channel_gain = rng.normal(1.0, 0.075, size=(n_per_class, 3))
        shadows = rng.normal(0.0, 10.0, size=(n_per_class, 1))
        noise = rng.normal(0.0, 17.0, size=(n_per_class, 3))
        x = np.clip(prototype * brightness * channel_gain + shadows + noise, 0, 255)
        all_x.append(x.astype(np.float32))
        all_y.append(np.full(n_per_class, cls, dtype=np.int64))
    x = np.concatenate(all_x)
    y = np.concatenate(all_y)
    order = rng.permutation(len(y))
    return x[order], y[order]


def train_color_classifier(seed: int = 17, epochs: int = 90) -> tuple[MLPColorClassifier, float]:
    """Train a compact 3→24→16→3 MLP using only synthetic camera-like samples."""
    rng = np.random.default_rng(seed)
    x, y = _synthetic_rgb_data(seed)
    x = x / 255.0
    split = int(len(y) * 0.85)
    x_train, y_train = x[:split], y[:split]
    x_test, y_test = x[split:], y[split:]
    onehot = np.eye(3, dtype=np.float32)[y_train]
    w1 = rng.normal(0, np.sqrt(2 / 3), size=(3, 24)).astype(np.float32)
    b1 = np.zeros(24, np.float32)
    w2 = rng.normal(0, np.sqrt(2 / 24), size=(24, 16)).astype(np.float32)
    b2 = np.zeros(16, np.float32)
    w3 = rng.normal(0, np.sqrt(2 / 16), size=(16, 3)).astype(np.float32)
    b3 = np.zeros(3, np.float32)
    params = [w1, b1, w2, b2, w3, b3]
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    beta1, beta2, lr, step = 0.9, 0.999, 0.018, 0
    batch_size = 192
    for _ in range(epochs):
        order = rng.permutation(len(y_train))
        for start in range(0, len(order), batch_size):
            ix = order[start:start + batch_size]
            xb, yb = x_train[ix], onehot[ix]
            h1 = np.maximum(0, xb @ w1 + b1)
            h2 = np.maximum(0, h1 @ w2 + b2)
            probs = softmax(h2 @ w3 + b3)
            dz3 = (probs - yb) / len(ix)
            dw3, db3 = h2.T @ dz3, dz3.sum(axis=0)
            dh2 = (dz3 @ w3.T) * (h2 > 0)
            dw2, db2 = h1.T @ dh2, dh2.sum(axis=0)
            dh1 = (dh2 @ w2.T) * (h1 > 0)
            dw1, db1 = xb.T @ dh1, dh1.sum(axis=0)
            grads = [dw1, db1, dw2, db2, dw3, db3]
            step += 1
            for i, grad in enumerate(grads):
                first[i] = beta1 * first[i] + (1 - beta1) * grad
                second[i] = beta2 * second[i] + (1 - beta2) * grad * grad
                mhat = first[i] / (1 - beta1 ** step)
                vhat = second[i] / (1 - beta2 ** step)
                params[i] -= lr * mhat / (np.sqrt(vhat) + 1e-8)
    model = MLPColorClassifier(*params)
    accuracy = float(np.mean(np.argmax(model.predict_proba(x_test * 255), axis=1) == y_test))
    return model, accuracy


def camera_frame(objects: list[dict], seed: int = 123) -> np.ndarray:
    """Render a noisy RGB overhead camera frame of currently unplaced objects."""
    rng = np.random.default_rng(seed)
    frame = np.full((WORLD_H, WORLD_W, 3), (205, 211, 216), dtype=np.uint8)
    # Mild spatial illumination gradient and sensor noise approximate a real camera.
    yy, xx = np.mgrid[0:WORLD_H, 0:WORLD_W]
    gradient = (0.035 * (xx - WORLD_W / 2) / WORLD_W + 0.02 * (yy - WORLD_H / 2) / WORLD_H)
    f = np.clip(frame.astype(np.float32) * (1 + gradient[..., None]), 0, 255)
    frame = f.astype(np.uint8)
    for obj in objects:
        x, y = map(int, obj["pos"])
        cv2.circle(frame, (x, WORLD_H - y), 17, COLORS[obj["class"]], -1, lineType=cv2.LINE_AA)
        cv2.circle(frame, (x - 4, WORLD_H - y - 5), 5, (245, 245, 245), -1, lineType=cv2.LINE_AA)
    noise = rng.normal(0, 2.6, frame.shape)
    return np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def detect_and_classify(frame: np.ndarray, model: MLPColorClassifier) -> list[dict]:
    """Segment saturated objects, estimate their centroids, and classify RGB patches."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array([0, 75, 65], np.uint8), np.array([179, 255, 255], np.uint8))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    found = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if not 650 <= area <= 1500:
            continue
        pixels = frame[labels == label]
        rgb = np.median(pixels, axis=0).astype(np.float32)
        prob = model.predict_proba(rgb[None, :])[0]
        cls = int(np.argmax(prob))
        cx, cy = centroids[label]
        found.append({"pos": np.array([cx, WORLD_H - cy], dtype=np.float32),
                      "class": cls, "confidence": float(prob[cls]), "rgb": rgb})
    found.sort(key=lambda row: (row["pos"][0], row["pos"][1]))
    return found


def inverse_kinematics(target: tuple[float, float] | np.ndarray) -> np.ndarray:
    """Analytic IK for a 2-link planar arm; elbow-down branch."""
    dx, dy = np.asarray(target, dtype=float) - BASE
    r2 = dx * dx + dy * dy
    cosine = (r2 - LINK_1**2 - LINK_2**2) / (2 * LINK_1 * LINK_2)
    if cosine < -1 - 1e-8 or cosine > 1 + 1e-8:
        raise ValueError(f"Target outside reachable workspace: {target}")
    cosine = float(np.clip(cosine, -1, 1))
    theta2 = math.acos(cosine)
    theta1 = math.atan2(dy, dx) - math.atan2(LINK_2 * math.sin(theta2), LINK_1 + LINK_2 * math.cos(theta2))
    return np.array([theta1, theta2], dtype=float)


def forward_kinematics(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p0 = BASE.copy()
    p1 = p0 + LINK_1 * np.array([math.cos(q[0]), math.sin(q[0])])
    p2 = p1 + LINK_2 * np.array([math.cos(q[0] + q[1]), math.sin(q[0] + q[1])])
    return p0, p1, p2


def smoothstep(u: float) -> float:
    u = float(np.clip(u, 0, 1))
    return u * u * (3 - 2 * u)


def screen(point: tuple[float, float] | np.ndarray) -> tuple[int, int]:
    x, y = point
    return int(100 + x * 1.08), int(655 - y * 1.08)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJKjp-Regular.otf",
        "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


class SortingDemo:
    def __init__(self, seed: int = 17):
        self.model, self.accuracy = train_color_classifier(seed)
        self.initial_objects = [{"id": i, "pos": np.array(pos, dtype=np.float32), "class": cls}
                                for i, (pos, cls) in enumerate(zip(OBJECT_POS, OBJECT_CLASSES))]
        self.camera = camera_frame(self.initial_objects, seed=seed)
        self.objects = detect_and_classify(self.camera, self.model)
        if len(self.objects) != len(self.initial_objects):
            raise RuntimeError(f"Expected 9 detections, got {len(self.objects)}")
        self.home = inverse_kinematics((520, 260))
        self.picks = [inverse_kinematics(o["pos"]) for o in self.objects]
        self.bins = [inverse_kinematics(BIN_POS[o["class"]]) for o in self.objects]
        self.n_done = len(self.objects)

    def pose_at(self, t: float) -> tuple[np.ndarray, int | None, bool, str]:
        intro = 5.0
        cycle = 5.0
        if t < intro:
            return self.home, None, False, "カメラ準備"
        i = int((t - intro) // cycle)
        if i >= self.n_done:
            return self.home, None, False, "仕分け完了"
        local = (t - intro) - i * cycle
        pick, drop = self.picks[i], self.bins[i]
        if local < 1.25:
            q = self.home + (pick - self.home) * smoothstep(local / 1.25)
            return q, None, False, "対象へ移動"
        if local < 1.55:
            return pick, i, True, "把持"
        if local < 3.15:
            q = pick + (drop - pick) * smoothstep((local - 1.55) / 1.60)
            return q, i, True, "ビンへ搬送"
        if local < 3.45:
            return drop, None, False, "解放"
        if local < 4.55:
            q = drop + (self.home - drop) * smoothstep((local - 3.45) / 1.10)
            return q, None, False, "待機位置へ復帰"
        return self.home, None, False, "次の対象"

    def make_frame(self, t: float, duration: float) -> np.ndarray:
        image = Image.new("RGB", (WIDTH, HEIGHT), (16, 22, 34))
        d = ImageDraw.Draw(image)
        font_title, font, font_small = _font(34, True), _font(23), _font(17)
        d.text((48, 26), "AIロボットによる色別仕分け", font=font_title, fill=(240, 245, 250))
        d.text((50, 72), "合成カメラ → 学習済み色分類器 → 2関節アーム → 色別ビン", font=font_small, fill=(158, 180, 204))
        # Work surface.
        d.rounded_rectangle((100, 112, 1120, 660), radius=26, fill=(38, 48, 61), outline=(76, 91, 108), width=3)
        d.text((124, 126), "シミュレーション作業台｜俯瞰", font=font_small, fill=(194, 207, 219))
        # Bins, capacity labels and sorted objects.
        for cls, name in LABELS.items():
            bx, by = BIN_SCREEN[cls]
            col = COLORS[cls]
            d.rounded_rectangle((bx - 70, by - 50, bx + 70, by + 50), radius=15,
                                fill=(47, 58, 72), outline=col, width=4)
            d.text((bx - 36, by - 42), name, font=font_small, fill=col)
        q, held_idx, gripped, phase = self.pose_at(t)
        placed_counts = {cls: 0 for cls in LABELS}
        cycle = 5.0
        finished = max(0, min(self.n_done, int(max(0, t - 5.0) // cycle)))
        if 5.0 <= t < 5.0 + self.n_done * cycle:
            current_local = (t - 5.0) - finished * cycle
            if current_local >= 3.15:
                finished = min(self.n_done, finished + 1)
        if t >= 5 + self.n_done * cycle:
            finished = self.n_done
        for i in range(finished):
            cls = self.objects[i]["class"]
            placed_counts[cls] += 1
        for cls, count in placed_counts.items():
            bx, by = BIN_SCREEN[cls]
            for j in range(count):
                px = bx - 38 + (j % 4) * 25
                py = by + 6 + (j // 4) * 19
                d.ellipse((px - 8, py - 8, px + 8, py + 8), fill=COLORS[cls], outline=(245, 245, 245), width=1)
                d.text((bx - 50, by + 53), f"仕分け {count}個", font=font_small, fill=(212, 222, 232))
        # Remaining objects in the tray; a released object is already shown in its bin.
        for i, obj in enumerate(self.objects):
            if i < finished:
                continue
            if held_idx == i and gripped:
                continue
            x, y = screen(obj["pos"])
            color = COLORS[obj["class"]]
            d.ellipse((x - 19, y - 19, x + 19, y + 19), fill=color, outline=(248, 248, 248), width=2)
            d.text((x - 8, y - 12), str(i + 1), font=font_small, fill=(255, 255, 255))
        # Arm pose and links.
        p0, p1, p2 = [screen(pt) for pt in forward_kinematics(q)]
        d.ellipse((p0[0] - 28, p0[1] - 28, p0[0] + 28, p0[1] + 28), fill=(115, 130, 148), outline=(226, 234, 240), width=3)
        d.line([p0, p1], fill=(120, 190, 225), width=23)
        d.ellipse((p1[0] - 15, p1[1] - 15, p1[0] + 15, p1[1] + 15), fill=(185, 204, 220), outline=(255, 255, 255), width=2)
        d.line([p1, p2], fill=(75, 152, 198), width=19)
        d.ellipse((p2[0] - 13, p2[1] - 13, p2[0] + 13, p2[1] + 13), fill=(229, 237, 242), outline=(35, 46, 58), width=2)
        # Gripper fingers.
        gap = 5 if gripped else 13
        d.line([(p2[0] - 4, p2[1] - 5), (p2[0] - gap, p2[1] - 18)], fill=(245, 210, 113), width=6)
        d.line([(p2[0] + 4, p2[1] - 5), (p2[0] + gap, p2[1] - 18)], fill=(245, 210, 113), width=6)
        if held_idx is not None and gripped:
            obj = self.objects[held_idx]
            d.ellipse((p2[0] - 15, p2[1] - 15, p2[0] + 15, p2[1] + 15), fill=COLORS[obj["class"]], outline=(255, 255, 255), width=2)
        # Status overlay.
        if phase == "仕分け完了":
            status = f"仕分け完了  |  全{self.n_done}個を分類"
        elif self.objects:
            current = min(self.n_done - 1, max(0, int(max(0, t - 5.0) // cycle)))
            obj = self.objects[current]
            status = f"{phase}  |  対象: {LABELS[obj['class']]}  |  確信度: {obj['confidence']:.1%}"
        else:
            status = "物体を検出できません"
        d.rounded_rectangle((126, 565, 1090, 636), radius=14, fill=(23, 31, 44), outline=(70, 88, 108), width=2)
        d.text((150, 576), status, font=font, fill=(239, 244, 248))
        d.text((150, 610), f"合成データ検証精度: {self.accuracy:.1%}  |  完了: {finished}/{self.n_done}個",
               font=font_small, fill=(154, 184, 202))
        # Timeline and progress.
        d.rounded_rectangle((100, 680, 1120, 691), radius=5, fill=(47, 59, 73))
        end = 100 + int(1020 * min(1.0, t / duration))
        d.rounded_rectangle((100, 680, max(101, end), 691), radius=5, fill=(74, 188, 158))
        return np.asarray(image, dtype=np.uint8)


def write_video(demo: SortingDemo, output: Path, duration: int = 60, fps: int = FPS,
                preview_path: Path | None = None) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(fps), "-i", "-",
           "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(output)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    frames = duration * fps
    try:
        for i in range(frames):
            t = i / fps
            frame = demo.make_frame(t, duration)
            if preview_path is not None and i == int((duration - 2) * fps):
                Image.fromarray(frame).save(preview_path)
            proc.stdin.write(frame.tobytes())
    except BrokenPipeError as exc:
        raise RuntimeError("ffmpeg stopped while encoding the video") from exc
    finally:
        proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"ffmpeg failed ({code}): {stderr}")


def self_test() -> int:
    demo = SortingDemo(seed=17)
    if demo.accuracy < 0.95:
        raise AssertionError(f"Classifier accuracy too low: {demo.accuracy:.3f}")
    if len(demo.objects) != 9:
        raise AssertionError(f"Expected 9 objects, got {len(demo.objects)}")
    for obj in demo.objects:
        target = obj["pos"]
        q = inverse_kinematics(target)
        actual = forward_kinematics(q)[-1]
        if np.linalg.norm(actual - target) > 1e-4:
            raise AssertionError("IK/FK round-trip error is too large")
    expected_by_pos = list(zip(OBJECT_POS, OBJECT_CLASSES))
    for obj in demo.objects:
        nearest = min(expected_by_pos, key=lambda item: np.linalg.norm(obj["pos"] - np.asarray(item[0])))
        if obj["class"] != nearest[1]:
            raise AssertionError("Classifier predicted an incorrect class")
    print(f"PASS: {len(demo.objects)} detections; MLP validation accuracy={demo.accuracy:.3%}; IK/FK round-trip valid")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("demo.mp4"), help="MP4 output path")
    parser.add_argument("--preview", type=Path, default=None, help="Save one preview PNG frame")
    parser.add_argument("--duration", type=int, default=60, help="Demo duration in seconds (1–180)")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if not 60 <= args.duration <= 180:
        parser.error("The submission demo duration must be between 60 and 180 seconds")
    demo = SortingDemo(seed=args.seed)
    write_video(demo, args.output, args.duration, preview_path=args.preview)
    print(f"Saved {args.output} ({args.duration}s); classifier validation accuracy={demo.accuracy:.3%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

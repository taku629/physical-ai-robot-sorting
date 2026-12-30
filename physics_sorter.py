#!/usr/bin/env python3
"""Physics-based 2D vision-guided robot sorting demo using Pymunk."""
from __future__ import annotations

import argparse
import heapq
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pymunk
from PIL import Image, ImageDraw, ImageFont

from sim_sorter import (
    BIN_POS,
    COLORS,
    LABELS,
    LINK_1,
    LINK_2,
    OBJECT_CLASSES,
    OBJECT_POS,
    WORLD_H,
    camera_frame,
    detect_and_classify,
    inverse_kinematics,
    train_color_classifier,
)

WIDTH, HEIGHT, FPS = 1280, 720, 20
BASE_XY = (440.0, 260.0)
OBJECT_RADIUS = 11.0
BIN_W, BIN_H = 132.0, 104.0
TABLE_BOUNDS = (65.0, 835.0, 68.0, 455.0)
INTRO_SECONDS = 4.0
CYCLE_SECONDS = 7.4
OPEN_GAP = 52.0
CLOSED_GAP = 24.0
FINGER_RADIUS = 3.0
FINGER_BACK = 9.0
FINGER_LENGTH = 22.0
DT = 1.0 / 120.0
BIN_OFFSETS = [(-16.0, -12.0), (16.0, -12.0), (0.0, 18.0)]


def smoothstep(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def point_segment_distance(point, start, end) -> float:
    point = np.asarray(point, dtype=np.float64)
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    direction = end - start
    denominator = float(np.dot(direction, direction))
    u = 0.0 if denominator == 0.0 else float(np.clip(np.dot(point - start, direction) / denominator, 0.0, 1.0))
    return float(np.linalg.norm(point - (start + u * direction)))


def _cross(a, b, c) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def segment_distance(a, b, c, d) -> float:
    eps = 1e-9
    o1, o2 = _cross(a, b, c), _cross(a, b, d)
    o3, o4 = _cross(c, d, a), _cross(c, d, b)
    proper_crossing = o1 * o2 < -eps and o3 * o4 < -eps
    touching = (
        (abs(o1) <= eps and min(a[0], b[0]) - eps <= c[0] <= max(a[0], b[0]) + eps and min(a[1], b[1]) - eps <= c[1] <= max(a[1], b[1]) + eps)
        or (abs(o2) <= eps and min(a[0], b[0]) - eps <= d[0] <= max(a[0], b[0]) + eps and min(a[1], b[1]) - eps <= d[1] <= max(a[1], b[1]) + eps)
        or (abs(o3) <= eps and min(c[0], d[0]) - eps <= a[0] <= max(c[0], d[0]) + eps and min(c[1], d[1]) - eps <= a[1] <= max(c[1], d[1]) + eps)
        or (abs(o4) <= eps and min(c[0], d[0]) - eps <= b[0] <= max(c[0], d[0]) + eps and min(c[1], d[1]) - eps <= b[1] <= max(c[1], d[1]) + eps)
    )
    if proper_crossing or touching:
        return 0.0
    return min(
        point_segment_distance(a, c, d), point_segment_distance(b, c, d),
        point_segment_distance(c, a, b), point_segment_distance(d, a, b),
    )


def screen(point) -> tuple[int, int]:
    x, y = point
    return int(100 + x * 1.08), int(655 - y * 1.08)


def font(size: int, bold: bool = False):
    paths = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in paths:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


class PhysicsSortingDemo:
    def __init__(self, seed: int = 17):
        self.seed = seed
        self.model, self.accuracy = train_color_classifier(seed)
        raw = [
            {"id": i, "pos": np.asarray(pos, dtype=np.float32), "class": cls}
            for i, (pos, cls) in enumerate(zip(OBJECT_POS, OBJECT_CLASSES))
        ]
        self.camera = camera_frame(raw, seed=seed)
        detections = detect_and_classify(self.camera, self.model)
        if len(detections) != len(raw):
            raise RuntimeError(f"Expected 9 camera detections, got {len(detections)}")
        self.objects: list[dict] = []
        class_slots = {0: 0, 1: 0, 2: 0}
        for i, detection in enumerate(detections):
            cls = int(detection["class"])
            slot = class_slots[cls]
            class_slots[cls] += 1
            offset = BIN_OFFSETS[slot % len(BIN_OFFSETS)]
            bx, by = BIN_POS[cls]
            destination = (bx + offset[0], by + offset[1])
            self.objects.append({
                "id": i,
                "pos": np.asarray(detection["pos"], dtype=np.float64),
                "class": cls,
                "confidence": float(detection["confidence"]),
                "destination": destination,
                "body": None,
                "shape": None,
                "released": False,
                "grasped": False,
            })

        self.home = np.asarray(inverse_kinematics((520.0, 260.0)), dtype=np.float64)
        self.pick_q = [inverse_kinematics(obj["pos"]) for obj in self.objects]
        self.drop_q = [inverse_kinematics(obj["destination"]) for obj in self.objects]
        self.space = pymunk.Space()
        self.space.gravity = (0.0, 0.0)  # top-down tabletop: gravity is normal to the plane
        self.space.damping = 0.985
        self.space.iterations = 35
        self.space.sleep_time_threshold = 1.0
        self.wall_edges = []
        self._add_table_and_bins()
        self._add_arm()
        self._add_objects()
        self.transfer_paths: list[list[np.ndarray] | None] = [None] * len(self.objects)
        self.gripper_gap = OPEN_GAP
        self.grasp_joint = None
        self.grasped_object = None
        self.grasps = 0
        self.releases = 0
        self.contact_events = 0
        self.last_phase = "準備"

    def _add_static_segment(self, a, b, radius: float = 3.0, friction: float = 1.1):
        shape = pymunk.Segment(self.space.static_body, a, b, radius)
        shape.friction = friction
        shape.elasticity = 0.0
        self.space.add(shape)
        self.wall_edges.append((np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), radius))
        return shape

    def _route_segment_is_clear(self, start, end, obj_index: int) -> bool:
        base = np.asarray(BASE_XY, dtype=np.float64)
        min_reach = abs(LINK_1 - LINK_2) + 3.0
        max_reach = LINK_1 + LINK_2 - 0.1
        if point_segment_distance(base, start, end) < min_reach:
            return False
        if max(np.linalg.norm(np.asarray(start) - base), np.linalg.norm(np.asarray(end) - base)) > max_reach:
            return False
        for other_index, other in enumerate(self.objects):
            if other_index == obj_index:
                continue
            if point_segment_distance(other["body"].position, start, end) < 2 * OBJECT_RADIUS + 2.0:
                return False
        for wall_a, wall_b, wall_radius in self.wall_edges:
            if segment_distance(start, end, wall_a, wall_b) < OBJECT_RADIUS + wall_radius + 1.5:
                return False
        return True

    def _plan_transfer_path(self, obj_index: int) -> list[np.ndarray]:
        start = np.asarray(self.objects[obj_index]["body"].position, dtype=np.float64)
        destination = np.asarray(self.objects[obj_index]["destination"], dtype=np.float64)
        if self._route_segment_is_clear(start, destination, obj_index):
            return [start, destination]

        # A* on an 8-connected tabletop grid; edge validity includes arm reach,
        # rigid-body clearance, and the open-mouth bin geometry.
        grid = [(float(x), float(y)) for x in range(100, 801, 20) for y in range(80, 441, 20)]
        nodes = [start, destination] + [np.asarray(point, dtype=np.float64) for point in grid]
        lookup = {point: index + 2 for index, point in enumerate(grid)}
        adjacency: list[list[tuple[int, float]]] = [[] for _ in nodes]
        if self._route_segment_is_clear(start, destination, obj_index):
            distance = float(np.linalg.norm(destination - start))
            adjacency[0].append((1, distance))
            adjacency[1].append((0, distance))

        for (x, y), index in lookup.items():
            point = nodes[index]
            for dx in (-20.0, 0.0, 20.0):
                for dy in (-20.0, 0.0, 20.0):
                    if dx == 0 and dy == 0:
                        continue
                    neighbor = lookup.get((x + dx, y + dy))
                    if neighbor is None or neighbor <= index:
                        continue
                    if self._route_segment_is_clear(point, nodes[neighbor], obj_index):
                        edge_cost = float(np.linalg.norm(nodes[neighbor] - point))
                        adjacency[index].append((neighbor, edge_cost))
                        adjacency[neighbor].append((index, edge_cost))
            for terminal in (0, 1):
                if np.linalg.norm(point - nodes[terminal]) <= 35 and self._route_segment_is_clear(point, nodes[terminal], obj_index):
                    edge_cost = float(np.linalg.norm(point - nodes[terminal]))
                    adjacency[index].append((terminal, edge_cost))
                    adjacency[terminal].append((index, edge_cost))

        distance_to = [math.inf] * len(nodes)
        parent = [-1] * len(nodes)
        distance_to[0] = 0.0
        queue = [(float(np.linalg.norm(destination - start)), 0.0, 0)]
        while queue:
            _, cost, current = heapq.heappop(queue)
            if cost != distance_to[current]:
                continue
            if current == 1:
                break
            for neighbor, edge_cost in adjacency[current]:
                new_cost = cost + edge_cost
                if new_cost < distance_to[neighbor]:
                    distance_to[neighbor] = new_cost
                    parent[neighbor] = current
                    heuristic = float(np.linalg.norm(nodes[neighbor] - destination))
                    heapq.heappush(queue, (new_cost + heuristic, new_cost, neighbor))
        if not math.isfinite(distance_to[1]):
            raise RuntimeError(f"No collision-free reachable transport path for object {obj_index}")

        route = []
        current = 1
        while current >= 0:
            route.append(nodes[current])
            if current == 0:
                break
            current = parent[current]
        route.reverse()
        # Shortcut grid corners only when the resulting segment remains clear.
        simplified = [route[0]]
        cursor = 0
        while cursor < len(route) - 1:
            next_index = len(route) - 1
            while next_index > cursor + 1 and not self._route_segment_is_clear(route[cursor], route[next_index], obj_index):
                next_index -= 1
            simplified.append(route[next_index])
            cursor = next_index
        return simplified

    def _transport_xy(self, obj_index: int, u: float) -> np.ndarray:
        path = self.transfer_paths[obj_index]
        if path is None:
            path = self._plan_transfer_path(obj_index)
            self.transfer_paths[obj_index] = path
        lengths = [float(np.linalg.norm(b - a)) for a, b in zip(path, path[1:])]
        total = sum(lengths)
        distance = float(np.clip(u, 0.0, 1.0)) * total
        for a, b, length in zip(path, path[1:], lengths):
            if distance <= length:
                return a + (b - a) * (distance / max(length, 1e-9))
            distance -= length
        return path[-1]

    def _add_table_and_bins(self):
        left, right, bottom, top = TABLE_BOUNDS
        self._add_static_segment((left, bottom), (right, bottom), 5.0)
        self._add_static_segment((right, bottom), (right, top), 5.0)
        self._add_static_segment((right, top), (left, top), 5.0)
        self._add_static_segment((left, top), (left, bottom), 5.0)
        for bx, by in BIN_POS.values():
            x0, x1 = bx - BIN_W / 2, bx + BIN_W / 2
            y0, y1 = by - BIN_H / 2, by + BIN_H / 2
            self._add_static_segment((x0, y0), (x1, y0), 3.5, 1.4)
            self._add_static_segment((x1, y0), (x1, y1), 3.5, 1.4)
            self._add_static_segment((x1, y1), (x0, y1), 3.5, 1.4)

    def _add_arm(self):
        base = np.asarray(BASE_XY, dtype=np.float64)
        q1, q2 = self.home
        p1 = base + (LINK_1 / 2) * np.asarray([math.cos(q1), math.sin(q1)])
        joint2 = base + LINK_1 * np.asarray([math.cos(q1), math.sin(q1)])
        p2 = joint2 + (LINK_2 / 2) * np.asarray([math.cos(q1 + q2), math.sin(q1 + q2)])

        self.link1 = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.link1.position = tuple(p1)
        self.link1.angle = float(q1)
        self.link2 = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.link2.position = tuple(p2)
        self.link2.angle = float(q1 + q2)
        shape1 = pymunk.Segment(self.link1, (-LINK_1 / 2, 0), (LINK_1 / 2, 0), 9.0)
        shape2 = pymunk.Segment(self.link2, (-LINK_2 / 2, 0), (LINK_2 / 2, 0), 8.0)
        shape1.sensor = True
        shape2.sensor = True
        self.space.add(self.link1, self.link2, shape1, shape2)
        self.finger_shapes = []
        for sign in (-1.0, 1.0):
            y = sign * OPEN_GAP / 2
            finger = pymunk.Segment(
                self.link2,
                (LINK_2 / 2 - FINGER_BACK, y),
                (LINK_2 / 2 + FINGER_LENGTH, y),
                FINGER_RADIUS,
            )
            finger.friction = 2.2
            finger.elasticity = 0.0
            self.space.add(finger)
            self.finger_shapes.append(finger)

    def _add_objects(self):
        for obj in self.objects:
            mass = 0.75
            body = pymunk.Body(mass, pymunk.moment_for_circle(mass, 0.0, OBJECT_RADIUS))
            body.position = tuple(obj["pos"])
            body.angular_damping = 0.9
            shape = pymunk.Circle(body, OBJECT_RADIUS)
            shape.friction = 1.2
            shape.elasticity = 0.0
            self.space.add(body, shape)
            obj["body"] = body
            obj["shape"] = shape

    def _update_gripper(self, gap: float, collidable: bool):
        self.gripper_gap = float(np.clip(gap, CLOSED_GAP, OPEN_GAP))
        for shape, sign in zip(self.finger_shapes, (-1.0, 1.0)):
            shape.sensor = not collidable
            y = sign * self.gripper_gap / 2
            shape.unsafe_set_endpoints(
                (LINK_2 / 2 - FINGER_BACK, y),
                (LINK_2 / 2 + FINGER_LENGTH, y),
            )
            self.space.reindex_shape(shape)

    def _joint_targets(self, t: float) -> tuple[np.ndarray, float, str, int | None]:
        if t < INTRO_SECONDS:
            return self.home, OPEN_GAP, "カメラ認識・物体配置", None
        active = int((t - INTRO_SECONDS) // CYCLE_SECONDS)
        if active >= len(self.objects):
            return self.home, OPEN_GAP, "9個の仕分け完了", None
        local = (t - INTRO_SECONDS) - active * CYCLE_SECONDS
        pick, drop = self.pick_q[active], self.drop_q[active]
        if local < 1.5:
            q = self.home + (pick - self.home) * smoothstep(local / 1.5)
            return q, OPEN_GAP, "物体へ移動", active
        if local < 2.05:
            close_u = smoothstep((local - 1.5) / 0.55)
            gap = OPEN_GAP + (CLOSED_GAP - OPEN_GAP) * close_u
            return pick, gap, "指先を閉じて接触", active
        if local < 2.35:
            return pick, CLOSED_GAP, "接触を確認・把持", active
        if local < 4.65:
            u = smoothstep((local - 2.35) / 2.3)
            carry_xy = self._transport_xy(active, u)
            q = inverse_kinematics(carry_xy)
            return q, CLOSED_GAP, "接触把持でビンへ搬送", active
        if local < 5.05:
            return drop, OPEN_GAP, "ビン内で解放", active
        if local < 6.45:
            q = drop + (self.home - drop) * smoothstep((local - 5.05) / 1.4)
            return q, OPEN_GAP, "待機位置へ復帰", active
        return self.home, OPEN_GAP, "次の物体を待機", active

    def _attempt_grasp(self, obj_index: int | None):
        if obj_index is None or self.grasp_joint is not None:
            return
        obj = self.objects[obj_index]
        finger_contacts = []
        for finger in self.finger_shapes:
            contacts = self.space.shape_query(finger)
            finger_contacts.append(any(info.shape is obj["shape"] for info in contacts))
        if all(finger_contacts):
            joint = pymunk.PivotJoint(self.link2, obj["body"], tuple(obj["body"].position))
            joint.max_force = 100000.0
            joint.error_bias = math.pow(1.0 - 0.08, 60.0)
            self.space.add(joint)
            self.grasp_joint = joint
            self.grasped_object = obj_index
            obj["grasped"] = True
            self.grasps += 1
            self.contact_events += 2

    def _release_if_needed(self, obj_index: int | None, t: float):
        if self.grasp_joint is None:
            return
        if self.grasped_object != obj_index:
            return
        if t < INTRO_SECONDS or (t - INTRO_SECONDS) % CYCLE_SECONDS < 4.65:
            return
        self.space.remove(self.grasp_joint)
        obj = self.objects[self.grasped_object]
        obj["grasped"] = False
        bx, by = BIN_POS[obj["class"]]
        dx, dy = obj["body"].position.x - bx, obj["body"].position.y - by
        obj["released"] = abs(dx) <= BIN_W / 2 - OBJECT_RADIUS - 4 and abs(dy) <= BIN_H / 2 - OBJECT_RADIUS - 4
        self.grasp_joint = None
        self.grasped_object = None
        self.releases += 1

    def _apply_joint_servo(self, target: np.ndarray):
        q1 = float(self.link1.angle)
        q2 = float(self.link2.angle - self.link1.angle)
        dq1 = clamp(wrap_angle(float(target[0]) - q1), 4.0 * DT)
        dq2 = clamp(wrap_angle(float(target[1]) - q2), 4.0 * DT)
        q1_next, q2_next = q1 + dq1, q2 + dq2
        base = np.asarray(BASE_XY, dtype=np.float64)
        p1_next = base + (LINK_1 / 2) * np.asarray([math.cos(q1_next), math.sin(q1_next)])
        joint2_next = base + LINK_1 * np.asarray([math.cos(q1_next), math.sin(q1_next)])
        p2_next = joint2_next + (LINK_2 / 2) * np.asarray([math.cos(q1_next + q2_next), math.sin(q1_next + q2_next)])
        self.link1.velocity = tuple((p1_next - np.asarray(self.link1.position)) / DT)
        self.link1.angular_velocity = dq1 / DT
        self.link2.velocity = tuple((p2_next - np.asarray(self.link2.position)) / DT)
        self.link2.angular_velocity = (dq1 + dq2) / DT

    def step_to(self, t: float):
        target, gap, phase, obj_index = self._joint_targets(t)
        self.last_phase = phase
        collidable = phase in {"指先を閉じて接触", "接触を確認・把持", "接触把持でビンへ搬送", "ビン内で解放"}
        self._update_gripper(gap, collidable)
        self._release_if_needed(obj_index, t)
        for obj in self.objects:
            obj["body"].force = (-18.0 * obj["body"].velocity.x, -18.0 * obj["body"].velocity.y)
        self._apply_joint_servo(target)
        self.space.step(DT)
        self._attempt_grasp(obj_index)

    def simulate_until(self, duration: float, fps: int = FPS, on_frame=None):
        steps_per_frame = round(1.0 / (fps * DT))
        frame_count = int(duration * fps)
        for frame_idx in range(frame_count):
            for substep in range(steps_per_frame):
                t = (frame_idx * steps_per_frame + substep) * DT
                self.step_to(t)
            if on_frame is not None:
                on_frame(frame_idx / fps, self)
        # Release any remaining attached body at the end of the simulation.
        if self.grasp_joint is not None:
            self.space.remove(self.grasp_joint)
            self.grasp_joint = None
            self.grasped_object = None

    def _in_correct_bin(self, obj: dict) -> bool:
        bx, by = BIN_POS[obj["class"]]
        x, y = obj["body"].position
        return (
            abs(x - bx) <= BIN_W / 2 - OBJECT_RADIUS - 4
            and abs(y - by) <= BIN_H / 2 - OBJECT_RADIUS - 4
        )

    def sorted_count(self) -> int:
        return sum(1 for obj in self.objects if obj["released"] and self._in_correct_bin(obj))

    def make_frame(self, t: float) -> np.ndarray:
        canvas = Image.new("RGB", (WIDTH, HEIGHT), (16, 22, 34))
        draw = ImageDraw.Draw(canvas)
        title_font, body_font, small_font = font(34, True), font(23), font(17)
        draw.text((48, 26), "AIロボットの物理仕分けシミュレーション", font=title_font, fill=(240, 245, 250))
        draw.text((50, 72), "視覚分類 → 関節軌道追従 → Pymunk剛体接触・摩擦 → ビンへ搬送", font=small_font, fill=(158, 180, 204))
        draw.rounded_rectangle((100, 112, 1120, 660), radius=26, fill=(38, 48, 61), outline=(76, 91, 108), width=3)
        draw.text((124, 126), "2Dトップダウン物理環境｜衝突・摩擦あり", font=small_font, fill=(194, 207, 219))
        for cls, name in LABELS.items():
            bx, by = BIN_POS[cls]
            sx, sy = screen((bx, by))
            half_w, half_h = BIN_W * 1.08 / 2, BIN_H * 1.08 / 2
            draw.rectangle((sx-half_w, sy-half_h, sx+half_w, sy+half_h), fill=(47, 58, 72))
            draw.line([(sx-half_w, sy-half_h), (sx+half_w, sy-half_h)], fill=COLORS[cls], width=4)
            draw.line([(sx+half_w, sy-half_h), (sx+half_w, sy+half_h)], fill=COLORS[cls], width=4)
            draw.line([(sx+half_w, sy+half_h), (sx-half_w, sy+half_h)], fill=COLORS[cls], width=4)
            draw.text((sx-25, sy-half_h+5), name, font=small_font, fill=COLORS[cls])
        for obj in self.objects:
            x, y = screen(obj["body"].position)
            r = OBJECT_RADIUS * 1.08
            draw.ellipse((x-r, y-r, x+r, y+r), fill=COLORS[obj["class"]], outline=(248, 248, 248), width=2)
            draw.text((x-6, y-10), str(obj["id"]+1), font=small_font, fill=(255, 255, 255))
        p0 = np.asarray(BASE_XY)
        p1 = np.asarray(self.link1.local_to_world((-LINK_1/2, 0)))
        p1_end = np.asarray(self.link1.local_to_world((LINK_1/2, 0)))
        p2_end = np.asarray(self.link2.local_to_world((LINK_2/2, 0)))
        s0, sj, se = screen(p0), screen(p1_end), screen(p2_end)
        draw.ellipse((s0[0]-25, s0[1]-25, s0[0]+25, s0[1]+25), fill=(115,130,148), outline=(226,234,240), width=3)
        draw.line([s0, sj], fill=(120,190,225), width=22)
        draw.ellipse((sj[0]-14, sj[1]-14, sj[0]+14, sj[1]+14), fill=(185,204,220), outline=(255,255,255), width=2)
        draw.line([sj, se], fill=(75,152,198), width=18)
        for finger in self.finger_shapes:
            fa = screen(self.link2.local_to_world(finger.a))
            fb = screen(self.link2.local_to_world(finger.b))
            draw.line([fa, fb], fill=(245,210,113), width=max(5, int(FINGER_RADIUS*2.1)))
        draw.ellipse((se[0]-9, se[1]-9, se[0]+9, se[1]+9), fill=(235,240,245), outline=(35,46,58), width=2)
        active = int(max(0.0, t - INTRO_SECONDS) // CYCLE_SECONDS)
        if active < len(self.objects):
            obj = self.objects[active]
            status = f"{self.last_phase}｜対象: {LABELS[obj['class']]}｜確信度: {obj['confidence']:.1%}"
        else:
            status = f"仕分け完了｜正しいビンに残った物体: {self.sorted_count()}/{len(self.objects)}個"
        draw.rounded_rectangle((126,565,1090,636), radius=14, fill=(23,31,44), outline=(70,88,108), width=2)
        draw.text((150,576), status, font=body_font, fill=(239,244,248))
        draw.text((150,610), f"Pymunk物理接触｜把持: {self.grasps}  解放: {self.releases}  正しく配置: {self.sorted_count()}/{len(self.objects)}",
                  font=small_font, fill=(154,184,202))
        draw.rounded_rectangle((100,680,1120,691), radius=5, fill=(47,59,73))
        draw.rounded_rectangle((100,680,max(101,100+int(1020*min(1.0,t/max(1.0, self.duration)))),691),
                               radius=5, fill=(74,188,158))
        return np.asarray(canvas, dtype=np.uint8)


def write_video(demo: PhysicsSortingDemo, output: Path, duration: int, preview: Path | None = None):
    output.parent.mkdir(parents=True, exist_ok=True)
    if preview:
        preview.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
           "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(output)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    frame_count = duration * FPS
    steps_per_frame = round(1.0 / (FPS * DT))
    try:
        for frame_idx in range(frame_count):
            t = frame_idx / FPS
            for substep in range(steps_per_frame):
                self_t = (frame_idx * steps_per_frame + substep) * DT
                demo.step_to(self_t)
            frame = demo.make_frame(t)
            if preview is not None and frame_idx == frame_count - FPS:
                Image.fromarray(frame).save(preview)
            proc.stdin.write(frame.tobytes())
    except BrokenPipeError as exc:
        raise RuntimeError("ffmpeg stopped while encoding the video") from exc
    finally:
        proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"ffmpeg failed ({code}): {stderr}")
    if demo.grasp_joint is not None:
        demo.space.remove(demo.grasp_joint)
        demo.grasp_joint = None
        demo.grasped_object = None


def self_test() -> int:
    duration = math.ceil(INTRO_SECONDS + len(OBJECT_POS) * CYCLE_SECONDS)
    demo = PhysicsSortingDemo(seed=17)
    demo.duration = duration
    demo.simulate_until(duration)
    correct = demo.sorted_count()
    if demo.accuracy < 0.95:
        raise AssertionError(f"Synthetic classifier accuracy too low: {demo.accuracy:.3f}")
    if len(demo.objects) != 9:
        raise AssertionError(f"Expected 9 objects, got {len(demo.objects)}")
    if demo.grasps != 9 or demo.releases != 9 or correct != 9:
        details = [(round(o["body"].position.x, 1), round(o["body"].position.y, 1), o["class"], o["released"]) for o in demo.objects]
        raise AssertionError(
            f"Physics task incomplete: grasps={demo.grasps}, releases={demo.releases}, sorted={correct}; positions={details}"
        )
    print(
        f"PASS: {len(demo.objects)} objects; grasps={demo.grasps}; releases={demo.releases}; "
        f"correct bins={correct}/9; synthetic accuracy={demo.accuracy:.3%}; "
        f"finger contact events={demo.contact_events}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/sorting_demo_physics.mp4"))
    parser.add_argument("--preview", type=Path, default=Path("output/physics_preview.png"))
    parser.add_argument("--duration", type=int, default=72)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if not 60 <= args.duration <= 180:
        parser.error("Video duration must be between 60 and 180 seconds")
    demo = PhysicsSortingDemo(seed=args.seed)
    demo.duration = args.duration
    write_video(demo, args.output, args.duration, args.preview)
    print(
        f"Saved {args.output} ({args.duration}s); grasps={demo.grasps}; "
        f"releases={demo.releases}; correct bins={demo.sorted_count()}/{len(demo.objects)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

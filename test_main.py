"""
CILQR Trajectory Tracking Test - Full Version with CARLA Visualization
"""

import json
import os
import re
import time
import math
import pathlib

import carla
import matplotlib.pyplot as plt
import numpy as np
import pygame

from env import Env
from src.cilqr_agent import CILQRAgent
from src.cilqr_controller import CILQRVehicle
from src.global_route_planner import GlobalRoutePlanner


# ====================== 地图/场景选择开关 ======================
# 想切换测试地图，只改下面这一行。
# 可选名称来自 maps 文件夹里的 json 文件名，例如：
# "high_speed_straight_tracking"、"urban_curve_tracking"、
# "static_obstacle_avoidance"、"occluded_pedestrian_crossing"、
# "dynamic_vehicle_interaction"、"narrow_corridor_passage"、
# "double_intersection_u_turn"。opportunistic_lane_change_blocked
selected_map = os.environ.get("CILQR_MAP", "opportunistic_lane_change_blocked_town05")
# ==============================================================

# ====================== 全局显示/调试开关 ======================
# 绿色粗路径开关：1=在 CARLA 里绘制绿色粗路线，0=不绘制。
# 这个开关覆盖 maps/*.json 里的 draw_route_debug，所有场景都按这里决定。
draw_green_route_debug = os.environ.get("CILQR_DRAW_GREEN_ROUTE", "1") == "1"

# CARLA 渲染开关：CILQR_RENDER=1 表示打开窗口渲染；其他值表示无渲染加速运行。
fast_no_rendering = os.environ.get("CILQR_RENDER", "1") != "1"
show_result_plot = os.environ.get(
    "CILQR_SHOW_PLOT",
    "0" if fast_no_rendering else "1",
) == "1"
# ==============================================================


def load_map_config(map_name):
    project_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(project_dir, "maps", f"{map_name}.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"找不到地图配置: {config_path}。请检查 test_main.py 里的 selected_map。"
        )

    with open(config_path, "r", encoding="utf-8") as config_file:
        config = json.load(config_file)

    required_keys = [
        "display_name",
        "carla_map",
        "start_idx",
        "end_idx",
        "target_v_kmh",
        "sample_res",
        "trajectory_xlim",
        "trajectory_ylim",
        "force_reload_world",
        "route_draw_life_time",
        "draw_route_debug",
        "enable_obstacle_avoidance",
        "enable_obstacle_reference_shaping",
        "spawn_static_obstacles",
        "static_obstacle_route_groups",
        "static_obstacles",
        "pedestrian_crossings",
        "scripted_vehicle_obstacles",
    ]
    missing_keys = [key for key in required_keys if key not in config]
    if missing_keys:
        raise KeyError(f"地图配置缺少字段: {missing_keys}，文件: {config_path}")

    return config


def build_result_save_path(map_name):
    project_dir = os.path.dirname(os.path.abspath(__file__))
    result_dir = os.path.join(project_dir, "result")
    os.makedirs(result_dir, exist_ok=True)

    result_name_pattern = re.compile(rf"^result_{re.escape(map_name)}_(\d+)\.png$")
    max_index = 0
    for filename in os.listdir(result_dir):
        match = result_name_pattern.match(filename)
        if match:
            max_index = max(max_index, int(match.group(1)))

    next_index = max_index + 1
    return os.path.join(result_dir, f"result_{map_name}_{next_index}.png")


map_config = load_map_config(selected_map)

simu_step = 0.1
target_v = float(map_config["target_v_kmh"])
sample_res = float(map_config["sample_res"])
display_mode = "spec"
town_name = str(map_config["carla_map"])
start_idx, end_idx = int(map_config["start_idx"]), int(map_config["end_idx"])
steer_limit_rad = 0.7
ilqr_horizon = 25
ilqr_max_iter = 4
debug_interval = 25
trace_interval = max(1, int(os.environ.get("CILQR_TRACE_INTERVAL", "1")))
trajectory_xlim = tuple(float(value) for value in map_config["trajectory_xlim"])
trajectory_ylim = tuple(float(value) for value in map_config["trajectory_ylim"])
force_reload_world = bool(map_config["force_reload_world"])
route_draw_life_time = float(map_config["route_draw_life_time"])
draw_route_debug = draw_green_route_debug

# 下面这些由 maps/*.json 控制，不建议直接在这里改。
enable_obstacle_avoidance = bool(map_config["enable_obstacle_avoidance"])
enable_obstacle_reference_shaping = bool(map_config["enable_obstacle_reference_shaping"])
spawn_static_obstacle_demo = bool(map_config["spawn_static_obstacles"])
static_obstacle_route_groups = list(map_config["static_obstacle_route_groups"])
static_obstacles = list(map_config["static_obstacles"])
pedestrian_crossings = list(map_config["pedestrian_crossings"])
scripted_vehicle_obstacles = list(map_config["scripted_vehicle_obstacles"])
arrival_distance_m = float(map_config.get("arrival_distance_m", 3.0))
acc_log_upper_bound = 10.0
acc_log_lower_bound = -5.0

AGENT_PARAM_OVERRIDES = (
    "obstacle_detection_range",
    "obstacle_path_lateral_limit",
    "obstacle_reference_entry_distance",
    "obstacle_reference_full_distance",
    "obstacle_reference_return_distance",
    "obstacle_reference_anchor_distance",
    "dynamic_vehicle_follow_buffer",
    "dynamic_vehicle_follow_time_headway",
    "dynamic_vehicle_follow_clearance_margin",
    "dynamic_vehicle_follow_speed_deficit_gain",
    "dynamic_vehicle_follow_max_slowdown",
    "dynamic_vehicle_reference_decel",
    "dynamic_follow_gate_clearance",
    "dynamic_lane_change_front_gap",
    "dynamic_lane_change_rear_gap",
    "dynamic_lane_change_target_lane_tolerance",
    "dynamic_lane_change_commit_clearance",
    "dynamic_lane_change_commit_profile",
    "dynamic_lane_change_commit_lateral_progress",
    "dynamic_lane_change_release_lateral_progress",
    "dynamic_lane_change_release_pass_profile",
    "dynamic_reference_shape_entry_clearance",
    "dynamic_require_target_lane_vehicle_for_bypass",
    "dynamic_overtake_start_distance",
    "dynamic_overtake_full_distance",
    "dynamic_overtake_return_front_clearance_lengths",
    "dynamic_overtake_return_distance",
)

MODEL_PARAM_OVERRIDES = (
    "obstacle_safe_dist",
    "obstacle_influence_dist",
    "obstacle_cost_weight",
    "obstacle_violation_weight",
    "obstacle_side_cost_weight",
    "obstacle_side_clearance",
    "obstacle_free_corridor_margin",
    "obstacle_side_start_dist",
    "obstacle_front_cost_distance",
    "obstacle_front_full_shift_distance",
    "obstacle_return_front_clearance_fraction",
    "obstacle_return_delay",
    "obstacle_return_distance",
    "obstacle_cluster_front_distance",
    "obstacle_cluster_gap",
    "obstacle_longitudinal_min_half",
    "obstacle_back_release_distance",
    "obstacle_bypass_speed",
    "obstacle_slowdown_weight",
    "obstacle_parallel_yaw_weight",
    "obstacle_lateral_velocity_weight",
    "obstacle_yaw_rate_weight",
    "obstacle_wrong_side_weight",
    "obstacle_lateral_release",
    "obstacle_release_ahead_distance",
    "obstacle_progress_weight",
    "obstacle_pass_side",
    "use_obstacle_reference_bypass",
    "enable_obstacle_corridor_passage",
)


def calculate_lateral_error(point, path_points):
    """Return distance from point to the nearest route segment."""
    path = np.asarray(path_points, dtype=float)
    if len(path) < 2:
        return 0.0

    point = np.asarray(point, dtype=float)
    starts = path[:-1]
    ends = path[1:]
    segment_vectors = ends - starts
    segment_lengths_sq = np.sum(segment_vectors * segment_vectors, axis=1)
    segment_lengths_sq = np.maximum(segment_lengths_sq, 1e-9)

    point_vectors = point - starts
    ratios = np.sum(point_vectors * segment_vectors, axis=1) / segment_lengths_sq
    ratios = np.clip(ratios, 0.0, 1.0)
    projections = starts + ratios[:, None] * segment_vectors
    distances = np.linalg.norm(point - projections, axis=1)
    return float(np.min(distances))


def resolve_override_attr(target_obj, attr_name):
    """Resolve config override names against public or private instance attrs."""
    if hasattr(target_obj, attr_name):
        return attr_name

    private_name = f"_{attr_name}"
    if hasattr(target_obj, private_name):
        return private_name

    return attr_name


def cast_override_value(target_obj, resolved_attr_name, override_value):
    """Preserve bool overrides and cast numeric values consistently."""
    current_value = getattr(target_obj, resolved_attr_name, None)
    if isinstance(current_value, bool):
        return bool(override_value)
    if isinstance(current_value, (int, float, np.floating, np.integer)):
        return float(override_value)
    return override_value


def calculate_trajectory_plot_limits(
    route_points,
    trajectory,
    end_location,
    obstacle_markers,
    pedestrian_markers,
    scripted_vehicle_entries,
):
    """Return plot limits covering the current scenario content."""
    point_sets = []

    def add_points(points):
        arr = np.asarray(points, dtype=float)
        if arr.size == 0:
            return
        if arr.ndim == 1:
            if arr.shape[0] >= 2:
                arr = arr[:2].reshape(1, 2)
            else:
                return
        elif arr.shape[1] > 2:
            arr = arr[:, :2]
        finite_mask = np.isfinite(arr).all(axis=1)
        if np.any(finite_mask):
            point_sets.append(arr[finite_mask])

    add_points(route_points)
    add_points(trajectory)
    add_points([end_location.x, end_location.y])
    add_points(obstacle_markers)

    for start_marker, end_marker in pedestrian_markers:
        add_points([start_marker[0], start_marker[1]])
        add_points([end_marker[0], end_marker[1]])

    for entry in scripted_vehicle_entries:
        path_points = entry.get("path_points", [])
        if path_points:
            add_points(path_points)

    if not point_sets:
        return trajectory_xlim, trajectory_ylim

    all_points = np.vstack(point_sets)
    min_xy = np.min(all_points, axis=0)
    max_xy = np.max(all_points, axis=0)
    span = max_xy - min_xy
    padding = np.maximum(span * 0.08, 5.0)

    xlim = (float(min_xy[0] - padding[0]), float(max_xy[0] + padding[0]))
    ylim = (float(min_xy[1] - padding[1]), float(max_xy[1] + padding[1]))
    return xlim, ylim


def trace_route_through_locations(route_planner, locations):
    """Trace one continuous route through ordered locations."""
    if len(locations) < 2:
        raise ValueError("Route planning needs at least start and end locations.")

    route = []
    for segment_index in range(len(locations) - 1):
        segment = route_planner.trace_route(
            locations[segment_index],
            locations[segment_index + 1],
        )
        if len(segment) == 0:
            raise RuntimeError(f"Global route planner returned an empty route segment: {segment_index}")

        if route:
            route.extend(segment[1:])
        else:
            route.extend(segment)

    return route


def draw_route_points(
    world,
    points,
    z=0.5,
    color=(0, 255, 0),
    life_time=0.5,
    draw_lines=True,
    persistent_lines=True,
    point_size=0.1,
    line_thickness=0.08,
):
    debug_color = carla.Color(r=color[0], g=color[1], b=color[2], a=255)
    last_point = None
    for x, y in np.asarray(points, dtype=float):
        begin = carla.Location(x=float(x), y=float(y), z=float(z))
        world.debug.draw_point(
            begin,
            size=point_size,
            color=debug_color,
            life_time=life_time,
            persistent_lines=persistent_lines,
        )
        if draw_lines and last_point is not None:
            world.debug.draw_line(
                last_point,
                begin,
                thickness=line_thickness,
                color=debug_color,
                life_time=life_time,
                persistent_lines=persistent_lines,
            )
        last_point = begin


class ManualRouteWaypoint:
    def __init__(self, x, y, yaw, lane_width=3.5):
        self.is_manual_route = True
        self.transform = carla.Transform(
            carla.Location(x=float(x), y=float(y), z=0.6),
            carla.Rotation(yaw=float(yaw)),
        )
        self.lane_width = float(lane_width)
        self.left_lane_marking = None
        self.right_lane_marking = None

    def get_left_lane(self):
        return None

    def get_right_lane(self):
        return None


def append_route_endpoint(route, end_location, end_yaw=None, lane_width=3.5, min_distance=0.2):
    """Append an explicit terminal point when the traced route stops short of the desired end."""
    if not route:
        return route

    end_x = float(end_location.x)
    end_y = float(end_location.y)
    final_wp = route[-1][0]
    final_loc = final_wp.transform.location
    dx = end_x - float(final_loc.x)
    dy = end_y - float(final_loc.y)
    if math.hypot(dx, dy) <= float(min_distance):
        return route

    yaw = float(end_yaw) if end_yaw is not None else math.degrees(math.atan2(dy, dx))
    route.append((ManualRouteWaypoint(end_x, end_y, yaw, lane_width=lane_width), None))
    return route


def build_manual_route(points, repeat_count=1):
    if len(points) < 2:
        raise ValueError("manual_route_points needs at least two points.")

    base_points = [(float(point[0]), float(point[1])) for point in points]
    repeat_count = max(1, int(repeat_count))
    route_points = []
    for repeat_index in range(repeat_count):
        if repeat_index == 0:
            route_points.extend(base_points)
        else:
            route_points.extend(base_points[1:])

    route = []
    for index, (x, y) in enumerate(route_points):
        if index + 1 < len(route_points):
            next_x, next_y = route_points[index + 1]
            yaw = math.degrees(math.atan2(next_y - y, next_x - x))
        elif index > 0:
            prev_x, prev_y = route_points[index - 1]
            yaw = math.degrees(math.atan2(y - prev_y, x - prev_x))
        else:
            yaw = 0.0
        route.append((ManualRouteWaypoint(x, y, yaw), None))
    return route


def route_transform_with_offset(route, route_index, lateral_offset=0.0, longitudinal_offset=0.0, z_offset=0.5):
    if route_index < 0 or route_index >= len(route):
        raise IndexError(
            f"route_index={route_index} 超出当前路线范围，当前路线点数={len(route)}"
        )

    base_transform = route[route_index][0].transform
    yaw_rad = np.radians(base_transform.rotation.yaw)
    forward = np.array([np.cos(yaw_rad), np.sin(yaw_rad)], dtype=float)
    left = np.array([-np.sin(yaw_rad), np.cos(yaw_rad)], dtype=float)
    offset_xy = longitudinal_offset * forward + lateral_offset * left
    base_location = base_transform.location
    location = carla.Location(
        x=base_location.x + float(offset_xy[0]),
        y=base_location.y + float(offset_xy[1]),
        z=base_location.z + float(z_offset),
    )
    return carla.Transform(location, base_transform.rotation)

def _route_point_to_xyz(point):
    """
    兼容多种 route 点格式：
    1. carla.Waypoint
    2. carla.Transform
    3. (carla.Waypoint, RoadOption)
    4. (carla.Transform, RoadOption)
    5. (x, y)
    6. (x, y, z)
    """

    # 情况 1：route 点是 (Waypoint, RoadOption) 或 (Transform, RoadOption)
    if isinstance(point, (tuple, list)) and len(point) > 0:
        first = point[0]

        # (Waypoint, RoadOption)
        if hasattr(first, "transform"):
            loc = first.transform.location
            return loc.x, loc.y, loc.z

        # (Transform, RoadOption)
        if hasattr(first, "location"):
            loc = first.location
            return loc.x, loc.y, loc.z

        # (x, y) 或 (x, y, z)
        if isinstance(first, (int, float)) and len(point) >= 2:
            x = float(point[0])
            y = float(point[1])
            z = float(point[2]) if len(point) >= 3 and isinstance(point[2], (int, float)) else 0.3
            return x, y, z

    # 情况 2：route 点本身是 Waypoint
    if hasattr(point, "transform"):
        loc = point.transform.location
        return loc.x, loc.y, loc.z

    # 情况 3：route 点本身是 Transform / Location-like
    if hasattr(point, "location"):
        loc = point.location
        return loc.x, loc.y, loc.z

    raise TypeError(f"不支持的 route 点类型: {type(point)}, 内容: {point}")


def route_transform_with_offset_by_distance(route, start_index, move_distance, lateral_offset=0.0):
    if len(route) < 2:
        raise ValueError("route 至少需要包含两个点")

    current_index = max(0, min(int(start_index), len(route) - 2))
    remaining_distance = max(0.0, float(move_distance))

    while current_index < len(route) - 2:
        p0 = route[current_index]
        p1 = route[current_index + 1]

        x0, y0, z0 = _route_point_to_xyz(p0)
        x1, y1, z1 = _route_point_to_xyz(p1)

        dx = x1 - x0
        dy = y1 - y0
        dz = z1 - z0

        segment_length = math.sqrt(dx * dx + dy * dy + dz * dz)

        if segment_length < 1e-6:
            current_index += 1
            continue

        if remaining_distance <= segment_length:
            ratio = remaining_distance / segment_length

            x = x0 + ratio * dx
            y = y0 + ratio * dy
            z = z0 + ratio * dz

            yaw = math.degrees(math.atan2(dy, dx))

            normal_x = -math.sin(math.radians(yaw))
            normal_y = math.cos(math.radians(yaw))

            location = carla.Location(
                x=x + lateral_offset * normal_x,
                y=y + lateral_offset * normal_y,
                z=z,
            )

            rotation = carla.Rotation(yaw=yaw)
            return carla.Transform(location, rotation)

        remaining_distance -= segment_length
        current_index += 1

    # 超出 route 末尾时，放到最后一个点
    prev = route[-2]
    last = route[-1]

    x0, y0, z0 = _route_point_to_xyz(prev)
    x1, y1, z1 = _route_point_to_xyz(last)

    yaw = math.degrees(math.atan2(y1 - y0, x1 - x0))

    normal_x = -math.sin(math.radians(yaw))
    normal_y = math.cos(math.radians(yaw))

    location = carla.Location(
        x=x1 + lateral_offset * normal_x,
        y=y1 + lateral_offset * normal_y,
        z=z1,
    )

    rotation = carla.Rotation(yaw=yaw)
    return carla.Transform(location, rotation)


def smoothstep01(value):
    value = float(np.clip(value, 0.0, 1.0))
    return value * value * (3.0 - 2.0 * value)


def scripted_merge_lateral_offset(
    move_distance,
    start_lateral_offset,
    end_lateral_offset,
    merge_start_distance,
    merge_distance,
):
    if abs(end_lateral_offset - start_lateral_offset) < 1e-6:
        return float(end_lateral_offset)

    if merge_distance <= 1e-6:
        if move_distance >= merge_start_distance:
            return float(end_lateral_offset)
        return float(start_lateral_offset)

    ratio = (float(move_distance) - float(merge_start_distance)) / float(merge_distance)
    ratio = smoothstep01(ratio)
    return float(start_lateral_offset + ratio * (end_lateral_offset - start_lateral_offset))


def route_transform_with_merge_by_distance(
    route,
    start_index,
    move_distance,
    start_lateral_offset,
    end_lateral_offset,
    merge_start_distance,
    merge_distance,
):
    lateral_offset = scripted_merge_lateral_offset(
        move_distance,
        start_lateral_offset,
        end_lateral_offset,
        merge_start_distance,
        merge_distance,
    )
    transform = route_transform_with_offset_by_distance(
        route,
        start_index,
        move_distance,
        lateral_offset,
    )

    if abs(end_lateral_offset - start_lateral_offset) < 1e-6:
        return transform

    sample_distance = 0.5
    previous_distance = max(0.0, float(move_distance) - sample_distance)
    next_distance = float(move_distance) + sample_distance
    previous_lateral = scripted_merge_lateral_offset(
        previous_distance,
        start_lateral_offset,
        end_lateral_offset,
        merge_start_distance,
        merge_distance,
    )
    next_lateral = scripted_merge_lateral_offset(
        next_distance,
        start_lateral_offset,
        end_lateral_offset,
        merge_start_distance,
        merge_distance,
    )
    previous_transform = route_transform_with_offset_by_distance(
        route,
        start_index,
        previous_distance,
        previous_lateral,
    )
    next_transform = route_transform_with_offset_by_distance(
        route,
        start_index,
        next_distance,
        next_lateral,
    )

    dx = next_transform.location.x - previous_transform.location.x
    dy = next_transform.location.y - previous_transform.location.y
    if math.hypot(dx, dy) > 1e-6:
        transform.rotation.yaw = math.degrees(math.atan2(dy, dx))

    return transform


def project_location_to_route_s(route, location):
    if len(route) < 2:
        raise ValueError("route 至少需要包含两个点")

    point = np.array([location.x, location.y], dtype=float)
    best_distance_sq = float("inf")
    best_s = 0.0
    accumulated_s = 0.0

    for index in range(len(route) - 1):
        x0, y0, _ = _route_point_to_xyz(route[index])
        x1, y1, _ = _route_point_to_xyz(route[index + 1])
        start = np.array([x0, y0], dtype=float)
        end = np.array([x1, y1], dtype=float)
        segment = end - start
        segment_length = float(np.linalg.norm(segment))
        if segment_length < 1e-6:
            continue

        ratio = float(np.clip(np.dot(point - start, segment) / (segment_length * segment_length), 0.0, 1.0))
        projected = start + ratio * segment
        distance_sq = float(np.sum((point - projected) * (point - projected)))
        if distance_sq < best_distance_sq:
            best_distance_sq = distance_sq
            best_s = accumulated_s + ratio * segment_length

        accumulated_s += segment_length

    return best_s


def destroy_scripted_vehicle(env, entry, sim_time, reason):
    actor = entry["actor"]
    env.scripted_actor_velocities.pop(actor.id, None)
    if actor in env.obstacle_vehicles:
        env.obstacle_vehicles.remove(actor)
    actor.destroy()
    entry["finished"] = True
    print(
        "    Scripted vehicle removed "
        f"(route index={entry['route_index']}, time={sim_time:.2f}s, reason={reason})"
    )


def freeze_scripted_vehicle(env, entry, sim_time, reason):
    actor = entry["actor"]
    if entry.get("frozen", False):
        return

    entry["frozen"] = True
    entry["freeze_transform"] = actor.get_transform()
    env.set_scripted_actor_velocity(actor, (0.0, 0.0))
    print(
        "    Scripted vehicle frozen "
        f"(route index={entry['route_index']}, time={sim_time:.2f}s, reason={reason})"
    )


def spawn_static_obstacles(env, route, route_groups, individual_obstacles):
    obstacle_markers = []

    if hasattr(env, "destroy_obstacle_vehicles"):
        env.destroy_obstacle_vehicles()

    obstacle_configs = []
    for group in route_groups:
        start_index = int(group["start_index"])
        count = int(group["count"])
        step = int(group["step"])
        lateral_offset = float(group["lateral_offset"])
        for offset in range(count):
            obstacle_configs.append(
                {
                    "route_index": start_index + offset * step,
                    "lateral_offset": lateral_offset,
                }
            )

    for obstacle in individual_obstacles:
        obstacle_configs.append(
            {
                "route_index": int(obstacle["route_index"]),
                "lateral_offset": float(obstacle["lateral_offset"]),
            }
        )

    for obstacle in obstacle_configs:
        obstacle_index = obstacle["route_index"]
        obstacle_transform = route_transform_with_offset(
            route,
            obstacle_index,
            lateral_offset=obstacle["lateral_offset"],
        )
        obstacle_actor = env.spawn_obstacle_vehicle(obstacle_transform)
        if obstacle_actor is None:
            raise RuntimeError(f"静态障碍物生成失败，route_index={obstacle_index}")

        obstacle_loc = obstacle_actor.get_location()
        obstacle_marker = np.array([obstacle_loc.x, obstacle_loc.y], dtype=float)
        obstacle_markers.append(obstacle_marker)
        print(
            "    Static obstacle: spawned "
            f"(route index={obstacle_index}, pos=({obstacle_marker[0]:.2f}, {obstacle_marker[1]:.2f}))"
        )

    return obstacle_markers


def spawn_pedestrian_crossings(env, route, pedestrian_configs):
    pedestrian_markers = []
    scripted_entries = []
    for config in pedestrian_configs:
        route_index = int(config["route_index"])
        speed = float(config["speed"])
        if speed <= 0.0:
            raise ValueError(f"行人 speed 必须大于 0，route_index={route_index}")

        if "start_location" in config and "end_location" in config:
            start_location = config["start_location"]
            end_location = config["end_location"]
            start_transform = carla.Transform(
                carla.Location(
                    x=float(start_location[0]),
                    y=float(start_location[1]),
                    z=float(start_location[2]) if len(start_location) > 2 else 1.0,
                )
            )
            target_transform = carla.Transform(
                carla.Location(
                    x=float(end_location[0]),
                    y=float(end_location[1]),
                    z=float(end_location[2]) if len(end_location) > 2 else 1.0,
                )
            )
        else:
            start_transform = route_transform_with_offset(
                route,
                route_index,
                lateral_offset=float(config["start_lateral_offset"]),
                z_offset=1.0,
            )
            target_transform = route_transform_with_offset(
                route,
                route_index,
                lateral_offset=float(config["end_lateral_offset"]),
                z_offset=1.0,
            )
        dx = target_transform.location.x - start_transform.location.x
        dy = target_transform.location.y - start_transform.location.y
        crossing_yaw = float(np.degrees(np.arctan2(dy, dx)))
        start_transform.rotation.yaw = crossing_yaw
        target_transform.rotation.yaw = crossing_yaw

        actor = env.spawn_scripted_pedestrian(start_transform, speed=speed)
        if actor is None:
            raise RuntimeError(f"脚本行人生成失败，route_index={route_index}")

        crossing_length = float(np.hypot(dx, dy))
        duration = float(config.get("duration", crossing_length / speed))
        if duration <= 0.0:
            raise ValueError(f"行人 duration 必须大于 0，route_index={route_index}")

        trigger_distance = config.get("trigger_distance")
        if trigger_distance is not None:
            trigger_distance = float(trigger_distance)
            if trigger_distance < 0.0:
                raise ValueError(
                    f"pedestrian trigger_distance must be non-negative, route_index={route_index}"
                )

        start_time = config.get("start_time")
        if start_time is None and trigger_distance is None:
            start_time = 0.0
        elif start_time is not None:
            start_time = float(start_time)

        entry = {
            "actor": actor,
            "route_index": route_index,
            "start_time": start_time,
            "duration": duration,
            "start_location": start_transform.location,
            "end_location": target_transform.location,
            "rotation": start_transform.rotation,
            "remove_after_crossing": bool(config.get("remove_after_crossing", True)),
            "trigger_distance": trigger_distance,
            "triggered_at_time": None,
            "trigger_location": carla.Location(
                x=0.5 * (start_transform.location.x + target_transform.location.x),
                y=0.5 * (start_transform.location.y + target_transform.location.y),
                z=0.5 * (start_transform.location.z + target_transform.location.z),
            ),
            "finished": False,
        }
        scripted_entries.append(entry)
        env.set_scripted_actor_velocity(actor, (0.0, 0.0))

        pedestrian_markers.append(
            (
                [start_transform.location.x, start_transform.location.y],
                [target_transform.location.x, target_transform.location.y],
            )
        )
        trigger_desc = (
            f"trigger_distance={trigger_distance:.2f}m"
            if trigger_distance is not None
            else f"start_time={entry['start_time']:.2f}s"
        )
        print(
            "    Pedestrian crossing: scripted "
            f"(route index={route_index}, {trigger_desc}, "
            f"duration={duration:.2f}s, speed={speed:.2f}m/s)"
        )

    return pedestrian_markers, scripted_entries


def update_scripted_pedestrian_crossings(env, scripted_entries, sim_time):
    for entry in scripted_entries:
        if entry.get("finished", False):
            continue

        start_time = entry.get("start_time")
        duration = entry["duration"]
        start = entry["start_location"]
        end = entry["end_location"]
        trigger_distance = entry.get("trigger_distance")

        if trigger_distance is not None and entry.get("triggered_at_time") is None:
            ego_vehicle = getattr(env, "ego_vehicle", None)
            if ego_vehicle is not None:
                ego_loc = ego_vehicle.get_location()
                trigger_loc = entry["trigger_location"]
                remaining_distance = math.hypot(
                    ego_loc.x - trigger_loc.x,
                    ego_loc.y - trigger_loc.y,
                )
                if remaining_distance <= trigger_distance:
                    entry["triggered_at_time"] = sim_time
                    print(
                        "    Pedestrian crossing triggered "
                        f"(route index={entry['route_index']}, time={sim_time:.2f}s, "
                        f"distance={remaining_distance:.2f}m)"
                    )

        if trigger_distance is not None:
            effective_start_time = entry.get("triggered_at_time")
        else:
            effective_start_time = start_time

        if effective_start_time is None or sim_time < effective_start_time:
            ratio = 0.0
            velocity = (0.0, 0.0)
        elif sim_time > effective_start_time + duration:
            if entry.get("remove_after_crossing", True):
                actor = entry["actor"]
                try:
                    env.scripted_actor_velocities.pop(actor.id, None)
                    if actor in env.pedestrians:
                        env.pedestrians.remove(actor)
                    actor.destroy()
                except Exception:
                    pass
                entry["finished"] = True
                continue

            ratio = 1.0
            velocity = (0.0, 0.0)
        else:
            ratio = (sim_time - effective_start_time) / duration
            velocity = ((end.x - start.x) / duration, (end.y - start.y) / duration)

        location = carla.Location(
            x=start.x + ratio * (end.x - start.x),
            y=start.y + ratio * (end.y - start.y),
            z=start.z + ratio * (end.z - start.z),
        )
        entry["actor"].set_transform(carla.Transform(location, entry["rotation"]))
        env.set_scripted_actor_velocity(entry["actor"], velocity)


def spawn_scripted_vehicle_obstacles(env, route, vehicle_configs):
    scripted_entries = []

    for config in vehicle_configs:
        route_index = int(config["route_index"])

        start_lateral_offset = float(config["start_lateral_offset"])
        end_lateral_offset = float(config["end_lateral_offset"])

        duration = float(config["duration"])
        if duration <= 0.0:
            raise ValueError(f"脚本动态车 duration 必须大于 0，route_index={route_index}")

        speed_kmh = float(config.get("speed_kmh", 0.0))
        speed_mps = speed_kmh / 3.6
        lane_change_duration = float(config.get("lane_change_duration", duration))
        if lane_change_duration <= 0.0:
            raise ValueError(f"脚本动态车 lane_change_duration 必须大于 0，route_index={route_index}")

        freeze_after_ego_passed_s = config.get("freeze_after_ego_passed_s")
        if freeze_after_ego_passed_s is not None:
            freeze_after_ego_passed_s = float(freeze_after_ego_passed_s)
            if freeze_after_ego_passed_s < 0.0:
                raise ValueError(
                    f"scripted vehicle freeze_after_ego_passed_s must be non-negative, route_index={route_index}"
                )

        trigger_distance = config.get("trigger_distance")
        if trigger_distance is not None:
            trigger_distance = float(trigger_distance)
            if trigger_distance < 0.0:
                raise ValueError(
                    f"scripted vehicle trigger_distance must be non-negative, route_index={route_index}"
                )

        has_lateral_change = abs(end_lateral_offset - start_lateral_offset) > 1e-6
        motion_type = str(
            config.get(
                "motion_type",
                "smooth_merge" if has_lateral_change and speed_mps > 0.0 else "offset_follow",
            )
        )
        merge_start_distance = float(config.get("merge_start_distance", 0.0))
        if merge_start_distance < 0.0:
            raise ValueError(f"scripted vehicle merge_start_distance must be non-negative, route_index={route_index}")
        merge_distance = config.get("merge_distance")
        if merge_distance is None:
            merge_distance = speed_mps * lane_change_duration
        merge_distance = float(merge_distance)
        if has_lateral_change and motion_type == "smooth_merge" and merge_distance <= 0.0:
            raise ValueError(f"scripted vehicle merge_distance must be positive, route_index={route_index}")

        start_transform = route_transform_with_merge_by_distance(
            route,
            route_index,
            0.0,
            start_lateral_offset,
            end_lateral_offset,
            merge_start_distance,
            merge_distance,
        )

        if speed_mps > 0.0:
            end_transform = route_transform_with_merge_by_distance(
                route,
                route_index,
                speed_mps * duration,
                start_lateral_offset,
                end_lateral_offset,
                merge_start_distance,
                merge_distance,
            )
        else:
            end_transform = route_transform_with_offset(
                route,
                route_index,
                lateral_offset=end_lateral_offset,
            )

        entry = {
            "actor": None,
            "route": route,
            "route_index": route_index,
            "start_time": float(config["start_time"]),
            "trigger_distance": trigger_distance,
            "triggered_at_time": None,
            "duration": duration,
            "lane_change_duration": lane_change_duration,
            "remove_after_duration": bool(config.get("remove_after_duration", False)),
            "remove_after_ego_passed_m": config.get("remove_after_ego_passed_m"),
            "freeze_after_ego_passed_s": freeze_after_ego_passed_s,
            "start_lateral_offset": start_lateral_offset,
            "end_lateral_offset": end_lateral_offset,
            "motion_type": motion_type,
            "merge_start_distance": merge_start_distance,
            "merge_distance": merge_distance,
            "start_transform": start_transform,
            "start_location": start_transform.location,
            "end_location": end_transform.location,
            "rotation": start_transform.rotation,
            "speed_kmh": speed_kmh,
            "speed_mps": speed_mps,
            "ego_passed_time": None,
            "frozen": False,
            "freeze_transform": None,
            "path_points": [],
        }

        scripted_entries.append(entry)

        print(
            "    Scripted vehicle: scheduled "
            f"(route index={route_index}, "
            f"{f'trigger_distance={trigger_distance:.2f}m, ' if trigger_distance is not None else ''}"
            f"start_time={entry['start_time']:.2f}s, "
            f"duration={duration:.2f}s, "
            f"speed={speed_kmh:.2f}km/h, "
            f"motion={motion_type})"
        )

    return scripted_entries


def update_scripted_vehicle_obstacles(env, scripted_entries, sim_time):
    for entry in scripted_entries:
        if entry.get("finished", False):
            continue

        route = entry["route"]

        start_time = entry["start_time"]
        trigger_distance = entry.get("trigger_distance")
        duration = entry["duration"]
        lane_change_duration = entry.get("lane_change_duration", duration)
        route_index = entry["route_index"]

        start_lateral_offset = entry["start_lateral_offset"]
        end_lateral_offset = entry["end_lateral_offset"]

        speed_mps = entry.get("speed_mps", 0.0)
        motion_type = entry.get("motion_type", "offset_follow")
        merge_start_distance = entry.get("merge_start_distance", 0.0)
        merge_distance = entry.get("merge_distance", speed_mps * lane_change_duration)

        if trigger_distance is not None and entry.get("triggered_at_time") is None:
            ego_vehicle = getattr(env, "ego_vehicle", None)
            if ego_vehicle is None:
                continue
            ego_s = project_location_to_route_s(route, ego_vehicle.get_location())
            obstacle_s = project_location_to_route_s(route, entry["start_location"])
            distance_ahead = obstacle_s - ego_s
            if 0.0 <= distance_ahead <= trigger_distance:
                entry["triggered_at_time"] = sim_time
                print(
                    "    Scripted vehicle triggered "
                    f"(route index={route_index}, time={sim_time:.2f}s, "
                    f"route_distance={distance_ahead:.2f}m)"
                )

        effective_start_time = entry.get("triggered_at_time") if trigger_distance is not None else start_time
        if effective_start_time is None or sim_time < effective_start_time:
            continue
        else:
            elapsed = sim_time - effective_start_time

        actor = entry["actor"]
        if actor is None:
            actor = env.spawn_obstacle_vehicle(entry["start_transform"])
            if actor is None:
                raise RuntimeError(f"脚本动态车生成失败，route_index={route_index}")
            entry["actor"] = actor
            print(
                "    Scripted vehicle spawned "
                f"(route index={route_index}, time={sim_time:.2f}s)"
            )

        if entry.get("frozen", False):
            freeze_transform = entry["freeze_transform"]
            actor.set_transform(freeze_transform)
            env.set_scripted_actor_velocity(actor, (0.0, 0.0))
            continue

        remove_after_ego_passed_m = entry.get("remove_after_ego_passed_m")
        freeze_after_ego_passed_s = entry.get("freeze_after_ego_passed_s")
        if (
            elapsed > duration
            and entry.get("remove_after_duration", False)
            and remove_after_ego_passed_m is None
            and freeze_after_ego_passed_s is None
        ):
            destroy_scripted_vehicle(env, entry, sim_time, "duration")
            continue

        # 横向插值进度，用于 cut-in；车辆纵向行驶时间仍由 duration 控制
        if sim_time < effective_start_time:
            lateral_ratio = 0.0
        elif sim_time > effective_start_time + lane_change_duration:
            lateral_ratio = 1.0
        else:
            lateral_ratio = elapsed / lane_change_duration

        lateral_offset = (
            start_lateral_offset
            + lateral_ratio * (end_lateral_offset - start_lateral_offset)
        )

        # ==================================================
        # 情况 1：speed_kmh > 0
        # 低速前车：沿 route 前进，并在 duration 后停止
        # ==================================================
        if speed_mps > 0.0:
            # 关键：限制运动时间，超过 duration 后不再继续前进
            move_elapsed = min(elapsed, duration)
            move_distance = speed_mps * move_elapsed

            if motion_type == "smooth_merge":
                current_transform = route_transform_with_merge_by_distance(
                    route,
                    route_index,
                    move_distance,
                    start_lateral_offset,
                    end_lateral_offset,
                    merge_start_distance,
                    merge_distance,
                )
            else:
                current_transform = route_transform_with_offset_by_distance(
                    route,
                    route_index,
                    move_distance,
                    lateral_offset,
                )

            # 保持生成时的高度，避免车辆飘起或陷入地面
            if "spawn_z" in entry:
                current_transform.location.z = entry["spawn_z"]

            actor.set_transform(current_transform)
            if elapsed <= duration:
                entry["path_points"].append(
                    (current_transform.location.x, current_transform.location.y)
                )

            # duration 结束后，速度置零
            if elapsed >= duration:
                velocity = (0.0, 0.0)
            else:
                yaw_rad = math.radians(current_transform.rotation.yaw)
                velocity = (
                    speed_mps * math.cos(yaw_rad),
                    speed_mps * math.sin(yaw_rad),
                )

            env.set_scripted_actor_velocity(actor, velocity)

        # ==================================================
        # 情况 2：speed_kmh == 0
        # 原逻辑：同一个 route_index 上做横向插值
        # 用于动态切入车 cut-in
        # ==================================================
        else:
            start = entry["start_location"]
            end = entry["end_location"]

            if sim_time < effective_start_time:
                ratio = 0.0
                velocity = (0.0, 0.0)
            elif sim_time > effective_start_time + duration:
                ratio = 1.0
                velocity = (0.0, 0.0)
            else:
                ratio = (sim_time - effective_start_time) / duration
                velocity = (
                    (end.x - start.x) / duration,
                    (end.y - start.y) / duration,
                )

            location = carla.Location(
                x=start.x + ratio * (end.x - start.x),
                y=start.y + ratio * (end.y - start.y),
                z=start.z + ratio * (end.z - start.z),
            )

            actor.set_transform(carla.Transform(location, entry["rotation"]))
            env.set_scripted_actor_velocity(actor, velocity)
            if elapsed <= duration:
                entry["path_points"].append((location.x, location.y))

        if entry.get("remove_after_duration", False) and remove_after_ego_passed_m is not None:
            ego_s = project_location_to_route_s(route, env.ego_vehicle.get_location())
            obstacle_s = project_location_to_route_s(route, actor.get_location())
            if ego_s - obstacle_s >= float(remove_after_ego_passed_m):
                if freeze_after_ego_passed_s is None:
                    destroy_scripted_vehicle(env, entry, sim_time, "ego_passed")
                    continue
                if entry.get("ego_passed_time") is None:
                    entry["ego_passed_time"] = sim_time

        if (
            freeze_after_ego_passed_s is not None
            and entry.get("ego_passed_time") is not None
            and not entry.get("frozen", False)
            and sim_time - entry["ego_passed_time"] >= freeze_after_ego_passed_s
        ):
            freeze_scripted_vehicle(env, entry, sim_time, "ego_passed")


if __name__ == "__main__":
    print("=" * 50)
    print("CILQR Trajectory Tracking - CARLA Simulation")
    print("=" * 50)
    print(f"Selected map config: {selected_map} ({map_config['display_name']})")

    print("\n[1/5] Initializing CARLA environment...")
    env = Env(
        display_method=display_mode,
        dt=simu_step,
        max_steer_rad=steer_limit_rad,
        no_rendering=fast_no_rendering,
        town_name=town_name,
        force_reload_world=force_reload_world,
    )
    env.clean()
    spawn_points = env.map.get_spawn_points()
    loaded_map_name = env.map.name.split("/")[-1]
    print(f"    Map: {env.map.name}")
    print(f"    Requested map: {town_name}")
    print(f"    Spawn points: {len(spawn_points)}")
    print(f"    CARLA no rendering: {fast_no_rendering}")
    print(f"    Draw green route debug: {draw_route_debug}")
    print(f"    Force reload world: {force_reload_world}")

    if start_idx >= len(spawn_points) or end_idx >= len(spawn_points):
        raise IndexError(
            f"Invalid start/end index: start={start_idx}, end={end_idx}, "
            f"available={len(spawn_points)} on map {loaded_map_name}"
        )

    print(f"\n[2/5] Spawning ego vehicle (start: {start_idx}, end: {end_idx})...")
    env.reset(spawn_point=spawn_points[start_idx])

    print(f"\n[3/5] Initializing CILQR controller...")
    print(f"    Horizon: {ilqr_horizon} steps")
    print(f"    Max iLQR iterations: {ilqr_max_iter}")
    print(f"    Target speed: {target_v} km/h")
    print(f"    Time step: {simu_step} s")

    dynamic_model = CILQRVehicle(
        actor=env.ego_vehicle,
        horizon=ilqr_horizon,
        target_v=target_v,
        delta_t=simu_step,
        max_iter=ilqr_max_iter,
        steer_bound=steer_limit_rad,
    )
    dynamic_model.enable_obstacle_cost = enable_obstacle_avoidance
    dynamic_model.enable_obstacle_corridor_passage = bool(
        map_config.get("enable_obstacle_corridor_passage", False)
    )
    applied_model_overrides = {}
    for attr_name in MODEL_PARAM_OVERRIDES:
        if attr_name not in map_config:
            continue
        override_value = map_config[attr_name]
        resolved_attr_name = resolve_override_attr(dynamic_model, attr_name)
        cast_value = cast_override_value(dynamic_model, resolved_attr_name, override_value)
        setattr(dynamic_model, resolved_attr_name, cast_value)
        applied_model_overrides[attr_name] = cast_value
    if applied_model_overrides:
        print("    CILQR model overrides:")
        for attr_name, override_value in applied_model_overrides.items():
            print(f"      {attr_name} = {override_value}")

    initial_state, _ = dynamic_model.get_state_carla()
    init_x, init_y, init_yaw, init_speed = initial_state[:4]
    start_location = env.ego_vehicle.get_location()
    print("\n[4/5] Planning route from actual ego position...")
    grp = GlobalRoutePlanner(env.map, sample_res)
    manual_route_points = map_config.get("manual_route_points")
    route_via_indices = []
    if manual_route_points:
        route = build_manual_route(
            manual_route_points,
            repeat_count=int(map_config.get("route_repeat_count", 1)),
        )
        end_location = route[-1][0].transform.location
        print("    Manual route points enabled.")
    else:
        end_location = spawn_points[end_idx].location
        route_via_indices = [int(value) for value in map_config.get("route_via_indices", [])]
        for route_via_index in route_via_indices:
            if route_via_index < 0 or route_via_index >= len(spawn_points):
                raise IndexError(
                    f"Invalid route_via_indices entry: {route_via_index}, "
                    f"available={len(spawn_points)} on map {loaded_map_name}"
                )

        route_locations = [start_location]
        route_locations.extend(spawn_points[index].location for index in route_via_indices)
        route_locations.append(end_location)
        route = trace_route_through_locations(grp, route_locations)
        route = append_route_endpoint(
            route,
            end_location,
            end_yaw=spawn_points[end_idx].rotation.yaw,
            lane_width=getattr(route[-1][0], "lane_width", 3.5),
        )
    if len(route) == 0:
        raise RuntimeError("Global route planner returned an empty route.")
    if route_via_indices:
        print(f"    Route via spawn indices: {route_via_indices}")
    require_route_completion = (bool(route_via_indices) or bool(manual_route_points)) and start_idx == end_idx
    route_end_index = map_config.get("route_end_index")
    if route_end_index is not None:
        route_end_index = int(route_end_index)
        if route_end_index < 1 or route_end_index >= len(route):
            raise IndexError(
                f"route_end_index={route_end_index} 超出当前路线范围，"
                f"当前路线点数={len(route)}"
            )
        route = route[: route_end_index + 1]
        end_location = route[-1][0].transform.location

    agent = CILQRAgent(env, dynamic_model, dt=simu_step)
    agent.enable_obstacle_avoidance = enable_obstacle_avoidance
    agent.enable_obstacle_reference_shaping = enable_obstacle_reference_shaping
    applied_agent_overrides = {}
    for attr_name in AGENT_PARAM_OVERRIDES:
        if attr_name not in map_config:
            continue
        resolved_attr_name = resolve_override_attr(agent, attr_name)
        cast_value = cast_override_value(agent, resolved_attr_name, map_config[attr_name])
        setattr(agent, resolved_attr_name, cast_value)
        applied_agent_overrides[attr_name] = cast_value
    if applied_agent_overrides:
        print("    CILQR agent overrides:")
        for attr_name, override_value in applied_agent_overrides.items():
            print(f"      {attr_name} = {override_value}")
    agent.set_start_end_transforms(start_idx, end_idx)
    if manual_route_points or route_end_index is not None:
        agent._end_transform = route[-1][0].transform
    agent.set_route(route)

    if agent._route_cache is not None:
        route_points = np.array(agent._route_cache["path_points"], dtype=float)
    else:
        route_points = []
        for wp, _ in route:
            wp_t = wp.transform
            route_points.append([wp_t.location.x, wp_t.location.y])
        route_points = np.array(route_points, dtype=float)

    if draw_route_debug:
        draw_route_points(
            env.world,
            route_points,
            z=0.5,
            color=(0, 255, 0),
            life_time=route_draw_life_time,
            draw_lines=False,
            point_size=0.14,
            line_thickness=0.18,
        )

    obstacle_markers = []
    pedestrian_markers = []
    scripted_pedestrian_entries = []
    scripted_vehicle_entries = []
    if spawn_static_obstacle_demo:
        obstacle_markers = spawn_static_obstacles(
            env,
            route,
            static_obstacle_route_groups,
            static_obstacles,
        )
    elif static_obstacle_route_groups or static_obstacles:
        raise ValueError("配置了静态障碍物，但 spawn_static_obstacles=false")

    pedestrian_markers, scripted_pedestrian_entries = spawn_pedestrian_crossings(
        env,
        route,
        pedestrian_crossings,
    )
    scripted_vehicle_entries = spawn_scripted_vehicle_obstacles(
        env,
        route,
        scripted_vehicle_obstacles,
    )
    update_scripted_pedestrian_crossings(env, scripted_pedestrian_entries, 0.0)
    update_scripted_vehicle_obstacles(env, scripted_vehicle_entries, 0.0)

    first_wp = route[0][0].transform.location
    if len(route) > 1:
        second_wp = route[1][0].transform.location
        route_yaw = np.degrees(np.arctan2(second_wp.y - first_wp.y, second_wp.x - first_wp.x))
    else:
        route_yaw = route[0][0].transform.rotation.yaw

    heading_error = (route_yaw - init_yaw + 180.0) % 360.0 - 180.0
    print(
        "\n[debug] Spawn consistency check:"
        f"\n    chosen_spawn=({agent._start_transform.location.x:.2f}, {agent._start_transform.location.y:.2f}, yaw={agent._start_transform.rotation.yaw:.2f})"
        f"\n    actual_vehicle=({init_x:.2f}, {init_y:.2f}, yaw={init_yaw:.2f}, v={init_speed:.2f})"
        f"\n    route_first=({first_wp.x:.2f}, {first_wp.y:.2f})"
        f"\n    route_yaw={route_yaw:.2f}, heading_error={heading_error:.2f} deg"
        f"\n    initial_error={np.hypot(init_x - agent._start_transform.location.x, init_y - agent._start_transform.location.y):.2f} m"
    )

    if env.display_method == "pygame":
        print("\n[display] Initializing pygame display...")
        env.init_display()

    print("\n[5/5] Starting simulation...")
    print("-" * 50)

    if "CILQR_MAX_STEPS" in os.environ:
        max_sim_steps = int(os.environ["CILQR_MAX_STEPS"])
    else:
        max_sim_time_s = float(map_config.get("max_sim_time_s", 300.0))
        max_sim_steps = int(math.ceil(max_sim_time_s / simu_step))

    trajectory = []
    yaws = []
    velocities = []
    accelerations = []
    jerks = []
    steerings = []
    steering_rates = []
    reference_speeds = []
    times = []
    compute_times = []
    solve_times = []
    solve_profiles = []
    loop_profiles = []
    lateral_errors = []
    obstacle_clearances = []

    trajectory.append([init_x, init_y])
    yaws.append(init_yaw)
    velocities.append(init_speed)
    accelerations.append(0.0)
    jerks.append(0.0)
    steerings.append(0.0)
    steering_rates.append(0.0)
    reference_speeds.append(float(getattr(agent, "_last_reference_speed", target_v / 3.6)))
    times.append(0.0)
    solve_times.append(0.0)
    lateral_errors.append(calculate_lateral_error([init_x, init_y], route_points))
    obstacle_clearances.append(float("inf"))

    try:
        for step in range(max_sim_steps):
            loop_start = time.perf_counter()
            phase_time = time.perf_counter()
            update_scripted_vehicle_obstacles(
                env,
                scripted_vehicle_entries,
                step * simu_step,
            )
            update_scripted_pedestrian_crossings(
                env,
                scripted_pedestrian_entries,
                step * simu_step,
            )
            scripted_update_ms = (time.perf_counter() - phase_time) * 1000.0

            try:
                phase_time = time.perf_counter()
                a_opt, delta_opt, pred_state = agent.run_step()
                agent_run_ms = (time.perf_counter() - phase_time) * 1000.0
                ct = (time.perf_counter() - loop_start) * 1000
                compute_times.append(ct)
                solve_time_ms = agent._last_solve_time_ms
                if getattr(dynamic_model, "last_solve_profile", None):
                    solve_profiles.append(dynamic_model.last_solve_profile.copy())

                phase_time = time.perf_counter()
                applied_control = env.step([a_opt, delta_opt])
                env_step_ms = (time.perf_counter() - phase_time) * 1000.0

                phase_time = time.perf_counter()
                actual_state, height = dynamic_model.get_state_carla()
                x, y, yaw, speed = actual_state[:4]
                velocity = env.ego_vehicle.get_velocity()
                vx = velocity.x
                vy = velocity.y
                omega = env.ego_vehicle.get_angular_velocity().z
                state_read_ms = (time.perf_counter() - phase_time) * 1000.0
                bookkeeping_start = time.perf_counter()

                if step % debug_interval == 0:
                    pred_x, pred_y, pred_yaw, pred_v, _, _ = pred_state[0]
                    print(
                        f"[main] step={step}, "
                        f"actual=({x:.2f}, {y:.2f}, yaw={yaw:.3f}, v={speed:.3f}), "
                        f"pred=({pred_x:.2f}, {pred_y:.2f}, yaw={pred_yaw:.3f}, v={pred_v:.3f}), "
                        f"vx={vx:.3f}, vy={vy:.3f}, omega={omega:.3f}, "
                        f"obstacles={agent._last_obstacle_count}, "
                        f"steer_cmd={delta_opt:.3f}, acc_cmd={a_opt:.3f}, "
                        f"carla_steer={applied_control.steer:.3f}, "
                        f"throttle={applied_control.throttle:.3f}, brake={applied_control.brake:.3f}"
                    )

                trajectory.append([x, y])
                yaws.append(yaw)
                actual_acc = (speed - velocities[-1]) / simu_step
                actual_acc = float(np.clip(actual_acc, acc_log_lower_bound, acc_log_upper_bound))
                actual_jerk = (actual_acc - accelerations[-1]) / simu_step
                steering_rate = (delta_opt - steerings[-1]) / simu_step
                velocities.append(speed)
                accelerations.append(actual_acc)
                jerks.append(actual_jerk)
                steerings.append(delta_opt)
                steering_rates.append(steering_rate)
                reference_speeds.append(float(getattr(agent, "_last_reference_speed", target_v / 3.6)))
                times.append((step + 1) * simu_step)
                solve_times.append(solve_time_ms)
                lateral_errors.append(calculate_lateral_error([x, y], route_points))
                obstacle_clearances.append(agent._last_min_obstacle_clearance)

                if step % trace_interval == 0:
                    print(
                        f"    Trace {step}: t={(step + 1) * simu_step:.2f}s, "
                        f"acc={actual_acc:.3f} m/s^2, jerk={actual_jerk:.3f} m/s^3"
                    )

                if env.display_method == "pygame":
                    env.hud.tick(env, env.clock)
                    if step == 0:
                        env.display.fill((0, 0, 0))
                    env.hud.render(env.display)
                    pygame.display.flip()
                    if env.check_quit():
                        break

                dist_to_end = np.linalg.norm([
                    x - agent._end_transform.location.x,
                    y - agent._end_transform.location.y,
                ])

                if step % 50 == 0:
                    print(
                        f"    Step {step}: pos=({x:.1f}, {y:.1f}), "
                        f"speed={speed*3.6:.1f} km/h, dist={dist_to_end:.1f}m, "
                        f"steer_rate={steering_rate:.3f} rad/s"
                    )

                bookkeeping_ms = (time.perf_counter() - bookkeeping_start) * 1000.0
                loop_profile = {
                    "loop_until_control_ms": ct,
                    "scripted_update_ms": scripted_update_ms,
                    "agent_run_ms": agent_run_ms,
                    "env_step_ms": env_step_ms,
                    "state_read_ms": state_read_ms,
                    "bookkeeping_ms": bookkeeping_ms,
                    "full_loop_ms": (time.perf_counter() - loop_start) * 1000.0,
                }
                loop_profile.update(getattr(agent, "_last_step_profile", {}))
                loop_profiles.append(loop_profile)

                if require_route_completion and len(agent._waypoints_queue) == 0:
                    print("\n>>> Destination reached! <<<")
                    break

                if not require_route_completion and dist_to_end < arrival_distance_m:
                    print("\n>>> Destination reached! <<<")
                    break

            except Exception as e:
                print(f"Warning: {e}")
                raise

    except KeyboardInterrupt:
        print("\nSimulation interrupted")

    print("\nPlotting results...")
    trajectory = np.array(trajectory)
    yaws = np.array(yaws)
    velocities = np.array(velocities)
    accelerations = np.array(accelerations)
    jerks = np.array(jerks)
    steerings = np.array(steerings)
    steering_rates = np.array(steering_rates)
    reference_speeds = np.array(reference_speeds)
    times = np.array(times)
    solve_times = np.array(solve_times)
    lateral_errors = np.array(lateral_errors)
    obstacle_clearances = np.array(obstacle_clearances)

    if len(times) > 0:
        fig, axs = plt.subplots(3, 2, figsize=(16, 14))

        axs[0, 0].plot(
            trajectory[:, 0],
            trajectory[:, 1],
            label="Vehicle Path",
            color="darkorange",
            linewidth=2,
        )
        axs[0, 0].scatter(
            trajectory[0, 0],
            trajectory[0, 1],
            color="green",
            label="Start",
            s=100,
            zorder=5,
        )
        axs[0, 0].scatter(
            agent._end_transform.location.x,
            agent._end_transform.location.y,
            color="red",
            label="End",
            s=100,
            zorder=5,
        )

        axs[0, 0].plot(
            route_points[:, 0],
            route_points[:, 1],
            color="royalblue",
            linestyle="--",
            linewidth=1.8,
            label="Planned Route",
            alpha=0.9,
            zorder=3,
        )
        if obstacle_markers:
            obstacle_markers_arr = np.array(obstacle_markers, dtype=float)
            axs[0, 0].scatter(
                obstacle_markers_arr[:, 0],
                obstacle_markers_arr[:, 1],
                marker="X",
                color="red",
                label="Static Obstacles",
                s=150,
                zorder=6,
            )
        if pedestrian_markers:
            for marker_index, (start_marker, end_marker) in enumerate(pedestrian_markers):
                label = "Pedestrian Crossing" if marker_index == 0 else None
                axs[0, 0].plot(
                    [start_marker[0], end_marker[0]],
                    [start_marker[1], end_marker[1]],
                    color="magenta",
                    linestyle=":",
                    linewidth=2,
                    label=label,
                    zorder=5,
                )
        if scripted_vehicle_entries:
            path_label_used = False
            for entry in scripted_vehicle_entries:
                path_points = np.asarray(entry.get("path_points", []), dtype=float)
                if path_points.ndim != 2 or path_points.shape[0] < 2:
                    continue
                label = "Dynamic Obstacle Path" if not path_label_used else None
                axs[0, 0].plot(
                    path_points[:, 0],
                    path_points[:, 1],
                    color="red",
                    linestyle="--",
                    linewidth=2,
                    label=label,
                    zorder=5,
                )
                path_label_used = True
        axs[0, 0].set_title("Vehicle Path and Planned Route", fontsize=14)
        axs[0, 0].set_xlabel("X Position", fontsize=12)
        axs[0, 0].set_ylabel("Y Position", fontsize=12)
        axs[0, 0].legend(loc="upper left", fontsize=10)
        axs[0, 0].grid(True, alpha=0.5)
        plot_xlim, plot_ylim = calculate_trajectory_plot_limits(
            route_points,
            trajectory,
            agent._end_transform.location,
            obstacle_markers,
            pedestrian_markers,
            scripted_vehicle_entries,
        )
        axs[0, 0].set_xlim(plot_xlim)
        axs[0, 0].set_ylim(plot_ylim)
        axs[0, 0].set_aspect("auto")

        axs[0, 1].plot(
            times,
            velocities,
            label="Velocity (m/s)",
            color="royalblue",
            linewidth=2,
        )
        if len(reference_speeds) == len(times):
            axs[0, 1].plot(
                times,
                reference_speeds,
                label="Local reference (m/s)",
                color="black",
                linestyle="-.",
                linewidth=1.6,
            )
        axs[0, 1].axhline(
            y=target_v / 3.6,
            color="r",
            linestyle="--",
            label=f"Global target ({target_v/3.6:.1f} m/s)",
        )
        axs[0, 1].set_title("Velocity over Time", fontsize=14)
        axs[0, 1].set_xlabel("Time (s)", fontsize=12)
        axs[0, 1].set_ylabel("Velocity (m/s)", fontsize=12)
        axs[0, 1].legend(loc="upper right", fontsize=10)
        axs[0, 1].grid(True, alpha=0.5)

        axs[1, 0].plot(
            times,
            accelerations,
            label="Acceleration (m/s^2)",
            color="orange",
            linewidth=2,
        )
        axs[1, 0].axhline(y=0, color="k", linestyle="-", alpha=0.3)
        axs[1, 0].set_title("Acceleration over Time", fontsize=14)
        axs[1, 0].set_xlabel("Time (s)", fontsize=12)
        axs[1, 0].set_ylabel("Acceleration (m/s^2)", fontsize=12)
        axs[1, 0].legend(loc="upper right", fontsize=10)
        axs[1, 0].grid(True, alpha=0.5)

        axs[1, 1].plot(
            times,
            steerings,
            label="Steering Angle (rad)",
            color="green",
            linewidth=2,
        )
        axs[1, 1].axhline(y=0, color="k", linestyle="-", alpha=0.3)
        axs[1, 1].set_title("Steering Angle over Time", fontsize=14)
        axs[1, 1].set_xlabel("Time (s)", fontsize=12)
        axs[1, 1].set_ylabel("Steering Angle (rad)", fontsize=12)
        axs[1, 1].legend(loc="upper right", fontsize=10)
        axs[1, 1].grid(True, alpha=0.5)

        axs[2, 0].plot(
            times,
            solve_times,
            label="Solve Time (ms)",
            color="purple",
            linewidth=1.5,
        )
        axs[2, 0].axhline(
            y=simu_step * 1000.0,
            color="red",
            linestyle="--",
            label=f"Real-time Limit ({simu_step * 1000:.0f}ms)",
            linewidth=2,
        )
        avg_solve_time = np.mean(solve_times[1:]) if len(solve_times) > 1 else 0.0
        axs[2, 0].axhline(
            y=avg_solve_time,
            color="orange",
            linestyle=":",
            label=f"Avg ({avg_solve_time:.1f}ms)",
            linewidth=2,
        )
        axs[2, 0].set_title("CILQR Solve Time over Time", fontsize=14)
        axs[2, 0].set_xlabel("Time (s)", fontsize=12)
        axs[2, 0].set_ylabel("Solve Time (ms)", fontsize=12)
        axs[2, 0].legend(loc="upper right", fontsize=10)
        axs[2, 0].grid(True, alpha=0.5)

        axs[2, 1].plot(
            times,
            lateral_errors,
            label="Lateral Error (m)",
            color="crimson",
            linewidth=1.5,
        )
        axs[2, 1].axhline(y=0, color="black", linestyle="-", linewidth=0.5, alpha=0.5)
        axs[2, 1].fill_between(times, lateral_errors, 0, alpha=0.3, color="crimson")
        max_lateral_error = np.max(lateral_errors) if len(lateral_errors) > 0 else 0.0
        avg_lateral_error = np.mean(lateral_errors) if len(lateral_errors) > 0 else 0.0
        std_lateral_error = np.std(lateral_errors) if len(lateral_errors) > 0 else 0.0
        axs[2, 1].axhline(
            y=max_lateral_error,
            color="darkred",
            linestyle="--",
            alpha=0.8,
            label=f"Max ({max_lateral_error:.3f}m)",
            linewidth=2,
        )
        axs[2, 1].axhline(
            y=avg_lateral_error,
            color="orange",
            linestyle=":",
            alpha=0.8,
            label=f"Avg ({avg_lateral_error:.3f}m)",
            linewidth=2,
        )
        axs[2, 1].axhline(
            y=avg_lateral_error + std_lateral_error,
            color="gray",
            linestyle="-.",
            alpha=0.5,
            label=f"+sigma ({std_lateral_error:.3f}m)",
        )
        axs[2, 1].set_title("Lateral Tracking Error over Time", fontsize=14)
        axs[2, 1].set_xlabel("Time (s)", fontsize=12)
        axs[2, 1].set_ylabel("Lateral Error (m)", fontsize=12)
        axs[2, 1].legend(loc="upper right", fontsize=10)
        axs[2, 1].grid(True, alpha=0.5)
        upper_error = max_lateral_error * 1.3 if max_lateral_error > 0 else 0.5
        axs[2, 1].set_ylim([0.0, upper_error])

        plt.subplots_adjust(hspace=0.45, wspace=0.3)

        save_path = build_result_save_path(selected_map)
        csv_save_path = pathlib.Path(save_path).with_suffix(".csv")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Result saved to: {save_path}")

        with open(csv_save_path, "w", encoding="utf-8-sig", newline="") as csv_file:
            csv_file.write("场景,step,time,x,y,yaw,speed,ac,steer,solve_time,lat_error,min_obstacle_dist,\n")
            for step_index in range(len(times)):
                min_obstacle_dist = (
                    f"{obstacle_clearances[step_index]:.6f}"
                    if np.isfinite(obstacle_clearances[step_index])
                    else ""
                )
                csv_file.write(
                    f"{selected_map},"
                    f"{step_index},"
                    f"{times[step_index]:.6f},"
                    f"{trajectory[step_index, 0]:.6f},"
                    f"{trajectory[step_index, 1]:.6f},"
                    f"{yaws[step_index]:.6f},"
                    f"{velocities[step_index]:.6f},"
                    f"{accelerations[step_index]:.6f},"
                    f"{steerings[step_index]:.6f},"
                    f"{solve_times[step_index]:.6f},"
                    f"{lateral_errors[step_index]:.6f},"
                    f"{min_obstacle_dist},\n"
                )
        print(f"Trace CSV saved to: {csv_save_path}")

        print("\n" + "=" * 50)
        print("Simulation Statistics:")
        print(f"  Total steps: {len(times)}")
        print(f"  Simulation time: {times[-1]:.2f} s")
        avg_compute_time = np.mean(compute_times) if len(compute_times) > 0 else 0.0
        max_compute_time = np.max(compute_times) if len(compute_times) > 0 else 0.0
        print(f"  Average compute time: {avg_compute_time:.2f} ms")
        print(f"  Max compute time: {max_compute_time:.2f} ms")
        print(f"  Average CILQR solve time: {avg_solve_time:.2f} ms")
        if solve_profiles:
            print("  CILQR profile avg/max:")
            profile_keys = [
                "total_ms",
                "obstacle_cache_ms",
                "backward_ms",
                "forward_line_search_ms",
                "backward_linearize_dynamics_ms",
                "backward_running_derivatives_ms",
                "backward_q_matrix_ms",
                "backward_solve_ms",
                "backward_value_update_ms",
            ]
            for profile_key in profile_keys:
                values = np.array(
                    [profile.get(profile_key, 0.0) for profile in solve_profiles],
                    dtype=float,
                )
                print(
                    f"    {profile_key}: avg={np.mean(values):.3f} ms, "
                    f"max={np.max(values):.3f} ms"
                )
        if loop_profiles:
            print("  Outer loop profile avg/max:")
            loop_profile_keys = [
                "full_loop_ms",
                "loop_until_control_ms",
                "scripted_update_ms",
                "agent_run_ms",
                "agent_get_state_ms",
                "agent_purge_ms",
                "agent_obstacle_scan_ms",
                "agent_pedestrian_scan_ms",
                "agent_reference_ms",
                "agent_solve_ms",
                "agent_postprocess_ms",
                "env_step_ms",
                "state_read_ms",
                "bookkeeping_ms",
            ]
            for profile_key in loop_profile_keys:
                values = np.array(
                    [profile.get(profile_key, 0.0) for profile in loop_profiles],
                    dtype=float,
                )
                print(
                    f"    {profile_key}: avg={np.mean(values):.3f} ms, "
                    f"max={np.max(values):.3f} ms"
                )
        max_abs_acceleration = np.max(np.abs(accelerations[1:])) if len(accelerations) > 1 else 0.0
        avg_abs_jerk = np.mean(np.abs(jerks[1:])) if len(jerks) > 1 else 0.0
        avg_abs_steering_rate = np.mean(np.abs(steering_rates[1:])) if len(steering_rates) > 1 else 0.0
        print(f"  Max lateral error: {max_lateral_error:.3f} m")
        print(f"  Average lateral error: {avg_lateral_error:.3f} m")
        print(f"  Max absolute acceleration: {max_abs_acceleration:.3f} m/s^2")
        print(f"  Average absolute jerk: {avg_abs_jerk:.3f} m/s^3")
        print(f"  Average absolute steering angle change rate: {avg_abs_steering_rate:.3f} rad/s")
        finite_clearances = obstacle_clearances[np.isfinite(obstacle_clearances)]
        configured_obstacles = obstacle_markers or pedestrian_markers or scripted_vehicle_entries
        if len(finite_clearances) > 0 and configured_obstacles:
            print(f"  Min predicted obstacle clearance: {np.min(finite_clearances):.3f} m")
        print(f"  Average speed: {np.mean(velocities):.2f} m/s")
        print(f"  Max speed: {np.max(velocities):.2f} m/s")
        if len(reference_speeds) == len(velocities):
            print(f"  Average local reference speed: {np.mean(reference_speeds):.2f} m/s")
        print("=" * 50)

        if show_result_plot:
            plt.show()
        else:
            plt.close(fig)

    if env.display_method == "pygame":
        pygame.quit()

    print("\nDone!")

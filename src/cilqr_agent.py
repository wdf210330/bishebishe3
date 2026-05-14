"""
CILQR Agent - Working version
"""

import math
import os
import sys
import time
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from scipy.interpolate import CubicSpline


class CILQRAgent:
    def __init__(self, env, model, dt=0.1):
        self._env = env
        self._vehicle = env.ego_vehicle
        self._model = model
        self._debug_step = 0
        self._debug_interval = 25
        self._last_solve_time_ms = 0.0
        self._last_reference_speed = float(getattr(model, "target_v", 0.0))
        self._last_reference_accel = 0.0
        self._last_obstacle_count = 0
        self._last_min_obstacle_clearance = float("inf")
        self._last_step_profile = {}
        self._last_gap_debug = None
        self._active_dynamic_bypass = None
        self._world = self._vehicle.get_world()
        self._map = self._world.get_map()

        self._base_min_distance = 2.0
        self._waypoints_queue = deque(maxlen=100000)
        self._route_cache = None
        self._route_start_index = 0
        self._route_progress_s = 0.0
        self._d_dist = 0.4
        self._sample_resolution = 2.0
        self._long_segment_length = max(2.5 * self._sample_resolution, 5.0)
        self._reference_yaw_window = 6.0
        self._curvature_sample_window = 3.0
        self._max_reference_lateral_accel = 1.0
        self._reference_comfort_decel = 1.0
        self._reference_comfort_accel = min(
            max(float(getattr(self._model, "acc_ubound", 1.2)), 0.1),
            0.8,
        )
        self._speed_profile_ds = 0.5
        self._speed_limit_envelope_window = 2.0
        self._smooth_path_ds = 0.5
        self._min_curve_speed = 2.4
        self._projection_min_lookahead = 15.0
        self._projection_time_lookahead = 3.0
        self._lane_bound_inactive = 1.0e6

        self._a_opt = np.array([0.0] * self._model.horizon)
        self._delta_opt = np.array([0.0] * self._model.horizon)
        self._dt = dt

        self._next_states = None

        # CILQR obstacle-cost switch. Set this to False to return to the
        # original pure trajectory-tracking behavior without editing the solver.
        self.enable_obstacle_avoidance = True
        self.obstacle_detection_range = 65.0
        self.enable_obstacle_reference_shaping = False
        self.obstacle_path_lateral_limit = 1.8
        self.obstacle_reference_entry_distance = 26.0
        self.obstacle_reference_full_distance = 9.0
        self.obstacle_reference_return_distance = 22.0
        self.obstacle_reference_anchor_distance = 10.0
        self._obstacle_reference_lateral_limit = 3.6
        self._obstacle_speed_entry_distance = 5.0
        self._obstacle_speed_exit_distance = 7.0
        self._dynamic_vehicle_prediction_time = 3.0
        self._dynamic_vehicle_conflict_lateral = 1.4
        self._dynamic_vehicle_watch_lateral = 4.5
        self._dynamic_vehicle_yield_distance = 28.0
        self._dynamic_vehicle_time_headway = 1.6
        self._dynamic_vehicle_stop_buffer = 5.0
        self._dynamic_vehicle_reference_decel = 2.3
        self._dynamic_waiting_follow_reference_decel = 3.0
        self._dynamic_vehicle_safe_dist = 1.8
        self._dynamic_vehicle_min_decel = 0.3
        self._dynamic_vehicle_comfort_decel = 1.1
        self._dynamic_vehicle_strong_decel = 3.2
        self._dynamic_vehicle_crawl_speed = 1.2
        self._dynamic_vehicle_follow_buffer = 0.8
        self._dynamic_vehicle_follow_time_headway = 0.20
        self._dynamic_vehicle_follow_clearance_margin = 0.65
        self._dynamic_vehicle_follow_speed_deficit_gain = 0.85
        self._dynamic_vehicle_follow_max_slowdown = 1.0
        self._dynamic_unknown_pass_lateral_eps = 0.35
        self._dynamic_overtake_same_lane_lateral = 1.75
        self._dynamic_overtake_min_speed_delta = 0.8
        self._dynamic_overtake_start_distance = 20.0
        self._dynamic_overtake_full_distance = 6.5
        self._dynamic_overtake_return_front_clearance_lengths = 1.2
        self._dynamic_overtake_return_distance = 14.0
        self._dynamic_active_return_front_clearance_lengths = 1.2
        self._dynamic_active_return_distance = 14.0
        self._dynamic_vehicle_rear_release_clearance = 1.0
        self._dynamic_follow_gate_clearance = 16.0
        self._dynamic_lane_change_front_gap = 14.0
        self._dynamic_lane_change_rear_gap = 6.0
        self._dynamic_lane_change_target_lane_tolerance = 1.6
        self._dynamic_lane_change_commit_clearance = 12.0
        self._dynamic_lane_change_commit_profile = 0.72
        self._dynamic_lane_change_commit_lateral_progress = 0.40
        self._dynamic_lane_change_release_lateral_progress = 0.55
        self._dynamic_lane_change_release_pass_profile = 0.80
        self._dynamic_reference_shape_entry_clearance = 14.0
        self._dynamic_require_target_lane_vehicle_for_bypass = False
        self._dynamic_lane_change_reference_lateral_limit = 3.0
        self._dynamic_reference_lateral_step_limit = 0.30

        self.dist_move = 0.2
        self.dist_step = 1.5

    def plan_route(self, start_location, end_location):
        from src.global_route_planner import GlobalRoutePlanner

        grp = GlobalRoutePlanner(self._map, self._sample_resolution)
        self._route = grp.trace_route(start_location, end_location)
        self.set_route(self._route)

    def set_route(self, route):
        self._route = route
        self._waypoints_queue.clear()
        self._route_start_index = 0
        self._route_progress_s = 0.0
        self._active_dynamic_bypass = None
        for waypoint in self._route:
            self._waypoints_queue.append(waypoint)
        self._route_cache = self._build_route_cache(self._route)

    def _build_route_cache(self, route):
        route_entry_points = []
        route_entry_bounds = []
        route_entry_s = []
        path_points = []
        path_bounds = []
        current_s = 0.0
        is_manual_route = True

        for waypoint, _ in route:
            is_manual_route = is_manual_route and bool(getattr(waypoint, "is_manual_route", False))
            loc = waypoint.transform.location
            point = np.array([loc.x, loc.y], dtype=float)
            bounds = np.array(self._reference_lane_bounds(waypoint), dtype=float)
            route_entry_points.append(point)
            route_entry_bounds.append(bounds)

            if len(path_points) == 0 or np.linalg.norm(point - path_points[-1]) > 1e-3:
                if len(path_points) > 0:
                    current_s += float(np.linalg.norm(point - path_points[-1]))
                path_points.append(point)
                path_bounds.append(bounds)

            route_entry_s.append(current_s)

        if len(path_points) < 2:
            return None

        raw_path_points = np.array(path_points, dtype=float)
        raw_path_bounds = np.array(path_bounds, dtype=float)
        raw_segment_lengths = np.hypot(
            np.diff(raw_path_points[:, 0]),
            np.diff(raw_path_points[:, 1]),
        )
        raw_arc_lengths = np.concatenate(([0.0], np.cumsum(raw_segment_lengths)))
        if is_manual_route:
            (
                smooth_source_s,
                path_points,
                path_bounds,
                segment_lengths,
                arc_lengths,
            ) = self._resample_manual_route_centerline(
                raw_path_points,
                raw_path_bounds,
                raw_arc_lengths,
            )
        else:
            (
                smooth_source_s,
                path_points,
                path_bounds,
                segment_lengths,
                arc_lengths,
            ) = self._smooth_route_centerline(raw_path_points, raw_path_bounds, raw_arc_lengths)
        route_entry_s = np.interp(
            np.array(route_entry_s, dtype=float),
            smooth_source_s,
            arc_lengths,
        )

        speed_profile = self._reference_speed_profile(
            path_points,
            arc_lengths,
            segment_lengths,
            0.0,
            end_s=float(arc_lengths[-1]),
        )

        return {
            "entry_points": np.array(route_entry_points, dtype=float),
            "entry_bounds": np.array(route_entry_bounds, dtype=float),
            "entry_s": route_entry_s,
            "raw_path_points": raw_path_points,
            "raw_path_bounds": raw_path_bounds,
            "raw_segment_lengths": raw_segment_lengths,
            "raw_arc_lengths": raw_arc_lengths,
            "smooth_source_s": smooth_source_s,
            "path_points": path_points,
            "path_bounds": path_bounds,
            "segment_lengths": segment_lengths,
            "arc_lengths": arc_lengths,
            "speed_profile": speed_profile,
        }

    def _resample_manual_route_centerline(self, path_points, path_bounds, arc_lengths):
        total_s = float(arc_lengths[-1])
        if total_s <= 1e-6:
            raise ValueError("Manual route length is too short to build a reference path.")

        ds = max(float(self._smooth_path_ds), 0.05)
        source_s = np.arange(0.0, total_s, ds, dtype=float)
        if len(source_s) == 0 or source_s[-1] < total_s:
            source_s = np.append(source_s, total_s)

        sampled_points = np.column_stack(
            (
                np.interp(source_s, arc_lengths, path_points[:, 0]),
                np.interp(source_s, arc_lengths, path_points[:, 1]),
            )
        )
        sampled_bounds = np.column_stack(
            (
                np.interp(source_s, arc_lengths, path_bounds[:, 0]),
                np.interp(source_s, arc_lengths, path_bounds[:, 1]),
            )
        )
        segment_lengths = np.hypot(
            np.diff(sampled_points[:, 0]),
            np.diff(sampled_points[:, 1]),
        )
        sampled_arc_lengths = np.concatenate(([0.0], np.cumsum(segment_lengths)))
        return source_s, sampled_points, sampled_bounds, segment_lengths, sampled_arc_lengths

    def _smooth_route_centerline(self, path_points, path_bounds, arc_lengths):
        if len(path_points) < 4:
            segment_lengths = np.hypot(
                np.diff(path_points[:, 0]),
                np.diff(path_points[:, 1]),
            )
            return (
                arc_lengths,
                path_points,
                path_bounds,
                segment_lengths,
                arc_lengths,
            )

        total_s = float(arc_lengths[-1])
        if total_s <= 1e-6:
            raise ValueError("Route length is too short to build a smooth reference path.")

        ds = max(float(self._smooth_path_ds), 0.05)
        source_s = np.arange(0.0, total_s, ds, dtype=float)
        if len(source_s) == 0 or source_s[-1] < total_s:
            source_s = np.append(source_s, total_s)

        spline_x = CubicSpline(arc_lengths, path_points[:, 0], bc_type="natural")
        spline_y = CubicSpline(arc_lengths, path_points[:, 1], bc_type="natural")
        smooth_points = np.column_stack((spline_x(source_s), spline_y(source_s)))
        smooth_bounds = np.column_stack(
            (
                np.interp(source_s, arc_lengths, path_bounds[:, 0]),
                np.interp(source_s, arc_lengths, path_bounds[:, 1]),
            )
        )

        keep = np.ones(len(smooth_points), dtype=bool)
        if len(smooth_points) > 1:
            keep[1:] = np.linalg.norm(np.diff(smooth_points, axis=0), axis=1) > 1e-5
        source_s = source_s[keep]
        smooth_points = smooth_points[keep]
        smooth_bounds = smooth_bounds[keep]
        if len(smooth_points) < 2:
            raise ValueError("Smooth reference path collapsed to fewer than two points.")

        segment_lengths = np.hypot(
            np.diff(smooth_points[:, 0]),
            np.diff(smooth_points[:, 1]),
        )
        smooth_arc_lengths = np.concatenate(([0.0], np.cumsum(segment_lengths)))
        return source_s, smooth_points, smooth_bounds, segment_lengths, smooth_arc_lengths

    @staticmethod
    def _sample_cached_path(cache, path_s):
        arc_lengths = cache["arc_lengths"]
        path_points = cache["path_points"]
        path_bounds = cache["path_bounds"]
        path_s = float(np.clip(path_s, 0.0, arc_lengths[-1]))
        point = np.array(
            [
                np.interp(path_s, arc_lengths, path_points[:, 0]),
                np.interp(path_s, arc_lengths, path_points[:, 1]),
            ],
            dtype=float,
        )
        bounds = np.array(
            [
                np.interp(path_s, arc_lengths, path_bounds[:, 0]),
                np.interp(path_s, arc_lengths, path_bounds[:, 1]),
            ],
            dtype=float,
        )
        return point, bounds

    def _window_geometry_from_route_cache(self):
        cache = self._route_cache
        if cache is None:
            return None

        total_s = float(cache["arc_lengths"][-1])
        if total_s <= 1e-6:
            return None

        start_s = float(np.clip(self._route_progress_s, 0.0, total_s))
        preview_distance = max(
            self._projection_min_lookahead,
            float(self._model.target_v) * self._dt * (self._model.horizon + 80),
            60.0,
        )
        end_s = min(start_s + preview_distance, total_s)
        if end_s <= start_s + 1e-6:
            return None

        smooth_arc = cache["arc_lengths"]
        start_index = int(np.searchsorted(smooth_arc, start_s, side="right"))
        end_index = int(np.searchsorted(smooth_arc, end_s, side="left"))
        window_s = np.concatenate(([start_s], smooth_arc[start_index:end_index], [end_s]))

        path_points = np.empty((len(window_s), 2), dtype=float)
        cache_points = cache["path_points"]
        path_points[:, 0] = np.interp(window_s, smooth_arc, cache_points[:, 0])
        path_points[:, 1] = np.interp(window_s, smooth_arc, cache_points[:, 1])

        cache_bounds = cache["path_bounds"]
        path_bounds = np.empty((len(window_s), 2), dtype=float)
        path_bounds[:, 0] = np.interp(window_s, smooth_arc, cache_bounds[:, 0])
        path_bounds[:, 1] = np.interp(window_s, smooth_arc, cache_bounds[:, 1])

        if len(path_points) > 1:
            keep = np.ones(len(path_points), dtype=bool)
            deltas = np.diff(path_points, axis=0)
            keep[1:] = np.einsum("ij,ij->i", deltas, deltas) > 1e-8
            path_points = path_points[keep]
            path_bounds = path_bounds[keep]

        if len(path_points) < 2:
            return None

        segment_lengths = np.hypot(
            np.diff(path_points[:, 0]),
            np.diff(path_points[:, 1]),
        )
        arc_lengths = np.concatenate(([0.0], np.cumsum(segment_lengths)))
        origin_s = start_s
        return path_points, path_bounds, segment_lengths, arc_lengths, origin_s

    def _update_cached_route_progress(self, vehicle_speed):
        cache = self._route_cache
        if cache is None:
            return False

        total_s = float(cache["arc_lengths"][-1])
        if total_s <= 1e-6:
            return False

        veh_location = self._vehicle.get_location()
        veh_xy = np.array([veh_location.x, veh_location.y], dtype=float)
        veh_yaw = np.radians(self._vehicle.get_transform().rotation.yaw)
        previous_s = float(np.clip(self._route_progress_s, 0.0, total_s))
        search_back = max(4.0, self._base_min_distance + 0.2 * max(vehicle_speed, 0.0))
        search_forward = max(
            self._projection_min_lookahead,
            self._base_min_distance + self._projection_time_lookahead * max(vehicle_speed, 0.0),
            25.0,
        )
        projected_s, _, _, _ = self._project_to_path(
            veh_xy,
            cache["path_points"],
            cache["arc_lengths"],
            cache["segment_lengths"],
            min_s=max(previous_s - search_back, 0.0),
            max_s=min(previous_s + search_forward, total_s),
            heading_yaw=veh_yaw,
        )
        self._route_progress_s = max(previous_s, float(projected_s))

        new_start_index = int(
            np.searchsorted(cache["entry_s"], self._route_progress_s, side="right") - 1
        )
        new_start_index = min(max(new_start_index, 0), len(cache["entry_s"]) - 1)
        remove_count = max(new_start_index - self._route_start_index, 0)
        for _ in range(min(remove_count, len(self._waypoints_queue))):
            self._waypoints_queue.popleft()
        self._route_start_index = new_start_index

        if total_s - self._route_progress_s <= 1.0:
            self._waypoints_queue.clear()
        return True

    def _window_geometry_from_queue(self):
        path_points = []
        path_bounds = []
        max_points = min(len(self._waypoints_queue), self._model.horizon + 80)
        for i in range(max_points):
            wp, _ = self._waypoints_queue[i]
            loc = wp.transform.location
            point = np.array([loc.x, loc.y], dtype=float)
            if len(path_points) == 0 or np.linalg.norm(point - path_points[-1]) > 1e-3:
                path_points.append(point)
                path_bounds.append(self._reference_lane_bounds(wp))

        if len(path_points) < 2:
            return None

        path_points = np.array(path_points, dtype=float)
        path_bounds = np.array(path_bounds, dtype=float)
        segment_lengths = np.hypot(
            np.diff(path_points[:, 0]),
            np.diff(path_points[:, 1]),
        )
        arc_lengths = np.concatenate(([0.0], np.cumsum(segment_lengths)))
        return path_points, path_bounds, segment_lengths, arc_lengths, 0.0

    def _current_window_geometry(self):
        cached = self._window_geometry_from_route_cache()
        if cached is not None:
            return cached
        return self._window_geometry_from_queue()

    def _speed_profile_for_window(
        self,
        path_points,
        arc_lengths,
        segment_lengths,
        origin_s,
        current_s,
    ):
        if self._route_cache is not None and self._route_cache.get("speed_profile") is not None:
            return (
                self._route_cache["speed_profile"],
                float(origin_s),
                float(origin_s) + float(arc_lengths[-1]),
            )

        return (
            self._reference_speed_profile(
                path_points,
                arc_lengths,
                segment_lengths,
                current_s,
            ),
            0.0,
            float(arc_lengths[-1]),
        )

    def set_start_end_transforms(self, start_idx, end_idx):
        spawn_points = self._map.get_spawn_points()
        if start_idx < len(spawn_points) and end_idx < len(spawn_points):
            self._start_transform = spawn_points[start_idx]
            self._end_transform = spawn_points[end_idx]
        else:
            raise IndexError("Start or end index out of bounds!")

    @staticmethod
    def _normalize_angle(angle):
        while angle > np.pi:
            angle -= 2.0 * np.pi
        while angle < -np.pi:
            angle += 2.0 * np.pi
        return angle

    def _project_to_path(
        self,
        point,
        path_points,
        arc_lengths,
        segment_lengths,
        min_s=None,
        max_s=None,
        heading_yaw=None,
    ):
        point = np.asarray(point, dtype=float)
        segment_count = len(segment_lengths)
        if segment_count <= 0:
            return 0.0, path_points[0], 0.0, 0.0

        start_idx = 0
        end_idx = segment_count
        if min_s is not None or max_s is not None:
            lower_s = 0.0 if min_s is None else float(min_s)
            upper_s = float(arc_lengths[-1]) if max_s is None else float(max_s)
            if upper_s < lower_s:
                lower_s, upper_s = upper_s, lower_s
            start_idx = int(np.searchsorted(arc_lengths[1:], lower_s, side="left"))
            end_idx = int(np.searchsorted(arc_lengths[:-1], upper_s, side="right"))
            start_idx = min(max(start_idx, 0), segment_count - 1)
            end_idx = min(max(end_idx, start_idx + 1), segment_count)

        starts = path_points[start_idx:end_idx]
        ends = path_points[start_idx + 1 : end_idx + 1]
        local_segment_lengths = segment_lengths[start_idx:end_idx]
        segment_vectors = ends - starts
        segment_lengths_sq = np.maximum(local_segment_lengths * local_segment_lengths, 1e-9)
        ratios = np.sum((point - starts) * segment_vectors, axis=1) / segment_lengths_sq
        ratios = np.clip(ratios, 0.0, 1.0)
        projections = starts + ratios[:, None] * segment_vectors
        distances_sq = np.sum((point - projections) * (point - projections), axis=1)

        candidate_s = arc_lengths[start_idx:end_idx] + ratios * local_segment_lengths
        valid = np.ones(len(candidate_s), dtype=bool)
        if min_s is not None:
            valid &= candidate_s >= float(min_s)
        if max_s is not None:
            valid &= candidate_s <= float(max_s)
        if not np.any(valid):
            valid[:] = True

        candidate_indices = np.flatnonzero(valid)
        scores = distances_sq[candidate_indices].copy()
        if heading_yaw is not None:
            segment_yaws = np.arctan2(
                segment_vectors[candidate_indices, 1],
                segment_vectors[candidate_indices, 0],
            )
            yaw_errors = np.arctan2(
                np.sin(segment_yaws - heading_yaw),
                np.cos(segment_yaws - heading_yaw),
            )
            scores += 4.0 * yaw_errors * yaw_errors

        local_idx = int(candidate_indices[int(np.argmin(scores))])
        seg_idx = start_idx + local_idx
        path_s = float(candidate_s[local_idx])
        yaw = float(np.arctan2(segment_vectors[local_idx, 1], segment_vectors[local_idx, 0]))
        lat_axis = np.array([-np.sin(yaw), np.cos(yaw)], dtype=float)
        lateral = float((point - projections[local_idx]) @ lat_axis)
        return path_s, projections[local_idx], yaw, lateral

    def _vehicle_projection_limit(self, vehicle_speed):
        return max(
            self._projection_min_lookahead,
            self._base_min_distance + self._projection_time_lookahead * max(vehicle_speed, 0.0),
        )

    def _sample_path_position(self, path_points, arc_lengths, segment_lengths, path_s):
        path_s = float(np.clip(path_s, 0.0, arc_lengths[-1]))
        seg_idx = int(np.searchsorted(arc_lengths, path_s, side="right") - 1)
        seg_idx = min(max(seg_idx, 0), len(segment_lengths) - 1)
        seg_len = max(float(segment_lengths[seg_idx]), 1e-6)
        ratio = (path_s - arc_lengths[seg_idx]) / seg_len
        ratio = float(np.clip(ratio, 0.0, 1.0))
        p0 = path_points[seg_idx]
        p1 = path_points[seg_idx + 1]
        return p0 + ratio * (p1 - p0)

    def _sample_path(self, path_points, arc_lengths, segment_lengths, path_s):
        path_s = float(np.clip(path_s, 0.0, arc_lengths[-1]))
        pos = self._sample_path_position(path_points, arc_lengths, segment_lengths, path_s)
        s0 = max(path_s - self._reference_yaw_window, 0.0)
        s1 = min(path_s + self._reference_yaw_window, arc_lengths[-1])
        p0 = self._sample_path_position(path_points, arc_lengths, segment_lengths, s0)
        p1 = self._sample_path_position(path_points, arc_lengths, segment_lengths, s1)
        delta = p1 - p0
        if np.linalg.norm(delta) < 1e-6:
            s1 = min(path_s + self._reference_yaw_window, arc_lengths[-1])
            p1 = self._sample_path_position(path_points, arc_lengths, segment_lengths, s1)
            delta = p1 - pos
        if np.linalg.norm(delta) < 1e-6:
            seg_idx = int(np.searchsorted(arc_lengths, path_s, side="right") - 1)
            seg_idx = min(max(seg_idx, 0), len(segment_lengths) - 1)
            delta = path_points[seg_idx + 1] - path_points[seg_idx]
        yaw = float(np.arctan2(delta[1], delta[0]))
        return pos, yaw

    def _reference_yaw_from_positions(self, positions, index):
        if len(positions) <= 1:
            return 0.0
        look_steps = min(4, len(positions) - 1)
        start = max(0, index - look_steps)
        end = min(len(positions) - 1, index + look_steps)
        if start == end:
            start = max(0, index - 1)
            end = min(len(positions) - 1, index + 1)
        delta = np.asarray(positions[end], dtype=float) - np.asarray(positions[start], dtype=float)
        if np.linalg.norm(delta) < 1e-6:
            if index < len(positions) - 1:
                delta = np.asarray(positions[index + 1], dtype=float) - np.asarray(
                    positions[index],
                    dtype=float,
                )
            else:
                delta = np.asarray(positions[index], dtype=float) - np.asarray(
                    positions[index - 1],
                    dtype=float,
                )
        return float(np.arctan2(delta[1], delta[0]))

    def _path_curvature_at(self, path_points, arc_lengths, segment_lengths, path_s):
        window = max(float(self._curvature_sample_window), 0.5)
        p0 = self._sample_path_position(
            path_points,
            arc_lengths,
            segment_lengths,
            max(path_s - window, 0.0),
        )
        p1 = self._sample_path_position(path_points, arc_lengths, segment_lengths, path_s)
        p2 = self._sample_path_position(
            path_points,
            arc_lengths,
            segment_lengths,
            min(path_s + window, arc_lengths[-1]),
        )

        side_a = float(np.linalg.norm(p1 - p0))
        side_b = float(np.linalg.norm(p2 - p1))
        side_c = float(np.linalg.norm(p2 - p0))
        if min(side_a, side_b, side_c) < 1e-6:
            return 0.0

        v10 = p1 - p0
        v20 = p2 - p0
        area_twice = abs(float(v10[0] * v20[1] - v10[1] * v20[0]))
        return 2.0 * area_twice / max(side_a * side_b * side_c, 1e-9)

    def _path_heading_curvature_at(self, path_points, arc_lengths, segment_lengths, path_s):
        spatial_step = max(float(self._d_dist), 0.2)
        s0 = float(np.clip(path_s, 0.0, arc_lengths[-1]))
        s1 = min(s0 + spatial_step, arc_lengths[-1])
        if s1 - s0 < 1e-6:
            s0 = max(s1 - spatial_step, 0.0)
        if s1 - s0 < 1e-6:
            return 0.0

        _, yaw0 = self._sample_path(path_points, arc_lengths, segment_lengths, s0)
        _, yaw1 = self._sample_path(path_points, arc_lengths, segment_lengths, s1)
        yaw_delta = self._normalize_angle(yaw1 - yaw0)
        return abs(yaw_delta) / max(s1 - s0, 1e-6)

    def _curve_speed_limit_at(self, path_points, arc_lengths, segment_lengths, path_s):
        target_speed = float(self._model.target_v)
        if target_speed <= 0.0:
            return target_speed

        preview_distance = max(
            target_speed * self._dt * self._model.horizon,
            self._curvature_sample_window,
        )
        preview_end_s = min(path_s + preview_distance, arc_lengths[-1])
        sample_count = max(
            3,
            int(np.ceil(preview_distance / max(self._curvature_sample_window, 1e-6))) + 1,
        )
        curvatures = [
            max(
                self._path_curvature_at(path_points, arc_lengths, segment_lengths, sample_s),
                self._path_heading_curvature_at(
                    path_points,
                    arc_lengths,
                    segment_lengths,
                    sample_s,
                ),
            )
            for sample_s in np.linspace(path_s, preview_end_s, sample_count)
        ]
        curvature = max(curvatures) if curvatures else 0.0
        if curvature < 1e-4:
            return target_speed

        curve_speed = math.sqrt(self._max_reference_lateral_accel / curvature)
        curve_speed = float(np.clip(curve_speed, self._min_curve_speed, target_speed))
        return curve_speed

    def _curvature_speed_envelope(self, grid_s, grid_v):
        if len(grid_v) <= 2:
            return grid_v

        ds_values = np.diff(grid_s)
        positive_ds = ds_values[ds_values > 1e-6]
        if len(positive_ds) == 0:
            return grid_v

        ds = float(np.median(positive_ds))
        half_window = int(
            max(
                1,
                round(float(self._speed_limit_envelope_window) / max(ds, 1e-6)),
            )
        )
        if half_window <= 1:
            return grid_v

        envelope = np.empty_like(grid_v)
        for index in range(len(grid_v)):
            start = max(0, index - half_window)
            end = min(len(grid_v), index + half_window + 1)
            envelope[index] = np.min(grid_v[start:end])
        return envelope

    def _reference_speed_profile(
        self,
        path_points,
        arc_lengths,
        segment_lengths,
        current_s,
        end_s=None,
    ):
        target_speed = float(self._model.target_v)
        if target_speed <= 0.0:
            return np.array([current_s], dtype=float), np.array([target_speed], dtype=float)

        max_decel = max(float(self._reference_comfort_decel), 1e-3)
        braking_distance = max(
            (target_speed * target_speed - self._min_curve_speed * self._min_curve_speed)
            / (2.0 * max_decel),
            0.0,
        )
        if end_s is None:
            horizon_distance = target_speed * self._dt * (self._model.horizon + 1)
            preview_distance = max(
                horizon_distance + braking_distance + self._reference_yaw_window,
                self._projection_min_lookahead,
                self._curvature_sample_window,
            )
            end_s = min(float(current_s) + preview_distance, float(arc_lengths[-1]))
        else:
            end_s = min(float(end_s), float(arc_lengths[-1]))
        ds = max(float(self._speed_profile_ds), 0.1)

        if end_s <= current_s + 1e-6:
            return np.array([current_s], dtype=float), np.array([0.0], dtype=float)

        grid_s = np.arange(float(current_s), end_s, ds, dtype=float)
        if len(grid_s) == 0 or abs(grid_s[-1] - end_s) > 1e-6:
            grid_s = np.append(grid_s, end_s)

        grid_v = np.array(
            [
                self._curve_speed_limit_at(path_points, arc_lengths, segment_lengths, sample_s)
                for sample_s in grid_s
            ],
            dtype=float,
        )
        grid_v = self._curvature_speed_envelope(grid_s, grid_v)

        for index in range(len(grid_s) - 2, -1, -1):
            segment_ds = max(float(grid_s[index + 1] - grid_s[index]), 1e-6)
            reachable_speed = math.sqrt(
                grid_v[index + 1] * grid_v[index + 1] + 2.0 * max_decel * segment_ds
            )
            grid_v[index] = min(grid_v[index], reachable_speed)

        max_accel = max(float(self._reference_comfort_accel), 1e-3)
        for index in range(len(grid_s) - 1):
            segment_ds = max(float(grid_s[index + 1] - grid_s[index]), 1e-6)
            reachable_speed = math.sqrt(
                grid_v[index] * grid_v[index] + 2.0 * max_accel * segment_ds
            )
            grid_v[index + 1] = min(grid_v[index + 1], reachable_speed)

        return grid_s, grid_v

    @staticmethod
    def _speed_at_profile_s(speed_profile, path_s):
        grid_s, grid_v = speed_profile
        return float(np.interp(float(path_s), grid_s, grid_v))

    def _advance_reference_s(self, current_s, speed_profile, total_length):
        ref_speed = self._speed_at_profile_s(speed_profile, current_s)
        next_s = float(current_s) + max(ref_speed, 0.5) * self._dt
        return min(next_s, float(total_length))

    def _reference_speed_at(self, path_points, arc_lengths, segment_lengths, path_s):
        return self._curve_speed_limit_at(path_points, arc_lengths, segment_lengths, path_s)

    @staticmethod
    def _lane_change_allows(marking, side):
        if marking is None:
            return False
        lane_change = str(getattr(marking, "lane_change", "")).lower()
        return "both" in lane_change or side in lane_change

    def _same_direction_driving_lane(self, waypoint, adjacent_waypoint):
        if adjacent_waypoint is None:
            return False
        if "driving" not in str(getattr(adjacent_waypoint, "lane_type", "")).lower():
            return False
        if getattr(waypoint, "lane_id", 0) * getattr(adjacent_waypoint, "lane_id", 0) <= 0:
            return False

        yaw_error = self._normalize_angle(
            np.radians(
                adjacent_waypoint.transform.rotation.yaw
                - waypoint.transform.rotation.yaw
            )
        )
        return abs(yaw_error) <= 0.5 * np.pi

    def _adjacent_lane_lateral_offset(self, waypoint, adjacent_waypoint):
        base_location = waypoint.transform.location
        adjacent_location = adjacent_waypoint.transform.location
        yaw = np.radians(waypoint.transform.rotation.yaw)
        lateral_axis = np.array([-np.sin(yaw), np.cos(yaw)], dtype=float)
        offset = np.array(
            [
                adjacent_location.x - base_location.x,
                adjacent_location.y - base_location.y,
            ],
            dtype=float,
        )
        return float(offset @ lateral_axis)

    def _extend_lane_bound(
        self,
        waypoint,
        adjacent_waypoint,
        current_lane_width,
        ego_half_width,
        margin,
        left_bound,
        right_bound,
    ):
        lateral_offset = self._adjacent_lane_lateral_offset(waypoint, adjacent_waypoint)
        adjacent_width = max(
            float(getattr(adjacent_waypoint, "lane_width", current_lane_width)),
            1e-3,
        )
        extended_bound = max(
            0.0,
            abs(lateral_offset) + 0.5 * adjacent_width - ego_half_width - margin,
        )
        if lateral_offset > 0.0:
            left_bound = max(left_bound, extended_bound)
        elif lateral_offset < 0.0:
            right_bound = max(right_bound, extended_bound)
        return left_bound, right_bound

    def _reference_lane_bounds(self, waypoint):
        lane_width = max(float(getattr(waypoint, "lane_width", 3.5)), 1e-3)
        ego_half_width = max(float(getattr(self._model, "ego_footprint_radius", 1.0)), 0.0)
        margin = max(float(getattr(self._model, "lane_boundary_margin", 0.2)), 0.0)
        base_bound = max(0.0, 0.5 * lane_width - ego_half_width - margin)

        left_bound = base_bound
        right_bound = base_bound

        left_lane = waypoint.get_left_lane()
        if (
            self._lane_change_allows(getattr(waypoint, "left_lane_marking", None), "left")
            and self._same_direction_driving_lane(waypoint, left_lane)
        ):
            left_bound, right_bound = self._extend_lane_bound(
                waypoint,
                left_lane,
                lane_width,
                ego_half_width,
                margin,
                left_bound,
                right_bound,
            )

        right_lane = waypoint.get_right_lane()
        if (
            self._lane_change_allows(getattr(waypoint, "right_lane_marking", None), "right")
            and self._same_direction_driving_lane(waypoint, right_lane)
        ):
            left_bound, right_bound = self._extend_lane_bound(
                waypoint,
                right_lane,
                lane_width,
                ego_half_width,
                margin,
                left_bound,
                right_bound,
            )

        return left_bound, right_bound

    def _sample_path_bounds(self, path_bounds, arc_lengths, segment_lengths, path_s):
        path_s = float(np.clip(path_s, 0.0, arc_lengths[-1]))
        seg_idx = int(np.searchsorted(arc_lengths, path_s, side="right") - 1)
        seg_idx = min(max(seg_idx, 0), len(segment_lengths) - 1)
        seg_len = max(float(segment_lengths[seg_idx]), 1e-6)
        ratio = (path_s - arc_lengths[seg_idx]) / seg_len
        ratio = float(np.clip(ratio, 0.0, 1.0))
        return (1.0 - ratio) * path_bounds[seg_idx] + ratio * path_bounds[seg_idx + 1]

    @staticmethod
    def _smoothstep_value(value):
        value = float(np.clip(value, 0.0, 1.0))
        return value * value * (3.0 - 2.0 * value)

    @staticmethod
    def _lane_bound_supports_offset(target_lateral, legal_bounds, required_ratio=0.75):
        target_lateral = float(target_lateral)
        if abs(target_lateral) <= 1e-6:
            return True
        left_bound = max(float(legal_bounds[0]), 0.0)
        right_bound = max(float(legal_bounds[1]), 0.0)
        needed = required_ratio * abs(target_lateral)
        if target_lateral > 0.0:
            return left_bound >= needed
        return right_bound >= needed

    def _lane_bound_supports_offset_ahead(
        self,
        target_lateral,
        cache,
        start_s,
        end_s,
        required_ratio=0.65,
        min_support_count=2,
        sample_count=7,
    ):
        if cache is None or abs(float(target_lateral)) <= 1e-6:
            return False

        total_s = float(cache["arc_lengths"][-1])
        start_s = float(np.clip(start_s, 0.0, total_s))
        end_s = float(np.clip(end_s, start_s, total_s))
        if end_s <= start_s + 1e-6:
            return False

        support_count = 0
        for sample_s in np.linspace(start_s, end_s, int(sample_count), dtype=float):
            legal_bounds = self._sample_path_bounds(
                cache["lane_bounds"],
                cache["arc_lengths"],
                cache["segment_lengths"],
                float(sample_s),
            )
            if self._lane_bound_supports_offset(
                target_lateral,
                legal_bounds,
                required_ratio=required_ratio,
            ):
                support_count += 1
                if support_count >= int(min_support_count):
                    return True
        return False

    def _infer_dynamic_route_pass_lateral(
        self,
        cache,
        start_s,
        lookahead_distance=None,
        sample_count=9,
        min_extra_lateral=1.6,
    ):
        if cache is None:
            return 0.0

        total_s = float(cache["arc_lengths"][-1])
        start_s = float(np.clip(start_s, 0.0, total_s))
        lookahead_distance = float(
            self._dynamic_overtake_start_distance if lookahead_distance is None else lookahead_distance
        )
        end_s = float(np.clip(start_s + max(lookahead_distance, 2.0), start_s, total_s))
        if end_s <= start_s + 1e-6:
            return 0.0

        best_lateral = 0.0
        best_extra = 0.0
        for sample_s in np.linspace(start_s, end_s, int(sample_count), dtype=float):
            legal_bounds = self._sample_path_bounds(
                cache["lane_bounds"],
                cache["arc_lengths"],
                cache["segment_lengths"],
                float(sample_s),
            )
            left_bound = max(float(legal_bounds[0]), 0.0)
            right_bound = max(float(legal_bounds[1]), 0.0)
            base_bound = min(left_bound, right_bound)
            extra_left = max(left_bound - base_bound, 0.0)
            extra_right = max(right_bound - base_bound, 0.0)

            if extra_left >= float(min_extra_lateral) and extra_left > best_extra:
                best_extra = extra_left
                best_lateral = extra_left
            if extra_right >= float(min_extra_lateral) and extra_right > best_extra:
                best_extra = extra_right
                best_lateral = -extra_right

        return float(best_lateral)

    def _preserve_dynamic_bypass_lateral(
        self,
        route_pass_lateral,
        ego_lateral_now,
        obs_s,
        current_s,
        cache,
    ):
        route_pass_lateral = float(route_pass_lateral)
        ego_lateral_now = float(ego_lateral_now)
        if cache is None:
            return route_pass_lateral
        if abs(route_pass_lateral) >= 1.2 or abs(ego_lateral_now) < 0.9:
            return route_pass_lateral
        if current_s is not None and float(obs_s) < float(current_s) - 1.0:
            return route_pass_lateral

        preserved_lateral = math.copysign(max(abs(ego_lateral_now), 2.4), ego_lateral_now)
        support_start = max(0.0, float(current_s) if current_s is not None else float(obs_s) - self._dynamic_overtake_start_distance)
        support_end = min(
            float(obs_s) + self._dynamic_overtake_start_distance,
            float(cache["arc_lengths"][-1]),
        )
        if self._lane_bound_supports_offset_ahead(
            preserved_lateral,
            cache,
            support_start,
            support_end,
        ):
            return preserved_lateral
        return route_pass_lateral

    def _clear_active_dynamic_bypass(self):
        self._active_dynamic_bypass = None

    @staticmethod
    def _cache_origin_s(cache):
        if cache is None:
            return 0.0
        origin_s = cache.get("origin_s", 0.0)
        if not np.isfinite(origin_s):
            return 0.0
        return float(origin_s)

    def _route_s_from_local(self, local_s, cache):
        return self._cache_origin_s(cache) + float(local_s)

    def _dynamic_bypass_hold_end_s(self, state):
        if state is None:
            return None
        ego_half_length = float(
            getattr(
                self._model,
                "ego_half_length",
                getattr(self._model, "ego_footprint_half_length", 2.4),
            )
        )
        obs_s = float(state.get("obs_s", 0.0))
        half_length = max(
            float(
                state.get(
                    "half_length",
                    getattr(self._model, "obstacle_longitudinal_min_half", 2.2),
                )
            ),
            float(getattr(self._model, "obstacle_longitudinal_min_half", 2.2)),
        )
        return_front_clearance_lengths = float(
            state.get(
                "return_front_clearance_lengths",
                self._dynamic_active_return_front_clearance_lengths,
            )
        )
        return_distance = float(
            state.get(
                "return_distance",
                self._dynamic_active_return_distance,
            )
        )
        return_front_clearance = max(
            (2.0 * return_front_clearance_lengths - 1.0) * ego_half_length,
            0.0,
        )
        return (
            obs_s
            + half_length
            + return_front_clearance
            + return_distance
        )

    def _prune_active_dynamic_bypass(self, current_s=None, cache=None):
        state = self._active_dynamic_bypass
        if state is None:
            return
        if int(state.get("last_seen_step", -1)) >= self._debug_step - 2:
            return
        hold_end_s = self._dynamic_bypass_hold_end_s(state)
        current_route_s = None
        if current_s is not None:
            current_route_s = self._route_s_from_local(current_s, cache)
        if (
            hold_end_s is not None
            and current_route_s is not None
            and float(current_route_s) >= float(hold_end_s)
        ):
            self._clear_active_dynamic_bypass()

    def _active_dynamic_bypass_cluster(self, cache, current_s):
        state = self._active_dynamic_bypass
        if state is None or cache is None:
            return None

        pass_lateral = float(state.get("lateral", 0.0))
        if abs(pass_lateral) < 1.2:
            return None

        origin_s = self._cache_origin_s(cache)
        current_s = float(0.0 if current_s is None else current_s)
        current_route_s = self._route_s_from_local(current_s, cache)
        obs_route_s = float(state.get("obs_s", current_route_s))
        obs_s = obs_route_s - origin_s
        half_length = max(
            float(state.get("half_length", getattr(self._model, "obstacle_longitudinal_min_half", 2.2))),
            float(getattr(self._model, "obstacle_longitudinal_min_half", 2.2)),
        )
        hold_end_s = self._dynamic_bypass_hold_end_s(state)
        if hold_end_s is not None and current_route_s >= hold_end_s:
            self._clear_active_dynamic_bypass()
            return None

        support_start = max(0.0, current_s)
        base_support_end = obs_s + half_length + self._dynamic_overtake_start_distance
        hold_end_local = None if hold_end_s is None else float(hold_end_s) - origin_s
        support_end = min(
            max(base_support_end, hold_end_local if hold_end_local is not None else base_support_end),
            float(cache["arc_lengths"][-1]),
        )
        if not self._lane_bound_supports_offset_ahead(
            pass_lateral,
            cache,
            support_start,
            support_end,
            required_ratio=0.55,
            min_support_count=2,
        ):
            return None

        return {
            "rear_s": obs_s - half_length,
            "front_s": obs_s + half_length,
            "pass_lateral": pass_lateral,
            "bypass_start_distance": self._dynamic_overtake_start_distance,
            "bypass_full_distance": self._dynamic_overtake_full_distance,
            "return_front_clearance_lengths": self._dynamic_active_return_front_clearance_lengths,
            "return_distance": self._dynamic_active_return_distance,
            "min_offset_ratio": 0.25,
            "reference_lateral_limit": min(
                max(abs(pass_lateral), self._obstacle_reference_lateral_limit),
                self._dynamic_lane_change_reference_lateral_limit,
            ),
        }

    def _lock_dynamic_bypass_lateral(
        self,
        route_pass_lateral,
        obstacle_row,
        obs_s,
        obs_lateral,
        half_length,
        current_s,
        cache,
        allow_state_update=True,
        commit_allowed=True,
    ):
        route_pass_lateral = float(route_pass_lateral)
        if cache is None:
            return route_pass_lateral

        obstacle_xy = np.asarray(obstacle_row[:2], dtype=float).flatten()
        if obstacle_xy.size < 2:
            return route_pass_lateral

        self._prune_active_dynamic_bypass(current_s=current_s, cache=cache)
        state = self._active_dynamic_bypass
        ego_half_length = float(
            getattr(
                self._model,
                "ego_half_length",
                getattr(self._model, "ego_footprint_half_length", 2.4),
            )
        )
        current_s = float(obs_s if current_s is None else current_s)
        origin_s = self._cache_origin_s(cache)
        current_route_s = self._route_s_from_local(current_s, cache)
        obs_route_s = self._route_s_from_local(obs_s, cache)
        current_clearance = float(obs_s) - current_s - float(half_length) - ego_half_length
        support_start = max(0.0, current_s)
        state_hold_end_s = self._dynamic_bypass_hold_end_s(state)
        state_hold_end_local = (
            None if state_hold_end_s is None else float(state_hold_end_s) - origin_s
        )
        base_support_end = float(obs_s) + float(half_length) + self._dynamic_overtake_start_distance
        support_end = min(
            max(
                base_support_end,
                state_hold_end_local if state_hold_end_local is not None else base_support_end,
            ),
            float(cache["arc_lengths"][-1]),
        )

        def supports(target_lateral):
            return self._lane_bound_supports_offset_ahead(
                target_lateral,
                cache,
                support_start,
                support_end,
                required_ratio=0.55,
                min_support_count=2,
            )

        if state is not None:
            active_lateral = float(state.get("lateral", 0.0))
            last_xy = np.asarray(state.get("obstacle_xy", []), dtype=float).flatten()
            world_gap = (
                float(np.linalg.norm(obstacle_xy - last_xy))
                if last_xy.size >= 2
                else float("inf")
            )
            obs_s_gap = abs(float(obs_route_s) - float(state.get("obs_s", obs_route_s)))
            lat_gap = abs(float(obs_lateral) - float(state.get("obs_lateral", obs_lateral)))
            same_lane_ahead = (
                abs(float(obs_lateral)) <= self._dynamic_overtake_same_lane_lateral
                and current_clearance >= -self._dynamic_vehicle_rear_release_clearance - 1.0
                and current_clearance <= self._dynamic_vehicle_yield_distance + 24.0
            )
            same_target = (
                abs(active_lateral) >= 1.2
                and same_lane_ahead
                and (
                    lat_gap <= 1.2
                    or world_gap <= 14.0
                    or obs_s_gap <= self._dynamic_overtake_start_distance + 8.0
                )
            )
            if same_target:
                if (
                    allow_state_update
                    and state_hold_end_s is not None
                    and current_route_s >= state_hold_end_s
                ):
                    self._clear_active_dynamic_bypass()
                    state = None
                elif supports(active_lateral):
                    if abs(route_pass_lateral) < 1.2:
                        route_pass_lateral = active_lateral
                    if allow_state_update:
                        state.update(
                            {
                                "lateral": float(active_lateral),
                                "obstacle_xy": obstacle_xy.copy(),
                                "obs_s": float(obs_route_s),
                                "obs_lateral": float(obs_lateral),
                                "half_length": float(half_length),
                                "return_front_clearance_lengths": float(
                                    self._dynamic_active_return_front_clearance_lengths
                                ),
                                "return_distance": float(self._dynamic_active_return_distance),
                                "last_seen_step": int(self._debug_step),
                            }
                        )
                    return route_pass_lateral
                elif allow_state_update:
                    self._clear_active_dynamic_bypass()
                    state = None

        dynamic_cluster = {
            "rear_s": float(obs_s) - float(half_length),
            "front_s": float(obs_s) + float(half_length),
            "bypass_start_distance": self._dynamic_overtake_start_distance,
            "bypass_full_distance": self._dynamic_overtake_full_distance,
            "return_front_clearance_lengths": self._dynamic_overtake_return_front_clearance_lengths,
            "return_distance": self._dynamic_overtake_return_distance,
        }
        pass_profile_now = self._route_bypass_profile(current_s, dynamic_cluster)
        if (
            allow_state_update
            and commit_allowed
            and
            abs(route_pass_lateral) >= 1.2
            and current_clearance <= self._dynamic_lane_change_commit_clearance
            and pass_profile_now >= self._dynamic_lane_change_commit_profile
            and supports(route_pass_lateral)
        ):
            self._active_dynamic_bypass = {
                "lateral": float(route_pass_lateral),
                "obstacle_xy": obstacle_xy.copy(),
                "obs_s": float(obs_route_s),
                "obs_lateral": float(obs_lateral),
                "half_length": float(half_length),
                "return_front_clearance_lengths": float(
                    self._dynamic_active_return_front_clearance_lengths
                ),
                "return_distance": float(self._dynamic_active_return_distance),
                "last_seen_step": int(self._debug_step),
            }
        return route_pass_lateral

    def _dynamic_target_lane_gap_blocked(
        self,
        obstacles,
        cache,
        current_s,
        candidate_obs_s,
        candidate_half_length,
        route_pass_lateral,
        debug_capture=False,
    ):
        if (
            obstacles is None
            or len(obstacles) == 0
            or cache is None
            or abs(route_pass_lateral) <= self._dynamic_unknown_pass_lateral_eps
        ):
            if debug_capture:
                self._last_gap_debug = {
                    "candidate_clearance": None,
                    "candidate_rear_s": None,
                    "candidate_front_s": None,
                    "corridor_start": None,
                    "corridor_end": None,
                    "merge_slot_length": None,
                    "targets": [],
                }
            return False, float("inf"), False

        obstacle_rows = np.asarray(obstacles, dtype=float)
        if obstacle_rows.ndim == 1:
            obstacle_rows = obstacle_rows.reshape(1, -1)

        static_speed_threshold = 0.25
        candidate_rear_s = float(candidate_obs_s) - float(candidate_half_length)
        candidate_front_s = float(candidate_obs_s) + float(candidate_half_length)
        ego_half_length = float(getattr(self._model, "ego_half_length", getattr(self._model, "ego_footprint_half_length", 2.4)))
        # 对这个场景，更关键的是“前车”和“旁路车”之间有没有形成可插入的纵向空隙，
        # 而不是要求目标车道从自车当前位置一直到前车前方整段都完全清空。
        # 当参考车道前车已经跑到旁路车前方并留出足够的插槽后，ego 应该可以开始并线，
        # 然后在旁路上继续超越旁侧车辆。
        # 对这个“先跟随、等窗口、再并线”的场景，更重要的是判断是否已经
        # 形成“可以开始发起并线”的纵向槽位，而不是要求 ego 当前就能
        # 完整塞进前车和旁路车之间的整车长度。
        # 否则控制器会一直等到旁路车明显落后很多才肯动，行为会比 MPC 晚。
        merge_slot_length = max(
            0.55 * ego_half_length + 0.25 * float(self._dynamic_lane_change_rear_gap),
            3.0,
        )
        ego_merge_start = max(
            float(current_s) + ego_half_length,
            candidate_rear_s - float(self._dynamic_overtake_start_distance),
        )
        corridor_start = ego_merge_start - float(self._dynamic_lane_change_rear_gap)
        # 这里只检查“当前是否有足够的并道空隙”，而不是把目标车道从自车位置
        # 一直到前方同车道障碍物整段都要求清空。后者会让控制器长期保守跟车，
        # 只有目标车道前车彻底远离后才愿意发起超车。
        corridor_end = candidate_front_s + float(self._dynamic_lane_change_front_gap)
        target_lane_center = float(route_pass_lateral)
        best_front_gap = float("inf")
        blocked = False
        target_lane_present = False
        current_s = float(current_s)
        ego_front_s = current_s + ego_half_length
        rear_release_clearance = max(
            0.5,
            0.25 * float(self._dynamic_lane_change_rear_gap),
        )
        gap_debug_targets = []

        for row in obstacle_rows:
            row = np.asarray(row, dtype=float).flatten()
            if len(row) < 9:
                continue

            vx = float(row[2]) if len(row) > 2 else 0.0
            vy = float(row[3]) if len(row) > 3 else 0.0
            obs_speed = math.hypot(vx, vy)
            is_vehicle = float(row[7]) if len(row) > 7 else 1.0
            if is_vehicle < 0.5 or obs_speed <= static_speed_threshold:
                continue

            other_s, _, _, other_lateral = self._project_to_path(
                row[:2],
                cache["path_points"],
                cache["arc_lengths"],
                cache["segment_lengths"],
            )
            other_half_length = max(
                float(row[5]) if len(row) > 5 else float(getattr(self._model, "obstacle_longitudinal_min_half", 2.2)),
                float(getattr(self._model, "obstacle_longitudinal_min_half", 2.2)),
            )
            if (
                abs(float(other_s) - float(candidate_obs_s)) < 1.0
                and abs(float(other_lateral)) <= self._dynamic_overtake_same_lane_lateral
            ):
                continue

            if abs(float(other_lateral) - target_lane_center) > self._dynamic_lane_change_target_lane_tolerance:
                continue

            target_lane_present = True
            other_rear_s = float(other_s) - other_half_length
            other_front_s = float(other_s) + other_half_length
            debug_item = {
                "other_lateral": float(other_lateral),
                "other_rear_clearance": other_rear_s - ego_front_s,
                "other_front_clearance": other_front_s - ego_front_s,
                "slot_gap": None,
                "front_gap": None,
                "reason": "free",
            }

            if other_rear_s >= candidate_front_s:
                front_gap = other_rear_s - candidate_front_s
                best_front_gap = min(best_front_gap, front_gap)
                debug_item["front_gap"] = float(front_gap)
                debug_item["reason"] = "ahead_gap"

            if other_front_s <= candidate_rear_s:
                slot_gap = candidate_rear_s - other_front_s
                debug_item["slot_gap"] = float(slot_gap)
                if (
                    slot_gap >= merge_slot_length
                    and other_front_s <= ego_front_s + rear_release_clearance
                ):
                    debug_item["reason"] = "rear_slot_free"
                    if debug_capture:
                        gap_debug_targets.append(debug_item)
                    continue
                debug_item["reason"] = "rear_slot_blocked"
                blocked = True
                if debug_capture:
                    gap_debug_targets.append(debug_item)
                continue

            if other_rear_s <= corridor_end and other_front_s >= corridor_start:
                debug_item["reason"] = "corridor_overlap"
                blocked = True
            if debug_capture:
                gap_debug_targets.append(debug_item)

        if debug_capture:
            self._last_gap_debug = {
                "candidate_clearance": candidate_rear_s - ego_front_s,
                "candidate_rear_s": float(candidate_rear_s),
                "candidate_front_s": float(candidate_front_s),
                "corridor_start": float(corridor_start),
                "corridor_end": float(corridor_end),
                "merge_slot_length": float(merge_slot_length),
                "rear_release_clearance": float(rear_release_clearance),
                "targets": gap_debug_targets,
            }

        return blocked, best_front_gap, target_lane_present

    def _dynamic_bypass_ready(
        self,
        lane_gap_blocked,
        target_lane_present,
        best_front_gap,
        current_clearance,
    ):
        if lane_gap_blocked or not target_lane_present:
            return False
        clearance_gate = max(
            6.0,
            min(
                float(self._dynamic_follow_gate_clearance) - 2.0,
                float(self._dynamic_lane_change_commit_clearance),
            ),
        )
        front_gap_gate = max(
            float(self._dynamic_lane_change_front_gap) + 1.0,
            clearance_gate + 1.0,
        )
        if float(current_clearance) > clearance_gate:
            return False
        if float(best_front_gap) < front_gap_gate:
            return False
        return True

    def _build_route_bypass_clusters(self, obstacles, cache, current_s=None):
        if obstacles is None or len(obstacles) == 0:
            return []

        obstacle_rows = np.asarray(obstacles, dtype=float)
        if obstacle_rows.ndim == 1:
            obstacle_rows = obstacle_rows.reshape(1, -1)

        ego_lateral_now = float(cache.get("ego_lateral_now", 0.0)) if cache is not None else 0.0
        candidates = []
        static_speed_threshold = 0.25
        dynamic_overtake_max_speed = max(
            static_speed_threshold,
            float(self._model.target_v) - self._dynamic_overtake_min_speed_delta,
        )
        ego_half_length = float(getattr(self._model, "ego_half_length", getattr(self._model, "ego_footprint_half_length", 2.4)))
        base_half_length = float(getattr(self._model, "obstacle_longitudinal_min_half", 2.2))
        base_return_front_lengths = max(
            0.5,
            float(getattr(self._model, "obstacle_return_front_clearance_fraction", 1.0)),
        )

        for row in obstacle_rows:
            row = np.asarray(row, dtype=float).flatten()
            if len(row) < 9:
                continue
            vx = float(row[2]) if len(row) > 2 else 0.0
            vy = float(row[3]) if len(row) > 3 else 0.0
            obs_speed = math.hypot(vx, vy)
            is_vehicle = float(row[7]) if len(row) > 7 else 1.0
            pass_lateral = float(row[8]) if len(row) > 8 else 0.0
            if is_vehicle < 0.5:
                continue

            obs_s, _, _, obs_lateral = self._project_to_path(
                row[:2],
                cache["path_points"],
                cache["arc_lengths"],
                cache["segment_lengths"],
            )
            route_pass_lateral = float(obs_lateral) + pass_lateral
            half_length = max(
                float(row[5]) if len(row) > 5 else base_half_length,
                base_half_length,
            )
            if obs_speed > static_speed_threshold:
                if current_s is not None:
                    current_clearance = (
                        float(obs_s)
                        - float(current_s)
                        - half_length
                        - ego_half_length
                    )
                    if (
                        current_clearance < -self._dynamic_vehicle_rear_release_clearance
                        or current_clearance > self._dynamic_vehicle_yield_distance + 15.0
                    ):
                        continue
                if abs(route_pass_lateral) <= self._dynamic_unknown_pass_lateral_eps:
                    route_pass_lateral = self._infer_dynamic_route_pass_lateral(
                        cache,
                        float(obs_s),
                        lookahead_distance=self._dynamic_overtake_start_distance + half_length,
                    )
                route_pass_lateral = self._preserve_dynamic_bypass_lateral(
                    route_pass_lateral,
                    ego_lateral_now,
                    float(obs_s),
                    current_s,
                    cache,
                )
                if abs(obs_lateral) > self._dynamic_overtake_same_lane_lateral:
                    continue
                if obs_speed >= dynamic_overtake_max_speed:
                    continue
                if abs(route_pass_lateral) <= self._dynamic_unknown_pass_lateral_eps:
                    continue
                current_lateral_gap = abs(ego_lateral_now - float(obs_lateral))
                release_lateral = (
                    max(1.2, 0.42 * abs(route_pass_lateral))
                    if abs(route_pass_lateral) > 1e-6
                    else 1.2
                )
                gap_debug_enabled = (
                    self._debug_step in {
                        175,
                        200,
                        225,
                        250,
                        275,
                        300,
                        325,
                        350,
                        375,
                        400,
                        425,
                        450,
                        475,
                        500,
                    }
                    and abs(float(obs_lateral)) <= self._dynamic_overtake_same_lane_lateral
                )
                lane_gap_blocked, best_front_gap, target_lane_present = self._dynamic_target_lane_gap_blocked(
                    obstacles,
                    cache,
                    float(current_s) if current_s is not None else float(obs_s),
                    float(obs_s),
                    half_length,
                    route_pass_lateral,
                    debug_capture=gap_debug_enabled,
                )
                target_lane_confirmed = (
                    target_lane_present
                    or self._active_dynamic_bypass is not None
                    or current_lateral_gap >= 0.85 * release_lateral
                )
                if self._dynamic_require_target_lane_vehicle_for_bypass and not target_lane_confirmed:
                    lane_gap_blocked = True
                bypass_ready = self._dynamic_bypass_ready(
                    lane_gap_blocked,
                    target_lane_present,
                    best_front_gap,
                    current_clearance,
                )
                route_pass_lateral = self._lock_dynamic_bypass_lateral(
                    route_pass_lateral,
                    row,
                    float(obs_s),
                    float(obs_lateral),
                    half_length,
                    current_s,
                    cache,
                    allow_state_update=(
                        not self._dynamic_require_target_lane_vehicle_for_bypass
                        or target_lane_confirmed
                    ),
                    commit_allowed=bypass_ready,
                )
                if gap_debug_enabled:
                    print(
                        "[agent-gap] step={}, clear={:.2f}, obs_lat={:.2f}, pass_lat={:.2f}, "
                        "gap_blocked={}, best_front_gap={:.2f}, target_present={}, bypass_ready={}, "
                        "lat_gap={:.2f}".format(
                            self._debug_step,
                            current_clearance,
                            float(obs_lateral),
                            route_pass_lateral,
                            lane_gap_blocked,
                            float(best_front_gap),
                            target_lane_present,
                            bypass_ready,
                            current_lateral_gap,
                        )
                    )
                    if self._last_gap_debug is not None:
                        debug_targets = self._last_gap_debug.get("targets", [])
                        target_summary = " | ".join(
                            "lat={:.2f},rear={:.2f},front={:.2f},slot={},fgap={},why={}".format(
                                float(item.get("other_lateral", 0.0)),
                                float(item.get("other_rear_clearance", float("inf"))),
                                float(item.get("other_front_clearance", float("inf"))),
                                (
                                    "{:.2f}".format(float(item.get("slot_gap")))
                                    if item.get("slot_gap") is not None
                                    else "None"
                                ),
                                (
                                    "{:.2f}".format(float(item.get("front_gap")))
                                    if item.get("front_gap") is not None
                                    else "None"
                                ),
                                item.get("reason", "unknown"),
                            )
                            for item in debug_targets
                        )
                        print(
                            "[agent-gap-detail] step={}, candidate_clear={:.2f}, corridor=[{:.2f},{:.2f}], "
                            "slot_len={:.2f}, targets={}".format(
                                self._debug_step,
                                float(self._last_gap_debug.get("candidate_clearance", float("nan"))),
                                float(self._last_gap_debug.get("corridor_start", float("nan"))),
                                float(self._last_gap_debug.get("corridor_end", float("nan"))),
                                float(self._last_gap_debug.get("merge_slot_length", float("nan"))),
                                target_summary,
                            )
                        )
                dynamic_cluster = {
                    "rear_s": float(obs_s) - half_length,
                    "front_s": float(obs_s) + half_length,
                    "bypass_start_distance": self._dynamic_overtake_start_distance,
                    "bypass_full_distance": self._dynamic_overtake_full_distance,
                    "return_front_clearance_lengths": self._dynamic_overtake_return_front_clearance_lengths,
                    "return_distance": self._dynamic_overtake_return_distance,
                }
                pass_profile_now = self._route_bypass_profile(
                    float(current_s) if current_s is not None else float(obs_s),
                    dynamic_cluster,
                )
                if not bypass_ready:
                    active_state = self._active_dynamic_bypass
                    keep_committed_bypass = (
                        active_state is not None
                        and abs(float(active_state.get("lateral", 0.0))) > 1.2
                        and float(active_state.get("lateral", 0.0)) * route_pass_lateral > 0.0
                        and (
                            current_lateral_gap >= max(0.18 * release_lateral, 0.25)
                            or pass_profile_now >= self._dynamic_lane_change_commit_profile
                        )
                    )
                    # If the gap closes again before the ego has really moved out
                    # of the reference lane, cancel the tentative commit instead
                    # of letting the reference keep pulling sideways.
                    if (
                        not keep_committed_bypass
                        and current_lateral_gap < 0.65 * release_lateral
                    ):
                        self._clear_active_dynamic_bypass()
                    continue
                candidate = {
                    "rear_s": float(obs_s) - half_length,
                    "front_s": float(obs_s) + half_length,
                    "pass_lateral": route_pass_lateral,
                    "bypass_start_distance": self._dynamic_overtake_start_distance,
                    "bypass_full_distance": self._dynamic_overtake_full_distance,
                    "return_front_clearance_lengths": self._dynamic_overtake_return_front_clearance_lengths,
                    "return_distance": self._dynamic_overtake_return_distance,
                    "min_offset_ratio": 0.25,
                    "reference_lateral_limit": min(
                        max(abs(route_pass_lateral), self._obstacle_reference_lateral_limit),
                        self._dynamic_lane_change_reference_lateral_limit,
                    ),
                }
            else:
                if abs(route_pass_lateral) <= self._dynamic_unknown_pass_lateral_eps:
                    continue
                candidate = {
                    "rear_s": float(obs_s) - half_length,
                    "front_s": float(obs_s) + half_length,
                    "pass_lateral": route_pass_lateral,
                    "bypass_start_distance": float(getattr(self._model, "obstacle_front_cost_distance", 5.0)),
                    "bypass_full_distance": float(getattr(self._model, "obstacle_front_full_shift_distance", 2.5)),
                    "return_front_clearance_lengths": base_return_front_lengths,
                    "return_distance": float(getattr(self._model, "obstacle_return_distance", 5.0)),
                    "min_offset_ratio": 0.75,
                    "reference_lateral_limit": float(self._obstacle_reference_lateral_limit),
                }
            candidates.append(candidate)

        candidates.sort(key=lambda item: item["rear_s"])
        clusters = []
        cluster_gap = float(getattr(self._model, "obstacle_cluster_gap", 10.0))
        for candidate in candidates:
            merged = False
            for cluster in clusters:
                if (
                    abs(candidate["pass_lateral"]) > 1e-6
                    and abs(cluster["pass_lateral"]) > 1e-6
                    and candidate["pass_lateral"] * cluster["pass_lateral"] <= 0.0
                ):
                    continue
                gap = max(
                    candidate["rear_s"] - cluster["front_s"],
                    cluster["rear_s"] - candidate["front_s"],
                    0.0,
                )
                if gap > cluster_gap:
                    continue

                cluster["rear_s"] = min(cluster["rear_s"], candidate["rear_s"])
                cluster["front_s"] = max(cluster["front_s"], candidate["front_s"])
                cluster["bypass_start_distance"] = max(
                    float(cluster.get("bypass_start_distance", getattr(self._model, "obstacle_front_cost_distance", 5.0))),
                    float(candidate.get("bypass_start_distance", getattr(self._model, "obstacle_front_cost_distance", 5.0))),
                )
                cluster["bypass_full_distance"] = max(
                    float(cluster.get("bypass_full_distance", getattr(self._model, "obstacle_front_full_shift_distance", 2.5))),
                    float(candidate.get("bypass_full_distance", getattr(self._model, "obstacle_front_full_shift_distance", 2.5))),
                )
                cluster["return_front_clearance_lengths"] = max(
                    float(cluster.get("return_front_clearance_lengths", base_return_front_lengths)),
                    float(candidate.get("return_front_clearance_lengths", base_return_front_lengths)),
                )
                cluster["return_distance"] = max(
                    float(cluster.get("return_distance", getattr(self._model, "obstacle_return_distance", 5.0))),
                    float(candidate.get("return_distance", getattr(self._model, "obstacle_return_distance", 5.0))),
                )
                cluster["min_offset_ratio"] = min(
                    float(cluster.get("min_offset_ratio", 0.75)),
                    float(candidate.get("min_offset_ratio", 0.75)),
                )
                cluster["reference_lateral_limit"] = max(
                    float(cluster.get("reference_lateral_limit", self._obstacle_reference_lateral_limit)),
                    float(candidate.get("reference_lateral_limit", self._obstacle_reference_lateral_limit)),
                )
                if abs(candidate["pass_lateral"]) > 1e-6:
                    if abs(cluster["pass_lateral"]) <= 1e-6:
                        cluster["pass_lateral"] = candidate["pass_lateral"]
                    else:
                        cluster["pass_lateral"] = math.copysign(
                            max(abs(cluster["pass_lateral"]), abs(candidate["pass_lateral"])),
                            cluster["pass_lateral"],
                        )
                merged = True
                break

            if not merged:
                clusters.append(dict(candidate))

        clusters = [cluster for cluster in clusters if abs(cluster["pass_lateral"]) > 1e-6]
        active_cluster = self._active_dynamic_bypass_cluster(
            cache,
            float(current_s) if current_s is not None else 0.0,
        )
        if active_cluster is None:
            return clusters

        merged = False
        for cluster in clusters:
            if cluster["pass_lateral"] * active_cluster["pass_lateral"] <= 0.0:
                continue
            gap = max(
                active_cluster["rear_s"] - cluster["front_s"],
                cluster["rear_s"] - active_cluster["front_s"],
                0.0,
            )
            if gap > cluster_gap:
                continue

            cluster["rear_s"] = min(cluster["rear_s"], active_cluster["rear_s"])
            cluster["front_s"] = max(cluster["front_s"], active_cluster["front_s"])
            cluster["bypass_start_distance"] = max(
                float(cluster.get("bypass_start_distance", self._dynamic_overtake_start_distance)),
                float(active_cluster["bypass_start_distance"]),
            )
            cluster["bypass_full_distance"] = max(
                float(cluster.get("bypass_full_distance", self._dynamic_overtake_full_distance)),
                float(active_cluster["bypass_full_distance"]),
            )
            cluster["return_front_clearance_lengths"] = max(
                float(cluster.get("return_front_clearance_lengths", self._dynamic_overtake_return_front_clearance_lengths)),
                float(active_cluster["return_front_clearance_lengths"]),
            )
            cluster["return_distance"] = max(
                float(cluster.get("return_distance", self._dynamic_overtake_return_distance)),
                float(active_cluster["return_distance"]),
            )
            cluster["min_offset_ratio"] = min(
                float(cluster.get("min_offset_ratio", 0.75)),
                float(active_cluster.get("min_offset_ratio", 0.25)),
            )
            cluster["reference_lateral_limit"] = max(
                float(cluster.get("reference_lateral_limit", self._obstacle_reference_lateral_limit)),
                float(active_cluster["reference_lateral_limit"]),
            )
            cluster["pass_lateral"] = math.copysign(
                max(abs(float(cluster["pass_lateral"])), abs(float(active_cluster["pass_lateral"]))),
                float(active_cluster["pass_lateral"]),
            )
            merged = True
            break

        if not merged:
            clusters.append(active_cluster)
            clusters.sort(key=lambda item: item["rear_s"])
        return clusters

    def _route_bypass_profile(self, path_s, cluster):
        ego_half_length = float(getattr(self._model, "ego_half_length", getattr(self._model, "ego_footprint_half_length", 2.4)))
        bypass_start_distance = float(
            cluster.get("bypass_start_distance", getattr(self._model, "obstacle_front_cost_distance", 5.0))
        )
        bypass_full_distance = float(
            cluster.get("bypass_full_distance", getattr(self._model, "obstacle_front_full_shift_distance", 2.5))
        )
        return_front_clearance_lengths = float(
            cluster.get(
                "return_front_clearance_lengths",
                max(0.5, float(getattr(self._model, "obstacle_return_front_clearance_fraction", 1.0))),
            )
        )
        return_distance = float(
            cluster.get("return_distance", getattr(self._model, "obstacle_return_distance", 5.0))
        )

        entry_start = cluster["rear_s"] - ego_half_length - bypass_start_distance
        entry_full = cluster["rear_s"] - ego_half_length - bypass_full_distance
        return_start = cluster["front_s"] + max(
            (2.0 * return_front_clearance_lengths - 1.0) * ego_half_length,
            0.0,
        )
        return_end = return_start + return_distance

        if path_s <= entry_start or path_s >= return_end:
            return 0.0
        if path_s < entry_full:
            return self._smoothstep_value(
                (path_s - entry_start) / max(entry_full - entry_start, 1e-6)
            )
        if path_s <= return_start:
            return 1.0
        return 1.0 - self._smoothstep_value(
            (path_s - return_start) / max(return_end - return_start, 1e-6)
        )

    def _route_bypass_offset(self, path_s, clusters, legal_bounds=None, ego_lateral_hint=None):
        if not clusters:
            return 0.0

        best_offset = 0.0
        best_debug = None
        if legal_bounds is None:
            left_bound = self._lane_bound_inactive
            right_bound = self._lane_bound_inactive
        else:
            left_bound = max(float(legal_bounds[0]), 0.0)
            right_bound = max(float(legal_bounds[1]), 0.0)
        for cluster in clusters:
            profile = self._route_bypass_profile(path_s, cluster)
            if profile <= 0.0:
                continue
            pass_lateral = float(cluster["pass_lateral"])
            dynamic_cluster = float(cluster.get("min_offset_ratio", 0.75)) <= 0.35
            if dynamic_cluster:
                side_clearance = float(
                    cluster.get("reference_lateral_limit", self._obstacle_reference_lateral_limit)
                )
            else:
                side_clearance = min(
                    float(getattr(self._model, "obstacle_side_clearance", 2.4)),
                    float(cluster.get("reference_lateral_limit", self._obstacle_reference_lateral_limit)),
                )
            desired_lateral = math.copysign(
                min(abs(pass_lateral), side_clearance),
                pass_lateral,
            )
            available_bound = left_bound if desired_lateral > 0.0 else right_bound
            min_offset_ratio = float(cluster.get("min_offset_ratio", 0.75))
            min_required_bound = max(min_offset_ratio * abs(desired_lateral), 0.15)
            committed_hold_lateral = 0.0
            if dynamic_cluster:
                obstacle_still_ahead = float(cluster["rear_s"]) > float(path_s) + 0.4
                active_state = self._active_dynamic_bypass
                if obstacle_still_ahead and active_state is not None:
                    active_lateral = float(active_state.get("lateral", 0.0))
                    same_target = (
                        abs(active_lateral) > 1.2
                        and active_lateral * desired_lateral > 0.0
                    )
                    if same_target:
                        committed_hold_lateral = math.copysign(
                            min(abs(desired_lateral), max(abs(active_lateral), 1.2)),
                            desired_lateral,
                        )
                if obstacle_still_ahead and ego_lateral_hint is not None:
                    ego_lateral_hint = float(ego_lateral_hint)
                    same_side = (
                        abs(ego_lateral_hint) > 0.85
                        and ego_lateral_hint * desired_lateral > 0.0
                    )
                    if same_side:
                        ego_hold_lateral = math.copysign(
                            min(abs(desired_lateral), max(abs(ego_lateral_hint), 1.2)),
                            desired_lateral,
                        )
                        if abs(ego_hold_lateral) > abs(committed_hold_lateral):
                            committed_hold_lateral = ego_hold_lateral

            if available_bound <= min_required_bound and committed_hold_lateral == 0.0 and not (
                dynamic_cluster and available_bound > 0.15
            ):
                if best_debug is None:
                    best_debug = {
                        "profile": profile,
                        "pass_lateral": pass_lateral,
                        "desired_lateral": desired_lateral,
                        "available_bound": available_bound,
                        "target_lateral": 0.0,
                        "rear_s": float(cluster["rear_s"]),
                        "front_s": float(cluster["front_s"]),
                        "min_offset_ratio": min_offset_ratio,
                    }
                continue
            target_lateral = float(np.clip(desired_lateral, -right_bound, left_bound))
            if committed_hold_lateral != 0.0:
                # 一旦动态超车已经明确提交，就优先保持已提交的横向目标。
                # 这里不能再被当前采样点的局部 lane bound 立即裁成很小的
                # 0.x m 侧偏，否则参考轨迹会一直卡在原车道边缘，控制器只能
                # 左右试探而无法稳定进入旁路。
                committed_target = float(committed_hold_lateral)
                if abs(committed_target) > abs(target_lateral):
                    target_lateral = committed_target
            if dynamic_cluster and ego_lateral_hint is not None:
                lateral_hint = float(ego_lateral_hint)
                if lateral_hint * desired_lateral < 0.0:
                    lateral_hint = 0.0
                desired_abs = max(abs(desired_lateral), 1e-3)
                hint_abs = abs(lateral_hint)
                target_abs = abs(target_lateral)
                lateral_progress = float(np.clip(hint_abs / desired_abs, 0.0, 1.0))
                overshoot_margin = hint_abs - target_abs
                if (
                    lateral_hint * target_lateral > 0.0
                    and overshoot_margin > 0.12
                ):
                    # Once the ego has already crossed deeper than the intended
                    # bypass-lane center, do not keep dragging the reference
                    # outward with the current ego lateral state. Let the
                    # reference sit back on the lane center so the controller
                    # can settle onto the bypass trajectory instead of
                    # continuing to dive away from it.
                    target_lateral = math.copysign(target_abs, target_lateral)
                else:
                    max_step = max(float(self._dynamic_reference_lateral_step_limit), 0.05)
                    if profile >= 0.78 and lateral_progress < 0.18:
                        max_step = min(max_step, 0.14)
                    elif profile >= 0.60 and lateral_progress < 0.38:
                        max_step = min(max_step, 0.18)
                    elif lateral_progress < 0.55:
                        max_step = min(max_step, 0.24)
                    target_lateral = float(
                        np.clip(
                            target_lateral,
                            lateral_hint - max_step,
                            lateral_hint + max_step,
                        )
                    )
            offset = profile * target_lateral
            if abs(offset) > abs(best_offset):
                best_offset = offset
                best_debug = {
                    "profile": profile,
                    "pass_lateral": pass_lateral,
                    "desired_lateral": desired_lateral,
                    "available_bound": available_bound,
                    "target_lateral": target_lateral,
                    "rear_s": float(cluster["rear_s"]),
                    "front_s": float(cluster["front_s"]),
                    "min_offset_ratio": min_offset_ratio,
                }

        if (
            self._debug_step % self._debug_interval == 0
            and abs(path_s) <= 1e-6
            and best_debug is not None
            and clusters
        ):
            print(
                f"[offset] step={self._debug_step}, path_s={path_s:.2f}, "
                f"bounds=({left_bound:.2f},{right_bound:.2f}), "
                f"profile={best_debug['profile']:.2f}, pass_lat={best_debug['pass_lateral']:.2f}, "
                f"desired={best_debug['desired_lateral']:.2f}, avail={best_debug['available_bound']:.2f}, "
                f"target={best_debug['target_lateral']:.2f}, "
                f"cluster=[{best_debug['rear_s']:.1f},{best_debug['front_s']:.1f}], "
                f"ratio={best_debug['min_offset_ratio']:.2f}"
            )
        return best_offset

    def _sample_shifted_reference_position(
        self,
        cache,
        path_s,
        bypass_clusters,
        legal_bounds=None,
        ego_lateral_hint=None,
    ):
        pos, ref_yaw = self._sample_path(
            cache["path_points"],
            cache["arc_lengths"],
            cache["segment_lengths"],
            path_s,
        )
        offset = self._route_bypass_offset(
            path_s,
            bypass_clusters,
            legal_bounds=legal_bounds,
            ego_lateral_hint=ego_lateral_hint,
        )
        if abs(offset) <= 1e-6:
            return pos
        left_axis = np.array([-math.sin(ref_yaw), math.cos(ref_yaw)], dtype=float)
        return pos + offset * left_axis

    def _sample_shifted_reference(
        self,
        cache,
        path_s,
        bypass_clusters,
        lane_bounds_path,
        ego_lateral_hint=None,
    ):
        path_s = float(np.clip(path_s, 0.0, cache["arc_lengths"][-1]))
        pos = self._sample_shifted_reference_position(
            cache,
            path_s,
            bypass_clusters,
            legal_bounds=self._sample_path_bounds(
                lane_bounds_path,
                cache["arc_lengths"],
                cache["segment_lengths"],
                path_s,
            ),
            ego_lateral_hint=ego_lateral_hint,
        )
        s0 = max(path_s - self._reference_yaw_window, 0.0)
        s1 = min(path_s + self._reference_yaw_window, cache["arc_lengths"][-1])
        p0 = self._sample_shifted_reference_position(
            cache,
            s0,
            bypass_clusters,
            legal_bounds=self._sample_path_bounds(
                lane_bounds_path,
                cache["arc_lengths"],
                cache["segment_lengths"],
                s0,
            ),
            ego_lateral_hint=ego_lateral_hint,
        )
        p1 = self._sample_shifted_reference_position(
            cache,
            s1,
            bypass_clusters,
            legal_bounds=self._sample_path_bounds(
                lane_bounds_path,
                cache["arc_lengths"],
                cache["segment_lengths"],
                s1,
            ),
            ego_lateral_hint=ego_lateral_hint,
        )
        delta = p1 - p0
        if np.linalg.norm(delta) < 1e-6:
            _, ref_yaw = self._sample_path(
                cache["path_points"],
                cache["arc_lengths"],
                cache["segment_lengths"],
                path_s,
            )
            return pos, ref_yaw
        return pos, float(np.arctan2(delta[1], delta[0]))

    def _obstacle_speed_limit_at(self, path_s, obstacles, cache):
        if obstacles is None or len(obstacles) == 0:
            return float(self._model.target_v)

        speed_limit = float(self._model.target_v)
        static_speed_threshold = 0.25
        ego_half_length = float(getattr(self._model, "ego_half_length", getattr(self._model, "ego_footprint_half_length", 2.4)))
        base_half_length = float(getattr(self._model, "obstacle_longitudinal_min_half", 2.2))
        base_radius = float(getattr(self._model, "obstacle_min_radius", 0.8))
        preview_dt = max(float(cache.get("preview_dt", 0.0)), 0.0)

        for obstacle in np.asarray(obstacles, dtype=float):
            obstacle = np.asarray(obstacle, dtype=float).flatten()
            if len(obstacle) < 9:
                continue

            vx = float(obstacle[2]) if len(obstacle) > 2 else 0.0
            vy = float(obstacle[3]) if len(obstacle) > 3 else 0.0
            obs_speed = math.hypot(vx, vy)
            radius = max(float(obstacle[4]) if len(obstacle) > 4 else base_radius, base_radius)
            half_length = max(float(obstacle[5]) if len(obstacle) > 5 else base_half_length, base_half_length)
            is_vehicle = float(obstacle[7]) if len(obstacle) > 7 else 1.0
            pass_lateral = float(obstacle[8]) if len(obstacle) > 8 else 0.0
            if is_vehicle < 0.5:
                continue

            obstacle_xy = np.array(obstacle[:2], dtype=float)
            if preview_dt > 1e-6 and obs_speed > static_speed_threshold:
                obstacle_xy = obstacle_xy + preview_dt * np.array([vx, vy], dtype=float)

            obs_s, _, _, obs_lateral = self._project_to_path(
                obstacle_xy,
                cache["path_points"],
                cache["arc_lengths"],
                cache["segment_lengths"],
            )
            route_pass_lateral = float(obs_lateral) + pass_lateral
            if obs_speed > static_speed_threshold:
                remaining_path = max(
                    0.0,
                    float(cache["arc_lengths"][-1]) - float(path_s),
                )
                if abs(route_pass_lateral) <= self._dynamic_unknown_pass_lateral_eps:
                    route_pass_lateral = self._infer_dynamic_route_pass_lateral(
                        cache,
                        float(obs_s),
                        lookahead_distance=self._dynamic_overtake_start_distance + half_length,
                    )
                route_pass_lateral = self._preserve_dynamic_bypass_lateral(
                    route_pass_lateral,
                    float(cache.get("ego_lateral_now", 0.0)),
                    float(obs_s),
                    path_s,
                    cache,
                )
                route_pass_lateral = self._lock_dynamic_bypass_lateral(
                    route_pass_lateral,
                    obstacle,
                    float(obs_s),
                    float(obs_lateral),
                    half_length,
                    path_s,
                    cache,
                    allow_state_update=False,
                )
                if abs(float(obs_lateral)) > self._dynamic_overtake_same_lane_lateral:
                    continue

                current_clearance = (
                    obs_s
                    - path_s
                    - half_length
                    - ego_half_length
                )
                if (
                    current_clearance < -self._dynamic_vehicle_rear_release_clearance
                    or current_clearance > self._dynamic_vehicle_yield_distance
                ):
                    continue

                lane_gap_blocked, best_front_gap, target_lane_present = self._dynamic_target_lane_gap_blocked(
                    obstacles,
                    cache,
                    path_s,
                    float(obs_s),
                    half_length,
                    route_pass_lateral,
                )

                ego_lateral_now = float(cache.get("ego_lateral_now", 0.0))
                reference_lateral = float(cache.get("reference_lateral", ego_lateral_now))
                ego_lateral_gap = abs(ego_lateral_now - float(obs_lateral))
                current_lateral_gap = max(
                    ego_lateral_gap,
                    abs(reference_lateral - float(obs_lateral)),
                )
                dynamic_cluster = {
                    "rear_s": float(obs_s) - half_length,
                    "front_s": float(obs_s) + half_length,
                    "bypass_start_distance": self._dynamic_overtake_start_distance,
                    "bypass_full_distance": self._dynamic_overtake_full_distance,
                    "return_front_clearance_lengths": self._dynamic_overtake_return_front_clearance_lengths,
                    "return_distance": self._dynamic_overtake_return_distance,
                }
                pass_profile = self._route_bypass_profile(path_s, dynamic_cluster)
                release_lateral = max(1.2, 0.42 * abs(route_pass_lateral)) if abs(route_pass_lateral) > 1e-6 else 1.2
                target_lateral_gap = max(abs(pass_lateral), release_lateral, 1e-3)
                lateral_progress = float(
                    np.clip(current_lateral_gap / target_lateral_gap, 0.0, 1.0)
                )
                target_lane_confirmed = (
                    target_lane_present
                    or self._active_dynamic_bypass is not None
                    or current_lateral_gap >= 0.85 * release_lateral
                )
                if self._dynamic_require_target_lane_vehicle_for_bypass and not target_lane_confirmed:
                    lane_gap_blocked = True
                bypass_ready = self._dynamic_bypass_ready(
                    lane_gap_blocked,
                    target_lane_present,
                    best_front_gap,
                    current_clearance,
                )
                # 主车已经真实脱离原车道后，不应继续被原车道前车的跟车限速长期钳住。
                # 目标车道上的动态车仍会通过 gap 判定和优化器障碍代价影响轨迹与速度。
                committed_lateral_gate = max(
                    1.6,
                    0.60 * abs(route_pass_lateral),
                )
                committed_progress_gate = 0.38
                if (
                    ego_lateral_gap >= committed_lateral_gate
                    or lateral_progress >= committed_progress_gate
                ):
                    continue
                overtake_committed = (
                    bypass_ready
                    and (
                        pass_profile >= self._dynamic_lane_change_commit_profile
                        or lateral_progress >= max(
                            self._dynamic_lane_change_commit_lateral_progress,
                            committed_progress_gate,
                        )
                        or current_lateral_gap >= committed_lateral_gate
                    )
                )
                if overtake_committed:
                    continue
                if current_lateral_gap >= release_lateral and bypass_ready:
                    continue

                legal_bounds_now = self._sample_path_bounds(
                    cache["lane_bounds"],
                    cache["arc_lengths"],
                    cache["segment_lengths"],
                    path_s,
                )
                if (
                    bypass_ready
                    and pass_profile >= 0.55
                    and self._lane_bound_supports_offset(
                        route_pass_lateral,
                        legal_bounds_now,
                        required_ratio=0.55,
                    )
                ):
                    continue

                support_window_end = min(
                    obs_s + half_length + self._dynamic_overtake_start_distance,
                    float(cache["arc_lengths"][-1]),
                )
                side_support_ahead = self._lane_bound_supports_offset_ahead(
                    route_pass_lateral,
                    cache,
                    path_s,
                    support_window_end,
                )
                clearance_margin = max(0.0, float(self._dynamic_vehicle_follow_clearance_margin))
                clearance_release_gate = max(
                    self._dynamic_follow_gate_clearance,
                    clearance_margin + 2.0,
                )
                if (
                    bypass_ready
                    and side_support_ahead
                    and current_clearance > clearance_release_gate
                ):
                    continue
                if (
                    bypass_ready
                    and side_support_ahead
                    and lateral_progress >= 0.24
                ):
                    continue

                # When we are still clearly waiting in the reference lane and the target
                # lane gap is blocked, avoid propagating an overly conservative
                # same-lane follow slowdown far into the preview horizon. Otherwise the
                # whole reference speed window collapses early and CILQR backs off from
                # the lead vehicle long before the lane-change gap actually opens.
                release_progress = 0.0
                if bypass_ready:
                    if pass_profile > 0.10:
                        release_progress = max(
                            release_progress,
                            float(
                                np.clip(
                                    (pass_profile - 0.10) / 0.50,
                                    0.0,
                                    1.0,
                                )
                            ),
                        )
                    if lateral_progress > 0.12:
                        release_progress = max(
                            release_progress,
                            float(
                                np.clip(
                                    (lateral_progress - 0.12) / 0.45,
                                    0.0,
                                    1.0,
                                )
                            ),
                        )
                    near_commit_window = max(
                        8.0,
                        (
                            self._dynamic_vehicle_follow_buffer
                            + self._dynamic_vehicle_follow_time_headway * max(obs_speed, 0.0)
                            + clearance_margin
                            + 1.5
                        ),
                    )
                    if current_clearance <= near_commit_window:
                        release_progress = min(release_progress, 0.45)

                follow_distance = (
                    self._dynamic_vehicle_follow_buffer
                    + self._dynamic_vehicle_follow_time_headway * max(obs_speed, 0.0)
                )
                safe_follow_distance = follow_distance + clearance_margin
                if current_clearance <= safe_follow_distance:
                    deficit_ratio = float(
                        np.clip(
                            (safe_follow_distance - current_clearance)
                            / max(safe_follow_distance, 1e-3),
                            0.0,
                            1.0,
                        )
                    )
                    slowdown = min(
                        float(self._dynamic_vehicle_follow_max_slowdown),
                        float(self._dynamic_vehicle_follow_speed_deficit_gain) * deficit_ratio,
                    )
                    follow_speed = max(
                        self._dynamic_vehicle_crawl_speed,
                        obs_speed - slowdown,
                    )
                    if release_progress > 0.0:
                        released_speed = follow_speed + release_progress * max(
                            float(self._model.target_v) - follow_speed,
                            0.0,
                        )
                        speed_limit = min(speed_limit, released_speed)
                        continue
                    speed_limit = min(speed_limit, follow_speed)
                    continue

                near_waiting_follow = (
                    lane_gap_blocked
                    and abs(reference_lateral) <= 0.15
                    and ego_lateral_gap <= 0.35
                )
                effective_clearance = current_clearance
                if near_waiting_follow:
                    near_follow_window = max(
                        safe_follow_distance + 1.8,
                        self._dynamic_follow_gate_clearance - 1.0,
                    )
                    if current_clearance > near_follow_window:
                        continue
                    effective_clearance = min(current_clearance, near_follow_window)

                reference_decel = float(self._dynamic_vehicle_reference_decel)
                if near_waiting_follow:
                    reference_decel = max(
                        reference_decel,
                        float(self._dynamic_waiting_follow_reference_decel),
                    )
                follow_cap_sq = (
                    obs_speed * obs_speed
                    + 2.0
                    * reference_decel
                    * max(effective_clearance - safe_follow_distance, 0.0)
                )
                follow_cap = math.sqrt(max(follow_cap_sq, 0.0))
                if bypass_ready:
                    if pass_profile >= 0.55:
                        follow_cap = max(
                            follow_cap,
                            obs_speed + 0.70 * max(float(self._model.target_v) - obs_speed, 0.0),
                        )
                    elif lateral_progress >= 0.22:
                        follow_cap = max(
                            follow_cap,
                            obs_speed + 0.50 * max(float(self._model.target_v) - obs_speed, 0.0),
                        )
                if release_progress > 0.0:
                    follow_cap = follow_cap + release_progress * max(
                        float(self._model.target_v) - follow_cap,
                        0.0,
                    )
                speed_limit = min(speed_limit, max(obs_speed, follow_cap))
                continue

            if abs(route_pass_lateral) <= self._dynamic_unknown_pass_lateral_eps:
                continue

            entry_s = obs_s - half_length - self._obstacle_speed_entry_distance
            exit_s = obs_s + half_length + self._obstacle_speed_exit_distance
            if entry_s <= path_s <= exit_s:
                speed_limit = min(speed_limit, float(getattr(self._model, "obstacle_bypass_speed", 3.0)))

        return speed_limit

    @staticmethod
    def _smootherstep(value):
        value = float(np.clip(value, 0.0, 1.0))
        return value * value * value * (10.0 + value * (-15.0 + 6.0 * value))

    def _reference_yaw_rate_limit(self, speed):
        speed = max(float(speed), 1e-3)
        lateral_accel_limit = self._max_reference_lateral_accel / speed
        reference_steer_bound = float(
            getattr(
                self._model,
                "reference_steer_bound",
                getattr(self._model, "seed_steer_bound", 0.35),
            )
        )
        wheelbase = float(getattr(self._model, "wheelbase", 2.89))
        steering_limit = speed * math.tan(reference_steer_bound) / max(wheelbase, 1e-6)
        return max(min(lateral_accel_limit, steering_limit), 0.0)

    def _reference_accelerations(self, speed_values):
        if len(speed_values) == 0:
            return []
        if len(speed_values) == 1:
            return [0.0]

        dt = max(float(self._dt), 1e-6)
        acc_lbound = float(getattr(self._model, "acc_lbound", -6.0))
        acc_ubound = float(getattr(self._model, "acc_ubound", 1.2))
        accelerations = []
        for index in range(len(speed_values)):
            if index < len(speed_values) - 1:
                acc = (float(speed_values[index + 1]) - float(speed_values[index])) / dt
            else:
                acc = (float(speed_values[index]) - float(speed_values[index - 1])) / dt
            accelerations.append(float(np.clip(acc, acc_lbound, acc_ubound)))
        return accelerations

    def _reference_yaw_rates(self, yaw_values, speed_values):
        if len(yaw_values) != len(speed_values):
            raise ValueError("yaw_values and speed_values must have the same length")
        if len(yaw_values) <= 1:
            return [0.0 for _ in yaw_values]

        dt = max(float(self._dt), 1e-6)
        wheelbase = float(getattr(self._model, "wheelbase", 2.89))
        steer_bound = float(
            getattr(
                self._model,
                "reference_steer_bound",
                getattr(self._model, "seed_steer_bound", 0.35),
            )
        )
        steer_rate_bound = max(float(getattr(self._model, "steer_rate_bound", 0.5)), 1e-6)
        max_steer_step = steer_rate_bound * dt
        steers = []
        for index in range(len(yaw_values)):
            if index < len(yaw_values) - 1:
                yaw_delta = self._normalize_angle(yaw_values[index + 1] - yaw_values[index])
            else:
                yaw_delta = self._normalize_angle(yaw_values[index] - yaw_values[index - 1])
            yaw_rate = yaw_delta / dt
            yaw_rate_limit = self._reference_yaw_rate_limit(speed_values[index])
            yaw_rate = float(np.clip(yaw_rate, -yaw_rate_limit, yaw_rate_limit))
            speed = max(float(speed_values[index]), 1e-3)
            steer = math.atan2(wheelbase * yaw_rate, speed)
            steers.append(float(np.clip(steer, -steer_bound, steer_bound)))

        # 参考控制本身也必须满足方向盘变化率。先从未来往回扫，
        # 让入弯前提前建立方向盘角；再往前扫，避免参考方向盘跳变。
        for index in range(len(steers) - 2, -1, -1):
            delta = steers[index + 1] - steers[index]
            if abs(delta) > max_steer_step:
                steers[index] = steers[index + 1] - math.copysign(max_steer_step, delta)

        for index in range(1, len(steers)):
            delta = steers[index] - steers[index - 1]
            if abs(delta) > max_steer_step:
                steers[index] = steers[index - 1] + math.copysign(max_steer_step, delta)

        rates = []
        for steer, speed in zip(steers, speed_values):
            speed = max(float(speed), 1e-3)
            rates.append(float(speed * math.tan(steer) / max(wheelbase, 1e-6)))
        return rates

    def _merge_static_obstacle_segments(
        self,
        obstacle_states,
        path_points,
        arc_lengths,
        segment_lengths,
        current_s,
    ):
        if (
            not self.enable_obstacle_avoidance
            or not self.enable_obstacle_reference_shaping
            or obstacle_states is None
        ):
            return []

        infos = []
        for obstacle in obstacle_states:
            obstacle = np.asarray(obstacle, dtype=float).flatten()
            if len(obstacle) < 2:
                continue

            obs_s, _, _, obs_lateral = self._project_to_path(
                obstacle[:2],
                path_points,
                arc_lengths,
                segment_lengths,
            )
            if abs(obs_lateral) > self.obstacle_path_lateral_limit:
                continue

            half_length = (
                obstacle[5]
                if len(obstacle) > 5
                else getattr(self._model, "obstacle_longitudinal_min_half", 2.2)
            )
            half_length = max(
                float(half_length),
                getattr(self._model, "obstacle_longitudinal_min_half", 2.2),
            )
            radius = (
                obstacle[4]
                if len(obstacle) > 4
                else getattr(self._model, "obstacle_min_radius", 0.8)
            )
            required_lateral = (
                float(radius)
                + getattr(self._model, "ego_footprint_radius", 1.0)
                + getattr(self._model, "obstacle_safe_dist", 0.35)
            )
            rear_s = obs_s - half_length
            front_s = obs_s + half_length

            if front_s < current_s - getattr(self._model, "obstacle_back_release_distance", 14.0):
                continue
            if rear_s > current_s + self.obstacle_detection_range:
                continue

            infos.append(
                {
                    "rear_s": rear_s,
                    "front_s": front_s,
                    "required_lateral": required_lateral,
                }
            )

        if not infos:
            return []

        infos.sort(key=lambda item: item["rear_s"])
        gap_limit = getattr(self._model, "obstacle_cluster_gap", 10.0)
        segments = []
        current = infos[0].copy()

        for info in infos[1:]:
            if info["rear_s"] - current["front_s"] <= gap_limit:
                current["front_s"] = max(current["front_s"], info["front_s"])
                current["required_lateral"] = max(
                    current["required_lateral"],
                    info["required_lateral"],
                )
            else:
                segments.append(current)
                current = info.copy()

        segments.append(current)
        return segments

    def _obstacle_reference_offset(self, path_s, obstacle_segments, left_bound, right_bound):
        if not obstacle_segments:
            return 0.0

        best_profile = 0.0
        best_clearance = getattr(self._model, "obstacle_side_clearance", 3.5)
        for segment in obstacle_segments:
            entry_start_s = segment["rear_s"] - self.obstacle_reference_entry_distance
            entry_full_s = segment["rear_s"] - self.obstacle_reference_full_distance
            return_front_factor = max(
                2.0 * getattr(self._model, "obstacle_return_front_clearance_fraction", 2.0 / 3.0)
                - 1.0,
                0.0,
            )
            return_start_s = (
                segment["front_s"]
                + getattr(self._model, "ego_half_length", 2.4) * return_front_factor
            )
            return_end_s = return_start_s + self.obstacle_reference_return_distance

            if path_s <= entry_start_s or path_s >= return_end_s:
                bypass_profile = 0.0
            elif path_s < entry_full_s:
                ratio = (path_s - entry_start_s) / max(
                    entry_full_s - entry_start_s,
                    1e-6,
                )
                bypass_profile = self._smootherstep(ratio)
            elif path_s <= return_start_s:
                bypass_profile = 1.0
            else:
                ratio = (path_s - return_start_s) / max(
                    self.obstacle_reference_return_distance,
                    1e-6,
                )
                bypass_profile = 1.0 - self._smootherstep(ratio)
            if bypass_profile > best_profile:
                best_profile = bypass_profile
                best_clearance = max(
                    getattr(self._model, "obstacle_side_clearance", 3.5),
                    segment.get("required_lateral", 0.0),
                )

        if best_profile <= 1e-6:
            return 0.0

        required_offset = max(float(best_clearance), 0.0)
        requested_offset = required_offset * best_profile
        left_capacity = max(float(left_bound), 0.0)
        right_capacity = max(float(right_bound), 0.0)
        pass_side = float(getattr(self._model, "obstacle_pass_side", 0.0))

        left_can_clear = left_capacity >= required_offset - 1e-6
        right_can_clear = right_capacity >= required_offset - 1e-6

        # Prefer the configured pass side only when that side can actually
        # provide the full bypass clearance. Otherwise fall back to the side
        # with enough available width, or finally to the larger remaining side.
        if pass_side > 0.0 and left_can_clear:
            return min(requested_offset, left_capacity)
        if pass_side < 0.0 and right_can_clear:
            return -min(requested_offset, right_capacity)

        if left_can_clear and not right_can_clear:
            return min(requested_offset, left_capacity)
        if right_can_clear and not left_can_clear:
            return -min(requested_offset, right_capacity)

        if pass_side > 0.0 and left_capacity > 0.0:
            return min(requested_offset, left_capacity)
        if pass_side < 0.0 and right_capacity > 0.0:
            return -min(requested_offset, right_capacity)

        if right_capacity > left_capacity:
            return -min(requested_offset, right_capacity)
        if left_capacity > 0.0:
            return min(requested_offset, left_capacity)
        return 0.0

    def _purge_passed_waypoints(self, vehicle_speed):
        if len(self._waypoints_queue) == 0:
            return

        if self._update_cached_route_progress(vehicle_speed):
            return

        veh_location = self._vehicle.get_location()
        veh_xy = np.array([veh_location.x, veh_location.y], dtype=float)
        min_distance = self._base_min_distance + 0.5 * vehicle_speed
        max_remove_count = max(
            3,
            int(
                np.ceil(
                    (vehicle_speed * self._dt + min_distance)
                    / max(self._sample_resolution, 1e-6)
                )
            )
            + 2,
        )
        num_waypoint_removed = 0

        for index, (waypoint, _) in enumerate(self._waypoints_queue):
            if num_waypoint_removed >= max_remove_count:
                break

            if len(self._waypoints_queue) - num_waypoint_removed == 1:
                current_min_distance = 1.0
            else:
                current_min_distance = min_distance

            waypoint_location = waypoint.transform.location
            waypoint_xy = np.array([waypoint_location.x, waypoint_location.y], dtype=float)
            distance_to_waypoint = float(np.linalg.norm(veh_xy - waypoint_xy))

            passed_by_distance = distance_to_waypoint < current_min_distance
            passed_by_route_progress = False
            if index + 1 < len(self._waypoints_queue):
                next_location = self._waypoints_queue[index + 1][0].transform.location
                next_xy = np.array([next_location.x, next_location.y], dtype=float)
                segment = next_xy - waypoint_xy
                segment_length = float(np.linalg.norm(segment))
                if segment_length > 1e-6:
                    route_forward = segment / segment_length
                    longitudinal_progress = float((veh_xy - waypoint_xy) @ route_forward)
                    lateral_axis = np.array([-route_forward[1], route_forward[0]], dtype=float)
                    lateral_progress_error = abs(float((veh_xy - waypoint_xy) @ lateral_axis))
                    # 绕障时车辆会横向偏离中心线，单纯用距离会导致旧路点删不掉。
                    # 但自相交路径中，另一条分支也可能空间接近，所以还要限制横向误差。
                    passed_by_route_progress = (
                        longitudinal_progress > 0.5
                        and lateral_progress_error <= current_min_distance
                    )
                    if segment_length > self._long_segment_length:
                        passed_by_distance = False
                        passed_by_route_progress = (
                            longitudinal_progress > segment_length - current_min_distance
                            and lateral_progress_error <= current_min_distance
                        )

            if passed_by_distance or passed_by_route_progress:
                num_waypoint_removed += 1
            else:
                break

        for _ in range(num_waypoint_removed):
            self._waypoints_queue.popleft()
        self._route_start_index = min(
            self._route_start_index + num_waypoint_removed,
            max(len(getattr(self, "_route", [])) - 1, 0),
        )

    def _build_tracking_reference_trajectory(self, x, y, yaw, v):
        geometry = self._current_window_geometry()
        if geometry is None:
            return [[x, y, yaw, self._model.target_v] for _ in range(self._model.horizon + 1)]

        path_points, path_bounds, segment_lengths, arc_lengths, origin_s = geometry
        total_length = arc_lengths[-1]
        projection_limit = self._vehicle_projection_limit(v)
        current_s, _, _, _ = self._project_to_path(
            [x, y],
            path_points,
            arc_lengths,
            segment_lengths,
            min_s=0.0,
            max_s=projection_limit,
            heading_yaw=np.radians(yaw),
        )
        speed_profile, profile_s_offset, profile_total_s = self._speed_profile_for_window(
            path_points,
            arc_lengths,
            segment_lengths,
            origin_s,
            current_s,
        )

        ref_samples = []
        ref_yaws = []
        ref_speeds = []
        path_s = current_s
        for k in range(self._model.horizon + 1):
            pos, ref_yaw = self._sample_path(path_points, arc_lengths, segment_lengths, path_s)
            profile_s = profile_s_offset + path_s
            ref_speed = self._speed_at_profile_s(speed_profile, profile_s)
            left_bound, right_bound = self._sample_path_bounds(
                path_bounds,
                arc_lengths,
                segment_lengths,
                path_s,
            )
            ref_samples.append((pos, ref_yaw, ref_speed, left_bound, right_bound))
            ref_yaws.append(ref_yaw)
            ref_speeds.append(ref_speed)
            if k < self._model.horizon:
                path_s = min(
                    self._advance_reference_s(profile_s, speed_profile, profile_total_s)
                    - profile_s_offset,
                    total_length,
                )

        ref_yaw_rates = self._reference_yaw_rates(ref_yaws, ref_speeds)
        ref_accelerations = self._reference_accelerations(ref_speeds)

        ref_points = []
        for (pos, ref_yaw, ref_speed, left_bound, right_bound), ref_yaw_rate, ref_acc in zip(
            ref_samples,
            ref_yaw_rates,
            ref_accelerations,
        ):
            ref_points.append(
                [
                    pos[0],
                    pos[1],
                    np.degrees(ref_yaw),
                    ref_speed,
                    ref_acc,
                    ref_yaw_rate,
                    left_bound,
                    right_bound,
                    0.0,
                ]
            )

        return ref_points

    def _build_reference_trajectory(self, x, y, yaw, v, obstacle_states=None):
        if len(self._waypoints_queue) == 0:
            return []

        if (
            not self.enable_obstacle_avoidance
            or not self.enable_obstacle_reference_shaping
            or not obstacle_states
        ):
            return self._build_tracking_reference_trajectory(x, y, yaw, v)

        geometry = self._current_window_geometry()
        if geometry is None:
            return [[x, y, yaw, self._model.target_v] for _ in range(self._model.horizon + 1)]

        path_points, path_bounds, segment_lengths, arc_lengths, origin_s = geometry
        total_length = arc_lengths[-1]
        projection_limit = self._vehicle_projection_limit(v)
        current_s, _, _, current_lateral = self._project_to_path(
            [x, y],
            path_points,
            arc_lengths,
            segment_lengths,
            min_s=0.0,
            max_s=projection_limit,
            heading_yaw=np.radians(yaw),
        )
        speed_profile, profile_s_offset, profile_total_s = self._speed_profile_for_window(
            path_points,
            arc_lengths,
            segment_lengths,
            origin_s,
            current_s,
        )
        self._prune_active_dynamic_bypass()
        local_cache = {
            "path_points": path_points,
            "segment_lengths": segment_lengths,
            "arc_lengths": arc_lengths,
            "lane_bounds": path_bounds,
            "origin_s": float(origin_s),
            "ego_lateral_now": float(current_lateral),
        }
        bypass_clusters = self._build_route_bypass_clusters(
            obstacle_states,
            local_cache,
            current_s=current_s,
        )
        if self._debug_step % self._debug_interval == 0 and bypass_clusters:
            cluster_summary = ", ".join(
                f"[{c['rear_s']:.1f},{c['front_s']:.1f}] lat={c['pass_lateral']:.2f}"
                for c in bypass_clusters[:4]
            )
            active_lateral = (
                float(self._active_dynamic_bypass.get("lateral", 0.0))
                if self._active_dynamic_bypass is not None
                else 0.0
            )
            print(
                f"[ref] step={self._debug_step}, current_s={current_s:.2f}, "
                f"current_lat={current_lateral:.2f}, active_lat={active_lateral:.2f}, "
                f"clusters={cluster_summary}"
            )

        shifted_positions = []
        shifted_yaws = []
        shifted_bounds = []
        shifted_speeds = []
        shifted_reference_laterals = []
        path_s = current_s
        reference_lateral_hint = float(current_lateral)
        for k in range(self._model.horizon + 1):
            bounds = self._sample_path_bounds(
                path_bounds,
                arc_lengths,
                segment_lengths,
                path_s,
            )
            profile_s = profile_s_offset + path_s
            ref_speed = self._speed_at_profile_s(speed_profile, profile_s)
            reference_lateral = 0.0
            if bypass_clusters:
                reference_lateral = self._route_bypass_offset(
                    path_s,
                    bypass_clusters,
                    legal_bounds=bounds,
                    ego_lateral_hint=reference_lateral_hint,
                )
                pos, ref_yaw = self._sample_shifted_reference(
                    local_cache,
                    path_s,
                    bypass_clusters,
                    path_bounds,
                    ego_lateral_hint=reference_lateral_hint,
                )
                reference_lateral_hint = float(reference_lateral)
            else:
                pos, ref_yaw = self._sample_path(path_points, arc_lengths, segment_lengths, path_s)
            if k == 0:
                pos = np.array([x, y], dtype=float)
            obstacle_cache = {
                "path_points": path_points,
                "segment_lengths": segment_lengths,
                "arc_lengths": arc_lengths,
                "lane_bounds": path_bounds,
                "origin_s": float(origin_s),
                "ego_lateral_now": float(current_lateral),
                "reference_lateral": float(reference_lateral),
                "preview_dt": float(k) * float(self._dt),
            }
            obstacle_speed_limit_now = self._obstacle_speed_limit_at(
                path_s,
                obstacle_states,
                obstacle_cache,
            )
            ref_speed = min(ref_speed, float(obstacle_speed_limit_now))
            if k == 0 and self._debug_step % self._debug_interval == 0:
                print(
                    f"[ref0] step={self._debug_step}, path_s={path_s:.2f}, "
                    f"ref_lat={reference_lateral:.2f}, ref_speed={ref_speed:.3f}"
                )
            shifted_positions.append(pos)
            shifted_yaws.append(ref_yaw)
            shifted_bounds.append(bounds)
            shifted_speeds.append(ref_speed)
            shifted_reference_laterals.append(float(reference_lateral))
            if k < self._model.horizon:
                path_s = min(
                    self._advance_reference_s(profile_s, speed_profile, profile_total_s)
                    - profile_s_offset,
                    total_length,
                )

        if self._debug_step in {175, 200, 225, 250, 275, 300, 325} and shifted_speeds:
            speed_window = ", ".join(f"{float(v):.2f}" for v in shifted_speeds[:8])
            print(
                f"[ref-window] step={self._debug_step}, min={min(shifted_speeds):.3f}, "
                f"head=[{speed_window}]"
            )

        ref_yaws = []
        ref_samples = []
        for k, pos in enumerate(shifted_positions):
            ref_yaw = shifted_yaws[k]
            left_bound, right_bound = shifted_bounds[k]
            ref_yaws.append(ref_yaw)
            ref_samples.append(
                (
                    pos,
                    ref_yaw,
                    shifted_speeds[k],
                    left_bound,
                    right_bound,
                    shifted_reference_laterals[k],
                )
            )

        ref_yaw_rates = self._reference_yaw_rates(ref_yaws, shifted_speeds)
        ref_accelerations = self._reference_accelerations(shifted_speeds)

        ref_points = []
        for (
            pos,
            ref_yaw,
            ref_speed,
            left_bound,
            right_bound,
            reference_lateral,
        ), ref_yaw_rate, ref_acc in zip(
            ref_samples,
            ref_yaw_rates,
            ref_accelerations,
        ):
            ref_points.append(
                [
                    pos[0],
                    pos[1],
                    np.degrees(ref_yaw),
                    ref_speed,
                    ref_acc,
                    ref_yaw_rate,
                    left_bound,
                    right_bound,
                    reference_lateral,
                ]
            )

        return ref_points

    def run_step(self):
        profile_start = time.perf_counter()
        profile = {
            "agent_total_ms": 0.0,
            "agent_get_state_ms": 0.0,
            "agent_purge_ms": 0.0,
            "agent_obstacle_scan_ms": 0.0,
            "agent_pedestrian_scan_ms": 0.0,
            "agent_reference_ms": 0.0,
            "agent_solve_ms": 0.0,
            "agent_postprocess_ms": 0.0,
        }
        phase_time = time.perf_counter()
        state, height = self._model.get_state_carla()
        profile["agent_get_state_ms"] = (time.perf_counter() - phase_time) * 1000.0
        x, y, yaw, v = state[:4]

        phase_time = time.perf_counter()
        self._purge_passed_waypoints(v)
        profile["agent_purge_ms"] = (time.perf_counter() - phase_time) * 1000.0

        if len(self._waypoints_queue) == 0:
            self._last_solve_time_ms = 0.0
            profile["agent_total_ms"] = (time.perf_counter() - profile_start) * 1000.0
            self._last_step_profile = profile
            return 0, 0, (np.array([x, y, yaw, v, 0, 0]), height)

        obstacle_states = None
        ped_states = None
        if self.enable_obstacle_avoidance and hasattr(self._env, "get_obstacle_states"):
            phase_time = time.perf_counter()
            obstacle_states = self._env.get_obstacle_states(
                max_distance=self.obstacle_detection_range,
                include_walkers=False,
            )
            profile["agent_obstacle_scan_ms"] = (time.perf_counter() - phase_time) * 1000.0
        if self.enable_obstacle_avoidance and hasattr(self._env, "get_pedestrian_states"):
            phase_time = time.perf_counter()
            ped_states = self._env.get_pedestrian_states()
            profile["agent_pedestrian_scan_ms"] = (time.perf_counter() - phase_time) * 1000.0

        phase_time = time.perf_counter()
        ref_points = self._build_reference_trajectory(x, y, yaw, v, obstacle_states)
        profile["agent_reference_ms"] = (time.perf_counter() - phase_time) * 1000.0

        if len(ref_points) == 0:
            self._last_solve_time_ms = 0.0
            profile["agent_total_ms"] = (time.perf_counter() - profile_start) * 1000.0
            self._last_step_profile = profile
            return 0, 0, (np.array([x, y, yaw, v, 0, 0]), height)

        ref_x, ref_y, ref_yaw, ref_v = ref_points[0][:4]
        self._last_reference_speed = float(ref_v)
        self._last_reference_accel = float(ref_points[0][4]) if len(ref_points[0]) > 4 else 0.0
        if self._debug_step % self._debug_interval == 0:
            print(
                f"[agent] step={self._debug_step}, "
                f"queue_len={len(self._waypoints_queue)}, "
                f"car_x={x:.2f}, car_y={y:.2f}, car_yaw={yaw:.3f}, car_v={v:.3f}, "
                f"ref_x={ref_x:.2f}, ref_y={ref_y:.2f}, ref_yaw={ref_yaw:.3f}, ref_v={ref_v:.3f}"
            )

        self._debug_step += 1

        try:
            current_state = np.array(state[:6])
            u0 = np.column_stack((self._a_opt, self._delta_opt))
            if hasattr(self._model, "use_obstacle_reference_bypass"):
                self._model.use_obstacle_reference_bypass = (
                    self.enable_obstacle_avoidance
                    and self.enable_obstacle_reference_shaping
                )
            if hasattr(self._model, "debug_step"):
                self._model.debug_step = int(self._debug_step - 1)

            phase_time = time.perf_counter()
            acc, steer, pred_states, cost_time = self._model.solve_CILQR(
                ref_points,
                current_state,
                u0=u0,
                ped_states=ped_states,
                obstacle_states=obstacle_states,
            )
            profile["agent_solve_ms"] = (time.perf_counter() - phase_time) * 1000.0
            self._last_solve_time_ms = cost_time * 1000.0
            obstacle_count = len(obstacle_states) if obstacle_states else 0
            pedestrian_count = len(ped_states) if ped_states else 0
            self._last_obstacle_count = obstacle_count + pedestrian_count
            self._last_min_obstacle_clearance = getattr(
                self._model,
                "last_min_obstacle_clearance",
                float("inf"),
            )
        except Exception as e:
            raise RuntimeError(f"CILQR solve failed: {e}") from e

        phase_time = time.perf_counter()
        if hasattr(self._model, "last_u_seq") and len(self._model.last_u_seq) >= self._model.horizon:
            self._a_opt[:-1] = self._model.last_u_seq[1:, 0]
            self._a_opt[-1] = self._model.last_u_seq[-1, 0]
            self._delta_opt[:-1] = self._model.last_u_seq[1:, 1]
            self._delta_opt[-1] = self._model.last_u_seq[-1, 1]
        else:
            self._a_opt = np.roll(self._a_opt, -1)
            self._a_opt[-1] = acc
            self._delta_opt = np.roll(self._delta_opt, -1)
            self._delta_opt[-1] = steer

        next_state = (
            pred_states[1]
            if len(pred_states) > 1
            else np.array([x, y, yaw, v, 0, 0])
        )
        profile["agent_postprocess_ms"] = (time.perf_counter() - phase_time) * 1000.0
        profile["agent_total_ms"] = (time.perf_counter() - profile_start) * 1000.0
        self._last_step_profile = profile

        return acc, steer, (next_state, height)

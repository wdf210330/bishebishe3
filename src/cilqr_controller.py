"""
Constrained iLQR/CILQR-style trajectory tracking controller.

The controller keeps the public interface used by CILQRAgent:
solve_CILQR(ref_traj, x0, u0) -> acc, steer, predicted_states, solve_time.
"""

import math
import time

import numpy as np


# Vehicle dynamics parameters copied from the MPC controller.
kf = -102129.8307648713
kr = -89999.99208226385
lf = 1.2868463998073212
lr = 1.6031536001974758
m = 1845.9998612883219
Iz = 2699.993738447328
Lk = lf * kf - lr * kr


class CILQRVehicle:
    """Vehicle model and constrained iterative LQR trajectory optimizer."""

    def __init__(
        self,
        state=None,
        actor=None,
        horizon=10,
        target_v=18,
        carla=True,
        delta_t=0.05,
        max_iter=10,
        steer_bound=0.7,
    ):
        self.carla = carla
        self.dt = delta_t

        self.actor = actor
        self.horizon = horizon
        self.max_iter = max_iter
        self.n_states = 6
        self.n_controls = 2

        self.steer_bound = steer_bound
        self.steer_rate_bound = 0.5
        self.seed_steer_bound = 0.35
        self.reference_steer_bound = self.seed_steer_bound
        self.wheelbase = lf + lr
        self.acc_lbound = -5.0
        self.acc_ubound = 10.0
        self.target_v = target_v / 3.6
        (
            self.ego_footprint_offsets,
            self.ego_footprint_radius,
            self.ego_half_length,
        ) = self._init_ego_footprint(actor)

        # 代价函数的核心权重。数值越大，CILQR 越不愿意让对应误差变大。
        # 状态是 [x, y, yaw(rad), vx, vy, omega]，控制量是 [acc, steer(rad)]。
        # 循迹代价按道路坐标计算：横向偏离重罚，沿道路前后误差轻罚。
        self.track_longitudinal_weight = 0.35
        self.track_lateral_weight = 5.0
        self.track_yaw_weight = 0.8
        self.track_speed_weight = 6.0
        self.track_lateral_velocity_weight = 2.0
        self.track_yaw_rate_weight = 4.0
        self.terminal_longitudinal_weight = 1.0
        self.terminal_lateral_weight = 20.0
        self.terminal_yaw_weight = 3.0
        self.terminal_speed_weight = 8.0
        self.terminal_lateral_velocity_weight = 3.0
        self.terminal_yaw_rate_weight = 5.0
        self.R = np.diag([2.0, 12.0])
        self.Rs = np.diag([4.0, 35.0])
        self.speed_limit_margin = 0.1
        self.speed_limit_weight = 300.0
        self.lane_boundary_margin = 0.20
        self.lane_boundary_weight = 900.0
        self.R_twice = 2.0 * self.R
        self.Rs_twice = 2.0 * self.Rs
        self.R_twice_diag = np.diag(self.R_twice)
        self.Rs_twice_diag = np.diag(self.Rs_twice)
        self.control_regularization_eye = np.eye(self.n_controls)
        self.l_uu_control = self.R_twice
        self.l_uu_smooth = self.R_twice + self.Rs_twice
        self.zero_state_vector = np.zeros(self.n_states)
        self.zero_state_matrix = np.zeros((self.n_states, self.n_states))

        self.pedestrian_safe_dist = 2.0
        self.pedestrian_yield_distance = 12.0
        self.pedestrian_path_half_width = 1.6
        self.pedestrian_release_lateral = 2.1
        self.pedestrian_stop_buffer = 2.3
        self.pedestrian_crossing_lookahead_time = 3.0
        self.pedestrian_min_decel = 0.25
        self.pedestrian_comfort_decel = 0.7
        self.pedestrian_strong_decel = 1.6
        self.pedestrian_lookahead = 8

        # 避障不是单独的规则开关，而是加进 CILQR 代价函数的“软约束”。
        # 车离障碍太近、没有进入旁车道、车头不够平行，都会让总代价变大。
        self.enable_obstacle_cost = True
        self.obstacle_safe_dist = 0.70
        self.obstacle_influence_dist = 2.2
        self.obstacle_cost_weight = 24.0
        self.obstacle_violation_weight = 900.0
        self.obstacle_min_radius = 0.8
        self.obstacle_yaw_gradient_scale = 0.0
        # 这组参数决定“现实避障动作”：接近障碍时进入可通行横向通道，
        # 经过时平行保持，车头超过障碍车头一定比例后再回原车道。
        self.obstacle_side_cost_weight = 28.0
        self.obstacle_side_clearance = 2.40
        self.obstacle_free_corridor_margin = 0.20
        self.obstacle_side_start_dist = 5.0
        self.obstacle_front_cost_distance = 5.0
        self.obstacle_front_full_shift_distance = 2.5
        self.obstacle_return_front_clearance_fraction = 1.0
        self.obstacle_return_delay = 2.0
        self.obstacle_return_distance = 5.0
        self.obstacle_cluster_front_distance = 65.0
        self.obstacle_cluster_gap = 36.0
        self.obstacle_longitudinal_min_half = 2.2
        self.obstacle_back_release_distance = 30.0
        self.obstacle_bypass_speed = 3.6
        self.obstacle_slowdown_weight = 24.0
        self.obstacle_parallel_yaw_weight = 20.0
        self.obstacle_lateral_velocity_weight = 5.0
        self.obstacle_yaw_rate_weight = 11.0
        self.obstacle_wrong_side_weight = 260.0
        self.obstacle_lateral_release = 2.6
        self.obstacle_release_ahead_distance = 0.5
        self.obstacle_progress_weight = 0.0
        self.obstacle_pass_side = -1.0
        self.use_obstacle_reference_bypass = False
        self.enable_obstacle_corridor_passage = False
        self.last_min_obstacle_clearance = float("inf")

        # Used only to build a good initial control sequence for iLQR.
        self.stanley_k = 0.10
        self.min_stanley_speed = 2.0
        self.seed_preview_min_distance = 4.0
        self.seed_preview_time = 0.8
        self.seed_preview_max_distance = 10.0
        self.seed_pursuit_weight = 0.65
        self.speed_kp = 0.8
        self.cost_tol = 1e-3
        self.cost_rel_tol = 2e-3
        self.stable_tracking_max_iter = 2
        self.stable_lateral_error_bound = 0.35
        self.stable_yaw_error_bound = 0.12
        self.stable_speed_error_bound = 1.2
        self.stable_yaw_rate_bound = 0.35

        self.last_u_seq = np.zeros((self.horizon, self.n_controls))
        self.last_applied_control = np.zeros(self.n_controls)
        self.last_solve_profile = {}
        self.profile_backward_detail = True
        self.debug_step = 0

    def _init_ego_footprint(self, actor):
        """Approximate the ego body with overlapping circles along its length."""
        if actor is not None:
            extent = actor.bounding_box.extent
            half_length = max(float(extent.x), 1e-3)
            half_width = max(float(extent.y), 1e-3)
        else:
            half_length = max(lf, lr) + 0.8
            half_width = 0.95

        offsets = np.linspace(-half_length, half_length, 5)
        return offsets, half_width, half_length

    def _ego_footprint_points(self, state):
        yaw = state[2]
        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)
        points = []

        for offset in self.ego_footprint_offsets:
            center = np.array(
                [
                    state[0] + offset * cos_yaw,
                    state[1] + offset * sin_yaw,
                ],
                dtype=float,
            )
            jac = np.zeros((2, self.n_states))
            jac[0, 0] = 1.0
            jac[1, 1] = 1.0
            jac[0, 2] = self.obstacle_yaw_gradient_scale * -offset * sin_yaw
            jac[1, 2] = self.obstacle_yaw_gradient_scale * offset * cos_yaw
            points.append((center, jac))

        return points

    @staticmethod
    def _smoothstep(value):
        value = float(np.clip(value, 0.0, 1.0))
        return value * value * (3.0 - 2.0 * value)

    def _obstacle_bypass_profile(self, obstacle_ahead, obstacle_half_length):
        front_clearance = (
            obstacle_ahead
            - obstacle_half_length
            - self.ego_half_length
        )
        entry_start = self.obstacle_front_cost_distance
        entry_full = self.obstacle_front_full_shift_distance
        return_front_factor = max(
            2.0 * self.obstacle_return_front_clearance_fraction - 1.0,
            0.0,
        )
        return_start = -(
            obstacle_half_length
            + self.ego_half_length * return_front_factor
            + self.obstacle_return_delay
        )
        return_end = return_start - self.obstacle_return_distance

        if front_clearance >= entry_start or obstacle_ahead <= return_end:
            return 0.0
        if front_clearance > entry_full:
            ratio = (entry_start - front_clearance) / max(entry_start - entry_full, 1e-6)
            return self._smoothstep(ratio)
        if obstacle_ahead >= return_start:
            return 1.0

        ratio = (return_start - obstacle_ahead) / max(self.obstacle_return_distance, 1e-6)
        return 1.0 - self._smoothstep(ratio)

    def _obstacle_bypass_cluster_profile(self, rear_edge, front_edge):
        first_obstacle_clearance = rear_edge - self.ego_half_length
        entry_start = self.obstacle_front_cost_distance
        entry_full = self.obstacle_front_full_shift_distance
        return_front_factor = max(
            2.0 * self.obstacle_return_front_clearance_fraction - 1.0,
            0.0,
        )
        return_start_edge = -(
            self.ego_half_length * return_front_factor
            + self.obstacle_return_delay
        )
        return_end_edge = return_start_edge - self.obstacle_return_distance

        if first_obstacle_clearance >= entry_start or front_edge <= return_end_edge:
            return 0.0
        if first_obstacle_clearance > entry_full:
            ratio = (entry_start - first_obstacle_clearance) / max(entry_start - entry_full, 1e-6)
            return self._smoothstep(ratio)
        if front_edge >= return_start_edge:
            return 1.0

        ratio = (return_start_edge - front_edge) / max(self.obstacle_return_distance, 1e-6)
        return 1.0 - self._smoothstep(ratio)

    def _merge_obstacle_clusters(self, obstacle_infos):
        if not obstacle_infos:
            return []

        sorted_infos = sorted(obstacle_infos, key=lambda item: item["rear_edge"])
        clusters = []
        current = {
            "rear_edge": sorted_infos[0]["rear_edge"],
            "front_edge": sorted_infos[0]["front_edge"],
            "min_clearance": sorted_infos[0]["min_clearance"],
            "required_lateral": sorted_infos[0]["required_lateral"],
            "forbidden_intervals": list(sorted_infos[0]["forbidden_intervals"]),
            "members": list(sorted_infos[0].get("members", [])),
        }

        for info in sorted_infos[1:]:
            gap = info["rear_edge"] - current["front_edge"]
            if gap <= self.obstacle_cluster_gap:
                current["front_edge"] = max(current["front_edge"], info["front_edge"])
                current["min_clearance"] = min(current["min_clearance"], info["min_clearance"])
                current["required_lateral"] = max(
                    current["required_lateral"],
                    info["required_lateral"],
                )
                current["forbidden_intervals"].extend(info["forbidden_intervals"])
                current["members"].extend(info.get("members", []))
            else:
                clusters.append(current)
                current = {
                    "rear_edge": info["rear_edge"],
                    "front_edge": info["front_edge"],
                    "min_clearance": info["min_clearance"],
                    "required_lateral": info["required_lateral"],
                    "forbidden_intervals": list(info["forbidden_intervals"]),
                    "members": list(info.get("members", [])),
                }

        clusters.append(current)
        return clusters

    def _merge_lateral_intervals(self, intervals):
        if not intervals:
            return []

        sorted_intervals = sorted((float(low), float(high)) for low, high in intervals)
        merged = [list(sorted_intervals[0])]
        for low, high in sorted_intervals[1:]:
            if low <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], high)
            else:
                merged.append([low, high])
        return [(low, high) for low, high in merged]

    def _free_lateral_intervals(self, forbidden_intervals, min_lateral, max_lateral):
        min_lateral = float(min_lateral)
        max_lateral = float(max_lateral)
        if min_lateral > max_lateral:
            raise ValueError("Invalid lateral corridor bounds.")

        clamped = []
        for low, high in self._merge_lateral_intervals(forbidden_intervals):
            low = max(float(low), min_lateral)
            high = min(float(high), max_lateral)
            if high > low:
                clamped.append((low, high))

        free_intervals = []
        cursor = min_lateral
        for low, high in clamped:
            if low > cursor:
                free_intervals.append((cursor, low))
            cursor = max(cursor, high)
        if cursor < max_lateral:
            free_intervals.append((cursor, max_lateral))
        return free_intervals

    def _corridor_passage_interval(self, cluster, min_lateral, max_lateral):
        if not self.enable_obstacle_corridor_passage:
            return None

        members = cluster.get("members", [])
        if len(members) < 2:
            return None

        has_left = any(float(member.get("lateral", 0.0)) > 0.0 for member in members)
        has_right = any(float(member.get("lateral", 0.0)) < 0.0 for member in members)
        if not has_left or not has_right:
            return None

        safety_intervals = [
            member["safety_forbidden_interval"]
            for member in members
            if "safety_forbidden_interval" in member
        ]
        if len(safety_intervals) < 2:
            return None

        for low, high in self._free_lateral_intervals(
            safety_intervals,
            min_lateral,
            max_lateral,
        ):
            if low <= 0.0 <= high:
                return (float(low), float(high))
        return None

    def _obstacle_members_overlap_along_route(self, member, other):
        if "rear_edge" not in member or "front_edge" not in member:
            return False
        if "rear_edge" not in other or "front_edge" not in other:
            return False
        return max(member["rear_edge"], other["rear_edge"]) <= min(
            member["front_edge"],
            other["front_edge"],
        )

    def _member_corridor_passage_interval(
        self,
        member,
        cluster,
        min_lateral,
        max_lateral,
    ):
        if not self.enable_obstacle_corridor_passage:
            return None

        gate_members = [
            other
            for other in cluster.get("members", [])
            if self._obstacle_members_overlap_along_route(member, other)
        ]
        if len(gate_members) < 2:
            return None

        has_left = any(float(other.get("lateral", 0.0)) > 0.0 for other in gate_members)
        has_right = any(float(other.get("lateral", 0.0)) < 0.0 for other in gate_members)
        if not has_left or not has_right:
            return None

        safety_intervals = [
            other["safety_forbidden_interval"]
            for other in gate_members
            if "safety_forbidden_interval" in other
        ]
        if len(safety_intervals) < 2:
            return None

        for low, high in self._free_lateral_intervals(
            safety_intervals,
            min_lateral,
            max_lateral,
        ):
            if low <= 0.0 <= high:
                return (float(low), float(high))
        return None

    def _active_corridor_passage_interval(self, cluster, min_lateral, max_lateral):
        corridor_interval = self._corridor_passage_interval(
            cluster,
            min_lateral,
            max_lateral,
        )
        if corridor_interval is not None:
            return corridor_interval

        for member in cluster.get("members", []):
            if member.get("front_clearance", float("inf")) > self.obstacle_front_cost_distance:
                continue
            corridor_interval = self._member_corridor_passage_interval(
                member,
                cluster,
                min_lateral,
                max_lateral,
            )
            if corridor_interval is not None:
                return corridor_interval
        return None

    def _free_corridor_lateral_target(
        self,
        forbidden_intervals,
        nominal_lateral=0.0,
        min_lateral=-float("inf"),
        max_lateral=float("inf"),
    ):
        merged = self._merge_lateral_intervals(forbidden_intervals)
        min_lateral = float(min_lateral)
        max_lateral = float(max_lateral)
        if min_lateral > max_lateral:
            raise ValueError("Invalid lateral corridor bounds.")

        target = float(np.clip(nominal_lateral, min_lateral, max_lateral))
        if not merged:
            return target

        for low, high in merged:
            if low <= target <= high:
                break
        else:
            return target

        free_intervals = []
        cursor = min_lateral
        for low, high in merged:
            low = max(float(low), min_lateral)
            high = min(float(high), max_lateral)
            if high <= cursor:
                continue
            if low > cursor:
                free_intervals.append((cursor, low))
            cursor = max(cursor, high)

        if cursor < max_lateral:
            free_intervals.append((cursor, max_lateral))

        if not free_intervals:
            boundary_candidates = [min_lateral, max_lateral]
            pass_side = float(self.obstacle_pass_side)

            def candidate_clearance(candidate):
                min_clearance = float("inf")
                for low, high in merged:
                    low = max(float(low), min_lateral)
                    high = min(float(high), max_lateral)
                    if high < low:
                        continue
                    if candidate < low:
                        clearance = low - candidate
                    elif candidate > high:
                        clearance = candidate - high
                    else:
                        clearance = -min(candidate - low, high - candidate)
                    min_clearance = min(min_clearance, clearance)
                return min_clearance

            scored = []
            for candidate in boundary_candidates:
                side_match = 0
                if pass_side < 0.0 and candidate <= nominal_lateral:
                    side_match = 1
                elif pass_side > 0.0 and candidate >= nominal_lateral:
                    side_match = 1
                scored.append(
                    (
                        candidate_clearance(candidate),
                        side_match,
                        -abs(candidate - nominal_lateral),
                        candidate,
                    )
                )
            scored.sort(reverse=True)
            return float(scored[0][3])

        def interval_target(interval):
            low, high = interval
            if low <= nominal_lateral <= high:
                return float(nominal_lateral)
            margin = min(
                self.obstacle_free_corridor_margin,
                0.5 * max(high - low, 0.0),
            )
            if high < nominal_lateral:
                return high - margin
            return low + margin

        all_candidates = [
            (
                abs(interval_target(interval) - nominal_lateral),
                -abs(interval[1] - interval[0]),
                interval_target(interval),
            )
            for interval in free_intervals
        ]

        pass_side = float(self.obstacle_pass_side)
        preferred = []
        if pass_side != 0.0:
            for interval in free_intervals:
                candidate = interval_target(interval)
                if pass_side > 0.0 and candidate >= nominal_lateral:
                    preferred.append((abs(candidate - nominal_lateral), -abs(interval[1] - interval[0]), candidate))
                elif pass_side < 0.0 and candidate <= nominal_lateral:
                    preferred.append((abs(candidate - nominal_lateral), -abs(interval[1] - interval[0]), candidate))

        if pass_side != 0.0 and preferred:
            candidates = preferred
        else:
            candidates = all_candidates
        if not candidates:
            return target
        candidates.sort(key=lambda item: (item[0], item[1]))
        return float(candidates[0][2])

    def _obstacle_bypass_side(self, required_lateral, min_lateral, max_lateral, desired_lateral):
        required_lateral = max(float(required_lateral), self.obstacle_side_clearance)
        right_capacity = max(-float(min_lateral), 0.0)
        left_capacity = max(float(max_lateral), 0.0)
        pass_side = float(self.obstacle_pass_side)

        if desired_lateral < -1e-6:
            return -1.0
        if desired_lateral > 1e-6:
            return 1.0
        if pass_side < 0.0 and right_capacity >= required_lateral:
            return -1.0
        if pass_side > 0.0 and left_capacity >= required_lateral:
            return 1.0
        if right_capacity >= required_lateral and left_capacity < required_lateral:
            return -1.0
        if left_capacity >= required_lateral and right_capacity < required_lateral:
            return 1.0
        return 0.0

    def _lane_bounds_from_ref(self, ref):
        if len(ref) < 8:
            return -float("inf"), float("inf")

        left_bound = float(ref[6])
        right_bound = float(ref[7])
        if not np.isfinite(left_bound) or not np.isfinite(right_bound):
            return -float("inf"), float("inf")
        if left_bound < 0.0 or right_bound < 0.0:
            raise ValueError("Reference lane bounds must be non-negative.")
        return -right_bound, left_bound

    @staticmethod
    def _reference_lateral_from_ref(ref):
        if len(ref) < 9:
            return 0.0
        value = float(ref[8])
        if not np.isfinite(value):
            return 0.0
        return value

    def _road_boundary_cost_derivatives(self, state, ref):
        min_lateral, max_lateral = self._lane_bounds_from_ref(ref)
        cost = 0.0
        if not np.isfinite(min_lateral) and not np.isfinite(max_lateral):
            return cost, self.zero_state_vector, self.zero_state_matrix

        yaw = float(ref[2])
        lat_x = -math.sin(yaw)
        lat_y = math.cos(yaw)
        route_lateral = float((state[0] - ref[0]) * lat_x + (state[1] - ref[1]) * lat_y)
        weight = self.lane_boundary_weight
        exceeds_left = np.isfinite(max_lateral) and route_lateral > max_lateral
        exceeds_right = np.isfinite(min_lateral) and route_lateral < min_lateral
        if not exceeds_left and not exceeds_right:
            return cost, self.zero_state_vector, self.zero_state_matrix

        l_x = np.zeros(self.n_states)
        l_xx = np.zeros((self.n_states, self.n_states))

        if exceeds_left:
            violation = route_lateral - max_lateral
            cost += weight * violation * violation
            grad_scale = 2.0 * weight * violation
            hess_scale = 2.0 * weight
            l_x[0] += grad_scale * lat_x
            l_x[1] += grad_scale * lat_y
            l_xx[0, 0] += hess_scale * lat_x * lat_x
            l_xx[0, 1] += hess_scale * lat_x * lat_y
            l_xx[1, 0] += hess_scale * lat_y * lat_x
            l_xx[1, 1] += hess_scale * lat_y * lat_y

        if exceeds_right:
            violation = min_lateral - route_lateral
            cost += weight * violation * violation
            grad_scale = -2.0 * weight * violation
            hess_scale = 2.0 * weight
            l_x[0] += grad_scale * lat_x
            l_x[1] += grad_scale * lat_y
            l_xx[0, 0] += hess_scale * lat_x * lat_x
            l_xx[0, 1] += hess_scale * lat_x * lat_y
            l_xx[1, 0] += hess_scale * lat_y * lat_x
            l_xx[1, 1] += hess_scale * lat_y * lat_y

        return cost, l_x, l_xx

    def get_state_carla(self):
        transform = self.actor.get_transform()
        velocity = self.actor.get_velocity()
        speed = math.sqrt(velocity.x**2 + velocity.y**2)
        angular_velocity = self.actor.get_angular_velocity()

        return [
            transform.location.x,
            transform.location.y,
            transform.rotation.yaw,
            speed,
            0.0,
            math.radians(angular_velocity.z),
        ], transform.location.z

    def get_v(self):
        if self.carla:
            state, _ = self.get_state_carla()
            return state[3]
        return 0.0

    def set_state(self, next_state):
        pass

    def set_target_velocity(self, target_v):
        self.target_v = target_v / 3.6

    def predict(self, prev_state, u):
        internal_next = self._dynamics(self._to_internal_state(prev_state), np.array(u, dtype=float))
        return (
            internal_next[0],
            internal_next[1],
            math.degrees(internal_next[2]),
            internal_next[3],
            internal_next[4],
            internal_next[5],
        )

    def predict_pedestrian_positions(self, ped_states, u, x0, horizon=None):
        if horizon is None:
            horizon = self.pedestrian_lookahead

        if ped_states is None or len(ped_states) == 0:
            return None

        num_peds = len(ped_states)
        ped_pos = np.zeros((horizon + 1, num_peds, 2))

        for i, ped in enumerate(ped_states):
            ped_pos[0, i, 0] = ped[0]
            ped_pos[0, i, 1] = ped[1]

        for k in range(1, horizon + 1):
            for i, ped in enumerate(ped_states):
                ped_pos[k, i, 0] = ped_pos[k - 1, i, 0] + ped[2] * self.dt
                ped_pos[k, i, 1] = ped_pos[k - 1, i, 1] + ped[3] * self.dt

        return ped_pos

    def check_collision_with_pedestrians(self, vehicle_x, vehicle_y, ped_states):
        if ped_states is None or len(ped_states) == 0:
            return False, float("inf")

        min_dist = float("inf")
        for ped in ped_states:
            dist = math.hypot(vehicle_x - ped[0], vehicle_y - ped[1])
            min_dist = min(min_dist, dist)
            if dist < self.pedestrian_safe_dist:
                return True, min_dist

        return False, min_dist

    def solve_CILQR(self, ref_traj, x0, u0=None, ped_states=None, obstacle_states=None):
        """Solve a constrained iLQR problem over the current receding horizon."""
        start_time = time.perf_counter()
        profile = {
            "prepare_ms": 0.0,
            "obstacle_cache_ms": 0.0,
            "initial_control_ms": 0.0,
            "smooth_reference_ms": 0.0,
            "initial_rollout_ms": 0.0,
            "backward_ms": 0.0,
            "forward_line_search_ms": 0.0,
            "pedestrian_brake_ms": 0.0,
            "output_ms": 0.0,
            "backward_terminal_derivatives_ms": 0.0,
            "backward_linearize_dynamics_ms": 0.0,
            "backward_running_derivatives_ms": 0.0,
            "backward_q_matrix_ms": 0.0,
            "backward_solve_ms": 0.0,
            "backward_value_update_ms": 0.0,
            "iterations": 0,
            "forward_trials": 0,
            "accepted_steps": 0,
            "regularization_failures": 0,
            "stable_mode": 0,
        }

        phase_time = time.perf_counter()
        x_init = self._to_internal_state(x0)
        ref = self._prepare_reference(ref_traj)
        ref_controls = self._prepare_reference_controls(ref)
        obstacles = self._prepare_obstacle_predictions(obstacle_states, ped_states)
        profile["prepare_ms"] = (time.perf_counter() - phase_time) * 1000.0

        phase_time = time.perf_counter()
        obstacle_route_cache = self._prepare_obstacle_route_cache(obstacles, ref)
        profile["obstacle_cache_ms"] = (time.perf_counter() - phase_time) * 1000.0

        phase_time = time.perf_counter()
        u_seq = self._initial_control_sequence(x_init, ref, u0, obstacle_route_cache, ref_controls)
        profile["initial_control_ms"] = (time.perf_counter() - phase_time) * 1000.0

        phase_time = time.perf_counter()
        smooth_ref = self._control_smooth_reference(u_seq)
        profile["smooth_reference_ms"] = (time.perf_counter() - phase_time) * 1000.0

        # CILQR 的核心循环：先预测一条轨迹并算总代价，再反向计算“怎么改控制量能降代价”。
        phase_time = time.perf_counter()
        x_seq, best_cost = self._rollout(
            x_init,
            u_seq,
            ref,
            obstacle_route_cache,
            smooth_ref,
            ref_controls,
        )
        profile["initial_rollout_ms"] = (time.perf_counter() - phase_time) * 1000.0
        reg = 1e-5
        last_cost = best_cost
        stable_mode = self._can_use_stable_tracking_solver(
            x_init,
            ref,
            u0,
            obstacle_route_cache,
            ped_states,
        )
        profile["stable_mode"] = 1 if stable_mode else 0
        iteration_limit = max(1, self.max_iter)
        if stable_mode:
            iteration_limit = min(iteration_limit, max(1, self.stable_tracking_max_iter))

        for _ in range(iteration_limit):
            profile["iterations"] += 1
            try:
                phase_time = time.perf_counter()
                k_seq, K_seq = self._backward_pass(
                    x_seq,
                    u_seq,
                    ref,
                    reg,
                    obstacle_route_cache,
                    smooth_ref,
                    ref_controls,
                    profile,
                )
                profile["backward_ms"] += (time.perf_counter() - phase_time) * 1000.0
            except np.linalg.LinAlgError:
                profile["regularization_failures"] += 1
                reg *= 10.0
                if reg > 1e8:
                    break
                continue

            accepted = False
            for alpha in (1.0, 0.5):
                profile["forward_trials"] += 1
                phase_time = time.perf_counter()
                cand_x, cand_u, cand_cost = self._forward_pass(
                    x_init,
                    x_seq,
                    u_seq,
                    k_seq,
                    K_seq,
                    alpha,
                    ref,
                    obstacle_route_cache,
                    smooth_ref,
                    ref_controls,
                    cost_limit=best_cost,
                )
                profile["forward_line_search_ms"] += (time.perf_counter() - phase_time) * 1000.0
                if cand_cost < best_cost:
                    x_seq, u_seq, best_cost = cand_x, cand_u, cand_cost
                    accepted = True
                    profile["accepted_steps"] += 1
                    break

            if not accepted:
                reg *= 10.0
                if stable_mode or profile["accepted_steps"] > 0:
                    break
                if reg > 1e8:
                    break
            else:
                reg = max(reg * 0.5, 1e-7)
                improvement = last_cost - best_cost
                convergence_tol = max(
                    self.cost_tol,
                    self.cost_rel_tol * max(abs(last_cost), 1.0),
                )
                if improvement <= convergence_tol:
                    break
                last_cost = best_cost

        if ped_states is not None and len(ped_states) > 0:
            phase_time = time.perf_counter()
            u_seq = self._apply_pedestrian_brake(x_seq, u_seq, ped_states, ref)
            u_seq = self._clip_control_sequence(u_seq)
            smooth_ref = self._control_smooth_reference(u_seq)
            x_seq, best_cost = self._rollout(
                x_init,
                u_seq,
                ref,
                obstacle_route_cache,
                smooth_ref,
                ref_controls,
            )
            profile["pedestrian_brake_ms"] = (time.perf_counter() - phase_time) * 1000.0

        phase_time = time.perf_counter()
        self.last_u_seq = u_seq.copy()
        self.last_applied_control = u_seq[0].copy()
        self.last_min_obstacle_clearance = self._min_obstacle_clearance(x_seq, obstacles)
        predicted_states = self._to_output_states(x_seq)
        profile["output_ms"] = (time.perf_counter() - phase_time) * 1000.0
        solve_time = time.perf_counter() - start_time
        profile["total_ms"] = solve_time * 1000.0
        measured_ms = sum(
            profile[key]
            for key in (
                "prepare_ms",
                "obstacle_cache_ms",
                "initial_control_ms",
                "smooth_reference_ms",
                "initial_rollout_ms",
                "backward_ms",
                "forward_line_search_ms",
                "pedestrian_brake_ms",
                "output_ms",
            )
        )
        profile["other_ms"] = max(0.0, profile["total_ms"] - measured_ms)
        self.last_solve_profile = profile
        return float(u_seq[0, 0]), float(u_seq[0, 1]), predicted_states, solve_time

    def _to_internal_state(self, state):
        state = np.array(state, dtype=float).flatten()
        if len(state) < self.n_states:
            state = np.pad(state, (0, self.n_states - len(state)))
        return np.array(
            [
                state[0],
                state[1],
                math.radians(state[2]),
                state[3],
                state[4],
                state[5],
            ],
            dtype=float,
        )

    def _prepare_reference(self, ref_traj):
        ref_arr = np.array(ref_traj if hasattr(ref_traj, "shape") else list(ref_traj), dtype=float)
        if len(ref_arr.shape) == 1:
            ref_arr = ref_arr.reshape(1, -1)

        if ref_arr.shape[1] < self.n_states:
            padded = np.zeros((ref_arr.shape[0], self.n_states))
            padded[:, : ref_arr.shape[1]] = ref_arr
            padded[:, 3] = self.target_v
            ref_arr = padded

        if len(ref_arr) < self.horizon + 1:
            tail = np.repeat(ref_arr[-1:, :], self.horizon + 1 - len(ref_arr), axis=0)
            ref_arr = np.vstack((ref_arr, tail))
        else:
            ref_arr = ref_arr[: self.horizon + 1]

        ref = ref_arr.copy()
        ref[:, 2] = np.radians(ref[:, 2])
        return ref

    def _prepare_reference_controls(self, ref):
        ref_controls = np.zeros((len(ref), self.n_controls), dtype=float)
        for index, ref_item in enumerate(ref):
            ref_controls[index, 0], ref_controls[index, 1] = self._reference_control_values(ref_item)
        return ref_controls

    def _prepare_obstacle_predictions(self, obstacle_states=None, ped_states=None):
        """Predict obstacle centers over the CILQR horizon.

        Expected obstacle row: [x, y, vx, vy, radius, half_length, yaw_rad,
        is_vehicle, pass_lateral]. Extra values are preserved in the prediction
        cache so downstream obstacle logic can distinguish dynamic lead vehicles
        from side-lane blockers. Pedestrians are handled by the braking check,
        not by this obstacle corridor cost. Comment out the obstacle_states argument at the
        solve_CILQR call site, or set enable_obstacle_cost=False, to run the
        original tracker with no obstacle terms.
        """
        if not self.enable_obstacle_cost:
            return None

        rows = []

        if obstacle_states is not None:
            for obstacle in obstacle_states:
                obstacle = np.array(obstacle, dtype=float).flatten()
                if len(obstacle) < 2:
                    continue
                vx = obstacle[2] if len(obstacle) > 2 else 0.0
                vy = obstacle[3] if len(obstacle) > 3 else 0.0
                radius = obstacle[4] if len(obstacle) > 4 else self.obstacle_min_radius
                radius = max(radius, self.obstacle_min_radius)
                half_length = obstacle[5] if len(obstacle) > 5 else self.obstacle_longitudinal_min_half
                half_length = max(half_length, self.obstacle_longitudinal_min_half)
                yaw_rad = obstacle[6] if len(obstacle) > 6 else 0.0
                is_vehicle = obstacle[7] if len(obstacle) > 7 else 1.0
                pass_lateral = obstacle[8] if len(obstacle) > 8 else 0.0
                rows.append(
                    [
                        obstacle[0],
                        obstacle[1],
                        vx,
                        vy,
                        radius,
                        half_length,
                        yaw_rad,
                        is_vehicle,
                        pass_lateral,
                    ]
                )

        if not rows:
            return None

        base = np.array(rows, dtype=float)
        predictions = np.zeros((self.horizon + 1, len(base), base.shape[1]), dtype=float)
        for t in range(self.horizon + 1):
            dt = t * self.dt
            predictions[t, :, 0] = base[:, 0] + base[:, 2] * dt
            predictions[t, :, 1] = base[:, 1] + base[:, 3] * dt
            if base.shape[1] > 2:
                predictions[t, :, 2:] = base[:, 2:]
        return predictions

    def _prepare_obstacle_route_cache(self, obstacles, ref):
        """Cache obstacle projection and cluster data for each reference step."""
        if obstacles is None:
            return None

        cached_steps = []
        for t in range(self.horizon + 1):
            obstacles_t = self._obstacles_at(obstacles, t)
            if obstacles_t is None:
                cached_steps.append(None)
                continue

            obstacles_arr = np.asarray(obstacles_t, dtype=float)
            if obstacles_arr.size == 0:
                cached_steps.append(None)
                continue
            if obstacles_arr.ndim == 1:
                obstacles_arr = obstacles_arr.reshape(1, -1)

            ref_item = ref[min(t, len(ref) - 1)]
            yaw = float(ref_item[2])
            cos_yaw = math.cos(yaw)
            sin_yaw = math.sin(yaw)
            forward_axis = np.array([cos_yaw, sin_yaw], dtype=float)
            lat_axis = np.array([-sin_yaw, cos_yaw], dtype=float)
            ref_xy = np.array([ref_item[0], ref_item[1]], dtype=float)

            xy = obstacles_arr[:, :2].copy()
            if obstacles_arr.shape[1] > 4:
                radius = obstacles_arr[:, 4].astype(float)
            else:
                radius = np.full(len(obstacles_arr), self.obstacle_min_radius, dtype=float)
            radius = np.maximum(radius, self.obstacle_min_radius)
            if obstacles_arr.shape[1] > 5:
                half_length = obstacles_arr[:, 5].astype(float)
            else:
                half_length = np.full(
                    len(obstacles_arr),
                    self.obstacle_longitudinal_min_half,
                    dtype=float,
                )
            half_length = np.maximum(half_length, self.obstacle_longitudinal_min_half)
            if obstacles_arr.shape[1] > 7:
                is_vehicle = obstacles_arr[:, 7].astype(float)
            else:
                is_vehicle = np.ones(len(obstacles_arr), dtype=float)
            if obstacles_arr.shape[1] > 8:
                pass_lateral = obstacles_arr[:, 8].astype(float)
            else:
                pass_lateral = np.zeros(len(obstacles_arr), dtype=float)
            speed = np.hypot(obstacles_arr[:, 2], obstacles_arr[:, 3])

            rel = xy - ref_xy
            ahead_ref = rel[:, 0] * cos_yaw + rel[:, 1] * sin_yaw
            lateral = -rel[:, 0] * sin_yaw + rel[:, 1] * cos_yaw
            required_lateral = radius + self.ego_footprint_radius + self.obstacle_safe_dist
            corridor_half_width = np.maximum(required_lateral, self.obstacle_side_clearance)

            obstacle_infos = []
            for index in range(len(obstacles_arr)):
                forbidden_interval = (
                    float(lateral[index] - corridor_half_width[index]),
                    float(lateral[index] + corridor_half_width[index]),
                )
                obstacle_member = {
                    "xy": xy[index],
                    "radius": float(radius[index]),
                    "half_length": float(half_length[index]),
                    "ahead_ref": float(ahead_ref[index]),
                    "lateral": float(lateral[index]),
                    "speed": float(speed[index]),
                    "is_vehicle": float(is_vehicle[index]),
                    "pass_lateral": float(pass_lateral[index]),
                    "rear_edge_ref": float(ahead_ref[index] - half_length[index]),
                    "front_edge_ref": float(ahead_ref[index] + half_length[index]),
                    "required_lateral": float(required_lateral[index]),
                    "forbidden_interval": forbidden_interval,
                    "safety_forbidden_interval": (
                        float(lateral[index] - required_lateral[index]),
                        float(lateral[index] + required_lateral[index]),
                    ),
                }
                obstacle_infos.append(
                    {
                        "rear_edge": obstacle_member["rear_edge_ref"],
                        "front_edge": obstacle_member["front_edge_ref"],
                        "min_clearance": float("inf"),
                        "required_lateral": obstacle_member["required_lateral"],
                        "members": [obstacle_member],
                        "forbidden_intervals": [forbidden_interval],
                    }
                )

            cached_steps.append(
                {
                    "ref_xy": ref_xy,
                    "forward_axis": forward_axis,
                    "lat_axis": lat_axis,
                    "clusters": self._merge_obstacle_clusters(obstacle_infos),
                }
            )

        return cached_steps

    def _obstacles_at(self, obstacles, index):
        if obstacles is None:
            return None
        index = min(max(index, 0), len(obstacles) - 1)
        return obstacles[index]

    def _control_ref_at(self, smooth_ref, index):
        if smooth_ref is None:
            return None
        index = min(max(index, 0), len(smooth_ref) - 1)
        return smooth_ref[index]

    def _control_smooth_reference(self, u_seq):
        smooth_ref = np.zeros_like(u_seq)
        if len(u_seq) == 0:
            return smooth_ref
        smooth_ref[0] = self.last_applied_control
        if len(u_seq) > 1:
            smooth_ref[1:] = u_seq[:-1]
        return smooth_ref

    def _can_use_stable_tracking_solver(self, x_init, ref, u0, obstacles, ped_states):
        if obstacles is not None:
            return False
        if ped_states is not None and len(ped_states) > 0:
            return False
        if u0 is None:
            return False

        u0_arr = np.array(u0, dtype=float).flatten()
        if u0_arr.size == 0 or np.linalg.norm(u0_arr) <= 1e-6:
            return False

        ref0 = ref[0]
        yaw = float(ref0[2])
        sin_yaw = math.sin(yaw)
        cos_yaw = math.cos(yaw)
        dx = float(x_init[0] - ref0[0])
        dy = float(x_init[1] - ref0[1])
        lateral_error = -dx * sin_yaw + dy * cos_yaw
        yaw_error = self._normalize_angle(float(x_init[2] - ref0[2]))
        speed_error = float(x_init[3] - ref0[3])
        ref_yaw_rate = float(ref0[5]) if len(ref0) > 5 else 0.0

        return (
            abs(lateral_error) <= self.stable_lateral_error_bound
            and abs(yaw_error) <= self.stable_yaw_error_bound
            and abs(speed_error) <= self.stable_speed_error_bound
            and abs(ref_yaw_rate) <= self.stable_yaw_rate_bound
        )

    def _clip_control_with_rate(self, control, previous_control):
        acc, steer = self._clip_control_values(control)
        _, previous_steer = self._clip_control_values(previous_control)
        max_steer_delta = self.steer_rate_bound * self.dt
        steer = min(
            max(steer, previous_steer - max_steer_delta),
            previous_steer + max_steer_delta,
        )
        return np.array([acc, steer], dtype=float)

    def _clip_control_sequence(self, u_seq):
        clipped_seq = np.zeros_like(u_seq)
        previous = self.last_applied_control
        for index in range(len(u_seq)):
            clipped_seq[index] = self._clip_control_with_rate(u_seq[index], previous)
            previous = clipped_seq[index]
        return clipped_seq

    def _tracking_seed_sequence(self, x0, ref):
        u_seq = np.zeros((self.horizon, self.n_controls))
        state = x0.copy()
        for t in range(self.horizon):
            speed_target = ref[min(t + 1, self.horizon)]
            steer_target = ref[self._tracking_seed_preview_index(state, ref, t)]
            u_seq[t] = self._tracking_seed_control(state, speed_target, steer_target)
            state = self._dynamics(state, u_seq[t])
        return self._clip_control_sequence(u_seq)

    def _tracking_seed_preview_index(self, state, ref, start_index):
        preview_distance = float(
            np.clip(
                self.seed_preview_min_distance + self.seed_preview_time * max(state[3], 0.0),
                self.seed_preview_min_distance,
                self.seed_preview_max_distance,
            )
        )
        start_index = min(max(int(start_index), 0), self.horizon)
        last_pos = np.asarray(ref[start_index, :2], dtype=float)
        distance = 0.0
        for index in range(start_index + 1, self.horizon + 1):
            pos = np.asarray(ref[index, :2], dtype=float)
            distance += float(np.linalg.norm(pos - last_pos))
            if distance >= preview_distance:
                return index
            last_pos = pos
        return self.horizon

    def _initial_control_sequence(self, x0, ref, u0, obstacles=None, ref_controls=None):
        candidates = []
        use_existing = u0 is not None
        if use_existing:
            u_seq = np.array(u0, dtype=float).reshape(-1, self.n_controls)
            if len(u_seq) < self.horizon:
                tail = np.repeat(u_seq[-1:, :], self.horizon - len(u_seq), axis=0)
                u_seq = np.vstack((u_seq, tail))
            u_seq = u_seq[: self.horizon]
            use_existing = np.linalg.norm(u_seq) > 1e-6

        if use_existing:
            candidates.append(self._clip_control_sequence(u_seq))

        if obstacles is None and use_existing:
            return candidates[0]

        candidates.append(self._tracking_seed_sequence(x0, ref))

        if len(candidates) == 1:
            return candidates[0]

        scored_candidates = []
        for candidate in candidates:
            _, cost = self._rollout(
                x0,
                candidate,
                ref,
                obstacles,
                smooth_ref=None,
                ref_controls=ref_controls,
            )
            scored_candidates.append((cost, candidate))
        scored_candidates.sort(key=lambda item: item[0])
        return scored_candidates[0][1]

    def _tracking_seed_control(self, state, speed_target, steer_target):
        dx = steer_target[0] - state[0]
        dy = steer_target[1] - state[1]
        local_y = -dx * math.sin(state[2]) + dy * math.cos(state[2])
        lookahead_sq = max(dx * dx + dy * dy, 1e-6)
        pursuit_curvature = 2.0 * local_y / lookahead_sq
        pursuit_steer = math.atan((lf + lr) * pursuit_curvature)

        ref_speed = max(float(steer_target[3]), self.min_stanley_speed)
        ref_yaw_rate = float(steer_target[5]) if len(steer_target) > 5 else 0.0
        feedforward_steer = math.atan2((lf + lr) * ref_yaw_rate, ref_speed)
        feedforward_steer = float(
            np.clip(
                feedforward_steer,
                -self.reference_steer_bound,
                self.reference_steer_bound,
            )
        )
        pursuit_steer = float(np.clip(pursuit_steer, -self.seed_steer_bound, self.seed_steer_bound))
        blend = float(np.clip(self.seed_pursuit_weight, 0.0, 1.0))
        steer = (1.0 - blend) * feedforward_steer + blend * pursuit_steer
        steer = float(np.clip(steer, -self.seed_steer_bound, self.seed_steer_bound))
        ref_acc = float(speed_target[4]) if len(speed_target) > 4 else 0.0
        acc = ref_acc + self.speed_kp * (speed_target[3] - state[3])
        return self._clip_control(np.array([acc, steer], dtype=float))

    def _rollout(self, x0, u_seq, ref, obstacles=None, smooth_ref=None, ref_controls=None):
        x_seq = np.zeros((self.horizon + 1, self.n_states))
        x_seq[0] = x0
        cost = 0.0
        for t in range(self.horizon):
            cost += self._running_cost(
                x_seq[t],
                u_seq[t],
                ref[t],
                self._obstacles_at(obstacles, t),
                self._control_ref_at(smooth_ref, t),
                self._control_ref_at(ref_controls, t),
            )
            x_seq[t + 1] = self._dynamics(x_seq[t], u_seq[t])
        cost += self._terminal_cost(x_seq[-1], ref[-1], self._obstacles_at(obstacles, self.horizon))
        return x_seq, cost

    def _forward_pass(
        self,
        x0,
        nominal_x,
        nominal_u,
        k_seq,
        K_seq,
        alpha,
        ref,
        obstacles=None,
        smooth_ref=None,
        ref_controls=None,
        cost_limit=None,
    ):
        x_new = np.zeros_like(nominal_x)
        u_new = np.zeros_like(nominal_u)
        x_new[0] = x0
        cost = 0.0

        for t in range(self.horizon):
            dx = x_new[t] - nominal_x[t]
            dx[2] = self._normalize_angle(dx[2])
            u = nominal_u[t] + alpha * k_seq[t] + K_seq[t] @ dx
            previous_control = self.last_applied_control if t == 0 else u_new[t - 1]
            u_new[t] = self._clip_control_with_rate(u, previous_control)
            cost += self._running_cost(
                x_new[t],
                u_new[t],
                ref[t],
                self._obstacles_at(obstacles, t),
                self._control_ref_at(smooth_ref, t),
                self._control_ref_at(ref_controls, t),
            )
            if cost_limit is not None and cost >= cost_limit:
                # 后续代价都是非负平方项，当前累计代价已不可能再优于 best_cost。
                return x_new, u_new, cost
            x_new[t + 1] = self._dynamics(x_new[t], u_new[t])

        cost += self._terminal_cost(x_new[-1], ref[-1], self._obstacles_at(obstacles, self.horizon))
        return x_new, u_new, cost

    def _backward_pass(
        self,
        x_seq,
        u_seq,
        ref,
        reg,
        obstacles=None,
        smooth_ref=None,
        ref_controls=None,
        profile=None,
    ):
        k_seq = np.zeros((self.horizon, self.n_controls))
        K_seq = np.zeros((self.horizon, self.n_controls, self.n_states))
        rhs = np.empty((self.n_controls, self.n_states + 1), dtype=float)

        detail_profile = profile if self.profile_backward_detail and profile is not None else None
        if detail_profile is not None:
            phase_time = time.perf_counter()
            V_x, V_xx = self._terminal_derivatives(
                x_seq[-1],
                ref[-1],
                self._obstacles_at(obstacles, self.horizon),
            )
            detail_profile["backward_terminal_derivatives_ms"] += (
                time.perf_counter() - phase_time
            ) * 1000.0
        else:
            V_x, V_xx = self._terminal_derivatives(
                x_seq[-1],
                ref[-1],
                self._obstacles_at(obstacles, self.horizon),
            )

        for t in reversed(range(self.horizon)):
            if detail_profile is not None:
                phase_time = time.perf_counter()
                A, B = self._linearize_dynamics(x_seq[t], u_seq[t])
                detail_profile["backward_linearize_dynamics_ms"] += (
                    time.perf_counter() - phase_time
                ) * 1000.0

                phase_time = time.perf_counter()
                l_x, l_u, l_xx, l_uu = self._running_derivatives(
                    x_seq[t],
                    u_seq[t],
                    ref[t],
                    self._obstacles_at(obstacles, t),
                    self._control_ref_at(smooth_ref, t),
                    self._control_ref_at(ref_controls, t),
                )
                detail_profile["backward_running_derivatives_ms"] += (
                    time.perf_counter() - phase_time
                ) * 1000.0

                phase_time = time.perf_counter()
                Vxx_A = V_xx @ A
                Vxx_B = V_xx @ B
                Q_x = l_x + A.T @ V_x
                Q_u = l_u + B.T @ V_x
                Q_xx = l_xx + A.T @ Vxx_A
                Q_ux = B.T @ Vxx_A
                Q_uu = l_uu + B.T @ Vxx_B
                Q_uu[0, 0] += reg
                Q_uu[1, 1] += reg
                detail_profile["backward_q_matrix_ms"] += (
                    time.perf_counter() - phase_time
                ) * 1000.0

                phase_time = time.perf_counter()
                rhs[:, 0] = Q_u
                rhs[:, 1:] = Q_ux
                gains = -self._solve_2x2(Q_uu, rhs)
                detail_profile["backward_solve_ms"] += (
                    time.perf_counter() - phase_time
                ) * 1000.0
            else:
                A, B = self._linearize_dynamics(x_seq[t], u_seq[t])
                l_x, l_u, l_xx, l_uu = self._running_derivatives(
                    x_seq[t],
                    u_seq[t],
                    ref[t],
                    self._obstacles_at(obstacles, t),
                    self._control_ref_at(smooth_ref, t),
                    self._control_ref_at(ref_controls, t),
                )

                Vxx_A = V_xx @ A
                Vxx_B = V_xx @ B
                Q_x = l_x + A.T @ V_x
                Q_u = l_u + B.T @ V_x
                Q_xx = l_xx + A.T @ Vxx_A
                Q_ux = B.T @ Vxx_A
                Q_uu = l_uu + B.T @ Vxx_B
                Q_uu[0, 0] += reg
                Q_uu[1, 1] += reg

                rhs[:, 0] = Q_u
                rhs[:, 1:] = Q_ux
                gains = -self._solve_2x2(Q_uu, rhs)
            k = gains[:, 0]
            K = gains[:, 1:]

            k_seq[t] = k
            K_seq[t] = K

            if detail_profile is not None:
                phase_time = time.perf_counter()
                Q_uu_k = Q_uu @ k
                Q_uu_K = Q_uu @ K
                V_x = Q_x + K.T @ (Q_uu_k + Q_u) + Q_ux.T @ k
                V_xx = Q_xx + K.T @ (Q_uu_K + Q_ux) + Q_ux.T @ K
                V_xx = 0.5 * (V_xx + V_xx.T)
                detail_profile["backward_value_update_ms"] += (
                    time.perf_counter() - phase_time
                ) * 1000.0
            else:
                Q_uu_k = Q_uu @ k
                Q_uu_K = Q_uu @ K
                V_x = Q_x + K.T @ (Q_uu_k + Q_u) + Q_ux.T @ k
                V_xx = Q_xx + K.T @ (Q_uu_K + Q_ux) + Q_ux.T @ K
                V_xx = 0.5 * (V_xx + V_xx.T)

        return k_seq, K_seq

    @staticmethod
    def _solve_2x2(matrix, rhs):
        a = float(matrix[0, 0])
        b = float(matrix[0, 1])
        c = float(matrix[1, 0])
        d = float(matrix[1, 1])
        det = a * d - b * c
        if det == 0.0:
            raise np.linalg.LinAlgError("Singular 2x2 system.")

        inv_det = 1.0 / det
        result = np.empty_like(rhs)
        result[0] = (d * rhs[0] - b * rhs[1]) * inv_det
        result[1] = (-c * rhs[0] + a * rhs[1]) * inv_det
        return result

    def _dynamics(self, state, control):
        acc, steer = self._clip_control_values(control)
        x, y, yaw, vx, vy, omega = state
        dt = self.dt

        x_next = x + (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt
        y_next = y + (vy * math.cos(yaw) + vx * math.sin(yaw)) * dt
        yaw_next = self._normalize_angle(yaw + omega * dt)
        vx_next = max(0.0, vx + acc * dt)

        vy_den = m * vx - dt * (kf + kr)
        omega_den = Iz * vx - dt * (lf * lf * kf + lr * lr * kr)
        vy_next = (
            m * vx * vy
            + dt * Lk * omega
            - dt * kf * steer * vx
            - dt * m * vx * vx * omega
        ) / vy_den
        omega_next = (
            Iz * vx * omega
            + dt * Lk * vy
            - dt * lf * kf * steer * vx
        ) / omega_den

        return np.array([x_next, y_next, yaw_next, vx_next, vy_next, omega_next], dtype=float)

    def _linearize_dynamics(self, state, control):
        """Analytical Jacobian of the MPC dynamic bicycle model.

        The equations match src/mcp_controller.py's six-state model.
        """
        acc, steer = self._clip_control_values(control)
        _, _, yaw, vx, vy, omega = state
        dt = self.dt
        sin_yaw = math.sin(yaw)
        cos_yaw = math.cos(yaw)

        A = np.zeros((self.n_states, self.n_states))
        B = np.zeros((self.n_states, self.n_controls))

        A[0, 0] = 1.0
        A[0, 2] = (-vx * sin_yaw - vy * cos_yaw) * dt
        A[0, 3] = cos_yaw * dt
        A[0, 4] = -sin_yaw * dt

        A[1, 1] = 1.0
        A[1, 2] = (-vy * sin_yaw + vx * cos_yaw) * dt
        A[1, 3] = sin_yaw * dt
        A[1, 4] = cos_yaw * dt

        A[2, 2] = 1.0
        A[2, 5] = dt

        if vx + acc * dt > 0.0 and self.acc_lbound < control[0] < self.acc_ubound:
            A[3, 3] = 1.0
            B[3, 0] = dt

        vy_num = (
            m * vx * vy
            + dt * Lk * omega
            - dt * kf * steer * vx
            - dt * m * vx * vx * omega
        )
        vy_den = m * vx - dt * (kf + kr)
        d_vy_num_vx = m * vy - dt * kf * steer - 2.0 * dt * m * vx * omega
        d_vy_num_vy = m * vx
        d_vy_num_omega = dt * Lk - dt * m * vx * vx
        d_vy_num_steer = -dt * kf * vx
        d_vy_den_vx = m

        A[4, 3] = (d_vy_num_vx * vy_den - vy_num * d_vy_den_vx) / (vy_den * vy_den)
        A[4, 4] = d_vy_num_vy / vy_den
        A[4, 5] = d_vy_num_omega / vy_den
        if -self.steer_bound < control[1] < self.steer_bound:
            B[4, 1] = d_vy_num_steer / vy_den

        omega_num = Iz * vx * omega + dt * Lk * vy - dt * lf * kf * steer * vx
        omega_den = Iz * vx - dt * (lf * lf * kf + lr * lr * kr)
        d_omega_num_vx = Iz * omega - dt * lf * kf * steer
        d_omega_num_vy = dt * Lk
        d_omega_num_omega = Iz * vx
        d_omega_num_steer = -dt * lf * kf * vx
        d_omega_den_vx = Iz

        A[5, 3] = (
            d_omega_num_vx * omega_den - omega_num * d_omega_den_vx
        ) / (omega_den * omega_den)
        A[5, 4] = d_omega_num_vy / omega_den
        A[5, 5] = d_omega_num_omega / omega_den
        if -self.steer_bound < control[1] < self.steer_bound:
            B[5, 1] = d_omega_num_steer / omega_den

        return A, B

    def _obstacle_cost_derivatives(self, state, ref, obstacles_t=None):
        """计算避障代价，并返回它对状态的梯度和二阶近似。

        这里有三类作用：
        1. 车身离障碍太近时提高代价，防止剐蹭或碰撞。
        2. 生成旁车道横向目标，让车绕过静态障碍。
        3. 绕行时约束车头方向、横向速度和横摆角速度，让动作更平顺。
        """
        cost = 0.0

        if obstacles_t is None or not self.enable_obstacle_cost:
            return cost, self.zero_state_vector, self.zero_state_matrix

        cached_obstacles = obstacles_t if isinstance(obstacles_t, dict) else None
        if cached_obstacles is None:
            obstacles = np.array(obstacles_t, dtype=float)
            if obstacles.size == 0:
                return cost, self.zero_state_vector, self.zero_state_matrix
            if obstacles.ndim == 1:
                obstacles = obstacles.reshape(1, -1)
        elif not cached_obstacles.get("clusters"):
            return cost, self.zero_state_vector, self.zero_state_matrix

        l_x = np.zeros(self.n_states)
        l_xx = np.zeros((self.n_states, self.n_states))

        # 用参考轨迹方向建立局部坐标：前方方向负责判断障碍在前后，
        # 横向方向负责判断车辆是否已经进入旁车道。
        state_xy = np.array([state[0], state[1]], dtype=float)
        if cached_obstacles is not None:
            forward_axis = cached_obstacles["forward_axis"]
            lat_axis = cached_obstacles["lat_axis"]
            ref_xy = cached_obstacles["ref_xy"]
        else:
            yaw = ref[2]
            forward_axis = np.array([math.cos(yaw), math.sin(yaw)], dtype=float)
            lat_axis = np.array([-math.sin(yaw), math.cos(yaw)], dtype=float)
            ref_xy = np.array([ref[0], ref[1]], dtype=float)

        route_rel = state_xy - ref_xy
        state_forward_offset = float(route_rel @ forward_axis)
        route_lateral = float(route_rel @ lat_axis)
        min_lateral, max_lateral = self._lane_bounds_from_ref(ref)
        reference_lateral = self._reference_lateral_from_ref(ref)
        waiting_for_lane_change = (
            abs(reference_lateral) <= 0.35
            and abs(route_lateral) <= 0.60
        )
        strict_waiting_follow = (
            waiting_for_lane_change
            and abs(reference_lateral) <= 0.15
            and abs(route_lateral) <= 0.75
        )
        obstacle_infos = []

        if cached_obstacles is not None:
            for cached_cluster in cached_obstacles["clusters"]:
                cluster_members = []
                cluster_forbidden_intervals = []
                cluster_rear_edge = float("inf")
                cluster_front_edge = -float("inf")
                cluster_required_lateral = 0.0
                for cached_member in cached_cluster.get("members", []):
                    obstacle_ahead = cached_member["ahead_ref"] - state_forward_offset
                    if obstacle_ahead < -self.obstacle_back_release_distance:
                        continue
                    if obstacle_ahead > self.obstacle_cluster_front_distance + self.ego_half_length:
                        continue

                    obstacle_half_length = cached_member["half_length"]
                    front_clearance = obstacle_ahead - obstacle_half_length - self.ego_half_length
                    rear_edge = cached_member["rear_edge_ref"] - state_forward_offset
                    front_edge = cached_member["front_edge_ref"] - state_forward_offset
                    obstacle_member = {
                        "xy": cached_member["xy"],
                        "radius": cached_member["radius"],
                        "front_clearance": front_clearance,
                        "lateral": cached_member.get("lateral", 0.0),
                        "speed": float(cached_member.get("speed", 0.0)),
                        "is_vehicle": float(cached_member.get("is_vehicle", 1.0)),
                        "pass_lateral": float(cached_member.get("pass_lateral", 0.0)),
                        "rear_edge": rear_edge,
                        "front_edge": front_edge,
                        "safety_forbidden_interval": cached_member.get(
                            "safety_forbidden_interval",
                            cached_member["forbidden_interval"],
                        ),
                    }
                    cluster_members.append(obstacle_member)
                    cluster_forbidden_intervals.append(cached_member["forbidden_interval"])
                    cluster_rear_edge = min(cluster_rear_edge, rear_edge)
                    cluster_front_edge = max(cluster_front_edge, front_edge)
                    cluster_required_lateral = max(
                        cluster_required_lateral,
                        cached_member["required_lateral"],
                    )

                if cluster_members:
                    obstacle_infos.append(
                        {
                            "rear_edge": cluster_rear_edge,
                            "front_edge": cluster_front_edge,
                            "min_clearance": float("inf"),
                            "required_lateral": cluster_required_lateral,
                            "members": cluster_members,
                            "forbidden_intervals": cluster_forbidden_intervals,
                        }
                    )
        else:
            for obstacle in obstacles:
                ox, oy = obstacle[0], obstacle[1]
                obstacle_xy = np.array([ox, oy], dtype=float)
                radius = max(obstacle[4], self.obstacle_min_radius) if len(obstacle) > 4 else self.obstacle_min_radius
                obstacle_half_length = (
                    max(obstacle[5], self.obstacle_longitudinal_min_half)
                    if len(obstacle) > 5
                    else self.obstacle_longitudinal_min_half
                )
                required_lateral = radius + self.ego_footprint_radius + self.obstacle_safe_dist
                corridor_half_width = max(required_lateral, self.obstacle_side_clearance)

                center_rel = state_xy - obstacle_xy
                obstacle_ahead = -float(center_rel @ forward_axis)
                obstacle_lateral = float((obstacle_xy - ref_xy) @ lat_axis)
                if obstacle_ahead < -self.obstacle_back_release_distance:
                    continue
                if obstacle_ahead > self.obstacle_cluster_front_distance + self.ego_half_length:
                    continue
                front_clearance = obstacle_ahead - obstacle_half_length - self.ego_half_length
                rear_edge = obstacle_ahead - obstacle_half_length
                front_edge = obstacle_ahead + obstacle_half_length
                obstacle_member = {
                    "xy": obstacle_xy,
                    "radius": radius,
                    "front_clearance": front_clearance,
                    "lateral": obstacle_lateral,
                    "rear_edge": rear_edge,
                    "front_edge": front_edge,
                    "safety_forbidden_interval": (
                        obstacle_lateral - required_lateral,
                        obstacle_lateral + required_lateral,
                    ),
                }

                # 保存障碍在参考线方向上的前后边界，用于把连续多辆障碍车合成一整段。
                obstacle_infos.append(
                    {
                        "rear_edge": obstacle_ahead - obstacle_half_length,
                        "front_edge": obstacle_ahead + obstacle_half_length,
                        "min_clearance": float("inf"),
                        "required_lateral": required_lateral,
                        "members": [obstacle_member],
                        "forbidden_intervals": [
                            (
                                obstacle_lateral - corridor_half_width,
                                obstacle_lateral + corridor_half_width,
                            )
                        ],
                    }
                )

        active_cluster = None
        active_profile = 0.0
        # 连续障碍合并后，只选择当前最需要绕行的一整段，避免每辆车各自产生回正目标。
        obstacle_clusters = obstacle_infos if cached_obstacles is not None else self._merge_obstacle_clusters(obstacle_infos)
        for cluster in obstacle_clusters:
            bypass_profile = self._obstacle_bypass_cluster_profile(
                cluster["rear_edge"],
                cluster["front_edge"],
            )
            if bypass_profile > active_profile:
                active_profile = bypass_profile
                active_cluster = cluster

        def is_waiting_follow_target(member):
            member_lateral = float(member.get("lateral", 0.0))
            member_pass_lateral = float(member.get("pass_lateral", 0.0))
            return (
                waiting_for_lane_change
                and float(member.get("is_vehicle", 1.0)) >= 0.5
                and float(member.get("speed", 0.0)) > 0.25
                and abs(member_lateral) <= 1.75
                and abs(member_pass_lateral) > 0.25
                and member_lateral * member_pass_lateral >= -0.25
            )

        if active_cluster is not None and active_profile > 1e-6:
            corridor_interval = self._active_corridor_passage_interval(
                active_cluster,
                min_lateral,
                max_lateral,
            )
            distance_members = [
                member
                for member in active_cluster.get("members", [])
                if member["front_clearance"] <= self.obstacle_front_cost_distance
            ]
            if strict_waiting_follow:
                follow_members = [
                    member
                    for member in active_cluster.get("members", [])
                    if is_waiting_follow_target(member)
                    and float(member.get("front_clearance", float("inf"))) >= 0.0
                ]
                if follow_members:
                    follow_members.sort(
                        key=lambda member: float(member.get("front_clearance", float("inf")))
                    )
                    follow_members = [follow_members[0]]
                    distance_members = follow_members
            if distance_members:
                yaw = float(state[2])
                cos_yaw = math.cos(yaw)
                sin_yaw = math.sin(yaw)
                for member in distance_members:
                    obstacle_xy = member["xy"]
                    radius = member["radius"]
                    member_corridor_interval = corridor_interval
                    if member_corridor_interval is None:
                        member_corridor_interval = self._member_corridor_passage_interval(
                            member,
                            active_cluster,
                            min_lateral,
                            max_lateral,
                        )
                    for offset in self.ego_footprint_offsets:
                        center_x = float(state[0] + offset * cos_yaw)
                        center_y = float(state[1] + offset * sin_yaw)
                        rel_x = center_x - float(obstacle_xy[0])
                        rel_y = center_y - float(obstacle_xy[1])
                        dist = math.hypot(rel_x, rel_y)
                        if dist < 1e-6:
                            unit_x = 1.0
                            unit_y = 0.0
                            dist = 1e-6
                        else:
                            inv_dist = 1.0 / dist
                            unit_x = rel_x * inv_dist
                            unit_y = rel_y * inv_dist

                        clearance = dist - radius - self.ego_footprint_radius
                        influence_dist = self.obstacle_influence_dist
                        distance_weight = self.obstacle_cost_weight
                        if is_waiting_follow_target(member):
                            if strict_waiting_follow:
                                influence_dist = self.obstacle_safe_dist
                                distance_weight = 0.0
                            else:
                                influence_dist = min(
                                    influence_dist,
                                    self.obstacle_safe_dist + 0.65,
                                )
                                distance_weight *= 0.35
                        if member_corridor_interval is not None:
                            footprint_lateral = float(
                                (center_x - ref_xy[0]) * lat_axis[0]
                                + (center_y - ref_xy[1]) * lat_axis[1]
                            )
                            if (
                                member_corridor_interval[0]
                                <= footprint_lateral
                                <= member_corridor_interval[1]
                            ):
                                influence_dist = self.obstacle_safe_dist
                        grad_scale = 0.0
                        hess_scale = 0.0

                        if clearance < influence_dist:
                            margin = influence_dist - clearance
                            weight = distance_weight
                            cost += weight * margin * margin
                            grad_scale += -2.0 * weight * margin
                            hess_scale += 2.0 * weight

                        if clearance < self.obstacle_safe_dist:
                            violation = self.obstacle_safe_dist - clearance
                            weight = self.obstacle_violation_weight
                            cost += weight * violation * violation
                            grad_scale += -2.0 * weight * violation
                            hess_scale += 2.0 * weight

                        if hess_scale <= 0.0:
                            continue

                        grad_x = grad_scale * unit_x
                        grad_y = grad_scale * unit_y
                        yaw_jac_x = self.obstacle_yaw_gradient_scale * -offset * sin_yaw
                        yaw_jac_y = self.obstacle_yaw_gradient_scale * offset * cos_yaw
                        l_x[0] += grad_x
                        l_x[1] += grad_y
                        l_x[2] += yaw_jac_x * grad_x + yaw_jac_y * grad_y

                        h00 = hess_scale * unit_x * unit_x
                        h01 = hess_scale * unit_x * unit_y
                        h11 = hess_scale * unit_y * unit_y
                        h02 = h00 * yaw_jac_x + h01 * yaw_jac_y
                        h12 = h01 * yaw_jac_x + h11 * yaw_jac_y
                        h22 = yaw_jac_x * h02 + yaw_jac_y * h12
                        l_xx[0, 0] += h00
                        l_xx[0, 1] += h01
                        l_xx[1, 0] += h01
                        l_xx[1, 1] += h11
                        l_xx[0, 2] += h02
                        l_xx[2, 0] += h02
                        l_xx[1, 2] += h12
                        l_xx[2, 1] += h12
                        l_xx[2, 2] += h22

        dynamic_waiting_lead = False
        waiting_lead_enabled = (
            waiting_for_lane_change
            and abs(reference_lateral) <= 0.20
            and abs(route_lateral) <= 0.55
        )
        if waiting_lead_enabled and active_cluster is not None:
            for member in active_cluster.get("members", []):
                if not is_waiting_follow_target(member):
                    continue
                if float(member.get("front_clearance", float("inf"))) < -self.obstacle_back_release_distance:
                    continue
                dynamic_waiting_lead = True
                break

        if (
            waiting_lead_enabled
            and active_cluster is not None
            and int(getattr(self, "debug_step", -1)) in {175, 200, 225, 250, 275, 300}
        ):
            member_summaries = []
            for member in active_cluster.get("members", []):
                member_summaries.append(
                    "lat={:.2f},clear={:.2f},spd={:.2f},pass={:.2f}".format(
                        float(member.get("lateral", 0.0)),
                        float(member.get("front_clearance", float("inf"))),
                        float(member.get("speed", 0.0)),
                        float(member.get("pass_lateral", 0.0)),
                    )
                )
            print(
                "[ctrl] step={}, ref_lat={:.2f}, route_lat={:.2f}, active=[{:.1f},{:.1f}], "
                "wait_lead={}, members={}".format(
                    int(getattr(self, "debug_step", -1)),
                    reference_lateral,
                    route_lateral,
                    float(active_cluster.get("rear_edge", 0.0)),
                    float(active_cluster.get("front_edge", 0.0)),
                    dynamic_waiting_lead,
                    " | ".join(member_summaries),
                )
            )

        enable_bypass_cost = (
            active_cluster is not None
            and not dynamic_waiting_lead
            and not self.use_obstacle_reference_bypass
            and self.obstacle_side_cost_weight > 0.0
            and active_profile > 1e-6
        )
        if enable_bypass_cost:
            phase_weight = 0.35 + 0.65 * active_profile
            corridor_interval = self._active_corridor_passage_interval(
                active_cluster,
                min_lateral,
                max_lateral,
            )
            if corridor_interval is not None:
                free_target = 0.0
            else:
                free_target = self._free_corridor_lateral_target(
                    active_cluster["forbidden_intervals"],
                    nominal_lateral=0.0,
                    min_lateral=min_lateral,
                    max_lateral=max_lateral,
                )
            desired_lateral = float(
                np.clip(
                    free_target * active_profile,
                    min_lateral,
                    max_lateral,
                )
            )
            if corridor_interval is not None:
                bypass_side = 0.0
            else:
                bypass_side = self._obstacle_bypass_side(
                    active_cluster["required_lateral"],
                    min_lateral,
                    max_lateral,
                    desired_lateral,
                )
            lateral_error = route_lateral - desired_lateral
            side_weight = self.obstacle_side_cost_weight * phase_weight
            # 横向通道代价：单侧障碍时自动绕到安全侧，双侧障碍时走中间通道。
            cost += side_weight * lateral_error * lateral_error
            grad_scale = 2.0 * side_weight * lateral_error
            hess_scale = 2.0 * side_weight
            lat_x = float(lat_axis[0])
            lat_y = float(lat_axis[1])
            l_x[0] += grad_scale * lat_x
            l_x[1] += grad_scale * lat_y
            l_xx[0, 0] += hess_scale * lat_x * lat_x
            l_xx[0, 1] += hess_scale * lat_x * lat_y
            l_xx[1, 0] += hess_scale * lat_y * lat_x
            l_xx[1, 1] += hess_scale * lat_y * lat_y

            if bypass_side < 0.0 and route_lateral > 0.0:
                wrong_side_weight = self.obstacle_wrong_side_weight * phase_weight
                cost += wrong_side_weight * route_lateral * route_lateral
                grad_scale = 2.0 * wrong_side_weight * route_lateral
                hess_scale = 2.0 * wrong_side_weight
                l_x[0] += grad_scale * lat_x
                l_x[1] += grad_scale * lat_y
                l_xx[0, 0] += hess_scale * lat_x * lat_x
                l_xx[0, 1] += hess_scale * lat_x * lat_y
                l_xx[1, 0] += hess_scale * lat_y * lat_x
                l_xx[1, 1] += hess_scale * lat_y * lat_y
            elif bypass_side > 0.0 and route_lateral < 0.0:
                wrong_side_weight = self.obstacle_wrong_side_weight * phase_weight
                wrong_side_error = -route_lateral
                cost += wrong_side_weight * wrong_side_error * wrong_side_error
                grad_scale = -2.0 * wrong_side_weight * wrong_side_error
                hess_scale = 2.0 * wrong_side_weight
                l_x[0] += grad_scale * lat_x
                l_x[1] += grad_scale * lat_y
                l_xx[0, 0] += hess_scale * lat_x * lat_x
                l_xx[0, 1] += hess_scale * lat_x * lat_y
                l_xx[1, 0] += hess_scale * lat_y * lat_x
                l_xx[1, 1] += hess_scale * lat_y * lat_y

            yaw_error = self._normalize_angle(state[2] - ref[2])
            yaw_weight = self.obstacle_parallel_yaw_weight * phase_weight
            # 平行行驶代价：绕障碍时希望车头尽量和道路方向一致，不要绕着障碍打圈。
            cost += yaw_weight * yaw_error * yaw_error
            l_x[2] += 2.0 * yaw_weight * yaw_error
            l_xx[2, 2] += 2.0 * yaw_weight

            lateral_velocity_weight = self.obstacle_lateral_velocity_weight * phase_weight
            # 横向速度代价：抑制左右摇摆，提高舒适性。
            cost += lateral_velocity_weight * state[4] * state[4]
            l_x[4] += 2.0 * lateral_velocity_weight * state[4]
            l_xx[4, 4] += 2.0 * lateral_velocity_weight

            yaw_rate_weight = self.obstacle_yaw_rate_weight * phase_weight
            # 横摆角速度代价：抑制猛打方向导致的车头快速摆动。
            cost += yaw_rate_weight * state[5] * state[5]
            l_x[5] += 2.0 * yaw_rate_weight * state[5]
            l_xx[5, 5] += 2.0 * yaw_rate_weight

            if (
                active_cluster["front_edge"] > -self.ego_half_length
                and self.obstacle_slowdown_weight > 0.0
            ):
                lateral_shortage = abs(desired_lateral - route_lateral)
                if lateral_shortage > 0.0:
                    # 如果前方还有障碍且横向避让还不够，就适当降低速度，给换道留时间。
                    slowdown_gate = np.clip(
                        lateral_shortage / max(self.obstacle_side_clearance, 1e-6),
                        0.0,
                        1.0,
                    ) * phase_weight
                    slowdown_weight = self.obstacle_slowdown_weight * slowdown_gate
                    speed_excess = state[3] - self.obstacle_bypass_speed
                    if speed_excess > 0.0:
                        cost += slowdown_weight * speed_excess * speed_excess
                        l_x[3] += 2.0 * slowdown_weight * speed_excess
                        l_xx[3, 3] += 2.0 * slowdown_weight

        return cost, l_x, l_xx

    def _tracking_cost_derivatives(self, state, ref, terminal=False):
        if terminal:
            lon_weight = self.terminal_longitudinal_weight
            lat_weight = self.terminal_lateral_weight
            yaw_weight = self.terminal_yaw_weight
            speed_weight = self.terminal_speed_weight
            lateral_velocity_weight = self.terminal_lateral_velocity_weight
            yaw_rate_weight = self.terminal_yaw_rate_weight
        else:
            lon_weight = self.track_longitudinal_weight
            lat_weight = self.track_lateral_weight
            yaw_weight = self.track_yaw_weight
            speed_weight = self.track_speed_weight
            lateral_velocity_weight = self.track_lateral_velocity_weight
            yaw_rate_weight = self.track_yaw_rate_weight

        l_x = np.zeros(self.n_states)
        l_xx = np.zeros((self.n_states, self.n_states))

        yaw = float(ref[2])
        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)
        dx = float(state[0] - ref[0])
        dy = float(state[1] - ref[1])
        longitudinal_error = dx * cos_yaw + dy * sin_yaw
        lateral_error = -dx * sin_yaw + dy * cos_yaw
        yaw_error = self._normalize_angle(float(state[2] - ref[2]))
        speed_error = float(state[3] - ref[3])
        # ref[4] stores reference longitudinal acceleration for the control
        # cost, not a lateral-velocity target. Keep lateral velocity centered
        # around zero so speed-profile changes do not inject fake sway targets.
        lateral_velocity_error = float(state[4])
        yaw_rate_error = float(state[5] - ref[5])
        reference_lateral = self._reference_lateral_from_ref(ref)
        lane_change_tracking_boost = 1.0
        if abs(reference_lateral) >= 0.45:
            lane_change_tracking_boost = 1.8
        elif abs(reference_lateral) >= 0.20:
            lane_change_tracking_boost = 1.35
        lat_weight *= lane_change_tracking_boost
        yaw_weight *= min(1.0 + 0.35 * (lane_change_tracking_boost - 1.0), 1.35)
        cost = (
            lon_weight * longitudinal_error * longitudinal_error
            + lat_weight * lateral_error * lateral_error
            + yaw_weight * yaw_error * yaw_error
            + speed_weight * speed_error * speed_error
            + lateral_velocity_weight * lateral_velocity_error * lateral_velocity_error
            + yaw_rate_weight * yaw_rate_error * yaw_rate_error
        )

        l_x[0] = 2.0 * lon_weight * longitudinal_error * cos_yaw - 2.0 * lat_weight * lateral_error * sin_yaw
        l_x[1] = 2.0 * lon_weight * longitudinal_error * sin_yaw + 2.0 * lat_weight * lateral_error * cos_yaw
        l_x[2] = 2.0 * yaw_weight * yaw_error
        l_x[3] = 2.0 * speed_weight * speed_error
        l_x[4] = 2.0 * lateral_velocity_weight * lateral_velocity_error
        l_x[5] = 2.0 * yaw_rate_weight * yaw_rate_error

        l_xx[0, 0] = 2.0 * (
            lon_weight * cos_yaw * cos_yaw
            + lat_weight * sin_yaw * sin_yaw
        )
        l_xx[0, 1] = 2.0 * (lon_weight - lat_weight) * sin_yaw * cos_yaw
        l_xx[1, 0] = l_xx[0, 1]
        l_xx[1, 1] = 2.0 * (
            lon_weight * sin_yaw * sin_yaw
            + lat_weight * cos_yaw * cos_yaw
        )
        l_xx[2, 2] = 2.0 * yaw_weight
        l_xx[3, 3] = 2.0 * speed_weight
        l_xx[4, 4] = 2.0 * lateral_velocity_weight
        l_xx[5, 5] = 2.0 * yaw_rate_weight

        return float(cost), l_x, l_xx

    def _speed_limit_cost_derivatives(self, state, ref=None):
        cost = 0.0

        speed_limit = self.target_v
        if ref is not None and len(ref) > 3:
            speed_limit = min(speed_limit, max(float(ref[3]), 0.0))

        overspeed = state[3] - (speed_limit + self.speed_limit_margin)
        if overspeed <= 0.0:
            return cost, self.zero_state_vector, self.zero_state_matrix

        l_x = np.zeros(self.n_states)
        l_xx = np.zeros((self.n_states, self.n_states))
        cost = self.speed_limit_weight * overspeed * overspeed
        l_x[3] = 2.0 * self.speed_limit_weight * overspeed
        l_xx[3, 3] = 2.0 * self.speed_limit_weight
        return cost, l_x, l_xx

    def _reference_control(self, ref):
        ref_acc, ref_steer = self._reference_control_values(ref)
        return np.array([ref_acc, ref_steer], dtype=float)

    def _reference_control_values(self, ref):
        ref_acc = float(ref[4]) if len(ref) > 4 else 0.0
        ref_acc = min(max(ref_acc, self.acc_lbound), self.acc_ubound)
        ref_speed = max(float(ref[3]), self.min_stanley_speed)
        ref_yaw_rate = float(ref[5]) if len(ref) > 5 else 0.0
        ref_steer = math.atan2((lf + lr) * ref_yaw_rate, ref_speed)
        ref_steer = min(
            max(ref_steer, -self.reference_steer_bound),
            self.reference_steer_bound,
        )
        return ref_acc, ref_steer

    def _running_cost(
        self,
        state,
        control,
        ref,
        obstacles_t=None,
        control_ref=None,
        ref_control=None,
    ):
        # 每个预测步都会算一次运行代价：
        # 循迹误差 + 控制用量 + 控制变化平滑性 + 避障代价。
        tracking_cost, _, _ = self._tracking_cost_derivatives(state, ref)
        obstacle_cost, _, _ = self._obstacle_cost_derivatives(state, ref, obstacles_t)
        boundary_cost, _, _ = self._road_boundary_cost_derivatives(state, ref)
        speed_cost, _, _ = self._speed_limit_cost_derivatives(state, ref)
        if ref_control is None:
            ref_acc, ref_steer = self._reference_control_values(ref)
        else:
            ref_acc = float(ref_control[0])
            ref_steer = float(ref_control[1])
        acc_error = float(control[0] - ref_acc)
        steer_error = float(control[1] - ref_steer)
        control_cost = (
            self.R[0, 0] * acc_error * acc_error
            + self.R[1, 1] * steer_error * steer_error
        )
        smooth_cost = 0.0
        if control_ref is not None:
            smooth_acc_error = float(control[0] - control_ref[0])
            smooth_steer_error = float(control[1] - control_ref[1])
            smooth_cost = (
                self.Rs[0, 0] * smooth_acc_error * smooth_acc_error
                + self.Rs[1, 1] * smooth_steer_error * smooth_steer_error
            )
        return float(
            tracking_cost
            + control_cost
            + smooth_cost
            + obstacle_cost
            + boundary_cost
            + speed_cost
        )

    def _terminal_cost(self, state, ref, obstacles_t=None):
        # 终端代价只看预测末端状态，权重 Qf 更大，作用是让预测轨迹末端也别跑偏。
        tracking_cost, _, _ = self._tracking_cost_derivatives(state, ref, terminal=True)
        obstacle_cost, _, _ = self._obstacle_cost_derivatives(state, ref, obstacles_t)
        boundary_cost, _, _ = self._road_boundary_cost_derivatives(state, ref)
        speed_cost, _, _ = self._speed_limit_cost_derivatives(state, ref)
        return float(tracking_cost + obstacle_cost + boundary_cost + speed_cost)

    def _running_derivatives(
        self,
        state,
        control,
        ref,
        obstacles_t=None,
        control_ref=None,
        ref_control=None,
    ):
        # 反向优化需要知道“状态/控制量变一点，代价会怎么变”。
        # l_x/l_u 是一阶导数，l_xx/l_uu 是二阶近似，供 CILQR backward pass 使用。
        _, tracking_x, tracking_xx = self._tracking_cost_derivatives(state, ref)
        _, obstacle_x, obstacle_xx = self._obstacle_cost_derivatives(state, ref, obstacles_t)
        _, boundary_x, boundary_xx = self._road_boundary_cost_derivatives(state, ref)
        l_x = tracking_x
        if ref_control is None:
            ref_acc, ref_steer = self._reference_control_values(ref)
        else:
            ref_acc = float(ref_control[0])
            ref_steer = float(ref_control[1])
        l_u = np.empty(self.n_controls, dtype=float)
        l_u[0] = self.R_twice_diag[0] * (control[0] - ref_acc)
        l_u[1] = self.R_twice_diag[1] * (control[1] - ref_steer)
        l_xx = tracking_xx
        if control_ref is not None:
            l_u[0] += self.Rs_twice_diag[0] * (control[0] - control_ref[0])
            l_u[1] += self.Rs_twice_diag[1] * (control[1] - control_ref[1])
            l_uu = self.l_uu_smooth
        else:
            l_uu = self.l_uu_control
        l_x += obstacle_x
        l_xx += obstacle_xx
        l_x += boundary_x
        l_xx += boundary_xx
        speed_limit = self.target_v
        if len(ref) > 3:
            speed_limit = min(speed_limit, max(float(ref[3]), 0.0))
        overspeed = state[3] - (speed_limit + self.speed_limit_margin)
        if overspeed > 0.0:
            l_x[3] += 2.0 * self.speed_limit_weight * overspeed
            l_xx[3, 3] += 2.0 * self.speed_limit_weight
        return l_x, l_u, l_xx, l_uu

    def _terminal_derivatives(self, state, ref, obstacles_t=None):
        # 预测末端没有控制量，只返回终端状态代价对状态的导数。
        _, tracking_x, tracking_xx = self._tracking_cost_derivatives(state, ref, terminal=True)
        _, obstacle_x, obstacle_xx = self._obstacle_cost_derivatives(state, ref, obstacles_t)
        _, boundary_x, boundary_xx = self._road_boundary_cost_derivatives(state, ref)
        _, speed_x, speed_xx = self._speed_limit_cost_derivatives(state, ref)
        return (
            tracking_x + obstacle_x + boundary_x + speed_x,
            tracking_xx + obstacle_xx + boundary_xx + speed_xx,
        )

    def _route_progress_and_lateral(self, point, ref):
        route_xy = ref[:, :2]
        if len(route_xy) < 2:
            return 0.0, float(np.linalg.norm(point - route_xy[0]))

        segment_starts = route_xy[:-1]
        segment_ends = route_xy[1:]
        segment_vectors = segment_ends - segment_starts
        segment_lengths = np.linalg.norm(segment_vectors, axis=1)
        cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))

        best_progress = 0.0
        best_lateral = float("inf")
        for index, vector in enumerate(segment_vectors):
            length_sq = float(np.dot(vector, vector))
            if length_sq < 1e-9:
                continue
            ratio = float(np.dot(point - segment_starts[index], vector) / length_sq)
            ratio = float(np.clip(ratio, 0.0, 1.0))
            projection = segment_starts[index] + ratio * vector
            lateral = float(np.linalg.norm(point - projection))
            if lateral < best_lateral:
                best_lateral = lateral
                best_progress = cumulative[index] + ratio * segment_lengths[index]

        return best_progress, best_lateral

    def _apply_pedestrian_brake(self, x_seq, u_seq, ped_states, ref):
        ped_arr = np.array(ped_states, dtype=float)
        if ped_arr.ndim == 1:
            ped_arr = ped_arr.reshape(1, -1)

        ego_state = x_seq[0]
        ego_speed = max(float(ego_state[3]), 0.0)

        horizon = min(len(x_seq), self.horizon + 1)
        min_path_dist = float("inf")
        closest_yield_ahead = float("inf")
        moving_pedestrian_seen = False

        for pedestrian in ped_arr:
            if len(pedestrian) < 2:
                continue
            ped_vx = pedestrian[2] if len(pedestrian) > 2 else 0.0
            ped_vy = pedestrian[3] if len(pedestrian) > 3 else 0.0
            ped_speed = math.hypot(ped_vx, ped_vy)
            if ped_speed < 0.05:
                continue

            moving_pedestrian_seen = True
            for dt in np.linspace(0.0, self.pedestrian_crossing_lookahead_time, 17):
                ped_xy = np.array(
                    [
                        pedestrian[0] + ped_vx * dt,
                        pedestrian[1] + ped_vy * dt,
                    ],
                    dtype=float,
                )
                ahead, lateral = self._route_progress_and_lateral(ped_xy, ref)
                if (
                    0.0 < ahead < self.pedestrian_yield_distance
                    and abs(lateral) <= self.pedestrian_path_half_width
                ):
                    closest_yield_ahead = min(closest_yield_ahead, ahead)
                    break

        for step, state in enumerate(x_seq[:horizon]):
            dt = step * self.dt
            for pedestrian in ped_arr:
                if len(pedestrian) < 2:
                    continue
                ped_vx = pedestrian[2] if len(pedestrian) > 2 else 0.0
                ped_vy = pedestrian[3] if len(pedestrian) > 3 else 0.0
                if math.hypot(ped_vx, ped_vy) < 0.05:
                    continue
                ped_x = pedestrian[0] + ped_vx * dt
                ped_y = pedestrian[1] + ped_vy * dt
                ped_xy = np.array([ped_x, ped_y], dtype=float)
                ahead, lateral = self._route_progress_and_lateral(ped_xy, ref)
                if 0.0 <= ahead <= self.pedestrian_yield_distance and (
                    abs(lateral) <= self.pedestrian_release_lateral
                ):
                    dist = math.hypot(state[0] - ped_x, state[1] - ped_y)
                    min_path_dist = min(min_path_dist, dist)

        if not moving_pedestrian_seen:
            return u_seq

        should_yield = closest_yield_ahead < float("inf")
        if should_yield or min_path_dist < self.pedestrian_safe_dist:
            u_seq = u_seq.copy()
            target_decel = 0.0

            if should_yield:
                stop_distance = max(
                    closest_yield_ahead - self.pedestrian_stop_buffer,
                    1.0,
                )
                target_decel = ego_speed * ego_speed / (2.0 * stop_distance)
                target_decel = float(
                    np.clip(
                        target_decel + 0.1,
                        self.pedestrian_min_decel,
                        self.pedestrian_strong_decel,
                    )
                )

            if min_path_dist < 0.8:
                target_decel = max(target_decel, 4.0)
            elif min_path_dist < 1.1:
                target_decel = max(target_decel, 2.2)
            elif min_path_dist < 1.5:
                target_decel = max(target_decel, 1.4)
            elif min_path_dist < self.pedestrian_safe_dist:
                target_decel = max(target_decel, self.pedestrian_comfort_decel)

            if target_decel > 0.0:
                if ego_speed < 0.2 and should_yield:
                    target_decel = max(target_decel, self.pedestrian_min_decel)
                u_seq[0, 0] = min(u_seq[0, 0], -target_decel)
        return u_seq

    def _min_obstacle_clearance(self, x_seq, obstacles):
        if obstacles is None:
            return float("inf")

        min_clearance = float("inf")
        for t, state in enumerate(x_seq):
            obs_t = self._obstacles_at(obstacles, t)
            if obs_t is None:
                continue
            footprint_points = self._ego_footprint_points(state)
            for obstacle in obs_t:
                radius = max(
                    obstacle[4] if len(obstacle) > 4 else obstacle[2],
                    self.obstacle_min_radius,
                )
                for footprint_center, _ in footprint_points:
                    clearance = (
                        math.hypot(
                            footprint_center[0] - obstacle[0],
                            footprint_center[1] - obstacle[1],
                        )
                        - radius
                        - self.ego_footprint_radius
                    )
                    min_clearance = min(min_clearance, clearance)
        return min_clearance

    def _to_output_states(self, x_seq):
        output = np.zeros((len(x_seq), 6))
        output[:, 0] = x_seq[:, 0]
        output[:, 1] = x_seq[:, 1]
        output[:, 2] = np.degrees(x_seq[:, 2])
        output[:, 3] = x_seq[:, 3]
        output[:, 4] = x_seq[:, 4]
        output[:, 5] = x_seq[:, 5]
        return output

    def _clip_control(self, control):
        return np.array(self._clip_control_values(control), dtype=float)

    def _clip_control_values(self, control):
        return (
            min(max(float(control[0]), self.acc_lbound), self.acc_ubound),
            min(max(float(control[1]), -self.steer_bound), self.steer_bound),
        )

    def _state_delta(self, a, b):
        a_arr = np.array(a, dtype=float).flatten()
        b_arr = np.array(b, dtype=float).flatten()[: len(a_arr)]
        delta = a_arr - b_arr
        delta[2] = self._normalize_angle(delta[2])
        return delta

    @staticmethod
    def _normalize_angle(angle):
        while angle > math.pi:
            angle -= 2 * math.pi
        while angle < -math.pi:
            angle += 2 * math.pi
        return angle


Vehicle = CILQRVehicle

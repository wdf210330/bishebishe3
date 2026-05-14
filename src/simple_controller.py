"""
简化的CILQR控制 - 直接可用的版本
"""

import numpy as np
import math


def simple_control(state, target, current_speed, target_speed):
    """
    简化的纵向+横向控制
    """
    # 提取状态
    x, y, yaw = state[0], state[1], state[2]
    tx, ty = target[0], target[1]
    
    # 横向控制 - 计算到目标的横向距离
    dx = tx - x
    dy = ty - y
    
    # 在车辆坐标系下计算横向误差
    local_x = dx * math.cos(-yaw) - dy * math.sin(-yaw)
    local_y = dx * math.sin(-yaw) + dy * math.cos(-yaw)
    
    # 横向误差 (侧向距离)
    lateral_error = local_y
    
    # 纵向误差
    longitudinal_error = local_x
    
    # 横向控制 - P控制器
    # steering = -lateral_error * 2.0
    # 使用预瞄点
    steer = -lateral_error * 1.5
    
    # 限制steering
    steer = np.clip(steer, -0.8, 0.8)
    
    # 纵向控制 - 根据距离调整速度
    dist = math.sqrt(dx**2 + dy**2)
    
    if dist < 5.0:
        # 接近目标，减速
        acc = -2.0
    else:
        # 速度误差
        speed_error = target_speed - current_speed
        acc = speed_error * 0.5
    
    # 限制加速度
    acc = np.clip(acc, -6.0, 3.0)
    
    return acc, steer


class SimpleCILQRVehicle:
    """简化版CILQR - 直接输出控制"""
    
    def __init__(self, actor=None, horizon=10, target_v=40, delta_t=0.05):
        self.actor = actor
        self.horizon = horizon
        self.target_v = target_v / 3.6  # m/s
        self.dt = delta_t
        
    def get_state(self):
        """获取车辆状态"""
        transform = self.actor.get_transform()
        vel = self.actor.get_velocity()
        
        x = transform.location.x
        y = transform.location.y
        yaw = transform.rotation.yaw * math.pi / 180
        v = math.sqrt(vel.x**2 + vel.y**2)
        
        return [x, y, yaw, v]
    
    def solve(self, ref_path, current_state):
        """
        直接使用简单控制
        """
        # 找到最近的参考点
        min_dist = float('inf')
        target_idx = 0
        
        for i, rp in enumerate(ref_path):
            dx = rp[0] - current_state[0]
            dy = rp[1] - current_state[1]
            dist = math.sqrt(dx**2 + dy**2)
            if dist < min_dist:
                min_dist = dist
                target_idx = i
        
        # 获取目标点 (前视)
        look_ahead = min(target_idx + 5, len(ref_path) - 1)
        target = ref_path[look_ahead]
        
        # 计算控制
        acc, steer = simple_control(current_state, target, current_state[3], self.target_v)
        
        return acc, steer

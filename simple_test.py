"""
CILQR Test - 走到路尽头
使用GlobalRoutePlanner生成轨迹
"""

import numpy as np
import carla
import math
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from src.global_route_planner import GlobalRoutePlanner

print("Connecting to CARLA...")
client = carla.Client('localhost', 2000)
client.set_timeout(10.0)
world = client.get_world()
map_obj = world.get_map()

settings = carla.WorldSettings(synchronous_mode=True, fixed_delta_seconds=0.05)
world.apply_settings(settings)

for actor in world.get_actors().filter('vehicle.*'):
    actor.destroy()
for actor in world.get_actors().filter('sensor.*'):
    actor.destroy()

spectator = world.get_spectator()

# Spawn - 用87
spawn_points = map_obj.get_spawn_points()
start_idx = 87

# 用87号点作为起点，一直往前开
route = []
wp = map_obj.get_waypoint(spawn_points[start_idx].location, project_to_road=True)

for _ in range(3000):
    route.append(wp)
    nexts = wp.next(2.0)
    if not nexts or len(nexts) == 0:
        break
    wp = nexts[0]

blueprint = world.get_blueprint_library().filter('vehicle.*')[0]
vehicle = world.spawn_actor(blueprint, spawn_points[start_idx])
vehicle.set_simulate_physics(True)

for _ in range(10):
    world.tick()

print(f"Vehicle at: {spawn_points[start_idx].location}")

# 路径规划 - 用GlobalRoutePlanner，尝试不同的spawn points
print("Planning route with GlobalRoutePlanner...")
from src.global_route_planner import GlobalRoutePlanner

sample_res = 2.0
grp = GlobalRoutePlanner(map_obj, sample_res)

# 尝试不同的点来得到S形路线
# 从87往南开，然后右转
start_idx = 87
end_idx = 70

# 如果效果不好，试试其他组合
# 82 -> 80,  90 -> 65 等

start_loc = spawn_points[start_idx].location
end_loc = spawn_points[end_idx].location
print(f"Start: {start_loc}, End: {end_loc}")

route_pairs = grp.trace_route(start_loc, end_loc)
route = [wp for wp, _ in route_pairs]

print(f"Route: {len(route)} waypoints")

# 路径点
start_point = route[0].transform.location
end_point = route[-1].transform.location
path_points = [[wp.transform.location.x, wp.transform.location.y] for wp in route]

# 绘制 - 画点和线，连成完整路径
# 画点
for wp in route:
    world.debug.draw_point(carla.Location(x=wp.transform.location.x, y=wp.transform.location.y, z=0.5), 
                          size=0.15, color=carla.Color(0, 255, 0), life_time=500)

# 画线（连接相邻点）
for i in range(len(route) - 1):
    p1 = route[i].transform.location
    p2 = route[i+1].transform.location
    world.debug.draw_line(
        carla.Location(x=p1.x, y=p1.y, z=0.5),
        carla.Location(x=p2.x, y=p2.y, z=0.5),
        thickness=0.1, color=carla.Color(0, 255, 0), life_time=500
    )

# 起点终点 - 不画了
# world.debug.draw_point...

# Stanley控制器 - 改善拐弯性能，恒定速度
CONSTANT_SPEED = 4.0  # 降低速度，更容易过弯

def simple_control(path_points, vehicle, target_speed=5.0):
    transform = vehicle.get_transform()
    vel = vehicle.get_velocity()
    
    x = transform.location.x
    y = transform.location.y
    yaw = transform.rotation.yaw * math.pi / 180
    speed = math.sqrt(vel.x**2 + vel.y**2)
    
    # 找到最近的参考点
    min_dist = float('inf')
    closest_idx = 0
    for i, pp in enumerate(path_points):
        d = math.sqrt((pp[0]-x)**2 + (pp[1]-y)**2)
        if d < min_dist:
            min_dist = d
            closest_idx = i
    
    # 前视点 - 进一步减小，更早转向
    look_ahead = 4  # 进一步减小
    look_idx = min(closest_idx + look_ahead, len(path_points) - 1)
    tx, ty = path_points[look_idx]
    
    # 角度误差
    dx = tx - x
    dy = ty - y
    angle = math.atan2(dy, dx)
    yaw_error = angle - yaw
    while yaw_error > math.pi: yaw_error -= 2*math.pi
    while yaw_error < -math.pi: yaw_error += 2*math.pi
    
    # 横向误差
    local_y = dx * math.sin(-yaw) + dy * math.cos(-yaw)
    
    # 转向控制 - 增大增益，增大最大转向
    k = 2.5  # 进一步增大
    steer = yaw_error + math.atan2(k * local_y, max(speed, 0.3))
    steer = np.clip(steer, -1.0, 1.0)  # 进一步增大最大转向
    
    # 恒定速度控制 - 减速过弯
    speed_error = CONSTANT_SPEED - speed
    acc = speed_error * 1.5
    acc = np.clip(acc, -3.0, 2.0)
    
    # 距离终点
    dist_end = math.sqrt((path_points[-1][0]-x)**2 + (path_points[-1][1]-y)**2)
    
    return acc, steer, dist_end

# 仿真
print("Starting...")
trajectory = []

try:
    for step in range(5000):
        acc, steer, dist = simple_control(path_points, vehicle)
        
        if acc > 0:
            throttle = min(acc / 2.0, 1.0)
            brake = 0.0
        else:
            throttle = 0.0
            brake = min(-acc / 3.0, 1.0)
        
        vehicle.apply_control(carla.VehicleControl(throttle=throttle, brake=brake, steer=steer))
        world.tick()
        
        t = vehicle.get_transform()
        v = vehicle.get_velocity()
        speed = math.sqrt(v.x**2 + v.y**2)
        trajectory.append([t.location.x, t.location.y])
        
        # 俯视跟随
        cam_loc = carla.Location(x=t.location.x, y=t.location.y, z=50.0)
        cam_rot = carla.Rotation(pitch=-90, yaw=0, roll=0)
        spectator.set_transform(carla.Transform(cam_loc, cam_rot))
        
        if step % 20 == 0:
            print(f"Step {step}: pos=({t.location.x:.1f}, {t.location.y:.1f}), speed={speed*3.6:.1f} km/h, dist={dist:.1f}m")
        
        if dist < 3.0:
            print("Reached!")
            break

except KeyboardInterrupt:
    print("Interrupted!")

# ============ 测试结果保存 ============
import matplotlib.pyplot as plt
import json
from datetime import datetime

# 创建时间戳
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# 1. 轨迹对比图
plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 1)
plt.plot([p[0] for p in path_points], [p[1] for p in path_points], 'g--', label='Reference', linewidth=2)
plt.plot([t[0] for t in trajectory], [t[1] for t in trajectory], 'r-', label='Vehicle', linewidth=2)
plt.scatter(path_points[0][0], path_points[0][1], c='green', s=100, marker='o', label='Start')
plt.scatter(path_points[-1][0], path_points[-1][1], c='red', s=100, marker='x', label='End')
plt.xlabel('X (m)')
plt.ylabel('Y (m)')
plt.title('Trajectory Tracking')
plt.legend()
plt.grid(True)
plt.axis('equal')

# 2. 速度曲线 - 计算速度历史
speed_history = []
for i in range(len(trajectory)):
    if i > 0:
        dx = trajectory[i][0] - trajectory[i-1][0]
        dy = trajectory[i][1] - trajectory[i-1][1]
        dt = 0.05  # 每个时间步长
        v = math.sqrt(dx**2 + dy**2) / dt
    else:
        v = 0
    speed_history.append(v)

plt.subplot(2, 2, 2)
plt.plot(speed_history, 'b-', label='Actual Speed', linewidth=1.5)
plt.axhline(y=CONSTANT_SPEED, color='r', linestyle='--', label=f'Target: {CONSTANT_SPEED} m/s')
plt.xlabel('Time Step')
plt.ylabel('Speed (m/s)')
plt.title('Speed Profile')
plt.legend()
plt.grid(True)

# 3. 横向误差
lateral_error = []
for i, (tx, ty) in enumerate(trajectory):
    min_dist = float('inf')
    for pp in path_points:
        d = math.sqrt((pp[0]-tx)**2 + (pp[1]-ty)**2)
        if d < min_dist:
            min_dist = d
    lateral_error.append(min_dist)

plt.subplot(2, 2, 3)
plt.plot(lateral_error, 'purple', linewidth=1.5)
plt.xlabel('Time Step')
plt.ylabel('Lateral Error (m)')
plt.title('Lateral Tracking Error')
plt.grid(True)

# 4. 统计信息
total_dist = sum([math.sqrt((trajectory[i][0]-trajectory[i-1][0])**2 + (trajectory[i][1]-trajectory[i-1][1])**2) for i in range(1, len(trajectory))])
avg_speed = sum(speed_history) / len(speed_history) if speed_history else 0
max_lateral_error = max(lateral_error) if lateral_error else 0
avg_lateral_error = sum(lateral_error) / len(lateral_error) if lateral_error else 0

stats_text = f"""Test Results:
- Total Distance: {total_dist:.2f} m
- Avg Speed: {avg_speed:.2f} m/s ({avg_speed*3.6:.1f} km/h)
- Max Lateral Error: {max_lateral_error:.2f} m
- Avg Lateral Error: {avg_lateral_error:.2f} m
- Time Steps: {len(trajectory)}
- Target Speed: {CONSTANT_SPEED} m/s"""

plt.subplot(2, 2, 4)
plt.text(0.1, 0.5, stats_text, fontsize=12, verticalalignment='center', 
         family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
plt.axis('off')

plt.tight_layout()
plt.savefig(f'result_{timestamp}.png', dpi=150)
print(f"Result saved to result_{timestamp}.png")

# 保存数据到JSON
test_data = {
    "timestamp": timestamp,
    "target_speed": CONSTANT_SPEED,
    "total_distance": total_dist,
    "avg_speed": avg_speed,
    "max_lateral_error": max_lateral_error,
    "avg_lateral_error": avg_lateral_error,
    "time_steps": len(trajectory),
    "trajectory": trajectory,
    "speed_history": speed_history,
    "lateral_error": lateral_error
}

with open(f'test_data_{timestamp}.json', 'w') as f:
    json.dump(test_data, f, indent=2)
print(f"Data saved to test_data_{timestamp}.json")

print(f"\n{stats_text}")

vehicle.destroy()
print("Done!")

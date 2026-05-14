"""
CILQR Pedestrian Avoidance Test
动态行人避障测试 - 使用CARLA AI控制器管理行人
"""

import numpy as np
import carla
import math
import sys
import os
import random
import matplotlib.pyplot as plt
import json
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from src.global_route_planner import GlobalRoutePlanner

print("=" * 50)
print("CILQR Pedestrian Avoidance Test (v4 - AI Walker)")
print("=" * 50)

print("\nConnecting to CARLA...")
client = carla.Client('localhost', 2000)
client.set_timeout(10.0)
world = client.get_world()
map_obj = world.get_map()

settings = carla.WorldSettings(synchronous_mode=True, fixed_delta_seconds=0.05)
world.apply_settings(settings)

# 清理
for actor in world.get_actors().filter('vehicle.*'):
    actor.destroy()
for actor in world.get_actors().filter('sensor.*'):
    actor.destroy()
for actor in world.get_actors().filter('walker.*'):
    actor.destroy()
for actor in world.get_actors().filter('controller.walker.*'):
    actor.destroy()

spectator = world.get_spectator()

spawn_points = map_obj.get_spawn_points()

# ============ 路径规划 ============
print("\nPlanning route...")
grp = GlobalRoutePlanner(map_obj, 2.0)

start_idx = 87
end_idx = 70

start_loc = spawn_points[start_idx].location
end_loc = spawn_points[end_idx].location
print(f"Start: {start_loc}, End: {end_loc}")

route_pairs = grp.trace_route(start_loc, end_loc)
route = [wp for wp, _ in route_pairs]
print(f"Route: {len(route)} waypoints")

# 路径点
path_points = [[wp.transform.location.x, wp.transform.location.y] for wp in route]

# 绘制路径
for i in range(len(route) - 1):
    p1 = route[i].transform.location
    p2 = route[i+1].transform.location
    world.debug.draw_line(
        carla.Location(x=p1.x, y=p1.y, z=0.5),
        carla.Location(x=p2.x, y=p2.y, z=0.5),
        thickness=0.1, color=carla.Color(0, 255, 0), life_time=500
    )

# ============ 生成车辆 ============
print("\nSpawning ego vehicle...")
blueprint = world.get_blueprint_library().filter('vehicle.*')[0]
vehicle = world.spawn_actor(blueprint, spawn_points[start_idx])
vehicle.set_simulate_physics(True)

for _ in range(10):
    world.tick()

print(f"Vehicle spawned at: {spawn_points[start_idx].location}")

# ============ 生成动态行人（使用AI控制器）============
print("\nSpawning pedestrians with AI controller...")

pedestrians = []
pedestrian_controllers = []

def spawn_pedestrian_with_ai(world, spawn_idx, path_points, speed=1.0):
    """使用AI控制器生成动态行人
    
    CARLA行人的移动需要：
    1. walker actor（行人本身）
    2. controller.ai.walker actor（AI控制器，绑定到walker）
    """
    if spawn_idx >= len(path_points):
        return None, None
    
    px, py = path_points[spawn_idx]
    
    # 行人放在道路旁边，z=1.0避免和车物理碰撞
    # 但会被检测到并触发绕行
    offset_x = random.choice([-1.5, 1.5])
    offset_y = random.choice([-1.5, 1.5])
    px += offset_x
    py += offset_y
    
    # 找行人生成蓝图
    walker_bp = world.get_blueprint_library().filter('walker.pedestrian.*')[0]
    walker_bp.set_attribute('speed', str(speed))
    
    walker = None
    # 尝试不同的位置
    offsets = [(0, 0), (0.5, 0.5), (-0.5, -0.5), (1, 0), (-1, 0)]
    for dx, dy in offsets:
        try:
            transform = carla.Transform(
                carla.Location(x=px + dx, y=py + dy, z=1.0),
                carla.Rotation(yaw=random.uniform(-180, 180))
            )
            walker = world.spawn_actor(walker_bp, transform)
            break
        except RuntimeError:
            continue
    
    if walker is None:
        print(f"  Failed to spawn pedestrian at index {spawn_idx}")
        return None, None
    
    # 获取AI控制器蓝图并生成（绑定到walker）
    controller_bp = world.get_blueprint_library().find('controller.ai.walker')
    controller = world.spawn_actor(controller_bp, carla.Transform(), attach_to=walker)
    
    # 启动控制器
    controller.start()
    
    # 设置初始目标（走向路径前方）
    target_idx = min(spawn_idx + random.randint(5, 15), len(path_points) - 1)
    tx, ty = path_points[target_idx]
    controller.go_to_location(carla.Location(x=tx, y=ty, z=0))
    controller.set_max_speed(speed)
    
    return walker, controller

# 在路径上的几个点生成行人（直接挡在路上）
pedestrian_spawn_indices = [8, 14, 20]  # 靠近起点
for idx in pedestrian_spawn_indices:
    walker, controller = spawn_pedestrian_with_ai(world, idx, path_points, speed=random.uniform(0.8, 1.5))
    if walker is not None:
        pedestrians.append(walker)
        pedestrian_controllers.append(controller)
        px, py = path_points[idx]
        print(f"  Pedestrian {len(pedestrians)}: path_idx={idx}, pos=({px:.1f}, {py:.1f})")

print(f"Total pedestrians: {len(pedestrians)}")

def get_pedestrian_states():
    """获取所有行人状态"""
    states = []
    for ped in pedestrians:
        try:
            transform = ped.get_transform()
            velocity = ped.get_velocity()
            x = transform.location.x
            y = transform.location.y
            vx = velocity.x
            vy = velocity.y
            states.append([x, y, vx, vy])
        except:
            pass
    return states

def update_pedestrians():
    """更新行人目标（随机换目的地）"""
    for i, controller in enumerate(pedestrian_controllers):
        try:
            if random.random() < 0.02:  # 2%概率换目标
                target_idx = random.randint(0, len(path_points) - 1)
                tx, ty = path_points[target_idx]
                controller.go_to_location(carla.Location(x=tx, y=ty, z=0))
        except:
            pass

# ============ 控制器 ============
CONSTANT_SPEED = 4.0  # m/s

# 行人避障参数
SAFE_DIST = 2.5       # 安全距离 (m)
WARNING_DIST = 8.0    # 预警距离 (m)
AVOID_DIST = 8.0     # 开始绕行的距离（增大）

def simple_control_with_ped_avoid(path_points, vehicle, ped_states, target_speed=5.0):
    """simple_control + 行人避障 + 绕行 steering 修正"""
    transform = vehicle.get_transform()
    vel = vehicle.get_velocity()
    
    x = transform.location.x
    y = transform.location.y
    yaw = transform.rotation.yaw * math.pi / 180
    speed = math.sqrt(vel.x**2 + vel.y**2)
    
    # ========== 原始simple_control逻辑 ==========
    min_dist = float('inf')
    closest_idx = 0
    for i, pp in enumerate(path_points):
        d = math.sqrt((pp[0]-x)**2 + (pp[1]-y)**2)
        if d < min_dist:
            min_dist = d
            closest_idx = i
    
    look_ahead = 4
    look_idx = min(closest_idx + look_ahead, len(path_points) - 1)
    tx, ty = path_points[look_idx]
    
    dx = tx - x
    dy = ty - y
    angle = math.atan2(dy, dx)
    yaw_error = angle - yaw
    while yaw_error > math.pi: yaw_error -= 2*math.pi
    while yaw_error < -math.pi: yaw_error += 2*math.pi
    
    local_y = dx * math.sin(-yaw) + dy * math.cos(-yaw)
    
    k = 2.5
    steer = yaw_error + math.atan2(k * local_y, max(speed, 0.3))
    steer = np.clip(steer, -1.0, 1.0)
    
    speed_error = target_speed - speed
    acc = speed_error * 1.5
    acc = np.clip(acc, -3.0, 2.0)
    
    # ========== 行人避障 - 交替左右绕行 ==========
    avoid_direction = 0  # 0=无避障, 1=左绕, -1=右绕
    
    if ped_states is not None and len(ped_states) > 0:
        # 找最近的行人
        min_ped_dist = float('inf')
        closest_ped = None
        
        for ped in ped_states:
            ped_x, ped_y = ped[0], ped[1]
            dx_ped = ped_x - x
            dy_ped = ped_y - y
            dist = math.sqrt(dx_ped**2 + dy_ped**2)
            
            if dist < min_ped_dist:
                min_ped_dist = dist
                closest_ped = (dx_ped, dy_ped, dist)
        
        if closest_ped and closest_ped[2] < AVOID_DIST:
            dx_ped, dy_ped, dist = closest_ped
            
            # 判断行人在左侧还是右侧
            right_x = math.cos(yaw - math.pi/2)
            right_y = math.sin(yaw - math.pi/2)
            side = dx_ped * right_x + dy_ped * right_y
            
            avoid_direction = 1 if side > 0 else -1  # 左绕 or 右绕
    
    # 应用避障
    if avoid_direction != 0 and min_ped_dist < AVOID_DIST:
        # 绕行模式：给一个恒定的转向，让车绕过去
        steer = float(avoid_direction * 0.7)  # 恒定转向
        # 轻微减速（不要刹停）
        if speed > 2.0:
            acc = -1.0  # 轻刹车
        else:
            acc = 1.0   # 保持低速前进
    else:
        # 正常跟踪模式
        pass  # steer和acc已经在上面算好了
    
    dist_end = math.sqrt((path_points[-1][0]-x)**2 + (path_points[-1][1]-y)**2)
    
    return acc, steer, dist_end

# ============ 仿真 ============
print("\nStarting simulation...")
print("-" * 50)

trajectory = []
speed_history = []
min_dist_history = []
collision_events = []

# 记录行人轨迹
pedestrian_trajectories = [[] for _ in range(len(pedestrians))]

stuck_speed_threshold = 0.5
stuck_steps = 0
max_stuck_steps = 100
recovery_mode = False

try:
    for step in range(5000):
        transform = vehicle.get_transform()
        vel = vehicle.get_velocity()
        
        x = transform.location.x
        y = transform.location.y
        yaw = transform.rotation.yaw
        speed = math.sqrt(vel.x**2 + vel.y**2)
        
        ped_states = get_pedestrian_states()
        update_pedestrians()
        
        # 记录行人轨迹
        for i, ped in enumerate(pedestrians):
            try:
                transform = ped.get_transform()
                pedestrian_trajectories[i].append([transform.location.x, transform.location.y])
            except:
                pass
        
        min_ped_dist = float('inf')
        for ped in ped_states:
            dx = x - ped[0]
            dy = y - ped[1]
            dist = math.sqrt(dx**2 + dy**2)
            if dist < min_ped_dist:
                min_ped_dist = dist
        
        # 困住检测
        if speed < stuck_speed_threshold:
            stuck_steps += 1
            if stuck_steps > max_stuck_steps and not recovery_mode:
                print(f"\n[Recovery] Vehicle stuck at step {step}! "
                      f"pos=({x:.1f}, {y:.1f}), speed={speed:.2f} m/s, "
                      f"min_ped_dist={min_ped_dist:.2f}m")
                recovery_mode = True
        else:
            stuck_steps = 0
            if recovery_mode:
                print("[Recovery] Vehicle moving again")
                recovery_mode = False
        
        if recovery_mode:
            acc = 0.5
            steer = 0.6 if (step // 20) % 2 == 0 else -0.6
        else:
            acc, steer, dist_end = simple_control_with_ped_avoid(
                path_points, vehicle, ped_states, target_speed=CONSTANT_SPEED
            )
        
        if acc > 0:
            throttle = min(acc / 2.0, 1.0)
            brake = 0.0
        else:
            throttle = 0.0
            brake = min(-acc / 3.0, 1.0)
        
        steer = float(np.clip(steer, -1, 1))
        
        vehicle.apply_control(carla.VehicleControl(
            throttle=throttle,
            brake=brake,
            steer=steer
        ))
        
        world.tick()
        
        trajectory.append([x, y])
        speed_history.append(speed * 3.6)
        min_dist_history.append(min_ped_dist)
        
        if min_ped_dist < SAFE_DIST:
            collision_events.append(step)
        
        cam_loc = carla.Location(x=x, y=y, z=50.0)
        cam_rot = carla.Rotation(pitch=-90, yaw=0, roll=0)
        spectator.set_transform(carla.Transform(cam_loc, cam_rot))
        
        if step % 20 == 0:
            dist_to_end = math.sqrt((path_points[-1][0]-x)**2 + (path_points[-1][1]-y)**2)
            recovery_info = " [RECOVERY]" if recovery_mode else ""
            print(f"Step {step:4d}: pos=({x:.1f}, {y:.1f}), "
                  f"speed={speed*3.6:.1f} km/h, "
                  f"min_ped={min_ped_dist:.1f}m, "
                  f"goal={dist_to_end:.1f}m{recovery_info}")
        
        dist_to_end = math.sqrt((path_points[-1][0]-x)**2 + (path_points[-1][1]-y)**2)
        if dist_to_end < 3.0:
            print("\nReached destination!")
            break

except KeyboardInterrupt:
    print("\nInterrupted by user!")

print("-" * 50)

# ============ 结果统计 ============
print("\n" + "=" * 50)
print("TEST RESULTS")
print("=" * 50)

total_dist = sum([math.sqrt((trajectory[i][0]-trajectory[i-1][0])**2 + 
                             (trajectory[i][1]-trajectory[i-1][1])**2) 
                  for i in range(1, len(trajectory))]) if len(trajectory) > 1 else 0

avg_speed = sum(speed_history) / len(speed_history) if speed_history else 0
max_speed = max(speed_history) if speed_history else 0

min_dist = min(min_dist_history) if min_dist_history else float('inf')
avg_dist = sum(min_dist_history) / len(min_dist_history) if min_dist_history else float('inf')

collision_count = len(collision_events)
near_collision_count = sum(1 for d in min_dist_history if d < 4.0)

print(f"Total steps: {len(trajectory)}")
print(f"Total distance: {total_dist:.2f} m")
print(f"Average speed: {avg_speed:.1f} km/h")
print(f"Max speed: {max_speed:.1f} km/h")
print(f"Min pedestrian distance: {min_dist:.2f} m")
print(f"Average pedestrian distance: {avg_dist:.2f} m")
print(f"Collision events (dist < {SAFE_DIST}m): {collision_count}")
print(f"Near-collision events (dist < 4m): {near_collision_count}")

if min_dist >= SAFE_DIST and collision_count == 0:
    print("\n✅ PASSED: No collision with pedestrians!")
else:
    print("\n⚠️  Warning: collision or near-collision detected")

# ============ 保存结果 ============
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# 1. 轨迹对比图
plt.figure(figsize=(14, 5))

plt.subplot(1, 3, 1)
plt.plot([p[0] for p in path_points], [p[1] for p in path_points], 'g--', 
         label='Reference Path', linewidth=1.5, alpha=0.7)
plt.plot([t[0] for t in trajectory], [t[1] for t in trajectory], 'b-', 
         label='Vehicle Trajectory', linewidth=2)
# 画行人轨迹
colors = ['red', 'orange', 'purple', 'brown', 'pink']
for i, ped_traj in enumerate(pedestrian_trajectories):
    if ped_traj:
        ped_x = [p[0] for p in ped_traj]
        ped_y = [p[1] for p in ped_traj]
        plt.plot(ped_x, ped_y, color=colors[i % len(colors)], linewidth=2, 
                 label=f'Pedestrian {i+1}', alpha=0.8)
# 画行人起点
for i, idx in enumerate(pedestrian_spawn_indices):
    if idx < len(path_points):
        px, py = path_points[idx]
        plt.scatter(px, py, c=colors[i % len(colors)], s=100, marker='o', zorder=5, 
                   edgecolors='black')
plt.scatter(path_points[0][0], path_points[0][1], c='green', s=150, marker='o', label='Start')
plt.scatter(path_points[-1][0], path_points[-1][1], c='red', s=150, marker='x', label='End')
plt.xlabel('X (m)')
plt.ylabel('Y (m)')
plt.title('Trajectory with Pedestrians')
plt.legend(loc='upper right', fontsize=8)
plt.grid(True)
plt.axis('equal')

# 2. 距离历史
plt.subplot(1, 3, 2)
plt.plot(min_dist_history, 'r-', linewidth=1.5, label='Min Distance to Pedestrian')
plt.axhline(y=SAFE_DIST, color='orange', linestyle='--', 
            label=f'Safe Distance ({SAFE_DIST}m)')
plt.axhline(y=AVOID_DIST, color='yellow', linestyle='--', 
            label=f'Avoid Distance ({AVOID_DIST}m)')
plt.xlabel('Time Step')
plt.ylabel('Distance (m)')
plt.title('Pedestrian Distance Over Time')
plt.legend()
plt.grid(True)

# 3. 速度历史
plt.subplot(1, 3, 3)
plt.plot(speed_history, 'b-', linewidth=1.5, label='Actual Speed')
plt.axhline(y=CONSTANT_SPEED*3.6, color='r', linestyle='--', 
            label=f'Target: {CONSTANT_SPEED*3.6:.0f} km/h')
plt.xlabel('Time Step')
plt.ylabel('Speed (km/h)')
plt.title('Speed Profile')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(f'pedestrian_test_{timestamp}.png', dpi=150)
print(f"\nResult saved: pedestrian_test_{timestamp}.png")

# 保存JSON
test_data = {
    "timestamp": timestamp,
    "test_type": "pedestrian_avoidance",
    "total_steps": len(trajectory),
    "total_distance": total_dist,
    "avg_speed_kmh": avg_speed,
    "max_speed_kmh": max_speed,
    "min_ped_distance": min_dist,
    "avg_ped_distance": avg_dist,
    "collision_count": collision_count,
    "near_collision_count": near_collision_count,
    "safe_distance": SAFE_DIST,
    "avoid_distance": AVOID_DIST,
    "pedestrian_count": len(pedestrians),
    "pedestrian_indices": pedestrian_spawn_indices
}

with open(f'pedestrian_test_data_{timestamp}.json', 'w') as f:
    json.dump(test_data, f, indent=2)
print(f"Data saved: pedestrian_test_data_{timestamp}.json")

# ============ 清理 ============
print("\nCleaning up...")
vehicle.destroy()
for controller in pedestrian_controllers:
    try:
        controller.stop()
        controller.destroy()
    except:
        pass
for walker in pedestrians:
    try:
        walker.destroy()
    except:
        pass

print("Done!")

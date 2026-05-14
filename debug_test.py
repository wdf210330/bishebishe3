"""
调试脚本 - 测试路径规划和控制
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import carla
import numpy as np
import time
import math

# 连接CARLA
client = carla.Client('localhost', 2000)
client.set_timeout(10.0)
world = client.get_world()
map = world.get_map()

# 设置仿真
settings = world.get_settings()
settings.fixed_delta_seconds = 0.05
settings.synchronous_mode = True
world.apply_settings(settings)

# 获取spawn点
spawn_points = map.get_spawn_points()
start_idx, end_idx = 87, 70

start_point = spawn_points[start_idx]
end_point = spawn_points[end_idx]

print(f"Start: {start_point.location}")
print(f"End: {end_point.location}")
print(f"Distance: {start_point.location.distance(end_point.location):.1f}m")

# 测试路径规划
start_wp = map.get_waypoint(start_point.location, project_to_road=True)
end_wp = map.get_waypoint(end_point.location, project_to_road=True)

print(f"\nStart WP: {start_wp.transform.location}")
print(f"End WP: {end_wp.transform.location}")

# 简单跟随
resolution = 2.0
route = []
current_wp = start_wp
count = 0
max_count = 100

print("\nTracing route...")
while count < max_count:
    route.append(current_wp)
    
    dist = current_wp.transform.location.distance(end_point.location)
    if dist < 5.0:
        print(f"Reached at {count} points!")
        break
    
    next_wps = current_wp.next(resolution)
    
    if next_wps and len(next_wps) > 0:
        current_wp = next_wps[0]
    else:
        print(f"No next waypoint at {count}")
        break
    
    count += 1
    
    if count % 10 == 0:
        print(f"  {count} points, dist to end: {dist:.1f}m")

print(f"\nTotal route: {len(route)} waypoints")
if len(route) > 0:
    print(f"First: {route[0].transform.location}")
    print(f"Last: {route[-1].transform.location}")
    print(f"Final dist: {route[-1].transform.location.distance(end_point.location):.1f}m")

# 生成车辆测试控制
print("\n--- Testing vehicle control ---")
blueprint = world.get_blueprint_library().filter('vehicle.*')[0]
vehicle = world.spawn_actor(blueprint, start_point)
vehicle.set_simulate_physics(True)

time.sleep(0.5)

# 测试不同throttle
print("\nTesting throttle=0.3 for 2 seconds...")
control = carla.VehicleControl(throttle=0.3, steer=0.0, brake=0.0)
vehicle.apply_control(control)

for i in range(40):
    world.tick()
    vel = vehicle.get_velocity()
    speed = math.sqrt(vel.x**2 + vel.y**2)
    if i % 10 == 0:
        print(f"  t={i*0.05:.2f}s: speed={speed:.2f} m/s ({speed*3.6:.1f} km/h)")

print("\nTesting brake...")
control = carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0)
vehicle.apply_control(control)

for i in range(20):
    world.tick()
    vel = vehicle.get_velocity()
    speed = math.sqrt(vel.x**2 + vel.y**2)
    if i % 5 == 0:
        print(f"  t={i*0.05:.2f}s: speed={speed:.2f} m/s")

# 清理
vehicle.destroy()
print("\nDone!")

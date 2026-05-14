"""
CILQR Test - Bird's eye view
"""

import numpy as np
import pygame
import carla
import math
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.global_route_planner import GlobalRoutePlanner


# 连接CARLA
print("Connecting to CARLA...")
client = carla.Client('localhost', 2000)
client.set_timeout(10.0)
world = client.get_world()
map_obj = world.get_map()

# 设置
settings = world.get_settings()
settings.fixed_delta_seconds = 0.05
settings.synchronous_mode = True
world.apply_settings(settings)

# 清理
for actor in world.get_actors().filter('vehicle.*'):
    actor.destroy()
for actor in world.get_actors().filter('sensor.*'):
    actor.destroy()

# Spawn
spawn_points = map_obj.get_spawn_points()
start_idx = 0
end_idx = 30

blueprint = world.get_blueprint_library().filter('vehicle.*')[0]
vehicle = world.spawn_actor(blueprint, spawn_points[start_idx])
vehicle.set_simulate_physics(True)

# 添加鸟瞰相机 - 固定在上方
camera_bp = world.get_blueprint_library().find('sensor.camera.rgb')
camera_bp.set_attribute('image_size_x', '600')
camera_bp.set_attribute('image_size_y', '600')
camera_bp.set_attribute('fov', '90')

# 俯视角度 - 车上方
camera_transform = carla.Transform(carla.Location(x=0, y=0, z=20), 
                                   carla.Rotation(pitch=-90, yaw=0, roll=0))
camera = world.spawn_actor(camera_bp, camera_transform, attach_to=vehicle)

# 图像
image_surface = None

def process_image(image):
    global image_surface
    array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
    array = array.reshape((image.height, image.width, 4))
    array = array[:, :, :3]
    image_surface = pygame.surfarray.make_surface(array.swapaxes(0, 1))

camera.listen(process_image)

# 等待物理
for _ in range(10):
    world.tick()

print(f"Vehicle spawned at: {vehicle.get_transform().location}")

# 规划路径
print("Planning route...")
grp = GlobalRoutePlanner(map_obj, resolution=1.0)
route = grp.trace_route(spawn_points[start_idx].location, spawn_points[end_idx].location)

path_points = [[wp.transform.location.x, wp.transform.location.y] for wp, _ in route]
print(f"Route has {len(path_points)} points")

# 绘制路径
for pp in path_points[::5]:
    world.debug.draw_point(carla.Location(x=pp[0], y=pp[1], z=0.1), 
                          size=0.3, color=carla.Color(0, 255, 0), life_time=60)

# 起点终点
world.debug.draw_point(carla.Location(x=path_points[0][0], y=path_points[0][1], z=0.5), 
                     size=0.5, color=carla.Color(0, 255, 0), life_time=60)
world.debug.draw_point(carla.Location(x=path_points[-1][0], y=path_points[-1][1], z=0.5), 
                     size=0.5, color=carla.Color(255, 0, 0), life_time=60)

# 控制器
def simple_control(vehicle, path_points, target_speed=8.0):
    transform = vehicle.get_transform()
    vel = vehicle.get_velocity()
    
    x = transform.location.x
    y = transform.location.y
    yaw = transform.rotation.yaw * math.pi / 180
    speed = math.sqrt(vel.x**2 + vel.y**2)
    
    # 找最近的点
    min_dist = float('inf')
    closest_idx = 0
    
    for i, pp in enumerate(path_points):
        dx = pp[0] - x
        dy = pp[1] - y
        d = math.sqrt(dx*dx + dy*dy)
        if d < min_dist:
            min_dist = d
            closest_idx = i
    
    look_idx = min(closest_idx + 15, len(path_points) - 1)
    tx, ty = path_points[look_idx]
    
    dx = tx - x
    dy = ty - y
    angle_to_target = math.atan2(dy, dx)
    yaw_error = angle_to_target - yaw
    while yaw_error > math.pi:
        yaw_error -= 2 * math.pi
    while yaw_error < -math.pi:
        yaw_error += 2 * math.pi
    
    local_y = dx * math.sin(-yaw) + dy * math.cos(-yaw)
    
    steer = yaw_error + math.atan2(0.5 * local_y, max(speed, 0.1))
    steer = np.clip(steer, -0.8, 0.8)
    
    dist_to_end = math.sqrt((path_points[-1][0] - x)**2 + (path_points[-1][1] - y)**2)
    speed_error = target_speed - speed
    acc = speed_error * 0.5
    
    if dist_to_end < 15.0:
        acc = -3.0
    elif dist_to_end < 30.0:
        acc = acc - 1.0
    
    acc = np.clip(acc, -6.0, 3.0)
    
    return acc, steer, dist_to_end

# Pygame
pygame.init()
screen = pygame.display.set_mode((600, 600))
pygame.display.set_caption("Bird's Eye View - CILQR")
clock = pygame.time.Clock()

print("Starting simulation... (Press ESC to stop)")

running = True
trajectory = []

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
    
    acc, steer, dist_to_end = simple_control(vehicle, path_points)
    
    if acc > 0:
        throttle = min(acc / 2.0, 1.0)
        brake = 0.0
    else:
        throttle = 0.0
        brake = min(-acc / 3.0, 1.0)
    
    vehicle.apply_control(carla.VehicleControl(throttle=throttle, brake=brake, steer=steer))
    world.tick()
    
    transform = vehicle.get_transform()
    vel = vehicle.get_velocity()
    speed = math.sqrt(vel.x**2 + vel.y**2)
    x, y = transform.location.x, transform.location.y
    
    trajectory.append([x, y])
    
    # 显示图像
    if image_surface is not None:
        screen.blit(image_surface, (0, 0))
    
    # HUD
    font = pygame.font.Font(None, 30)
    text = font.render(f"Speed: {speed*3.6:.1f} km/h  Dist: {dist_to_end:.1f}m", True, (0, 255, 0))
    screen.blit(text, (10, 10))
    
    pygame.display.flip()
    clock.tick(30)
    
    if dist_to_end < 3.0:
        print("Reached!")
        break

# 保存结果
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 8))
path_arr = np.array(path_points)
plt.plot(path_arr[:, 0], path_arr[:, 1], 'g--', label='Reference Path', linewidth=2)
traj_arr = np.array(trajectory)
plt.plot(traj_arr[:, 0], traj_arr[:, 1], 'r-', label='Vehicle Trajectory', linewidth=2)
plt.scatter(path_points[0][0], path_points[0][1], c='green', s=100, label='Start')
plt.scatter(path_points[-1][0], path_points[-1][1], c='red', s=100, label='End')
plt.xlabel('X (m)')
plt.ylabel('Y (m)')
plt.title('CILQR Trajectory Tracking')
plt.legend()
plt.grid(True)
plt.axis('equal')
plt.savefig('result.png', dpi=150)
print("Result saved!")

camera.destroy()
vehicle.destroy()
pygame.quit()
print("Done!")

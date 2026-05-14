import sys
sys.path.insert(0, 'src')
import carla
import math

client = carla.Client('localhost', 2000)
client.set_timeout(10.0)
world = client.get_world()
map_obj = world.get_map()

spawn_points = map_obj.get_spawn_points()
print('Total spawn points:', len(spawn_points))

s87 = spawn_points[87].location
s70 = spawn_points[70].location
print('Spawn 87: (%.1f, %.1f)' % (s87.x, s87.y))
print('Spawn 70: (%.1f, %.1f)' % (s70.x, s70.y))

dist = math.sqrt((s70.x-s87.x)**2 + (s70.y-s87.y)**2)
print('Distance 87->70: %.1f m' % dist)

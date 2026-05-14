import carla
client = carla.Client('localhost', 2000)
client.set_timeout(10.0)
world = client.get_world()
bp_lib = world.get_blueprint_library()
all_controllers = bp_lib.filter('controller.*')
print('All controllers:')
for bp in all_controllers:
    print(' ', bp.id)

"""Test my_way_home scenario for exploration data."""
import vizdoom as vzd
import numpy as np

game = vzd.DoomGame()
game.set_window_visible(False)
wad_dir = "/opt/anaconda3/lib/python3.12/site-packages/vizdoom/scenarios"
game.load_config(wad_dir + "/my_way_home.cfg")
game.init()
game.new_episode()

state = game.get_state()
print("my_way_home variables:")
for name in game.get_available_game_variables():
    val = game.get_game_variable(name)
    print(f"  {name}: {val}")
print("Buttons:", game.get_available_buttons())
print()

n = game.get_available_buttons_size()
positions = []
for step in range(50):
    action = [0] * n
    idx = np.random.randint(n)
    action[idx] = 1
    game.make_action(action)
    if game.get_state():
        px = game.get_game_variable(vzd.GameVariable.POSITION_X)
        pz = game.get_game_variable(vzd.GameVariable.POSITION_Z)
        positions.append((px, pz))

print(f"After 50 steps, got {len(positions)} position readings")
if positions:
    xs = [p[0] for p in positions]
    zs = [p[1] for p in positions]
    print(f"  X range: [{min(xs):.1f}, {max(xs):.1f}]")
    print(f"  Z range: [{min(zs):.1f}, {max(zs):.1f}]")
    unique = set((round(x, 1), round(z, 1)) for x, z in positions)
    print(f"  Unique positions: {len(unique)}")

game.close()
print("OK")

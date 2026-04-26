"""Quick test for VizDoom capabilities."""
import vizdoom as vzd
import numpy as np

# Create game with full variables
game = vzd.DoomGame()
game.set_window_visible(False)
wad_dir = "/opt/anaconda3/lib/python3.12/site-packages/vizdoom/scenarios"
game.set_doom_scenario_path(wad_dir + "/defend_the_center.wad")
game.set_screen_resolution(vzd.ScreenResolution.RES_640X480)
game.set_episode_timeout(200)

# Add buttons
for btn in [vzd.Button.MOVE_FORWARD, vzd.Button.MOVE_BACKWARD,
            vzd.Button.MOVE_LEFT, vzd.Button.MOVE_RIGHT,
            vzd.Button.TURN_LEFT, vzd.Button.TURN_RIGHT,
            vzd.Button.ATTACK]:
    game.add_available_button(btn)

# Add game variables
for var in [vzd.GameVariable.POSITION_X, vzd.GameVariable.POSITION_Y,
            vzd.GameVariable.POSITION_Z, vzd.GameVariable.ANGLE,
            vzd.GameVariable.HEALTH, vzd.GameVariable.ARMOR,
            vzd.GameVariable.SELECTED_WEAPON, vzd.GameVariable.SELECTED_WEAPON_AMMO,
            vzd.GameVariable.KILLCOUNT, vzd.GameVariable.ITEMCOUNT,
            vzd.GameVariable.SECRETCOUNT, vzd.GameVariable.DAMAGECOUNT,
            vzd.GameVariable.DEATHCOUNT, vzd.GameVariable.HITCOUNT,
            vzd.GameVariable.AMMO2, vzd.GameVariable.AMMO3]:
    game.add_available_game_variable(var)

game.init()
game.new_episode()

state = game.get_state()
print("Game variables:")
for name in game.get_available_game_variables():
    val = game.get_game_variable(name)
    print(f"  {name}: {val}")

print("\nButtons:", game.get_available_buttons())
print("Num buttons:", game.get_available_buttons_size())

# Test random actions
n = game.get_available_buttons_size()
for step in range(10):
    action = [0] * n
    action[np.random.randint(n)] = 1
    game.make_action(action)

state = game.get_state()
if state:
    print("\nAfter 10 random steps:")
    for name in game.get_available_game_variables():
        val = game.get_game_variable(name)
        print(f"  {name}: {val}")

game.close()
print("\nAll OK")

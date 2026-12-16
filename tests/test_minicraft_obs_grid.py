from minicraft.env import MiniCraftEnv


def test_observe_grid_opt_in_shape_and_center():
    env = MiniCraftEnv(seed=0)
    obs = env.observe()
    assert "obs_grid" not in obs

    obs2 = env.observe(include_grid=True)
    grid = obs2["obs_grid"]
    assert grid.shape == (7, 7, 3)
    # center marks player position
    assert grid[3, 3, 1] == 1.0
    # tile channel normalized to [0,1]
    assert float(grid[..., 0].min()) >= 0.0
    assert float(grid[..., 0].max()) <= 1.0

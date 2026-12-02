

    def test_set_goal_validates_dimension(self):
        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.goal_dim = 2
        soul = Soul(cfg)

        # Valid goal
        soul.set_goal(np.array([0.5, -0.2], np.float32))
        self.assertEqual(soul._goal.shape, (1, 2))

        # Invalid goal dimension
        with self.assertRaisesRegex(ValueError, "goal dimension"):
            soul.set_goal(np.array([0.1, 0.2, 0.3], np.float32))

    def test_observe_validates_goal_dimension(self):
        cfg = Config()
        cfg.model.hidden_dim = 8
        cfg.model.latent_dim = 4
        cfg.model.action_dim = 1
        cfg.model.goal_dim = 2
        soul = Soul(cfg)

        # Valid goal in observe
        soul.observe({"x": 0.1}, np.zeros(1, np.float32), 0.0, False,
                     goal=np.array([0.5, -0.2], np.float32))

        # Invalid goal dimension in observe
        with self.assertRaisesRegex(ValueError, "goal dimension"):
            soul.observe({"x": 0.1}, np.zeros(1, np.float32), 0.0, False,
                         goal=np.array([0.1, 0.2, 0.3], np.float32))

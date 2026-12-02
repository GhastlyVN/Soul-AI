        # Vector hóa quan sát mới.
        enc = self._encode_observation(observation)
        if goal is not None:
            g = np.asarray(goal, dtype=np.float32).reshape(-1)
            if g.size != self.model.goal_dim:
                raise ValueError(
                    f"goal dimension {g.size} does not match config goal_dim {self.model.goal_dim}"
                )
        else:
            g = (self._goal if self._goal is not None
                 else np.zeros(self.model.goal_dim, np.float32)).reshape(-1)

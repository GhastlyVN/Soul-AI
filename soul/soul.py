    def set_goal(self, goal: np.ndarray):
        """Đặt mục tiêu cho chuỗi hành động tới. Vector mục tiêu có thể
        là one-hot, hoặc bất kỳ embedding nào bạn cung cấp. Mô hình chỉ
        quan tâm rằng nó có cùng `goal_dim` đã khai báo trong config."""
        g = np.asarray(goal, dtype=np.float32)
        if g.ndim == 1:
            g = g.reshape(1, -1)
        if g.shape[1] != self.model.goal_dim:
            raise ValueError(
                f"goal dimension {g.shape[1]} does not match config goal_dim {self.model.goal_dim}"
            )
        self._goal = g
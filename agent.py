import torch

class Agent:
    def __init__(self, env, seed=None):
        self.env = env
        self.seed = seed
        self._state = self.env.reset(seed=None)[0]
        self._average_episodelength = 0

    def state(self):
        return self._state
    
    def step(self, action):
        self._state, reward, terminated, truncated, _ = self.env.step(action)
        if terminated or truncated:
            self._state, _ = self.env.reset(seed=self.seed)
        return self._state, reward, terminated, truncated
    
    def action_space(self):
        return self.env.action_space
    
    def average_episodelength(self):
        return self._average_episodelength
    
    @torch.no_grad()
    def play(self, model: torch.nn.Module):
        dtype = next(model.parameters()).dtype
        self.state, _ = self.env.reset(seed=self.seed)
        done = False
        reward = 0
        while not done:
            action = torch.argmax(model(torch.tensor(self.state, dtype=dtype))).item()
            self.state, _, terminated, truncated, _ = self.env.step(action)
            done = terminated or truncated
            reward += 1
        return reward
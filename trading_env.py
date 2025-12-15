import gym
import numpy as np

class TradingEnv(gym.Env):
    """
    Minimal Gym trading environment for daily frequency.
    - state: features for current timestep + portfolio state
    - action: continuous target position in [-1, 1]
    - reward: P&L net of fees
    """
    metadata = {"render.modes": ["human"]}

    def __init__(self, prices, features, initial_cash=1e6, max_pos=1.0, transaction_cost=0.001):
        super().__init__()
        self.prices = prices  # shape (T,)
        self.features = features  # shape (T, F)
        self.initial_cash = initial_cash
        self.max_pos = max_pos
        self.transaction_cost = transaction_cost
        self.n_steps = len(prices)

        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.features.shape[1] + 2,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        self.reset()

    def reset(self):
        self.step_idx = 0
        self.cash = self.initial_cash
        self.position = 0.0  # fraction of portfolio in the asset
        self.portfolio_value = self.initial_cash
        return self._get_obs()

    def _get_obs(self):
        feat = self.features[self.step_idx]
        obs = np.concatenate([feat, np.array([self.position, self.portfolio_value])])
        return obs.astype(np.float32)

    def step(self, action):
        target_pos = float(np.clip(action[0], -self.max_pos, self.max_pos))
        price = self.prices[self.step_idx]
        delta_pos = target_pos - self.position
        trade_value = delta_pos * self.portfolio_value
        cost = abs(trade_value) * self.transaction_cost

        # Assume immediate fill at current price
        self.position = target_pos

        # Advance price
        self.step_idx += 1
        next_price = self.prices[self.step_idx] if self.step_idx < self.n_steps else price

        pnl = self.position * (next_price - price)
        self.portfolio_value += pnl - cost
        reward = pnl - cost

        done = self.step_idx >= (self.n_steps - 1)
        obs = self._get_obs() if not done else np.zeros(self.observation_space.shape, dtype=np.float32)
        info = {"portfolio_value": self.portfolio_value}
        return obs, reward, done, info

    def render(self, mode="human"):
        idx = min(self.step_idx, self.n_steps - 1)
        print(f"Step {idx}, Price {self.prices[idx]}, Position {self.position:.3f}, PV {self.portfolio_value:.2f}")
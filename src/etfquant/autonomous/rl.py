"""Train new multi-ETF capital-allocation policies with SB3 PPO."""
from hashlib import sha256
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import stable_baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
import torch

from .arena import Arena
from .market import OUT
from .policies import NetworkPolicy

WEIGHTS = Path("models/phase3")


class TradingEnv(gym.Env):
    def __init__(self, market, interval, cfg, penalty):
        canonical_train = market.interval(cfg["splits"]["train"])
        if not canonical_train[0] <= interval[0] < interval[1] <= canonical_train[1]:
            raise ValueError("PPO gradient updates are restricted to training sessions")
        self.market, self.interval = market, interval
        self.cfg, self.penalty = cfg, penalty
        self.stride = cfg["policy"]["ppo_decision_stride"]
        self.days = min(cfg["ppo"]["episode_days"], (interval[1]-interval[0])//48)
        self.action_space = gym.spaces.Discrete(2 + 5*len(market.codes))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf,
            shape=((market.features.shape[2] + 4)*len(market.codes) + 7,), dtype=np.float32)
        self.ledger = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        low = self.interval[0]//48
        high = self.interval[1]//48 - self.days
        day = int(self.np_random.integers(low, high+1))
        self.ledger = Arena(self.market, (day*48,(day+self.days)*48), model="ppo",
                            band=self.cfg["policy"]["rebalance_band"])
        self.reward_sum = self.turnover = 0.
        return self.ledger.observation(), {}

    def step(self, action):
        arena = self.ledger
        reward = 0.
        for j in range(min(self.stride, arena.stop-arena.i)):
            target = arena.allocation(action) if j == 0 and arena.i > 48 else None
            delta, turnover = arena.step(target)
            reward += delta*10_000 - self.penalty*turnover
            self.turnover += turnover
        self.reward_sum += reward
        done = arena.i == arena.stop
        info = {}
        if done:
            info = {"reward_bps": self.reward_sum, "nav": arena.nav, "turnover": self.turnover,
                    "episode_start": arena.market.dates[arena.start//48],
                    "episode_end": arena.market.dates[arena.stop//48-1]}
        obs = np.zeros(self.observation_space.shape, dtype=np.float32) if done else arena.observation()
        return obs, reward, done, False, info


class Trace(BaseCallback):
    def __init__(self, label):
        super().__init__()
        self.label = label
        self.rows = []

    def _on_step(self):
        for info in self.locals["infos"]:
            if "reward_bps" in info:
                self.rows.append({"model_key": self.label, "step": self.num_timesteps,
                                  **{k: v for k, v in info.items() if k != "TimeLimit.truncated"}})
        return True


def predictor(model):
    def decide(obs):
        with torch.inference_mode():
            x = torch.as_tensor(obs, dtype=torch.float32, device=model.device).unsqueeze(0)
            return int(model.policy.get_distribution(x).mode().item())
    return decide


def replay_predict(market, interval, cfg, model):
    arena = Arena(market, interval, model="ppo", band=cfg["policy"]["rebalance_band"])
    policy = NetworkPolicy(predictor(model), cfg["policy"]["ppo_decision_stride"])
    while arena.i < arena.stop:
        a = policy.choose(arena)
        arena.step(a.target, a.action, a.reason, a.refresh)
    return arena


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def train_one(market, train, val, cfg, label, seed, penalty, steps):
    if not train[1] <= val[0] < val[1] <= market.interval(cfg["splits"]["validation"])[1]:
        raise ValueError("Checkpoint validation must follow training and precede test")
    env = TradingEnv(market, train, cfg, penalty)
    trace = Trace(label)
    agent = PPO("MlpPolicy", env, seed=seed, device="cpu", n_steps=cfg["ppo"]["rollout"], batch_size=128,
                n_epochs=5, learning_rate=.0003, gamma=.995, gae_lambda=.95, ent_coef=.008,
                policy_kwargs={"net_arch":[64,64]})
    agent.learn(steps, callback=trace)
    check = replay_predict(market, val, cfg, agent)
    path = WEIGHTS / f"{label}.zip"
    agent.save(path)
    row = {"key": label, "seed": seed, "penalty_bps": penalty, "steps": int(agent.num_timesteps),
           "val_nav": check.nav, "val_drawdown": check.lowest, "sha256": digest(path),
           "train_first": str(market.dates[train[0]//48].date()),
           "train_last": str(market.dates[train[1]//48-1].date()),
           "val_first": str(market.dates[val[0]//48].date()),
           "val_last": str(market.dates[val[1]//48-1].date())}
    print(f"{label}: {agent.num_timesteps} steps / validation NAV {check.nav:,.2f}", flush=True)
    env.close()
    return row, trace.rows


def training(market, cfg):
    torch.set_num_threads(1)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    Path(OUT).mkdir(parents=True, exist_ok=True)
    train = market.interval(cfg["splits"]["train"])
    val = market.interval(cfg["splits"]["validation"])
    log, checks, walk = [], [], {}
    for i, seed in enumerate(cfg["ppo"]["seeds"]):
        result, rows = train_one(market, train, val, cfg, f"main_seed_{seed}", seed,
                                 cfg["ppo"]["turnover_penalty_bps"][i], cfg["ppo"]["steps"])
        checks.append(result)
        log.extend(rows)
    chosen = max(checks, key=lambda r: (r["val_nav"], r["val_drawdown"]))
    other_seed = next(s for s in cfg["ppo"]["seeds"] if s != chosen["seed"])
    seed_check, rows = train_one(market, train, val, cfg, f"seed_check_{other_seed}", other_seed,
                                 chosen["penalty_bps"], cfg["ppo"]["steps"])
    checks.append(seed_check)
    log.extend(rows)
    for i, month in enumerate(cfg["policy"]["walk_months"]):
        day = int(np.flatnonzero(market.dates.to_period("M") == month)[0])
        cutoff = day * 48
        fold_val = cutoff - cfg["policy"]["walk_validation_sessions"] * 48
        fold_train = (train[0], fold_val)
        row, rows = train_one(market, fold_train, (fold_val, cutoff), cfg, f"walk_{month}",
                             cfg["ppo"]["seeds"][0] + 101 + i, cfg["ppo"]["turnover_penalty_bps"][0],
                             cfg["ppo"]["walk_steps"])
        walk[month] = row
        checks.append(row)
        log.extend(rows)
    pd.DataFrame(log).to_csv(Path(OUT)/"ppo_training.csv", index=False)
    pd.DataFrame(checks).to_csv(Path(OUT)/"ppo_validation.csv", index=False)
    meta = {"chosen": chosen, "main": [r for r in checks if r["key"].startswith(("main","seed_check"))],
            "walk": walk, "sb3": stable_baselines3.__version__, "torch": torch.__version__,
            "tape_sha256": cfg["data"]["tape_sha256"]}
    (WEIGHTS/"frozen_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load(row):
    path = WEIGHTS / f"{row['key']}.zip"
    if digest(path) != row["sha256"]:
        raise ValueError("PPO checkpoint has been modified")
    p = PPO.load(path, device="cpu")
    if p.num_timesteps != row["steps"] or p.num_timesteps <= 0:
        raise ValueError("PPO checkpoint does not contain the trained allocator")
    return predictor(p)

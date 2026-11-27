"""Gymnasium adapter using SB3's trained clipped PPO with the same paper ledger."""
from collections import Counter
import json

import gymnasium as gym
import numpy as np
import pandas as pd
import stable_baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
import torch

from .paired import ACTION, Episode, OUT, replay


class OrderEnv(gym.Env):
    def __init__(self, market, tasks, penalty):
        self.market, self.tasks, self.penalty = market, tasks, penalty
        if not tasks or any(t.split != "train" for t in tasks):
            raise ValueError("The PPO training environment accepts training tasks only")
        self.action_space = gym.spaces.Discrete(len(ACTION))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(15,), dtype=np.float32)
        self.ep = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        task = self.tasks[int(self.np_random.integers(len(self.tasks)))]
        self.ep = Episode(self.market, task, "base")
        self.total_reward = 0.
        return self.ep.observation(), {}

    def step(self, action):
        ep = self.ep
        delta = ep.step(ep.ppo_quantity(action), "05")
        done = ep.done or ep.remaining == 0
        reward = -delta * 10_000 / ep.task.notional
        info = {}
        if done:
            reward -= max(ep.opportunity, 0) * 10_000 / ep.task.notional
            reward -= self.penalty * ep.remaining / ep.task.qty
            info["episode_reward_bps"] = self.total_reward + reward
            info["completion"] = ep.filled / ep.task.qty
            info["task_id"] = ep.task.task_id
        self.total_reward += reward
        return ep.observation(), reward, done, False, info


class Trace(BaseCallback):
    def __init__(self, candidate):
        super().__init__()
        self.candidate = candidate
        self.episodes = []
        self.actions = Counter()

    def _on_step(self):
        self.actions.update(np.asarray(self.locals["actions"]).ravel().tolist())
        for item in self.locals["infos"]:
            if "episode_reward_bps" in item:
                self.episodes.append({"candidate": self.candidate, "step": self.num_timesteps, **item})
        return True


def policy_for(model):
    def decide(obs):
        with torch.inference_mode():
            tensor = torch.as_tensor(obs, device=model.device).unsqueeze(0)
            acts = model.policy.get_distribution(tensor).mode()
            return int(acts.item())
    return decide


def validation(market, tasks, model, penalty):
    policy = policy_for(model)
    values = []
    completion = []
    for task in tasks:
        ep, _ = replay(market, task, "base", "05", policy=policy)
        values.append(ep.score(penalty))
        completion.append(ep.filled / task.qty)
    return float(np.mean(values)), float(np.mean(completion))


def train(market, training, valid, config):
    if not valid or any(t.split != "validation" for t in valid):
        raise ValueError("PPO checkpoint selection accepts validation tasks only")
    params = config["ppo"]
    selection = config["selection"]["completion_penalty_bps"]
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    valid = tuple(valid[i] for i in np.linspace(0, len(valid) - 1,
                                               min(params["validation_tasks"], len(valid)), dtype=int))
    best, best_row = (float("inf"), 0.), None
    traces, checkpoints, action_rows = [], [], []
    for i, penalty in enumerate(params["reward_penalties"], 1):
        seed = params["seed"] + i - 1
        env = OrderEnv(market, training, penalty)
        model = PPO("MlpPolicy", env, seed=seed, device="cpu", n_steps=params["rollout"],
                    batch_size=128, n_epochs=5, learning_rate=.0003, gamma=1., gae_lambda=.95,
                    ent_coef=.005, policy_kwargs={"net_arch": [48, 48]})
        trace = Trace(i)
        for step in range(params["checkpoint_steps"], params["timesteps"] + 1, params["checkpoint_steps"]):
            model.learn(params["checkpoint_steps"], reset_num_timesteps=(step == params["checkpoint_steps"]),
                        callback=trace)
            score, completion = validation(market, valid, model, selection)
            row = {"candidate": i, "seed": seed, "reward_penalty_bps": penalty,
                   "timesteps": int(model.num_timesteps), "validation_score_bps": score,
                   "validation_completion": completion, "validation_tasks": len(valid)}
            checkpoints.append(row)
            print(f"PPO candidate {i}: {step} steps, validation score {score:.3f} bp, "
                  f"completion {completion:.3%}", flush=True)
            if (score, -completion) < best:
                best, best_row = (score, -completion), row
                model.save(OUT / "ppo_trained.zip")
        traces.extend(trace.episodes)
        action_rows.extend({"candidate": i, "action": int(a), "count": n} for a, n in sorted(trace.actions.items()))
        env.close()
    if best_row is None:
        raise ValueError("No PPO checkpoint was trained")
    pd.DataFrame(traces).to_csv(OUT / "ppo_training_episodes.csv", index=False)
    pd.DataFrame(checkpoints).to_csv(OUT / "ppo_validation_checkpoints.csv", index=False)
    pd.DataFrame(action_rows).to_csv(OUT / "ppo_training_actions.csv", index=False)
    record = {**best_row, "trainer": f"Stable-Baselines3 {stable_baselines3.__version__}",
              "torch": torch.__version__, "gymnasium": gym.__version__, "training_tasks": len(training),
              "action_values": [0, .5, 1, 2, 4, "all_remaining"],
              "train_task_days": [str(min(t.date for t in training).date()),
                                  str(max(t.date for t in training).date())],
              "selection_task_ids": [t.task_id for t in valid]}
    (OUT / "ppo_selected.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def load_policy():
    if not (OUT / "ppo_selected.json").is_file() or not (OUT / "ppo_trained.zip").is_file():
        raise FileNotFoundError("A phase2b trained validation-selected PPO checkpoint is required")
    torch.set_num_threads(1)
    record = json.loads((OUT / "ppo_selected.json").read_text(encoding="utf-8"))
    model = PPO.load(OUT / "ppo_trained.zip", device="cpu")
    if model.num_timesteps != record["timesteps"] or model.num_timesteps <= 0:
        raise ValueError("Saved PPO weights do not match the trained checkpoint")
    return policy_for(model)

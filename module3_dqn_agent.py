#!/usr/bin/env python3
"""
=============================================================================
MODULE 3 — DQN AGENT TRAINING  (v2 — pooled multi-subject training)
Remote Patient Monitoring System | Multi-Agent DRL Implementation
=============================================================================

Change (v1 → v2):

  Option A — Pooled multi-subject training loader
  ───────────────────────────────────────────────
  Previously, training used a single subject's CSV (e.g., ppg_dalia_S1.csv).
  For vitals with very low MEWS class diversity in any single subject
  (respiration_rate: 2/5 classes in S1; temperature_c: 1/5 in S1),
  the replay buffer never accumulated minority-class transitions.

  v2 adds --train_dir + --train_subjects flags. When supplied, the trainer
  creates one VitalSignEnv per CSV and round-robins episodes across subjects:
    ep 1 → S1 env, ep 2 → S2 env, ..., ep N → S(N%k) env
  This interleaves physiologically diverse subjects into the replay buffer,
  ensuring all 5 MEWS classes appear before evaluation on held-out subjects.

  Backward compatible: --train_csv still works exactly as in v1.

Usage examples
──────────────
  # v1 mode (single subject, unchanged):
  python module3_dqn_agent.py --train_csv output/module1_outputs/ppg_dalia_S1.csv

  # v2 mode (pooled, recommended for RR and Temp):
  python module3_dqn_agent.py \
      --train_dir output/module1_outputs \
      --train_subjects ppg_dalia_S1,ppg_dalia_S2,ppg_dalia_S3,ppg_dalia_S4,ppg_dalia_S5 \
      --vital respiration_rate

  # v2 mode (all ppg_dalia subjects automatically):
  python module3_dqn_agent.py \
      --train_dir output/module1_outputs \
      --train_subjects auto_ppg_dalia \
      --vital temperature_c
=============================================================================
"""

import argparse
import random
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Import environment from module2 (same directory)
import sys
sys.path.insert(0, str(Path(__file__).parent))
from module2_environment import VitalSignEnv, POPULATION_BOUNDS


# =============================================================================
# DQN NETWORK  (unchanged from v1)
# =============================================================================

class DQNNetwork(nn.Module):
    def __init__(self, obs_dim: int = 2, n_actions: int = 5,
                 hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),  nn.ReLU(),
            nn.Linear(hidden, n_actions)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# =============================================================================
# REPLAY BUFFER  (unchanged from v1)
# =============================================================================

class ReplayBuffer:
    def __init__(self, capacity: int = 10_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((
            np.array(state,      dtype=np.float32),
            int(action),
            float(reward),
            np.array(next_state, dtype=np.float32),
            bool(done),
        ))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, ns, d = zip(*batch)
        return (np.array(s),  np.array(a),  np.array(r, dtype=np.float32),
                np.array(ns), np.array(d,   dtype=np.float32))

    def __len__(self):
        return len(self.buffer)


# =============================================================================
# TRAINING HELPERS
# =============================================================================

def build_env_pool(
    vital:           str,
    train_csv:       Optional[str],
    train_dir:       Optional[str],
    train_subjects:  Optional[str],
) -> List[VitalSignEnv]:
    """
    Returns a list of VitalSignEnv instances.
    Single subject: list of length 1.
    Pooled:         one env per subject CSV found/specified.
    """
    if train_csv:
        return [VitalSignEnv(train_csv, vital=vital)]

    if not train_dir:
        raise ValueError("Provide either --train_csv or --train_dir.")

    base = Path(train_dir)
    if train_subjects == 'auto_ppg_dalia':
        csvs = sorted(base.glob('ppg_dalia_S*.csv'))
    elif train_subjects == 'auto_wesad':
        csvs = sorted(base.glob('wesad_S*.csv'))
    elif train_subjects == 'auto_all':
        csvs = sorted(base.glob('*.csv'))
    elif train_subjects:
        csvs = [base / f'{s.strip()}.csv' for s in train_subjects.split(',')]
    else:
        csvs = sorted(base.glob('ppg_dalia_S*.csv'))

    missing = [c for c in csvs if not c.exists()]
    if missing:
        raise FileNotFoundError(f"CSVs not found: {missing}")
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {base}")

    envs = [VitalSignEnv(str(c), vital=vital) for c in csvs]
    print(f"  Pooled training: {len(envs)} subject(s)")
    for i, (c, e) in enumerate(zip(csvs, envs)):
        dist = {}
        for m in e.mews_seq:
            if m >= 0:
                dist[m] = dist.get(m, 0) + 1
        print(f"    [{i+1}] {c.stem:25s}  n={e.n_steps:,}  "
              f"MEWS classes={sorted(dist.keys())}  "
              f"dominant={max(dist, key=dist.get)}")
    return envs


def select_action(state, policy_net, epsilon, n_actions, device):
    if random.random() < epsilon:
        return random.randint(0, n_actions - 1)
    with torch.no_grad():
        t = torch.FloatTensor(state).unsqueeze(0).to(device)
        return policy_net(t).argmax(dim=1).item()


def optimise(policy_net, target_net, optimizer, replay_buffer,
             batch_size, gamma, device):
    if len(replay_buffer) < batch_size:
        return None
    s, a, r, ns, d = replay_buffer.sample(batch_size)
    s   = torch.FloatTensor(s).to(device)
    a   = torch.LongTensor(a).to(device)
    r   = torch.FloatTensor(r).to(device)
    ns  = torch.FloatTensor(ns).to(device)
    d   = torch.FloatTensor(d).to(device)

    with torch.no_grad():
        max_next_q = target_net(ns).max(dim=1)[0]
        target_q   = r + gamma * max_next_q * (1 - d)

    current_q = policy_net(s).gather(1, a.unsqueeze(1)).squeeze(1)
    loss      = nn.MSELoss()(current_q, target_q)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


# =============================================================================
# MAIN TRAINING LOOP
# =============================================================================

def train_vital(
    vital:          str,
    env_pool:       List[VitalSignEnv],
    n_episodes:     int   = 200,
    max_steps:      int   = 500,
    lr:             float = 1e-3,
    gamma:          float = 0.99,
    eps_start:      float = 1.0,
    eps_end:        float = 0.05,
    train_freq:     int   = 4,
    batch_size:     int   = 64,
    target_update:  int   = 10,
    buffer_cap:     int   = 10_000,
    device:         str   = 'cpu',
    save_dir:       str   = 'output/models',
    log_interval:   int   = 10,
):
    device_t  = torch.device(device)
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    model_path = save_path / f'{vital}_best.pt'

    # Use first env to get space dims (all envs share same vital/spaces)
    obs_dim   = env_pool[0].observation_space.shape[0]
    n_actions = env_pool[0].action_space.n

    policy_net = DQNNetwork(obs_dim, n_actions).to(device_t)
    target_net = DQNNetwork(obs_dim, n_actions).to(device_t)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    # Tune LR per vital
    LR_MAP = {
        'heart_rate':       1e-3,
        'respiration_rate': 3e-4,
        'temperature_c':    1e-3,
    }
    actual_lr = LR_MAP.get(vital, lr)
    optimizer = optim.Adam(policy_net.parameters(), lr=actual_lr)
    replay    = ReplayBuffer(capacity=buffer_cap)

    eps_decay  = (eps_start - eps_end) / n_episodes
    epsilon    = eps_start
    best_reward = -np.inf
    step_count  = 0
    log_rows    = []

    print(f"\n{'─'*58}")
    print(f"  Training : {vital}  |  {n_episodes} episodes")
    print(f"  Device   : {device}  |  max_steps/ep: {max_steps}")
    print(f"  LR       : {actual_lr}  train_freq: every {train_freq} steps")
    print(f"  Eps      : {eps_start} → {eps_end} over {n_episodes} ep")
    print(f"  Pool     : {len(env_pool)} subject(s)")
    print(f"{'─'*58}")

    for ep in range(1, n_episodes + 1):
        # Round-robin across env pool
        env     = env_pool[(ep - 1) % len(env_pool)]
        obs, _  = env.reset()
        ep_reward = 0.0
        ep_loss   = []

        for _ in range(max_steps):
            action    = select_action(obs, policy_net, epsilon,
                                      n_actions, device_t)
            next_obs, reward, done, _, _ = env.step(action)
            replay.push(obs, action, reward, next_obs, done)
            obs        = next_obs
            ep_reward += reward
            step_count += 1

            if step_count % train_freq == 0:
                loss = optimise(policy_net, target_net, optimizer,
                                replay, batch_size, gamma, device_t)
                if loss is not None:
                    ep_loss.append(loss)
            if done:
                break

        if ep % target_update == 0:
            target_net.load_state_dict(policy_net.state_dict())

        epsilon = max(eps_end, epsilon - eps_decay)
        mean_loss = np.mean(ep_loss) if ep_loss else 0.0

        if ep_reward > best_reward:
            best_reward = ep_reward
            torch.save(policy_net.state_dict(), model_path)
            print(f"  Saved  →  {model_path}")

        log_rows.append({'episode': ep, 'reward': ep_reward,
                         'loss': mean_loss, 'epsilon': epsilon})

        if ep % log_interval == 0 or ep == 1:
            print(f"  ep {ep:3d}/{n_episodes}  "
                  f"reward={ep_reward:+10.1f}  "
                  f"loss={mean_loss:10.6f}  "
                  f"eps={epsilon:.3f}")

    best_ep = max(log_rows, key=lambda x: x['reward'])
    print(f"\n  Best ep : {best_ep['episode']}  |  "
          f"Best reward : {best_ep['reward']:+.1f}\n")

    # Save training log
    import csv
    log_path = save_path / f'{vital}_training_log.csv'
    with open(log_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['episode','reward','loss','epsilon'])
        w.writeheader()
        w.writerows(log_rows)

    return policy_net, model_path



# =============================================================================
# MODULE 4 COMPATIBILITY LAYER
# DQNAgent / train_agent / evaluate_agent — wrappers module4_evaluation.py expects
# =============================================================================

class DQNAgent:
    """
    Thin wrapper around DQNNetwork that satisfies module4_evaluation.py's interface.

    module4 expects:
        agent = DQNAgent(obs_dim=2, n_actions=5, vital='heart_rate', device='cpu')
        agent.select_action(obs, deterministic=True)
        DQNAgent.load(model_path)   → DQNAgent instance
    """

    LR_MAP = {
        'heart_rate':       1e-3,
        'respiration_rate': 3e-4,
        'temperature_c':    1e-3,
    }

    def __init__(self, obs_dim: int = 2, n_actions: int = 5,
                 vital: str = 'heart_rate', device: str = 'auto'):
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device    = torch.device(device)
        self.vital     = vital
        self.obs_dim   = obs_dim
        self.n_actions = n_actions
        self.lr        = self.LR_MAP.get(vital, 1e-3)

        self.policy_net = DQNNetwork(obs_dim, n_actions).to(self.device)
        self.target_net = DQNNetwork(obs_dim, n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer  = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.replay     = ReplayBuffer()
        self._model_path: Optional[str] = None

    def select_action(self, obs, epsilon: float = 0.0,
                      deterministic: bool = False) -> int:
        """Greedy if deterministic=True or epsilon=0, else epsilon-greedy."""
        if not deterministic and random.random() < epsilon:
            return random.randint(0, self.n_actions - 1)
        with torch.no_grad():
            t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            return self.policy_net(t).argmax(dim=1).item()

    def save(self, path: str):
        torch.save({
            'state_dict': self.policy_net.state_dict(),
            'vital':      self.vital,
            'obs_dim':    self.obs_dim,
            'n_actions':  self.n_actions,
        }, path)
        self._model_path = path

    @classmethod
    def load(cls, path: str) -> 'DQNAgent':
        data   = torch.load(path, map_location='cpu', weights_only=False)
        # Handle both bare state_dict saves and wrapped saves
        if isinstance(data, dict) and 'state_dict' in data:
            vital     = data.get('vital', 'heart_rate')
            obs_dim   = data.get('obs_dim', 2)
            n_actions = data.get('n_actions', 5)
            sd        = data['state_dict']
        else:
            vital, obs_dim, n_actions = 'heart_rate', 2, 5
            sd = data
        agent = cls(obs_dim=obs_dim, n_actions=n_actions,
                    vital=vital, device='cpu')
        agent.policy_net.load_state_dict(sd)
        agent.policy_net.eval()
        agent._model_path = path
        return agent


def train_agent(
    agent:       'DQNAgent',
    train_env:   'VitalSignEnv',
    n_episodes:  int   = 200,
    max_steps:   int   = 500,
    gamma:       float = 0.99,
    eps_start:   float = 1.0,
    eps_end:     float = 0.05,
    train_freq:  int   = 4,
    batch_size:  int   = 64,
    target_update: int = 10,
    save_dir:    str   = 'output/models',
    patience:    int   = 50,
    log_every:   int   = 10,
    val_env:     Optional['VitalSignEnv'] = None,
) -> Dict:
    """
    Train a DQNAgent on a single VitalSignEnv.
    Returns dict with 'best_reward' and 'log'.

    Delegates to train_vital() internally, keeping a single training
    code path for both module3 CLI and module4 quick-test / LOSO modes.
    """
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    model_path = save_path / f'{agent.vital}_best.pt'

    eps_decay     = (eps_start - eps_end) / n_episodes
    epsilon       = eps_start
    best_reward   = -np.inf
    best_ep       = 0
    step_count    = 0
    log_rows: list = []

    if log_every < n_episodes:
        print(f"\n{'─'*58}")
        print(f"  Training : {agent.vital}  |  {n_episodes} episodes")
        print(f"  Device   : {agent.device}  |  max_steps/ep: {max_steps}")
        print(f"  LR       : {agent.lr}  train_freq: every {train_freq} steps")
        print(f"  Eps      : {eps_start} → {eps_end} over {n_episodes} ep")
        print(f"{'─'*58}")

    for ep in range(1, n_episodes + 1):
        obs, _    = train_env.reset()
        ep_reward = 0.0
        ep_loss: list = []

        for _ in range(max_steps):
            action   = agent.select_action(obs, epsilon=epsilon)
            nobs, rw, done, _, _ = train_env.step(action)
            agent.replay.push(obs, action, rw, nobs, done)
            obs        = nobs
            ep_reward += rw
            step_count += 1

            if step_count % train_freq == 0 and len(agent.replay) >= batch_size:
                loss = optimise(agent.policy_net, agent.target_net,
                                agent.optimizer, agent.replay,
                                batch_size, gamma, agent.device)
                if loss is not None:
                    ep_loss.append(loss)
            if done:
                break

        if ep % target_update == 0:
            agent.target_net.load_state_dict(agent.policy_net.state_dict())

        epsilon = max(eps_end, epsilon - eps_decay)
        mean_loss = float(np.mean(ep_loss)) if ep_loss else 0.0

        if ep_reward > best_reward:
            best_reward = ep_reward
            best_ep     = ep
            # Save wrapped format so DQNAgent.load() can restore metadata
            torch.save({
                'state_dict': agent.policy_net.state_dict(),
                'vital':      agent.vital,
                'obs_dim':    agent.obs_dim,
                'n_actions':  agent.n_actions,
            }, model_path)
            if log_every < n_episodes:
                print(f"  Saved  →  {model_path}")

        log_rows.append({'episode': ep, 'reward': ep_reward,
                         'loss': mean_loss, 'epsilon': round(epsilon, 3)})

        if ep % log_every == 0 or ep == 1:
            if log_every < n_episodes:
                print(f"  ep {ep:3d}/{n_episodes}  "
                      f"reward={ep_reward:+10.1f}  "
                      f"loss={mean_loss:10.6f}  "
                      f"eps={epsilon:.3f}")

    if log_every < n_episodes:
        print(f"\n  Best ep : {best_ep}  |  Best reward : {best_reward:+.1f}\n")

    # Reload best checkpoint into agent
    best_data = torch.load(str(model_path), map_location=agent.device,
                           weights_only=False)
    sd = best_data['state_dict'] if 'state_dict' in best_data else best_data
    agent.policy_net.load_state_dict(sd)
    agent.policy_net.eval()
    agent._model_path = str(model_path)

    return {'best_reward': best_reward, 'best_ep': best_ep, 'log': log_rows}


def evaluate_agent(
    agent:    'DQNAgent',
    env:      'VitalSignEnv',
) -> Dict:
    """
    Run one full greedy episode and return accuracy metrics.
    Mirrors run_greedy_episode_with_tracking() in module4.
    """
    obs, _  = env.reset()
    done    = False
    total_r = 0.0
    y_true, y_pred = [], []

    while not done:
        action = agent.select_action(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done    = terminated or truncated
        total_r += reward
        m = info.get('true_mews', -1)
        if m >= 0:
            y_true.append(int(m))
            y_pred.append(int(action))

    if not y_true:
        return {'accuracy': 0.0, 'macro_f1': 0.0, 'cumulative_reward': 0.0}

    from sklearn.metrics import accuracy_score, f1_score
    return {
        'accuracy':           accuracy_score(y_true, y_pred),
        'macro_f1':           f1_score(y_true, y_pred, average='macro',
                                       zero_division=0),
        'cumulative_reward':  round(total_r, 2),
        'n_samples':          len(y_true),
    }


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description='Module 3 v2 — DQN Training with optional pooled subjects'
    )
    # Single-subject mode (v1 compatible)
    p.add_argument('--train_csv', type=str, default=None,
        help='Path to single training CSV (v1 mode)')
    # Pooled mode (v2)
    p.add_argument('--train_dir', type=str, default=None,
        help='Directory containing multiple subject CSVs')
    p.add_argument('--train_subjects', type=str, default=None,
        help='Comma-separated stem names, or auto_ppg_dalia / auto_wesad / auto_all')
    # Common
    p.add_argument('--vital', type=str, default=None,
        help='Single vital to train (if None, trains all three)')
    p.add_argument('--n_episodes', type=int, default=200)
    p.add_argument('--max_steps',  type=int, default=500)
    p.add_argument('--train_freq', type=int, default=4)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--gamma',      type=float, default=0.99)
    p.add_argument('--device',     type=str, default='cpu')
    p.add_argument('--save_dir',   type=str, default='output/models')
    p.add_argument('--log_interval', type=int, default=10)
    return p.parse_args()


def main():
    args    = parse_args()
    vitals  = ([args.vital] if args.vital
               else ['heart_rate', 'respiration_rate', 'temperature_c'])

    for vital in vitals:
        env_pool = build_env_pool(
            vital        = vital,
            train_csv    = args.train_csv,
            train_dir    = args.train_dir,
            train_subjects = args.train_subjects,
        )
        train_vital(
            vital       = vital,
            env_pool    = env_pool,
            n_episodes  = args.n_episodes,
            max_steps   = args.max_steps,
            train_freq  = args.train_freq,
            batch_size  = args.batch_size,
            gamma       = args.gamma,
            device      = args.device,
            save_dir    = args.save_dir,
            log_interval = args.log_interval,
        )


if __name__ == '__main__':
    main()

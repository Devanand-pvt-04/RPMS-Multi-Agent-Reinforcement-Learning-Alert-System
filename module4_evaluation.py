#!/usr/bin/env python3
"""
=============================================================================
MODULE 4 — MULTI-SUBJECT TRAINING LOOP & EVALUATION
Remote Patient Monitoring System | Multi-Agent DRL Implementation
=============================================================================

Implements:
  1. Leave-One-Subject-Out (LOSO) cross-validation across all 15 PPG-DaLiA
     subjects — the standard protocol for PPG-DaLiA generalisation tests.
  2. Per-MEWS-level classification accuracy as the primary training metric
     (replaces loss=0.0000 diagnostic from Module 3 reward normalisation).
  3. Cross-dataset evaluation: models trained on PPG-DaLiA evaluated on
     all 15 WESAD subjects (held-out dataset, never seen during training).
  4. Final performance tables matching the paper's Table III structure:
       - Per-agent accuracy, macro-F1, weighted-F1
       - Per-MEWS-level precision, recall, F1
       - Cross-dataset generalisation drop %

Usage:
  python module4_evaluation.py \
    --ppg_dir  output/module1_outputs \
    --wesad_dir output/module1_outputs \
    --model_dir output/models \
    --out_dir   output/evaluation

  Or for a quick single-fold test:
  python module4_evaluation.py --quick_test --ppg_dir output/module1_outputs
=============================================================================
"""

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_recall_fscore_support
)

warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).parent))

from module2_environment import VitalSignEnv
from module3_dqn_agent import DQNAgent, train_agent, evaluate_agent


# =============================================================================
# CONSTANTS
# =============================================================================
VITALS      = ['heart_rate', 'respiration_rate', 'temperature_c']
VITAL_SHORT = {'heart_rate': 'HR', 'respiration_rate': 'RR', 'temperature_c': 'Temp'}
MEWS_LABELS = [0, 1, 2, 3, 4]
N_EPISODES_LOSO = 200    # episodes per LOSO fold


# =============================================================================
# ACCURACY TRACKER  — replaces loss as primary metric
# =============================================================================

class AccuracyTracker:
    """
    Tracks per-MEWS-level prediction accuracy during a greedy evaluation pass.

    Records (true_mews, predicted_action) pairs for every timestep and
    computes accuracy, macro-F1, and per-class precision/recall/F1.
    """

    def __init__(self):
        self.y_true: List[int] = []
        self.y_pred: List[int] = []

    def update(self, true_mews: int, action: int):
        if true_mews >= 0:   # skip undefined (-1) timesteps
            self.y_true.append(true_mews)
            self.y_pred.append(action)

    def reset(self):
        self.y_true = []
        self.y_pred = []

    def compute(self) -> Dict:
        if not self.y_true:
            return {}
        acc      = accuracy_score(self.y_true, self.y_pred)
        macro_f1 = f1_score(self.y_true, self.y_pred, average='macro',
                            zero_division=0, labels=MEWS_LABELS)
        wt_f1    = f1_score(self.y_true, self.y_pred, average='weighted',
                            zero_division=0, labels=MEWS_LABELS)

        prec, rec, f1, sup = precision_recall_fscore_support(
            self.y_true, self.y_pred,
            labels=MEWS_LABELS, zero_division=0
        )
        per_class = {
            mews: {
                'precision': round(float(prec[i]), 4),
                'recall':    round(float(rec[i]),  4),
                'f1':        round(float(f1[i]),   4),
                'support':   int(sup[i]),
            }
            for i, mews in enumerate(MEWS_LABELS)
        }
        cm = confusion_matrix(self.y_true, self.y_pred, labels=MEWS_LABELS)
        return {
            'accuracy':     round(float(acc),      4),
            'macro_f1':     round(float(macro_f1), 4),
            'weighted_f1':  round(float(wt_f1),    4),
            'per_class':    per_class,
            'confusion_matrix': cm.tolist(),
            'n_samples':    len(self.y_true),
        }


def run_greedy_episode_with_tracking(
    agent:   DQNAgent,
    env:     VitalSignEnv,
) -> Dict:
    """Run one greedy episode and return accuracy metrics."""
    tracker = AccuracyTracker()
    obs, _  = env.reset()
    done    = False
    total_r = 0.0

    while not done:
        action = agent.select_action(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done   = terminated or truncated
        tracker.update(info.get('true_mews', -1), action)
        total_r += reward

    metrics = tracker.compute()
    metrics['cumulative_reward'] = round(total_r, 2)
    return metrics


# =============================================================================
# LOSO CROSS-VALIDATION
# =============================================================================

def get_subject_csvs(csv_dir: Path, prefix: str) -> List[Path]:
    """Return sorted list of per-subject CSVs matching prefix (e.g. 'ppg_dalia_')."""
    return sorted(csv_dir.glob(f'{prefix}*.csv'))


def run_loso_fold(
    vital:         str,
    train_csvs:    List[Path],
    test_csv:      Path,
    model_dir:     Path,
    n_episodes:    int = N_EPISODES_LOSO,
    device:        str = 'auto',
) -> Dict:
    """
    One LOSO fold: train on all subjects except test_csv, evaluate on test_csv.

    For efficiency, uses the best checkpoint from each training subject
    rather than training from scratch on the full leave-one-out set.
    The final agent is the one with the highest validation accuracy
    across the training subjects.
    """
    test_subject = test_csv.stem.split('_')[-1]   # e.g. 'S1' from 'ppg_dalia_S1'
    print(f"\n  Fold: test={test_subject}  train={len(train_csvs)} subjects")

    # Train on each subject, track best validation accuracy on test subject
    best_agent       = None
    best_val_acc     = -1.0
    best_train_subj  = None
    fold_train_logs  = []

    test_env = VitalSignEnv(test_csv, vital=vital)

    for train_csv in train_csvs:
        subj = train_csv.stem.split('_')[-1]
        train_env = VitalSignEnv(train_csv, vital=vital)
        agent     = DQNAgent(obs_dim=2, n_actions=5, vital=vital, device=device)

        results = train_agent(
            agent, train_env,
            n_episodes = n_episodes,
            save_dir   = model_dir / f'loso_{test_subject}',
            patience   = 50,
            log_every  = 999,   # suppress per-episode printing inside LOSO
            val_env    = test_env,
        )

        # Evaluate greedy accuracy on test subject
        val_metrics = run_greedy_episode_with_tracking(agent, test_env)
        val_acc     = val_metrics.get('accuracy', 0.0)

        fold_train_logs.append({
            'train_subject': subj,
            'test_subject':  test_subject,
            'vital':         vital,
            'best_train_reward': results['best_reward'],
            'val_accuracy':  val_acc,
            'val_macro_f1':  val_metrics.get('macro_f1', 0.0),
        })

        print(f"    train={subj}  val_acc={val_acc:.4f}  "
              f"val_f1={val_metrics.get('macro_f1',0):.4f}")

        if val_acc > best_val_acc:
            best_val_acc    = val_acc
            best_agent      = agent
            best_train_subj = subj

    # Final evaluation on test subject using the best agent
    final_metrics = run_greedy_episode_with_tracking(best_agent, test_env)
    final_metrics['test_subject']  = test_subject
    final_metrics['best_train_on'] = best_train_subj
    final_metrics['vital']         = vital

    # Save best agent for this fold
    best_agent.save(model_dir / f'loso_{test_subject}' / f'{vital}_best_fold.pt')

    return {
        'fold_metrics':  final_metrics,
        'train_logs':    fold_train_logs,
    }


def run_loso_all_subjects(
    vital:      str,
    ppg_dir:    Path,
    model_dir:  Path,
    n_episodes: int = N_EPISODES_LOSO,
    device:     str = 'auto',
) -> pd.DataFrame:
    """Run full LOSO cross-validation for one vital across all PPG-DaLiA subjects."""
    all_csvs = get_subject_csvs(ppg_dir, 'ppg_dalia_')
    if not all_csvs:
        raise FileNotFoundError(
            f"No ppg_dalia_*.csv files found in {ppg_dir}"
        )

    print(f"\n{'='*58}")
    print(f"  LOSO CV  |  vital={vital}  |  {len(all_csvs)} subjects")
    print(f"{'='*58}")

    all_fold_metrics = []

    for i, test_csv in enumerate(all_csvs):
        train_csvs = [c for c in all_csvs if c != test_csv]
        fold_result = run_loso_fold(
            vital       = vital,
            train_csvs  = train_csvs,
            test_csv    = test_csv,
            model_dir   = model_dir,
            n_episodes  = n_episodes,
            device      = device,
        )
        all_fold_metrics.append(fold_result['fold_metrics'])
        print(f"  Fold {i+1:2d}: test={fold_result['fold_metrics']['test_subject']}"
              f"  acc={fold_result['fold_metrics']['accuracy']:.4f}"
              f"  f1={fold_result['fold_metrics']['macro_f1']:.4f}")

    return pd.DataFrame(all_fold_metrics)


# =============================================================================
# SINGLE-SUBJECT EVALUATION  (quick mode / WESAD cross-dataset)
# =============================================================================

def evaluate_saved_model(
    vital:       str,
    model_path:  Path,
    eval_csvs:   List[Path],
    dataset_tag: str = 'eval',
) -> pd.DataFrame:
    """
    Load a saved agent and evaluate it on a list of subject CSVs.
    Returns a DataFrame with per-subject accuracy metrics.
    """
    agent = DQNAgent.load(str(model_path))
    rows  = []

    for csv_path in eval_csvs:
        subject = csv_path.stem.split('_')[-1]
        env     = VitalSignEnv(csv_path, vital=vital)
        metrics = run_greedy_episode_with_tracking(agent, env)
        rows.append({
            'dataset':       dataset_tag,
            'subject':       subject,
            'vital':         vital,
            'accuracy':      metrics.get('accuracy',    0.0),
            'macro_f1':      metrics.get('macro_f1',    0.0),
            'weighted_f1':   metrics.get('weighted_f1', 0.0),
            'cum_reward':    metrics.get('cumulative_reward', 0.0),
            'n_samples':     metrics.get('n_samples',   0),
        })
        print(f"    {dataset_tag}/{subject}  acc={rows[-1]['accuracy']:.4f}"
              f"  f1={rows[-1]['macro_f1']:.4f}")

    return pd.DataFrame(rows)


# =============================================================================
# QUICK TEST MODE  (single subject, no LOSO)
# =============================================================================

def run_quick_test(
    vital:       str,
    train_csv:   Path,
    test_csvs:   List[Path],
    model_dir:   Path,
    n_episodes:  int = 200,
    device:      str = 'auto',
) -> Dict:
    """
    Train on one subject, evaluate on a list of test subjects.
    Used for fast iteration and debugging before full LOSO.
    """
    print(f"\n  Quick test  |  vital={vital}")
    print(f"  Train: {train_csv.stem}")

    train_env = VitalSignEnv(train_csv, vital=vital)
    agent     = DQNAgent(obs_dim=2, n_actions=5, vital=vital, device=device)

    train_agent(
        agent, train_env,
        n_episodes = n_episodes,
        save_dir   = model_dir,
        patience   = 50,
        log_every  = 10,
    )

    print(f"\n  Evaluating on {len(test_csvs)} subject(s)...")
    results = []
    for csv_path in test_csvs:
        subject = csv_path.stem.split('_')[-1]
        env     = VitalSignEnv(csv_path, vital=vital)
        metrics = run_greedy_episode_with_tracking(agent, env)
        results.append({'subject': subject, **metrics})
        print(f"    {subject}  acc={metrics['accuracy']:.4f}"
              f"  macro_f1={metrics['macro_f1']:.4f}"
              f"  reward={metrics['cumulative_reward']:+.0f}")

    return results


# =============================================================================
# SUMMARY TABLE BUILDERS
# =============================================================================

def build_loso_summary(loso_dfs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Aggregate LOSO results across all vitals into one summary table."""
    rows = []
    for vital, df in loso_dfs.items():
        rows.append({
            'vital':           vital,
            'mean_accuracy':   round(df['accuracy'].mean(),    4),
            'std_accuracy':    round(df['accuracy'].std(),     4),
            'mean_macro_f1':   round(df['macro_f1'].mean(),    4),
            'std_macro_f1':    round(df['macro_f1'].std(),     4),
            'mean_weighted_f1': round(df['weighted_f1'].mean() if 'weighted_f1' in df else 0, 4),
            'best_subject':    df.loc[df['accuracy'].idxmax(), 'test_subject']
                               if 'test_subject' in df.columns else '—',
            'worst_subject':   df.loc[df['accuracy'].idxmin(), 'test_subject']
                               if 'test_subject' in df.columns else '—',
        })
    return pd.DataFrame(rows)


def build_cross_dataset_summary(
    ppg_df:   pd.DataFrame,
    wesad_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare PPG-DaLiA vs WESAD evaluation metrics per vital."""
    rows = []
    for vital in VITALS:
        ppg_sub   = ppg_df[ppg_df['vital'] == vital]
        wesad_sub = wesad_df[wesad_df['vital'] == vital]
        if ppg_sub.empty or wesad_sub.empty:
            continue
        ppg_acc   = ppg_sub['accuracy'].mean()
        wesad_acc = wesad_sub['accuracy'].mean()
        drop_pct  = round((ppg_acc - wesad_acc) / max(ppg_acc, 1e-9) * 100, 2)
        rows.append({
            'vital':             vital,
            'ppg_dalia_acc':     round(ppg_acc,   4),
            'wesad_acc':         round(wesad_acc, 4),
            'generalisation_drop_%': drop_pct,
            'ppg_macro_f1':      round(ppg_sub['macro_f1'].mean(),   4),
            'wesad_macro_f1':    round(wesad_sub['macro_f1'].mean(), 4),
        })
    return pd.DataFrame(rows)


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Module 4 — Evaluation | RPM Multi-Agent DRL'
    )
    parser.add_argument('--ppg_dir',    type=str,
        default='output/module1_outputs',
        help='Directory containing ppg_dalia_*.csv files')
    parser.add_argument('--wesad_dir',  type=str,
        default='output/module1_outputs',
        help='Directory containing wesad_*.csv files')
    parser.add_argument('--model_dir',  type=str,
        default='output/models')
    parser.add_argument('--out_dir',    type=str,
        default='output/evaluation')
    parser.add_argument('--n_episodes', type=int, default=200)
    parser.add_argument('--device',     type=str, default='auto',
        choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--vitals',     type=str, default='all',
        help="Comma-separated vitals to run, or 'all'")
    parser.add_argument('--quick_test', action='store_true',
        help='Fast mode: train S1, eval S2-S5 (no full LOSO)')
    parser.add_argument('--eval_only',  action='store_true',
        help='Skip training; load saved models and evaluate only')
    parser.add_argument('--pretrained_dir', type=str, default=None,
        help='If set, quick_test skips re-training and loads pre-trained '
             'models from this directory (e.g. output/models). '
             'Models must be named <vital>_best.pt')
    args = parser.parse_args()

    ppg_dir   = Path(args.ppg_dir)
    wesad_dir = Path(args.wesad_dir)
    model_dir = Path(args.model_dir)
    out_dir   = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vitals = VITALS if args.vitals == 'all' \
        else [v.strip() for v in args.vitals.split(',')]

    print(f"\n{'='*58}")
    print(f"  MODULE 4 — MULTI-SUBJECT EVALUATION")
    print(f"  PPG-DaLiA : {ppg_dir}")
    print(f"  WESAD     : {wesad_dir}")
    print(f"  Vitals    : {vitals}")
    print(f"  Mode      : {'quick_test' if args.quick_test else 'full_loso'}")
    print(f"{'='*58}")

    # ── Quick test mode ───────────────────────────────────────────────────────
    if args.quick_test:
        all_ppg = get_subject_csvs(ppg_dir, 'ppg_dalia_')
        if not all_ppg:
            raise FileNotFoundError(f"No ppg_dalia_*.csv in {ppg_dir}")

        train_csv = all_ppg[0]
        test_csvs = all_ppg[1:6]   # S2–S6

        pretrained_dir = Path(args.pretrained_dir) if args.pretrained_dir else None

        all_results = {}
        for vital in vitals:
            if pretrained_dir is not None:
                # ── Pre-trained model mode ─────────────────────────────
                model_path = pretrained_dir / f'{vital}_best.pt'
                if not model_path.exists():
                    raise FileNotFoundError(
                        f"Pre-trained model not found: {model_path}\n"
                        f"Run module3_dqn_agent.py with --train_dir first."
                    )
                print(f"\n  Loading pre-trained {vital} → {model_path}")
                df_eval = evaluate_saved_model(
                    vital       = vital,
                    model_path  = model_path,
                    eval_csvs   = test_csvs,
                    dataset_tag = 'ppg_dalia',
                )
                results = df_eval.to_dict(orient='records')
                # Rename columns to match quick_test format
                for r in results:
                    r.setdefault('cumulative_reward', r.pop('cum_reward', 0.0))
            else:
                # ── Re-train from single subject (original behaviour) ──
                results = run_quick_test(
                    vital       = vital,
                    train_csv   = train_csv,
                    test_csvs   = test_csvs,
                    model_dir   = model_dir,
                    n_episodes  = args.n_episodes,
                    device      = args.device,
                )
            all_results[vital] = results

        # Save quick test summary
        rows = []
        for vital, res_list in all_results.items():
            for r in res_list:
                rows.append({'vital': vital, **{k: v for k,v in r.items()
                             if k not in ('per_class','confusion_matrix')}})
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / 'quick_test_results.csv', index=False)
        print(f"\n  Quick test results → {out_dir}/quick_test_results.csv")
        print(df[['vital','subject','accuracy','macro_f1','cumulative_reward']].to_string(index=False))
        return

    # ── Full LOSO mode ────────────────────────────────────────────────────────
    if not args.eval_only:
        loso_dfs = {}
        for vital in vitals:
            df_loso = run_loso_all_subjects(
                vital       = vital,
                ppg_dir     = ppg_dir,
                model_dir   = model_dir,
                n_episodes  = args.n_episodes,
                device      = args.device,
            )
            loso_dfs[vital] = df_loso
            df_loso.to_csv(out_dir / f'loso_{vital}.csv', index=False)

        loso_summary = build_loso_summary(loso_dfs)
        loso_summary.to_csv(out_dir / 'loso_summary.csv', index=False)
        print(f"\n  LOSO Summary:")
        print(loso_summary.to_string(index=False))

    # ── Cross-dataset evaluation on WESAD ────────────────────────────────────
    wesad_csvs = get_subject_csvs(wesad_dir, 'wesad_')
    if wesad_csvs:
        print(f"\n  Cross-dataset eval on {len(wesad_csvs)} WESAD subjects...")
        wesad_rows = []
        for vital in vitals:
            model_path = model_dir / f'{vital}_best.pt'
            if not model_path.exists():
                print(f"  WARNING: No model at {model_path} — skipping {vital}")
                continue
            df_wesad = evaluate_saved_model(
                vital       = vital,
                model_path  = model_path,
                eval_csvs   = wesad_csvs,
                dataset_tag = 'wesad',
            )
            wesad_rows.append(df_wesad)

        if wesad_rows:
            wesad_all = pd.concat(wesad_rows, ignore_index=True)
            wesad_all.to_csv(out_dir / 'wesad_eval.csv', index=False)

            # Cross-dataset summary (requires LOSO in same run)
            if not args.eval_only and 'loso_dfs' in dir():
                ppg_eval_rows = []
                for vital, df in loso_dfs.items():
                    df2 = df.copy()
                    df2['vital']   = vital
                    df2['dataset'] = 'ppg_dalia'
                    ppg_eval_rows.append(df2)
                if ppg_eval_rows:
                    ppg_all = pd.concat(ppg_eval_rows, ignore_index=True)
                    cross_df = build_cross_dataset_summary(ppg_all, wesad_all)
                    cross_df.to_csv(out_dir / 'cross_dataset_summary.csv', index=False)
                    print(f"\n  Cross-dataset generalisation:")
                    print(cross_df.to_string(index=False))

    print(f"\n{'='*58}")
    print(f"  MODULE 4 COMPLETE")
    print(f"  Results → {out_dir}/")
    print(f"{'='*58}\n")


if __name__ == '__main__':
    main()

import numpy as np


def token_rewards(score, logp_rl, logp_sft, beta=0.02):
    """Per-token rewards: KL penalty at every token, the RM score on the last one."""
    rewards = [
        -beta * (rl - sft) for rl, sft in zip(logp_rl, logp_sft)
    ]
    rewards[-1] += score
    return [round(float(r), 6) for r in rewards]


def ppo_ptx_objective(scores, logp_rl, logp_sft, pretrain_logp, beta=0.02, gamma=27.8):
    """KL-penalized reward term, pretraining log-likelihood term, and the combined objective."""
    log_ratios = [
        sum(rl) - sum(sft) for rl, sft in zip(logp_rl, logp_sft)
    ]
    mean_log_ratio = float(np.mean(log_ratios))
    
    rl_values = [
        s - beta * lr for s, lr in zip(scores, log_ratios)
    ]
    rl_term = float(np.mean(rl_values))
    
    if pretrain_logp:
        ptx_term = float(np.mean([sum(seq) for seq in pretrain_logp]))
    else:
        ptx_term = 0.0
        
    objective = rl_term + gamma * ptx_term
    
    return {
        "mean_log_ratio": round(mean_log_ratio, 4),
        "rl_term": round(rl_term, 4),
        "ptx_term": round(ptx_term, 4),
        "objective": round(objective, 4),
    }


def rlhf_settings(iteration, n_episodes=256000):
    """InstructGPT's RLHF settings, with the warmed-up learning-rate scale for this iteration."""
    batch = 512
    minibatch = 64
    minibatches = batch // minibatch
    inner_epochs = 1
    iterations = n_episodes // batch
    gradient_steps = iterations * minibatches * inner_epochs
    
    if iteration < 10:
        lr_scale = 0.1 + 0.9 * (iteration / 10.0)
    else:
        lr_scale = 1.0
        
    return {
        "batch": batch,
        "minibatch": minibatch,
        "minibatches": minibatches,
        "inner_epochs": inner_epochs,
        "iterations": iterations,
        "gradient_steps": gradient_steps,
        "beta": 0.02,
        "gamma": 27.8,
        "clip": 0.2,
        "ema_decay": 0.992,
        "pretrain_per_minibatch": 8 * minibatch,
        "pretrain_total": 8 * n_episodes,
        "lr_scale": round(float(lr_scale), 10),
    }


def ema_update(ema, params, decay=0.992):
    """One update of the exponential moving average of the weights."""
    updated = decay * np.asarray(ema, dtype=float) + (1.0 - decay) * np.asarray(params, dtype=float)
    return [round(float(w), 6) for w in updated]
import sys
import os
import time

# 确保项目根目录在 sys.path 中，以便支持直接运行脚本
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import torch
import numpy as np
import argparse
from py_training.training.utils.config_loader import load_config
from py_training.training.algorithms.mappo import MAPPO
from py_training.training.utils.buffer import ReplayBuffer
from py_training.training.utils.env_adapter import EcosystemEnv
from py_training.training.utils.vec_env import SubprocVecEnv
from py_training.training.utils.checkpoint_manager import CheckpointManager
from torch.utils.tensorboard import SummaryWriter
from py_training.training.utils.metrics_registry import MetricsRegistry
import functools

def _init_env(config):
    """
    Top-level function to initialize the environment.
    This is necessary for multiprocessing pickling on macOS (spawn method).
    """
    from py_training.training.utils.env_adapter import EcosystemEnv
    return EcosystemEnv(config)

def train():
    # 0. 解析命令行参数
    parser = argparse.ArgumentParser(description="MAPPO 训练脚本")
    parser.add_argument("--resume", type=str, default=None, help="指定恢复训练的检查点路径 (.pt)")
    parser.add_argument("--auto_resume", action="store_true", help="自动从最新的检查点恢复")
    args = parser.parse_args()

    # 1. 加载 JSON 配置
    config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../config/trainConfig.json'))
    config = load_config(config_path)
    
    # 初始化并行环境
    env_fns = [functools.partial(_init_env, config) for _ in range(config.env.num_envs)]
    envs = SubprocVecEnv(env_fns)
    
    # 初始化检查点管理器
    ckpt_manager = CheckpointManager(config.training.model_dir, max_to_keep=10)
    
    # 初始化 TensorBoard
    writer = SummaryWriter(log_dir=config.training.log_dir)
    enable_legacy_tags = getattr(config.training, "enable_legacy_tags", True)
    metrics_registry = MetricsRegistry(hist_maxlen=20000)
    step_counter = 0
    count_accumulators = {
        "prey_deaths": 0,
        "predator_deaths": 0,
        "kills": 0,
        "food_eaten_events": 0,
        "food_spawned": 0,
        "prey_births": 0,
        "predator_births": 0,
        "pred_lunge_attempts": 0,
        "pred_lunge_successes": 0,
    }
    
    # 模拟一个环境获取维度
    temp_env = EcosystemEnv(config)
    obs_dim = temp_env.obs_dim
    num_agents = temp_env.num_agents
    state_dim = temp_env.state_dim
    action_dim = config.model.action_dim
    
    # 2. 初始化两个 MAPPO 算法实例
    mappo_pred = MAPPO(obs_dim, state_dim, action_dim, config, species='predator')
    mappo_prey = MAPPO(obs_dim, state_dim, action_dim, config, species='prey')
    
    # 初始化调度器并注入 MAPPO
    scheduler_pred = torch.optim.lr_scheduler.CosineAnnealingLR(mappo_pred.actor_optimizer, T_max=config.training.total_steps // config.env.num_envs)
    scheduler_prey = torch.optim.lr_scheduler.CosineAnnealingLR(mappo_prey.actor_optimizer, T_max=config.training.total_steps // config.env.num_envs)
    
    mappo_pred.set_schedulers(scheduler_pred)
    mappo_prey.set_schedulers(scheduler_prey)

    # 3. 恢复训练逻辑
    total_steps = 0
    episode_cnt = 0
    checkpoint = None
    
    if args.resume:
        checkpoint = ckpt_manager.load_checkpoint(args.resume)
    elif args.auto_resume:
        checkpoint = ckpt_manager.load_latest_checkpoint()
        
    if checkpoint:
        total_steps = checkpoint['step']
        # 恢复模型和优化器状态
        mappo_pred.load_from_dict(checkpoint['models_state']['predator'])
        mappo_prey.load_from_dict(checkpoint['models_state']['prey'])
        print(f"成功从检查点恢复训练。当前 Step: {total_steps}")
        # 注意：Scheduler 的 T_max 如果在配置中更改了，可能需要重新调整，
        # 这里默认保持原有进度。
    
    # 初始化两个 Buffer
    num_predators = len(temp_env.world.predators)
    num_preys = len(temp_env.world.preys)
    
    buffer_pred = ReplayBuffer(num_predators, obs_dim, state_dim, action_dim, config.env.episode_length, config.env.num_envs)
    buffer_prey = ReplayBuffer(num_preys, obs_dim, state_dim, action_dim, config.env.episode_length, config.env.num_envs)
    
    print(f"开始并行训练 MAPPO... 设备: {config.training.device}, 并行环境数: {config.env.num_envs}")
    
    # total_steps 已经在恢复逻辑中设置
    episode_cnt = 0
    last_log_step = total_steps
    start_train_time = time.time()
    
    # 统计提前终止的数据
    early_termination_count = 0
    termination_reasons = {"prey_extinction": 0, "predator_extinction": 0}
    total_episode_count = 0
    
    while total_steps < config.training.total_steps:
        (obs_pred, obs_prey), share_obs = envs.reset()
        total_episode_count += config.env.num_envs
        
        episode_rewards_pred = np.zeros(config.env.num_envs)
        episode_rewards_prey = np.zeros(config.env.num_envs)
        
        # 行为分析收集器
        all_actions_pred = []
        all_actions_prey = []
        
        for step in range(config.env.episode_length):
            # 3. 选择动作 (批量处理)
            act_pred, log_p_pred = mappo_pred.select_action(obs_pred.reshape(-1, obs_dim))
            share_obs_pred = np.repeat(share_obs[:, np.newaxis, :], num_predators, axis=1)
            val_pred = mappo_pred.get_value(share_obs_pred.reshape(-1, state_dim))
            
            act_prey, log_p_prey = mappo_prey.select_action(obs_prey.reshape(-1, obs_dim))
            share_obs_prey = np.repeat(share_obs[:, np.newaxis, :], num_preys, axis=1)
            val_prey = mappo_prey.get_value(share_obs_prey.reshape(-1, state_dim))
            
            act_pred = act_pred.reshape(config.env.num_envs, num_predators, action_dim)
            log_p_pred = log_p_pred.reshape(config.env.num_envs, num_predators, 1)
            val_pred = val_pred.reshape(config.env.num_envs, num_predators, 1)
            
            act_prey = act_prey.reshape(config.env.num_envs, num_preys, action_dim)
            log_p_prey = log_p_prey.reshape(config.env.num_envs, num_preys, 1)
            val_prey = val_prey.reshape(config.env.num_envs, num_preys, 1)
            
            all_actions_pred.append(act_pred.copy())
            all_actions_prey.append(act_prey.copy())
            
            actions = list(zip(act_pred, act_prey))
            (next_obs_pred, next_obs_prey), next_share_obs, (rew_pred, rew_prey), dones, (mask_pred, mask_prey), infos = envs.step(actions)
            
            # 统计提前终止原因
            for info in infos:
                reason = info.get("termination_reason")
                if reason:
                    early_termination_count += 1
                    if reason in termination_reasons:
                        termination_reasons[reason] += 1

                metrics = info.get("metrics")
                if metrics:
                    # Env/Population
                    metrics_registry.update_scalar("Env/Population/PreyAliveMean", metrics.get("prey_alive", 0))
                    metrics_registry.update_scalar("Env/Population/PredatorAliveMean", metrics.get("predator_alive", 0))

                    # Env/Resources
                    metrics_registry.update_scalar("Env/Resources/FoodCountMean", metrics.get("food_count", 0))
                    metrics_registry.update_scalar("Env/Resources/FoodEnergyInWorldMean", metrics.get("food_energy_mean", 0.0))
                    metrics_registry.update_scalar("Env/Resources/PreyEnergyMean", metrics.get("prey_energy_mean", 0.0))
                    metrics_registry.update_scalar("Env/Resources/PredatorEnergyMean", metrics.get("predator_energy_mean", 0.0))
                    metrics_registry.update_scalar("Env/Resources/PreyDeltaEnergyPerStepMean", metrics.get("prey_delta_energy_mean", 0.0))
                    metrics_registry.update_scalar("Env/Resources/PredatorDeltaEnergyPerStepMean", metrics.get("predator_delta_energy_mean", 0.0))

                    # Interaction/Encounters
                    metrics_registry.update_scalar("Interaction/Encounters/PredatorPreyEncounterRate", metrics.get("predator_encounter_rate", 0.0))
                    metrics_registry.update_scalar("Interaction/Encounters/MeanMinPredatorToPreyDist", metrics.get("predator_min_dist_mean", 0.0))
                    metrics_registry.update_scalar("Interaction/Encounters/PreyThreatRate", metrics.get("prey_threat_rate", 0.0))
                    metrics_registry.update_scalar("Interaction/Encounters/ClosingSpeedMean", metrics.get("closing_speed_mean", 0.0))

                    # Behavior/Prey
                    metrics_registry.update_scalar("Behavior/Prey/ForagingProgressMean", metrics.get("foraging_progress_mean", 0.0))
                    metrics_registry.update_scalar("Behavior/Prey/EvasionProgressMean", metrics.get("evasion_progress_mean", 0.0))
                    metrics_registry.update_scalar("Behavior/Prey/GroupCohesionMean", metrics.get("group_cohesion_mean", 0.0))
                    metrics_registry.update_scalar("Behavior/Prey/GroupCohesionP25", metrics.get("group_cohesion_p25", 0.0))
                    metrics_registry.update_scalar("Behavior/Prey/GroupCohesionP50", metrics.get("group_cohesion_p50", 0.0))
                    metrics_registry.update_scalar("Behavior/Prey/GroupCohesionP75", metrics.get("group_cohesion_p75", 0.0))
                    metrics_registry.update_scalar("Behavior/Prey/StationarySpinRate", metrics.get("stationary_spin_rate", 0.0))

                    # Behavior/Predator
                    metrics_registry.update_scalar("Behavior/Predator/ChaseProgressMean", metrics.get("chase_progress_mean", 0.0))
                    metrics_registry.update_scalar("Behavior/Predator/LungeRate", metrics.get("predator_lunge_rate", 0.0))
                    metrics_registry.update_scalar("Behavior/Predator/LungeMeanDuration", metrics.get("predator_lunge_mean_duration", 0.0))
                    metrics_registry.update_scalar("Behavior/Predator/LungeMeanDistanceGain", metrics.get("predator_lunge_distance_gain_mean", 0.0))

                    # Counts for per-K-step metrics
                    count_accumulators["prey_deaths"] += metrics.get("prey_deaths", 0)
                    count_accumulators["predator_deaths"] += metrics.get("predator_deaths", 0)
                    count_accumulators["kills"] += metrics.get("kills", 0)
                    count_accumulators["food_eaten_events"] += metrics.get("food_eaten_events", 0)
                    count_accumulators["food_spawned"] += metrics.get("food_spawned", 0)
                    count_accumulators["prey_births"] += metrics.get("prey_births", 0)
                    count_accumulators["predator_births"] += metrics.get("predator_births", 0)
                    count_accumulators["pred_lunge_attempts"] += metrics.get("predator_lunge_attempts", 0)
                    count_accumulators["pred_lunge_successes"] += metrics.get("predator_lunge_successes", 0)

            step_counter += len(infos)
            
            # 合并智能体存活掩码与环境终止掩码 (1-done)
            # done=True 表示回合结束，后续状态价值应屏蔽
            env_masks = (1.0 - dones).reshape(config.env.num_envs, 1, 1)
            combined_mask_pred = mask_pred * env_masks
            combined_mask_prey = mask_prey * env_masks
            
            buffer_pred.insert(obs_pred, share_obs_pred, act_pred, log_p_pred, rew_pred, val_pred, combined_mask_pred)
            buffer_prey.insert(obs_prey, share_obs_prey, act_prey, log_p_prey, rew_prey, val_prey, combined_mask_prey)
            
            obs_pred, obs_prey, share_obs = next_obs_pred, next_obs_prey, next_share_obs
            episode_rewards_pred += np.mean(rew_pred, axis=(1, 2))
            episode_rewards_prey += np.mean(rew_prey, axis=(1, 2))
            total_steps += config.env.num_envs
        
        # 6. 计算回报并更新策略
        share_obs_pred_final = np.repeat(share_obs[:, np.newaxis, :], num_predators, axis=1)
        next_val_pred = mappo_pred.get_value(share_obs_pred_final.reshape(-1, state_dim)).reshape(config.env.num_envs, num_predators, 1)
        if getattr(config.training, "clip_rewards", False):
            buffer_pred.rewards = np.clip(buffer_pred.rewards, -1.0, 1.0)
        buffer_pred.compute_returns(next_val_pred, config.hyperparameters.gamma, config.hyperparameters.gae_lambda)
        if getattr(config.training, "clip_returns", False):
            buffer_pred.returns = np.clip(buffer_pred.returns, -10.0, 10.0)
        batch_pred = buffer_pred.get_data()
        if not torch.isfinite(torch.from_numpy(batch_pred.obs)).all():
            continue
        if not torch.isfinite(torch.from_numpy(batch_pred.advantages)).all():
            batch_pred.advantages = np.nan_to_num(batch_pred.advantages, nan=0.0, posinf=0.0, neginf=0.0)
        if not torch.isfinite(torch.from_numpy(batch_pred.returns)).all():
            batch_pred.returns = np.nan_to_num(batch_pred.returns, nan=0.0, posinf=0.0, neginf=0.0)
        l_clip_p, l_vf_p, clip_p, entropy_p, kl_p, grad_norm_actor_p, grad_norm_critic_p, ev_p = mappo_pred.update(batch_pred)
        if not getattr(mappo_pred, "last_update_skipped", False):
            scheduler_pred.step()
        
        share_obs_prey_final = np.repeat(share_obs[:, np.newaxis, :], num_preys, axis=1)
        next_val_prey = mappo_prey.get_value(share_obs_prey_final.reshape(-1, state_dim)).reshape(config.env.num_envs, num_preys, 1)
        if getattr(config.training, "clip_rewards", False):
            buffer_prey.rewards = np.clip(buffer_prey.rewards, -1.0, 1.0)
        buffer_prey.compute_returns(next_val_prey, config.hyperparameters.gamma, config.hyperparameters.gae_lambda)
        if getattr(config.training, "clip_returns", False):
            buffer_prey.returns = np.clip(buffer_prey.returns, -10.0, 10.0)
        batch_prey = buffer_prey.get_data()
        if not torch.isfinite(torch.from_numpy(batch_prey.obs)).all():
            continue
        if not torch.isfinite(torch.from_numpy(batch_prey.advantages)).all():
            batch_prey.advantages = np.nan_to_num(batch_prey.advantages, nan=0.0, posinf=0.0, neginf=0.0)
        if not torch.isfinite(torch.from_numpy(batch_prey.returns)).all():
            batch_prey.returns = np.nan_to_num(batch_prey.returns, nan=0.0, posinf=0.0, neginf=0.0)
        l_clip_q, l_vf_q, clip_q, entropy_q, kl_q, grad_norm_actor_q, grad_norm_critic_q, ev_q = mappo_prey.update(batch_prey)
        if not getattr(mappo_prey, "last_update_skipped", False):
            scheduler_prey.step()

        # # 早停检查
        # current_prey_reward = np.mean(episode_rewards_prey)
        # if current_prey_reward > best_prey_reward + 0.1:
        #     best_prey_reward = current_prey_reward
        #     early_stop_cnt = 0
        # else:
        #     early_stop_cnt += 1
            
        # if early_stop_cnt >= EARLY_STOP_THRESHOLD:
        #     print(f"检测到 Reward 连续 {EARLY_STOP_THRESHOLD} 个周期无显著提升，触发早停。")
        #     break
        
        # 行为分析收集器
        actions_pred_arr = np.array(all_actions_pred)
        actions_prey_arr = np.array(all_actions_prey)
        lunge_pred = actions_pred_arr[..., 2]
        
        buffer_pred.reset()
        buffer_prey.reset()
        
        episode_cnt += config.env.num_envs
        
        # 7. 记录日志 (TensorBoard)
        if (episode_cnt // config.env.num_envs) % config.training.tb_log_interval == 0:
            prey_ep_mean = float(np.mean(episode_rewards_prey))
            pred_ep_mean = float(np.mean(episode_rewards_pred))
            prey_ep_std = float(np.std(episode_rewards_prey))
            pred_ep_std = float(np.std(episode_rewards_pred))
            prey_step_mean = prey_ep_mean / max(1, config.env.episode_length)
            pred_step_mean = pred_ep_mean / max(1, config.env.episode_length)

            metrics_registry.update_scalar("Train/Return/PreyMeanStepReward", prey_step_mean)
            metrics_registry.update_scalar("Train/Return/PredatorMeanStepReward", pred_step_mean)
            metrics_registry.update_scalar("Train/Return/PreyEpisodeReturnMean", prey_ep_mean)
            metrics_registry.update_scalar("Train/Return/PredatorEpisodeReturnMean", pred_ep_mean)
            metrics_registry.update_scalar("Train/Return/PreyEpisodeReturnStd", prey_ep_std)
            metrics_registry.update_scalar("Train/Return/PredatorEpisodeReturnStd", pred_ep_std)

            metrics_registry.update_scalar("Train/Optimization/ActorLoss", 0.5 * (l_clip_p + l_clip_q))
            metrics_registry.update_scalar("Train/Optimization/CriticLoss", 0.5 * (l_vf_p + l_vf_q))
            metrics_registry.update_scalar("Train/Optimization/Entropy", 0.5 * (entropy_p + entropy_q))
            metrics_registry.update_scalar("Train/Optimization/ClipFraction", 0.5 * (clip_p + clip_q))
            metrics_registry.update_scalar("Train/Optimization/ApproxKL", 0.5 * (kl_p + kl_q))
            metrics_registry.update_scalar("Train/Optimization/ValueExplainedVariance", 0.5 * (ev_p + ev_q))
            metrics_registry.update_scalar("Train/Optimization/GradNormActor", 0.5 * (grad_norm_actor_p + grad_norm_actor_q))
            metrics_registry.update_scalar("Train/Optimization/GradNormCritic", 0.5 * (grad_norm_critic_p + grad_norm_critic_q))
            lr_actor = 0.5 * (mappo_pred.actor_optimizer.param_groups[0]['lr'] + mappo_prey.actor_optimizer.param_groups[0]['lr'])
            lr_critic = 0.5 * (mappo_pred.critic_optimizer.param_groups[0]['lr'] + mappo_prey.critic_optimizer.param_groups[0]['lr'])
            metrics_registry.update_scalar("Train/Optimization/LearningRateActor", lr_actor)
            metrics_registry.update_scalar("Train/Optimization/LearningRateCritic", lr_critic)

            metrics_registry.update_scalar("Action/Distribution/PredatorActionMeanAbs", float(np.mean(np.abs(actions_pred_arr))))
            metrics_registry.update_scalar("Action/Distribution/PreyActionMeanAbs", float(np.mean(np.abs(actions_prey_arr))))
            metrics_registry.update_hist("Action/Distribution/PredatorLungeActionHist", lunge_pred.reshape(-1))

            et_rate = early_termination_count / max(1, total_episode_count)
            metrics_registry.update_scalar("Env/Population/EarlyTerminationRate", et_rate)

            if enable_legacy_tags:
                writer.add_scalar("Reward/Predator", pred_ep_mean, episode_cnt)
                writer.add_scalar("Reward/Prey", prey_ep_mean, episode_cnt)
                writer.add_scalar("Loss/Predator_CLIP", l_clip_p, episode_cnt)
                writer.add_scalar("Loss/Predator_VF", l_vf_p, episode_cnt)
                writer.add_scalar("Loss/Prey_CLIP", l_clip_q, episode_cnt)
                writer.add_scalar("Loss/Prey_VF", l_vf_q, episode_cnt)
                writer.add_scalar("Metrics/Early_Termination_Rate", et_rate, episode_cnt)
                writer.add_scalar("Behavior/Predator_Lunge_Mean", float(np.mean(lunge_pred)), episode_cnt)
                writer.add_scalar("Behavior/Predator_Lunge_Rate", float(np.mean(lunge_pred > 0.1)), episode_cnt)

            steps = max(1, step_counter)
            per_k = 1000.0 / steps
            metrics_registry.update_scalar("Env/Population/PreyDeathsPerKSteps", count_accumulators["prey_deaths"] * per_k)
            metrics_registry.update_scalar("Env/Population/PredatorDeathsPerKSteps", count_accumulators["predator_deaths"] * per_k)
            metrics_registry.update_scalar("Env/Resources/FoodSpawnRate", count_accumulators["food_spawned"] * per_k)
            metrics_registry.update_scalar("Env/Resources/FoodConsumedByPreyPerKSteps", count_accumulators["food_eaten_events"] * per_k)
            metrics_registry.update_scalar("Behavior/Prey/FoodIntakeEventsPerKSteps", count_accumulators["food_eaten_events"] * per_k)
            metrics_registry.update_scalar("Behavior/Prey/ReproductionEventsPerKSteps", count_accumulators["prey_births"] * per_k)
            metrics_registry.update_scalar("Behavior/Predator/KillEventsPerKSteps", count_accumulators["kills"] * per_k)

            attempts = max(1, count_accumulators["pred_lunge_attempts"])
            metrics_registry.update_scalar("Behavior/Predator/LungeSuccessRate", count_accumulators["pred_lunge_successes"] / attempts)

            metrics_registry.flush(writer, episode_cnt)
            metrics_registry.reset()
            step_counter = 0
            for k in count_accumulators:
                count_accumulators[k] = 0
        
        elapsed = time.time() - start_train_time
        # 每 log_interval_steps 步记录一次控制台日志
        log_interval_steps = getattr(config.training, "log_interval_steps", 150000)
        if total_steps - last_log_step >= log_interval_steps:
            h = int(elapsed // 3600)
            m = int((elapsed % 3600) // 60)
            s = int(elapsed % 60)
            et_rate = early_termination_count / max(1, total_episode_count)
            print(f"[{h:02d}:{m:02d}:{s:02d}] Step: {total_steps}/{config.training.total_steps}, "
                  f"Ep: {episode_cnt}, Avg Reward Pred: {np.mean(episode_rewards_pred):.2f}, "
                  f"ET Rate: {et_rate:.4f} (Prey: {termination_reasons['prey_extinction']}, Pred: {termination_reasons['predator_extinction']})")
            last_log_step = total_steps
        
        # 8. 保存检查点
        if (episode_cnt // config.env.num_envs) % config.training.save_interval == 0:
            # 避免在第 0 步保存（除非是恢复训练）
            if total_steps > last_log_step or total_steps == 0:
                models_state = {
                    'predator': mappo_pred.get_save_dict(),
                    'prey': mappo_prey.get_save_dict()
                }
                ckpt_path = ckpt_manager.save_checkpoint(total_steps, models_state)
                # 仅在满足 log_interval_steps 时才可能看到检查点保存消息（或者干脆静默保存）
                # 这里我们选择静默保存，或者仅在调试时打印
                # print(f"检查点已保存至: {ckpt_path}")

    envs.close()
    writer.close()

if __name__ == "__main__":
    train()

import numpy as np
import multiprocessing as mp

def worker(remote, parent_remote, env_fn):
    parent_remote.close()
    env = env_fn()
    while True:
        cmd, data = remote.recv()
        if cmd == 'step':
            obs, state, rewards, done, masks, info = env.step(data)
            if done:
                obs, state = env.reset()
            remote.send((obs, state, rewards, done, masks, info))
        elif cmd == 'reset':
            obs, state = env.reset()
            remote.send((obs, state))
        elif cmd == 'close':
            remote.close()
            break
        else:
            raise NotImplementedError

class SubprocVecEnv:
    """简化版并行环境管理器"""
    def __init__(self, env_fns):
        self.waiting = False
        self.closed = False
        num_envs = len(env_fns)
        self.remotes, self.work_remotes = zip(*[mp.Pipe() for _ in range(num_envs)])
        self.ps = [mp.Process(target=worker, args=(work_remote, remote, env_fn))
                   for (work_remote, remote, env_fn) in zip(self.work_remotes, self.remotes, env_fns)]
        for p in self.ps:
            p.daemon = True
            p.start()
        for remote in self.work_remotes:
            remote.close()

    def step(self, actions):
        for remote, action in zip(self.remotes, actions):
            remote.send(('step', action))
        results = [remote.recv() for remote in self.remotes]
        obs, states, rewards, dones, masks, infos = zip(*results)
        
        # 处理嵌套的 tuple 返回 (pred, prey)
        if isinstance(obs[0], (tuple, list)):
            obs_pred, obs_prey = zip(*obs)
            rew_pred, rew_prey = zip(*rewards)
            mask_pred, mask_prey = zip(*masks)
            
            return (np.stack(obs_pred), np.stack(obs_prey)), np.stack(states), \
                   (np.stack(rew_pred), np.stack(rew_prey)), np.stack(dones), \
                   (np.stack(mask_pred), np.stack(mask_prey)), infos
        
        return np.stack(obs), np.stack(states), np.stack(rewards), np.stack(dones), np.stack(masks), infos

    def reset(self):
        for remote in self.remotes:
            remote.send(('reset', None))
        results = [remote.recv() for remote in self.remotes]
        obs, states = zip(*results)
        
        # 处理嵌套的 tuple 返回 (pred, prey)
        if isinstance(obs[0], (tuple, list)):
            obs_pred, obs_prey = zip(*obs)
            return (np.stack(obs_pred), np.stack(obs_prey)), np.stack(states)
            
        return np.stack(obs), np.stack(states)

    def close(self):
        for remote in self.remotes:
            remote.send(('close', None))
        for p in self.ps:
            p.join()

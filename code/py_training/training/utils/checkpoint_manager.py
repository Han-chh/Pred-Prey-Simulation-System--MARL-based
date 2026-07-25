import os
import torch
import numpy as np
import random
import glob
import shutil
import re

class CheckpointManager:
    """
    检查点管理类：负责自动检测、版本管理、备份与 RNG 状态恢复
    """
    def __init__(self, checkpoint_dir, max_to_keep=5):
        self.checkpoint_dir = checkpoint_dir
        self.max_to_keep = max_to_keep
        if not os.path.exists(checkpoint_dir):
            os.makedirs(checkpoint_dir)

    def save_checkpoint(self, step, models_state, rng_state=None, is_best=False):
        """
        保存检查点，包含模型状态和 RNG 状态
        """
        # 1. 构造文件名 (版本化)
        filename = f"checkpoint_step_{step}.pt"
        path = os.path.join(self.checkpoint_dir, filename)
        
        # 2. 准备保存数据
        save_dict = {
            'step': step,
            'models_state': models_state, # 这里通常是一个包含多个模型 state_dict 的字典
        }
        
        # 保存 RNG 状态
        if rng_state is None:
            save_dict['rng_state'] = {
                'torch': torch.get_rng_state(),
                'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                'numpy': np.random.get_state(),
                'random': random.getstate()
            }
        else:
            save_dict['rng_state'] = rng_state

        # 3. 自动备份逻辑 (原子性写入)
        temp_path = path + ".tmp"
        try:
            torch.save(save_dict, temp_path)
            if os.path.exists(path):
                shutil.move(path, path + ".bak")
            shutil.move(temp_path, path)
        except Exception as e:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise e

        # 4. 如果是最佳模型，额外保存一份
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, "model_best.pt")
            shutil.copyfile(path, best_path)

        # 5. 清理旧的检查点
        self._cleanup_old_checkpoints()
        
        return path

    def load_latest_checkpoint(self):
        """
        自动检测并加载最新的检查点
        """
        ckpt_files = glob.glob(os.path.join(self.checkpoint_dir, "checkpoint_step_*.pt"))
        if not ckpt_files:
            return None
        
        # 按 step 数字排序
        def extract_step(f):
            match = re.search(r'checkpoint_step_(\d+)\.pt', f)
            return int(match.group(1)) if match else -1
            
        latest_ckpt = max(ckpt_files, key=extract_step)
        return self.load_checkpoint(latest_ckpt)

    def load_checkpoint(self, path):
        """
        加载指定路径的检查点并恢复 RNG 状态
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint file not found: {path}")
            
        checkpoint = torch.load(path, map_location='cpu', weights_only=False) # 先加载到 CPU
        
        # 恢复 RNG 状态
        if 'rng_state' in checkpoint:
            rng = checkpoint['rng_state']
            torch.set_rng_state(rng['torch'])
            if torch.cuda.is_available() and rng['torch_cuda'] is not None:
                torch.cuda.set_rng_state_all(rng['torch_cuda'])
            np.random.set_state(rng['numpy'])
            random.setstate(rng['random'])
            
        return checkpoint

    def _cleanup_old_checkpoints(self):
        """
        清理多余的检查点，只保留最近的 max_to_keep 个
        """
        ckpt_files = glob.glob(os.path.join(self.checkpoint_dir, "checkpoint_step_*.pt"))
        if len(ckpt_files) <= self.max_to_keep:
            return
            
        def extract_step(f):
            match = re.search(r'checkpoint_step_(\d+)\.pt', f)
            return int(match.group(1)) if match else -1
            
        sorted_ckpts = sorted(ckpt_files, key=extract_step)
        to_delete = sorted_ckpts[:-self.max_to_keep]
        
        for f in to_delete:
            os.remove(f)
            # 同时删除对应的 .bak 文件（如果存在）
            bak_file = f + ".bak"
            if os.path.exists(bak_file):
                os.remove(bak_file)

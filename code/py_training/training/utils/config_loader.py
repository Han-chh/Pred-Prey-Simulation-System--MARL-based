import json
import os
import torch

class Config:
    def __init__(self, config_dict):
        for key, value in config_dict.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)
    
    def to_dict(self):
        res = {}
        for key, value in self.__dict__.items():
            if isinstance(value, Config):
                res[key] = value.to_dict()
            else:
                res[key] = value
        return res

def load_config(path, override_path=None):
    """
    加载并验证 JSON 配置文件，支持继承和覆盖机制。
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"基础配置文件未找到: {path}")
    
    with open(path, 'r') as f:
        config_dict = json.load(f)
    
    if override_path and os.path.exists(override_path):
        with open(override_path, 'r') as f:
            override_dict = json.load(f)
        # 深度合并字典
        _deep_update(config_dict, override_dict)
    
    # 自动设置设备
    if torch.backends.mps.is_available():
        config_dict['training']['device'] = 'mps'
    elif torch.cuda.is_available():
        config_dict['training']['device'] = 'cuda'
    else:
        config_dict['training']['device'] = 'cpu'
        
    # 参数验证
    _validate_config(config_dict)
    
    return Config(config_dict)

def _deep_update(base, override):
    for k, v in override.items():
        if isinstance(v, dict) and k in base and isinstance(base[k], dict):
            _deep_update(base[k], v)
        else:
            base[k] = v

def _validate_config(c):
    # 验证关键参数是否存在且合理
    required = [
        ('hyperparameters', 'actor_lr'),
        ('hyperparameters', 'gamma'),
        ('hyperparameters', 'clip_param'),
        ('env', 'episode_length')
    ]
    for section, key in required:
        if section not in c or key not in c[section]:
            raise ValueError(f"配置错误: 缺少必要参数 {section}.{key}")
    
    if not (0 < c['hyperparameters']['gamma'] <= 1.0):
        raise ValueError("gamma 必须在 (0, 1] 之间")
    if not (0 < c['hyperparameters']['clip_param'] < 1.0):
        raise ValueError("clip_param 必须在 (0, 1) 之间")

if __name__ == "__main__":
    # 测试加载
    cfg = load_config('config/trainConfig.json')
    print(f"Loaded config version: {cfg.version}")
    print(f"Device: {cfg.training.device}")

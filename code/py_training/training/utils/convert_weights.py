import torch
import json
import os
import numpy as np

def convert_to_json(checkpoint_path, output_dir):
    """
    将 PyTorch .pt 检查点转换为人类可读的 JSON 权重文件
    支持单角色检查点和 joint CheckpointManager 检查点
    """
    if not os.path.exists(checkpoint_path):
        print(f"错误: 找不到文件 {checkpoint_path}")
        return

    print(f"正在分析检查点: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    # 自动识别结构
    to_convert = []
    
    # 情况 A: CheckpointManager 联合保存
    if 'models_state' in checkpoint:
        print("检测到联合检查点结构 (Joint Checkpoint)")
        for species in ['predator', 'prey']:
            if species in checkpoint['models_state']:
                state = checkpoint['models_state'][species]
                if 'actor_state_dict' in state:
                    to_convert.append({
                        'type': species,
                        'state_dict': state['actor_state_dict'],
                        'output': os.path.join(output_dir, f"{species}_weights.json")
                    })
    
    # 情况 B: 单独的物种保存 (mappo.save_model)
    elif 'actor_state_dict' in checkpoint:
        print("检测到单一模型检查点结构 (Single Actor)")
        # 尝试从文件名猜测物种
        species = 'predator' if 'predator' in checkpoint_path.lower() else 'prey'
        to_convert.append({
            'type': species,
            'state_dict': checkpoint['actor_state_dict'],
            'output': os.path.join(output_dir, f"{species}_weights.json")
        })

    if not to_convert:
        print("错误: 无法在检查点中找到 actor_state_dict")
        return

    for item in to_convert:
        weights = {}
        for key, value in item['state_dict'].items():
            # 转换为 FP32 列表以平衡精度和体积
            weights[key] = value.float().numpy().tolist()

        metadata = {
            "version": "1.1",
            "actor_type": item['type'],
            "source": os.path.basename(checkpoint_path),
            "timestamp": os.path.getmtime(checkpoint_path),
            "layers": list(weights.keys())
        }

        final_data = {
            "metadata": metadata,
            "weights": weights
        }

        with open(item['output'], 'w') as f:
            json.dump(final_data, f) # 压缩模式 (移除 indent)
        
        print(f"成功导出 {item['type']} -> {item['output']} ({len(weights)} 层)")

if __name__ == "__main__":
    checkpoint_dir = "py_training/training/checkpoints"
    output_dir = "js/weights"
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 优先转换最新的联合检查点
    latest_step_ckpt = "py_training/training/checkpoints/checkpoint_step_12000000.pt"
    if os.path.exists(latest_step_ckpt):
        convert_to_json(latest_step_ckpt, output_dir)
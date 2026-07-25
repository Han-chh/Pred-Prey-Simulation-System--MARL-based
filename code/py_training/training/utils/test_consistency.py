import torch
import json
import numpy as np
import os

def test_consistency(pt_path, json_path, species):
    print(f"\n--- 验证一致性: {species.upper()} ---")
    
    # 1. 加载 PyTorch 模型并执行推理
    checkpoint = torch.load(pt_path, map_location='cpu', weights_only=False)
    if 'models_state' in checkpoint:
        state_dict = checkpoint['models_state'][species]['actor_state_dict']
    else:
        state_dict = checkpoint['actor_state_dict']
        
    # 构造随机输入 (40 维)
    obs = np.random.randn(1, 40).astype(np.float32)
    obs_torch = torch.from_numpy(obs)
    
    # 模拟简单的 Python 推理 (仅针对 mu_head)
    def python_forward(x, sd):
        if species == 'predator':
            # fc1 -> relu -> fc2 -> relu -> mu_head
            x = torch.nn.functional.linear(x, sd['fc1.weight'], sd['fc1.bias']).clamp(min=0)
            x = torch.nn.functional.linear(x, sd['fc2.weight'], sd['fc2.bias']).clamp(min=0)
            mu = torch.nn.functional.linear(x, sd['mu_head.weight'], sd['mu_head.bias'])
            return mu.numpy()[0]
        else:
            # encoder.0 -> relu -> encoder.2 -> relu
            feat = torch.nn.functional.linear(x, sd['encoder.0.weight'], sd['encoder.0.bias']).clamp(min=0)
            feat = torch.nn.functional.linear(feat, sd['encoder.2.weight'], sd['encoder.2.bias']).clamp(min=0)
            
            gating = torch.nn.functional.linear(feat, sd['gating.weight'], sd['gating.bias'])
            alpha = torch.sigmoid(gating).numpy()[0, 0]
            
            f_mu = torch.nn.functional.linear(feat, sd['foraging_mu.weight'], sd['foraging_mu.bias']).numpy()[0]
            e_mu = torch.nn.functional.linear(feat, sd['escaping_mu.weight'], sd['escaping_mu.bias']).numpy()[0]
            
            return alpha * f_mu + (1 - alpha) * e_mu

    expected = python_forward(obs_torch, state_dict)

    # 2. 加载 JSON 权重并模拟 JS 推理
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    weights = data['weights']
    
    def js_linear(inp, name):
        w = np.array(weights[f"{name}.weight"])
        b = np.array(weights[f"{name}.bias"])
        return inp @ w.T + b

    def js_forward(o):
        if species == 'predator':
            # o is (1, 40), need to take [0] or handle batch
            x = o[0]
            x = np.maximum(0, js_linear(x, 'fc1'))
            x = np.maximum(0, js_linear(x, 'fc2'))
            return js_linear(x, 'mu_head')
        else:
            x = o[0]
            feat = np.maximum(0, js_linear(x, 'encoder.0'))
            feat = np.maximum(0, js_linear(feat, 'encoder.2'))
            alpha = 1 / (1 + np.exp(-js_linear(feat, 'gating')[0]))
            f_mu = js_linear(feat, 'foraging_mu')
            e_mu = js_linear(feat, 'escaping_mu')
            return alpha * f_mu + (1 - alpha) * e_mu

    actual = js_forward(obs)

    # 3. 对比结果
    diff = np.abs(expected - actual).max()
    print(f"最大绝对误差: {diff:.2e}")
    if diff < 1e-5:
        print("✅ 验证通过: 转换精度符合预期")
    else:
        print("❌ 验证失败: 存在较大偏差")

if __name__ == "__main__":
    pt_file = "py_training/training/checkpoints/checkpoint_step_3200000.pt"
    if os.path.exists(pt_file):
        test_consistency(pt_file, "js/weights/predator_weights.json", "predator")
        test_consistency(pt_file, "js/weights/prey_weights.json", "prey")
    else:
        print("找不到测试用的 .pt 文件")

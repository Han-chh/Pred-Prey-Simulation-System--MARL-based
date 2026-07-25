import torch
import os
import sys

# 确保能找到项目模块
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

from py_training.training.models.actor_critic import PredatorActor, PreyActor

def generate_dummy_checkpoints():
    cp_dir = "py_training/training/checkpoints"
    if not os.path.exists(cp_dir):
        os.makedirs(cp_dir)
        
    obs_dim = 40
    action_dim = 3
    
    # 1. Predator
    pred = PredatorActor(obs_dim, action_dim)
    torch.save({'actor_state_dict': pred.state_dict()}, f"{cp_dir}/predator_dummy.pt")
    print(f"Generated dummy: {cp_dir}/predator_dummy.pt")
    
    # 2. Prey
    prey = PreyActor(obs_dim, action_dim)
    torch.save({'actor_state_dict': prey.state_dict()}, f"{cp_dir}/prey_dummy.pt")
    print(f"Generated dummy: {cp_dir}/prey_dummy.pt")

if __name__ == "__main__":
    generate_dummy_checkpoints()

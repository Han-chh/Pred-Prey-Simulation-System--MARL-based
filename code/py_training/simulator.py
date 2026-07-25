import time
from py_training.world import World
from py_training.config import config

def run_simulation(max_steps=None):
    """运行模拟循环"""
    world = World()
    fps = config['world']['fps']
    dt = 1.0 / fps
    
    step = 0
    start_time = time.time()
    
    # 统计数据记录
    history = {
        'steps': [],
        'prey_count': [],
        'predator_count': []
    }

    print("=== 生态系统模拟器启动 ===")
    print(f"初始状态: Prey={len(world.preys)}, Predator={len(world.predators)}")
    
    try:
        while True:
            step += 1
            events = world.step(dt)
            
            # 记录日志
            if events:
                for event in events:
                    print(f"[Step {step}] {event}")
            
            # 实时统计
            prey_count = len(world.preys)
            pred_count = len(world.predators)
            
            # 每 60 步输出一次种群状态报告 (约每秒一次)
            if step % 60 == 0:
                print(f"[报告] Step {step}: Prey={prey_count}, Predator={pred_count}")
                history['steps'].append(step)
                history['prey_count'].append(prey_count)
                history['predator_count'].append(pred_count)

            # 终止条件 1: 物种灭绝
            if prey_count == 0 or pred_count == 0:
                print("\n=== 模拟终止: 物种灭绝 ===")
                if prey_count == 0:
                    print("原因: Prey 灭绝")
                if pred_count == 0:
                    print("原因: Predator 灭绝")
                break
            
            # 终止条件 2: 达到最大步数
            if max_steps and step >= max_steps:
                print(f"\n=== 模拟终止: 达到最大步数 {max_steps} ===")
                break
                
            # 控制模拟速度 (可选)
            # time.sleep(0.01)

    except KeyboardInterrupt:
        print("\n=== 模拟终止: 用户中断 ===")

    # 最终统计报告
    duration = time.time() - start_time
    print("\n" + "="*30)
    print("      最终统计报告")
    print("="*30)
    print(f"总计步数: {step}")
    print(f"运行时间: {duration:.2f} 秒")
    print(f"最终 Prey 数量: {len(world.preys)}")
    print(f"最终 Predator 数量: {len(world.predators)}")
    print("="*30)
    
    return history

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="生态系统模拟器")
    maximum_steps = 500
    parser.add_argument("--steps", type=int, default=maximum_steps, help="最大模拟步数")
    args = parser.parse_args()
    
    run_simulation(max_steps=args.steps)

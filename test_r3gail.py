"""
R3GAIL 单元测试脚本
用于验证 R3GAIL 实现的正确性
"""

import torch
import numpy as np
from gail_airl_ppo.algo.r3gail import R3GAIL
from gail_airl_ppo.buffer import SerializedBuffer


def test_gradient_penalty():
    """测试梯度惩罚函数的正确性"""
    print("=" * 50)
    print("测试 1: 梯度惩罚函数")
    print("=" * 50)
    
    # 创建测试数据
    batch_size = 32
    data_dim = 10
    
    # 需要设置 requires_grad=True
    samples = torch.randn(batch_size, data_dim, requires_grad=True)
    critics = torch.randn(batch_size, 1)
    
    try:
        penalty = R3GAIL.ZeroCenteredGradientPenalty(samples, critics)
        print(f"✅ 梯度惩罚计算成功")
        print(f"   Penalty 值: {penalty.item():.4f}")
        print(f"   Penalty 形状: {penalty.shape}")
        assert penalty.dim() == 0, "梯度惩罚应该是标量"
        assert penalty.item() >= 0, "梯度惩罚应该非负"
        print(f"✅ 梯度惩罚值有效 (>= 0)")
    except Exception as e:
        print(f"❌ 梯度惩罚计算失败: {e}")
        return False
    
    print()
    return True


def test_r3gail_initialization():
    """测试 R3GAIL 初始化"""
    print("=" * 50)
    print("测试 2: R3GAIL 初始化")
    print("=" * 50)
    
    # 创建虚拟专家buffer
    state_shape = (4,)
    action_shape = (2,)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 创建专家数据buffer
    buffer_exp = SerializedBuffer(
        path='dummy_path',  # 实际不会用到
        device=device
    )
    
    # 手动填充一些数据
    buffer_exp.states = torch.randn(100, *state_shape).to(device)
    buffer_exp.actions = torch.randn(100, *action_shape).to(device)
    buffer_exp.rewards = torch.randn(100, 1).to(device)
    buffer_exp.dones = torch.zeros(100, 1).to(device)
    buffer_exp._n = 100
    buffer_exp._p = 0
    
    try:
        # 初始化 R3GAIL
        agent = R3GAIL(
            buffer_exp=buffer_exp,
            state_shape=state_shape,
            action_shape=action_shape,
            device=device,
            seed=0,
            gamma=0.995,
            rollout_length=2048,
            batch_size=64,
            grad_penalty_coefficient=10.0
        )
        
        print(f"✅ R3GAIL 初始化成功")
        print(f"   设备: {device}")
        print(f"   状态维度: {state_shape}")
        print(f"   动作维度: {action_shape}")
        print(f"   梯度惩罚系数: {agent.grad_penalty_coefficient}")
        print(f"   判别器参数数量: {sum(p.numel() for p in agent.disc.parameters())}")
        
    except Exception as e:
        print(f"❌ R3GAIL 初始化失败: {e}")
        return False
    
    print()
    return True


def test_discriminator_forward():
    """测试判别器前向传播"""
    print("=" * 50)
    print("测试 3: 判别器前向传播")
    print("=" * 50)
    
    state_shape = (4,)
    action_shape = (2,)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 创建虚拟buffer
    buffer_exp = SerializedBuffer(path='dummy', device=device)
    buffer_exp.states = torch.randn(100, *state_shape).to(device)
    buffer_exp.actions = torch.randn(100, *action_shape).to(device)
    buffer_exp.rewards = torch.randn(100, 1).to(device)
    buffer_exp.dones = torch.zeros(100, 1).to(device)
    buffer_exp._n = 100
    buffer_exp._p = 0
    
    agent = R3GAIL(
        buffer_exp=buffer_exp,
        state_shape=state_shape,
        action_shape=action_shape,
        device=device,
        seed=0
    )
    
    # 测试前向传播
    batch_size = 32
    states = torch.randn(batch_size, *state_shape).to(device)
    actions = torch.randn(batch_size, *action_shape).to(device)
    
    try:
        # 测试判别器输出
        logits = agent.disc(states, actions)
        print(f"✅ 判别器前向传播成功")
        print(f"   输入形状: states {states.shape}, actions {actions.shape}")
        print(f"   输出形状: {logits.shape}")
        assert logits.shape == (batch_size, 1), f"输出形状应该是 ({batch_size}, 1)"
        
        # 测试奖励计算
        rewards = agent.disc.calculate_reward(states, actions)
        print(f"✅ 奖励计算成功")
        print(f"   奖励形状: {rewards.shape}")
        print(f"   奖励范围: [{rewards.min().item():.4f}, {rewards.max().item():.4f}]")
        
    except Exception as e:
        print(f"❌ 判别器测试失败: {e}")
        return False
    
    print()
    return True


def test_gradient_flow():
    """测试梯度流是否正确"""
    print("=" * 50)
    print("测试 4: 梯度流验证")
    print("=" * 50)
    
    state_shape = (4,)
    action_shape = (2,)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 创建虚拟buffer
    buffer_exp = SerializedBuffer(path='dummy', device=device)
    buffer_exp.states = torch.randn(100, *state_shape).to(device)
    buffer_exp.actions = torch.randn(100, *action_shape).to(device)
    buffer_exp.rewards = torch.randn(100, 1).to(device)
    buffer_exp.dones = torch.zeros(100, 1).to(device)
    buffer_exp._n = 100
    buffer_exp._p = 0
    
    agent = R3GAIL(
        buffer_exp=buffer_exp,
        state_shape=state_shape,
        action_shape=action_shape,
        device=device,
        seed=0,
        batch_size=32
    )
    
    try:
        # 模拟一次判别器更新
        batch_size = 32
        states = torch.randn(batch_size, *state_shape).to(device)
        actions = torch.randn(batch_size, *action_shape).to(device)
        states_exp = torch.randn(batch_size, *state_shape).to(device)
        actions_exp = torch.randn(batch_size, *action_shape).to(device)
        
        # 合并数据并设置 requires_grad
        generator_data = torch.cat([states, actions], dim=-1).requires_grad_(True)
        expert_data = torch.cat([states_exp, actions_exp], dim=-1).requires_grad_(True)
        
        # 前向传播
        logits_pi = agent.disc.net(generator_data)
        logits_exp = agent.disc.net(expert_data)
        
        # 计算损失
        relativistic_logits = logits_exp - logits_pi
        adversarial_loss = torch.nn.functional.softplus(-relativistic_logits).mean()
        
        # 计算梯度惩罚
        r1_penalty = R3GAIL.ZeroCenteredGradientPenalty(expert_data, logits_exp)
        r2_penalty = R3GAIL.ZeroCenteredGradientPenalty(generator_data, logits_pi)
        
        # 总损失
        loss = adversarial_loss + 10.0 * (r1_penalty + r2_penalty)
        
        print(f"✅ 损失计算成功")
        print(f"   对抗损失: {adversarial_loss.item():.4f}")
        print(f"   R1 惩罚: {r1_penalty.item():.4f}")
        print(f"   R2 惩罚: {r2_penalty.item():.4f}")
        print(f"   总损失: {loss.item():.4f}")
        
        # 反向传播测试
        agent.optim_disc.zero_grad()
        loss.backward()
        
        # 检查梯度
        has_grad = False
        for name, param in agent.disc.named_parameters():
            if param.grad is not None:
                has_grad = True
                grad_norm = param.grad.norm().item()
                print(f"   {name}: grad_norm = {grad_norm:.4f}")
        
        if has_grad:
            print(f"✅ 梯度反向传播成功")
        else:
            print(f"❌ 没有梯度被计算")
            return False
            
    except Exception as e:
        print(f"❌ 梯度流测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print()
    return True


def main():
    """运行所有测试"""
    print("\n" + "=" * 50)
    print("R3GAIL 单元测试")
    print("=" * 50 + "\n")
    
    tests = [
        test_gradient_penalty,
        test_r3gail_initialization,
        test_discriminator_forward,
        test_gradient_flow
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"❌ 测试异常: {e}")
            import traceback
            traceback.print_exc()
            results.append(False)
    
    # 总结
    print("=" * 50)
    print("测试总结")
    print("=" * 50)
    passed = sum(results)
    total = len(results)
    print(f"通过: {passed}/{total}")
    
    if passed == total:
        print("🎉 所有测试通过!")
    else:
        print("⚠️  部分测试失败,请检查实现")
    
    return passed == total


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)

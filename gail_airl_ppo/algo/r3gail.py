import torch
from torch import nn
import torch.nn.functional as F
from torch.optim import Adam

from .ppo import PPO
from gail_airl_ppo.network import GAILDiscrim


class R3GAIL(PPO):

    def __init__(self, buffer_exp, state_shape, action_shape, device, seed,
                 gamma=0.995, rollout_length=50000, mix_buffer=1,
                 batch_size=64, lr_actor=3e-4, lr_critic=3e-4, lr_disc=3e-4,
                 units_actor=(64, 64), units_critic=(64, 64),
                 units_disc=(100, 100), epoch_ppo=50, epoch_disc=10,
                 clip_eps=0.2, lambd=0.97, coef_ent=0.0, max_grad_norm=10.0,
                 grad_penalty_coefficient=10.0):
        super().__init__(
            state_shape, action_shape, device, seed, gamma, rollout_length,
            mix_buffer, lr_actor, lr_critic, units_actor, units_critic,
            epoch_ppo, clip_eps, lambd, coef_ent, max_grad_norm
        )

        # Expert's buffer.
        self.buffer_exp = buffer_exp

        # Discriminator.
        self.disc = GAILDiscrim(
            state_shape=state_shape,
            action_shape=action_shape,
            hidden_units=units_disc,
            hidden_activation=nn.Tanh()
        ).to(device)

        self.learning_steps_disc = 0
        self.optim_disc = Adam(self.disc.parameters(), lr=lr_disc)
        self.batch_size = batch_size
        self.epoch_disc = epoch_disc
        self.grad_penalty_coefficient = grad_penalty_coefficient

    def update(self, writer):
        self.learning_steps += 1

        for _ in range(self.epoch_disc):
            self.learning_steps_disc += 1

            # Samples from current policy's trajectories.
            states, actions = self.buffer.sample(self.batch_size)[:2]
            # Samples from expert's demonstrations.
            states_exp, actions_exp = self.buffer_exp.sample(self.batch_size)[:2]
            # Update discriminator.
            self.update_disc(states, actions, states_exp, actions_exp, writer)

        # We don't use reward signals here,
        states, actions, _, dones, log_pis, next_states = self.buffer.get()

        # Calculate rewards.
        rewards = self.disc.calculate_reward(states, actions)

        # Update PPO using estimated rewards.
        self.update_ppo(
            states, actions, rewards, dones, log_pis, next_states, writer)
        
    @staticmethod
    def ZeroCenteredGradientPenalty(samples, critics):
        """
        零中心梯度惩罚函数 (R1/R2 Regularization)
        
        参数:
            samples: 输入样本 [batch_size, data_dim], 需要设置 requires_grad=True
            critics: 判别器输出 [batch_size, 1] 或 [batch_size]
        
        返回:
            梯度惩罚项 (标量): E[||∇_x D(x)||²]
        """
        # 确保critics是正确的形状
        if critics.dim() == 2:
            critics = critics.squeeze(-1)
        
        # 计算梯度
        gradients = torch.autograd.grad(
            outputs=critics.sum(),
            inputs=samples,
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        
        # 计算每个样本的梯度L2范数的平方
        # 使用 view 来确保正确的维度处理
        penalty = gradients.view(gradients.size(0), -1).pow(2).sum(dim=1).mean()
        
        return penalty

    def update_disc(self, states, actions, states_exp, actions_exp, writer):
        """
        更新判别器
        使用 R3GAN 损失: RpGAN loss + (R₁ + R₂) * λ
        
        - RpGAN loss: 相对论判别器损失,让真假样本之间的差距尽可能大
        - R₁, R₂: 梯度惩罚项,让判别器的梯度更小,提升训练稳定性
        """
        # 组合 states 和 actions, 并设置 requires_grad 用于梯度惩罚计算
        generator_data = torch.cat([states, actions], dim=-1).requires_grad_(True)
        expert_data = torch.cat([states_exp, actions_exp], dim=-1).requires_grad_(True)
        
        # 一次性计算判别器输出,同时用于对抗损失和梯度惩罚
        # 直接在组合后的数据上计算,避免重复前向传播
        logits_pi = self.disc.net(generator_data)
        logits_exp = self.disc.net(expert_data)

        # Relativistic Discriminator Loss
        # L(θ,ψ) = E[softplus(-(D(x_real) - D(x_fake)))]
        # 相对论损失: 期望真实数据的得分高于生成数据的得分
        relativistic_logits = logits_exp - logits_pi
        adversarial_loss = F.softplus(-relativistic_logits).mean()

        # Zero-centered gradient penalty (R1 + R2 Regularization)
        # R₁(ψ) = E_{x~p_data}[||∇_x D(x)||²] - 真实数据梯度惩罚
        r1_penalty = self.ZeroCenteredGradientPenalty(expert_data, logits_exp)

        # R₂(θ,ψ) = E_{x~p_θ}[||∇_x D(x)||²] - 生成数据梯度惩罚
        r2_penalty = self.ZeroCenteredGradientPenalty(generator_data, logits_pi)

        # 总损失: R3GAIL = RpGAN loss + λ * (R₁ + R₂)
        loss_disc = adversarial_loss + self.grad_penalty_coefficient * (r1_penalty + r2_penalty)

        # 更新判别器
        self.optim_disc.zero_grad()
        loss_disc.backward()
        self.optim_disc.step()

        # 记录训练统计信息
        if self.learning_steps_disc % self.epoch_disc == 0:
            writer.add_scalar('loss/disc', loss_disc.item(), self.learning_steps)
            writer.add_scalar('loss/adversarial', adversarial_loss.item(), self.learning_steps)
            writer.add_scalar('loss/r1_penalty', r1_penalty.item(), self.learning_steps)
            writer.add_scalar('loss/r2_penalty', r2_penalty.item(), self.learning_steps)

            # 判别器准确率
            # acc_pi: 判别器将策略生成的数据正确分类为假的比例 (logits < 0)
            # acc_exp: 判别器将专家数据正确分类为真的比例 (logits > 0)
            with torch.no_grad():
                acc_pi = (logits_pi < 0).float().mean().item()
                acc_exp = (logits_exp > 0).float().mean().item()
            writer.add_scalar('stats/acc_pi', acc_pi, self.learning_steps)
            writer.add_scalar('stats/acc_exp', acc_exp, self.learning_steps)

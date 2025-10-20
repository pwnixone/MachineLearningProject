import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.distributions import Normal

class ActorCritic(nn.Module):
    def __init__(self, obs_size, action_size, hidden_size=256):
        super().__init__()
        
        # Shared feature extractor
        self.feature_net = nn.Sequential(
            nn.Linear(obs_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU()
        )
        
        # Actor network (policy)
        self.actor_mean = nn.Linear(hidden_size, action_size)
        self.actor_log_std = nn.Parameter(torch.zeros(action_size))
        
        # Critic network (value function)
        self.critic = nn.Linear(hidden_size, 1)
        
    def forward(self, x):
        features = self.feature_net(x)
        
        # Actor output
        action_mean = self.actor_mean(features)
        action_std = self.actor_log_std.exp()
        
        # Critic output
        value = self.critic(features)
        
        return action_mean, action_std, value

    def get_action(self, state, deterministic=False):
        state = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            action_mean, action_std, value = self.forward(state)
            
            if deterministic:
                action = action_mean
            else:
                dist = Normal(action_mean, action_std)
                action = dist.sample()
            
            log_prob = Normal(action_mean, action_std).log_prob(action).sum(dim=-1)
            
        return (action.squeeze(0).numpy(),
                value.squeeze(0).numpy(),
                log_prob.squeeze(0).numpy())

class SoccerAgent:
    def __init__(self, obs_size, action_size, learning_rate=3e-4, gamma=0.99,
                 gae_lambda=0.95, clip_ratio=0.2, hidden_size=256):
        self.policy = ActorCritic(obs_size, action_size, hidden_size)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=learning_rate)
        
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        
    def update(self, states, actions, advantages, returns, log_probs_old):
        states = torch.FloatTensor(states)
        actions = torch.FloatTensor(actions)
        advantages = torch.FloatTensor(advantages)
        returns = torch.FloatTensor(returns)
        log_probs_old = torch.FloatTensor(log_probs_old)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Policy loss
        action_means, action_stds, values = self.policy(states)
        dist = Normal(action_means, action_stds)
        log_probs = dist.log_prob(actions).sum(dim=-1)
        
        ratio = torch.exp(log_probs - log_probs_old)
        clip_adv = torch.clamp(ratio, 1-self.clip_ratio, 1+self.clip_ratio) * advantages
        policy_loss = -torch.min(ratio * advantages, clip_adv).mean()
        
        # Value loss
        value_loss = F.mse_loss(values.squeeze(-1), returns)
        
        # Total loss
        loss = policy_loss + 0.5 * value_loss
        
        # Update policy
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'total_loss': loss.item()
        }
        
    def compute_gae(self, rewards, values, dones, next_value):
        advantages = np.zeros_like(rewards)
        last_gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_val = next_value
            else:
                next_val = values[t + 1]
                
            delta = rewards[t] + self.gamma * next_val * (1 - dones[t]) - values[t]
            advantages[t] = last_gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * last_gae
            
        returns = advantages + values
        return advantages, returns
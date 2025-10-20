import numpy as np
import torch
from soccer_env import SoccerEnvironment
from agent import SoccerAgent
from torch.utils.tensorboard import SummaryWriter
import time
from collections import defaultdict

def train_agents(num_episodes=10000, steps_per_episode=1000, update_frequency=2048):
    # Initialize environment and agents
    env = SoccerEnvironment(num_players_per_team=3)
    obs_size = env._observation_spaces[env.possible_agents[0]].shape[0]
    action_size = env._action_spaces[env.possible_agents[0]].shape[0]
    
    agents = {
        agent_id: SoccerAgent(obs_size, action_size)
        for agent_id in env.possible_agents
    }
    
    # Initialize tensorboard writer
    writer = SummaryWriter(f'runs/soccer_training_{int(time.time())}')
    
    # Training buffers
    buffers = {
        agent_id: {
            'states': [], 'actions': [], 'rewards': [],
            'values': [], 'log_probs': [], 'dones': []
        }
        for agent_id in env.possible_agents
    }
    
    step_count = 0
    
    for episode in range(num_episodes):
        observations, info = env.reset()
        episode_rewards = defaultdict(float)
        
        for step in range(steps_per_episode):
            # Collect actions from all agents
            actions = {}
            for agent_id, obs in observations.items():
                action, value, log_prob = agents[agent_id].policy.get_action(obs)
                actions[agent_id] = action
                
                # Store transition in buffer
                buffers[agent_id]['states'].append(obs)
                buffers[agent_id]['actions'].append(action)
                buffers[agent_id]['values'].append(value)
                buffers[agent_id]['log_probs'].append(log_prob)
                
            # Environment step
            next_observations, rewards, terminateds, truncateds, infos = env.step(actions)
            
            # Store rewards and dones
            for agent_id in env.agents:
                buffers[agent_id]['rewards'].append(rewards[agent_id])
                buffers[agent_id]['dones'].append(terminateds[agent_id] or truncateds[agent_id])
                episode_rewards[agent_id] += rewards[agent_id]
            
            observations = next_observations
            step_count += 1
            
            # Update policy if buffer is full
            if step_count % update_frequency == 0:
                for agent_id in env.agents:
                    # Get final value estimate
                    _, final_value, _ = agents[agent_id].policy.get_action(observations[agent_id])
                    
                    # Compute advantages and returns
                    advantages, returns = agents[agent_id].compute_gae(
                        np.array(buffers[agent_id]['rewards']),
                        np.array(buffers[agent_id]['values']),
                        np.array(buffers[agent_id]['dones']),
                        final_value
                    )
                    
                    # Update policy
                    update_info = agents[agent_id].update(
                        np.array(buffers[agent_id]['states']),
                        np.array(buffers[agent_id]['actions']),
                        advantages,
                        returns,
                        np.array(buffers[agent_id]['log_probs'])
                    )
                    
                    # Clear buffer
                    for key in buffers[agent_id]:
                        buffers[agent_id][key] = []
                    
                    # Log metrics
                    writer.add_scalar(f'loss/policy_{agent_id}',
                                   update_info['policy_loss'],
                                   step_count)
                    writer.add_scalar(f'loss/value_{agent_id}',
                                   update_info['value_loss'],
                                   step_count)
        
        # Log episode metrics
        for agent_id, reward in episode_rewards.items():
            writer.add_scalar(f'reward/{agent_id}', reward, episode)
            
        # Log team scores
        if episode % 10 == 0:
            print(f"Episode {episode}")
            print(f"Team 1 Score: {infos[env.agents[0]]['score']['team_1']}")
            print(f"Team 2 Score: {infos[env.agents[0]]['score']['team_2']}")
            print(f"Average Reward Team 1: {np.mean([episode_rewards[aid] for aid in env.agents if 'team_1' in aid]):.2f}")
            print(f"Average Reward Team 2: {np.mean([episode_rewards[aid] for aid in env.agents if 'team_2' in aid]):.2f}")
            print("-" * 50)
    
    writer.close()
    return agents

if __name__ == "__main__":
    trained_agents = train_agents()
    # Save trained agents
    import pickle
    with open("trained_agents.pkl", "wb") as f:
        pickle.dump(trained_agents, f)
    print("Trained agents saved to trained_agents.pkl")
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from pettingzoo import ParallelEnv
from typing import Dict, List, Tuple

class SoccerEnvironment(ParallelEnv):
    metadata = {"render_modes": ["human", "rgb_array"], "name": "soccer_v0"}

    def __init__(self, num_players_per_team=3, field_size=(800, 600), render_mode=None):
        super().__init__()
        self.num_players_per_team = num_players_per_team
        self.field_width, self.field_height = field_size
        self.render_mode = render_mode
        # Ball visual/physical radius (pixels)
        self.ball_radius = 5.0
        
        # Define possible agents (players)
        self.possible_agents = ([f"team_1_player_{i}" for i in range(num_players_per_team)] + 
                              [f"team_2_player_{i}" for i in range(num_players_per_team)])

        # Action space for each agent (movement and actions)
        # [move_x, move_y, kick_power, kick_direction]
        self._action_spaces = {
            agent: spaces.Box(low=np.array([-1, -1, 0, -np.pi]),
                            high=np.array([1, 1, 1, np.pi]),
                            dtype=np.float32)
            for agent in self.possible_agents
        }

        # Observation space for each agent
        # [pos_x, pos_y, vel_x, vel_y, ball_rel_x, ball_rel_y, goal_rel_x, goal_rel_y, 
        #  teammates_rel_pos (2*num_players-2), opponents_rel_pos (2*num_players)]
        obs_size = 8 + 2 * (num_players_per_team - 1) + 2 * num_players_per_team
        self._observation_spaces = {
            agent: spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(obs_size,), dtype=np.float32
            )
            for agent in self.possible_agents
        }

        # Initialize game state
        self.reset()

    def reset(self, seed=None, options=None):
        self.agents = self.possible_agents[:]

        # Initialize containers then set kickoff positions
        self.player_positions = {}
        self.player_velocities = {}
        self._set_initial_positions()

        self.score = {"team_1": 0, "team_2": 0}
        observations = self._get_observations()
        info = {agent: {} for agent in self.agents}
        # No recent goal on fresh reset
        self.last_goal = None

        return observations, info

    def _set_initial_positions(self):
        """Set players and ball to initial kickoff positions (used on reset and after a goal)."""
        # Ball to center
        self.ball_pos = np.array([self.field_width/2, self.field_height/2], dtype=np.float32)
        self.ball_vel = np.zeros(2, dtype=np.float32)

        # Team 1 (left side)
        for i in range(self.num_players_per_team):
            agent = f"team_1_player_{i}"
            self.player_positions[agent] = np.array([
                self.field_width * 0.25,
                self.field_height * (i + 1)/(self.num_players_per_team + 1)
            ])
            self.player_velocities[agent] = np.zeros(2)

        # Team 2 (right side)
        for i in range(self.num_players_per_team):
            agent = f"team_2_player_{i}"
            self.player_positions[agent] = np.array([
                self.field_width * 0.75,
                self.field_height * (i + 1)/(self.num_players_per_team + 1)
            ])
            self.player_velocities[agent] = np.zeros(2)

    def _get_observations(self) -> Dict:
        observations = {}
        
        for agent in self.agents:
            team = "team_1" if "team_1" in agent else "team_2"
            pos = self.player_positions[agent]
            vel = self.player_velocities[agent]
            
            # Calculate relative positions
            ball_rel = self.ball_pos - pos
            goal_pos = np.array([self.field_width, self.field_height/2]) if team == "team_1" else np.array([0, self.field_height/2])
            goal_rel = goal_pos - pos
            
            # Get teammate and opponent relative positions
            teammate_positions = []
            opponent_positions = []
            
            for other_agent in self.agents:
                if other_agent != agent:
                    other_pos = self.player_positions[other_agent]
                    rel_pos = other_pos - pos
                    if ("team_1" in other_agent) == ("team_1" in agent):
                        teammate_positions.extend(rel_pos)
                    else:
                        opponent_positions.extend(rel_pos)
            
            obs = np.concatenate([
                pos, vel, ball_rel, goal_rel,
                np.array(teammate_positions),
                np.array(opponent_positions)
            ])
            
            observations[agent] = obs.astype(np.float32)
        
        return observations

    def step(self, actions):
        rewards = {agent: 0.0 for agent in self.agents}
        terminated = {agent: False for agent in self.agents}
        truncated = {agent: False for agent in self.agents}
        
        # Update player positions and velocities
        for agent, action in actions.items():
            move = action[:2]  # Movement direction
            kick = action[2:]  # Kick power and direction
            
            # Update player position
            self.player_velocities[agent] = move * 5  # Scale movement
            self.player_positions[agent] += self.player_velocities[agent]
            
            # Keep players in bounds
            self.player_positions[agent] = np.clip(
                self.player_positions[agent],
                [0, 0],
                [self.field_width, self.field_height]
            )
            
            # Handle ball interaction
            player_to_ball = self.ball_pos - self.player_positions[agent]
            dist_to_ball = np.linalg.norm(player_to_ball)
            
            if dist_to_ball < 10:  # Ball possession radius
                kick_vector = np.array([
                    np.cos(kick[1]) * kick[0],
                    np.sin(kick[1]) * kick[0]
                ]) * 20  # Scale kick power
                self.ball_vel = kick_vector
        
        # Update ball position
        self.ball_pos += self.ball_vel
        self.ball_vel *= 0.95  # Friction
        
        # Keep ball in bounds and check for goals (use ball radius to determine overlap with goal line)
        goal_scored = False
        scoring_team = None

        goal_ymin = 0.35 * self.field_height
        goal_ymax = 0.65 * self.field_height

        # Detect goals when the ball overlaps the goal line between the posts
        left_goal = (self.ball_pos[0] - self.ball_radius) < 0 and (goal_ymin < self.ball_pos[1] < goal_ymax)
        right_goal = (self.ball_pos[0] + self.ball_radius) > self.field_width and (goal_ymin < self.ball_pos[1] < goal_ymax)

        if left_goal:
            # Goal for team 2
            self.score["team_2"] += 1
            rewards.update({agent: 10 if "team_2" in agent else -10 for agent in self.agents})
            goal_scored = True
            scoring_team = "team_2"
        elif right_goal:
            # Goal for team 1
            self.score["team_1"] += 1
            rewards.update({agent: 10 if "team_1" in agent else -10 for agent in self.agents})
            goal_scored = True
            scoring_team = "team_1"

        # If no goal was scored, handle wall/post collisions and keep ball in bounds
        if not goal_scored:
            # Left side collision
            if (self.ball_pos[0] - self.ball_radius) < 0:
                # If outside the goal vertical area, reflect off the wall/post
                if not (goal_ymin < self.ball_pos[1] < goal_ymax):
                    self.ball_pos[0] = self.ball_radius
                    self.ball_vel[0] *= -0.5
                else:
                    # Ball touching the goal mouth but not scoring: reflect slightly
                    self.ball_pos[0] = self.ball_radius
                    self.ball_vel[0] *= -0.5

            # Right side collision
            if (self.ball_pos[0] + self.ball_radius) > self.field_width:
                if not (goal_ymin < self.ball_pos[1] < goal_ymax):
                    self.ball_pos[0] = self.field_width - self.ball_radius
                    self.ball_vel[0] *= -0.5
                else:
                    self.ball_pos[0] = self.field_width - self.ball_radius
                    self.ball_vel[0] *= -0.5
        
        if self.ball_pos[1] < 0 or self.ball_pos[1] > self.field_height:
            self.ball_pos[1] = np.clip(self.ball_pos[1], 0, self.field_height)
            self.ball_vel[1] *= -0.5
            
        # Add rewards for ball possession and field position
        for agent in self.agents:
            dist_to_ball = np.linalg.norm(self.ball_pos - self.player_positions[agent])
            rewards[agent] += 0.1 * (1.0 / (1.0 + dist_to_ball))  # Ball possession reward
            
            # Field position reward (encourage offensive/defensive positioning)
            if "team_1" in agent:
                rewards[agent] += 0.01 * (self.ball_pos[0] / self.field_width)
            else:
                rewards[agent] += 0.01 * (1 - self.ball_pos[0] / self.field_width)
        
        observations = self._get_observations()
        info = {agent: {"score": self.score} for agent in self.agents}

        # If a goal was scored, reset positions to kickoff arrangement and include goal info
        if goal_scored:
            self.last_goal = scoring_team
            # Provide info about which team scored
            for agent in self.agents:
                info[agent]["last_goal"] = scoring_team

            # Reset positions for kickoff
            self._set_initial_positions()
            # Also provide kickoff positions in info for one-step awareness
            for agent in self.agents:
                info[agent]["kickoff_positions"] = {a: self.player_positions[a].tolist() for a in self.agents}
        
        return observations, rewards, terminated, truncated, info
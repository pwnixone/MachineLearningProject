import argparse
import math
import os
import pickle
import pygame
import numpy as np
from soccer_env import SoccerEnvironment

class SoccerRenderer:
    def __init__(self, env):
        pygame.init()
        self.env = env
        self.screen = pygame.display.set_mode((env.field_width, env.field_height))
        pygame.display.set_caption("Robot Soccer")
        
        # Colors
        self.WHITE = (255, 255, 255)
        self.GREEN = (50, 205, 50)
        self.RED = (255, 0, 0)
        self.BLUE = (0, 0, 255)
        self.BLACK = (0, 0, 0)
        
    def render(self):
        # Fill background
        self.screen.fill(self.GREEN)
        
        # Draw field lines
        pygame.draw.rect(self.screen, self.WHITE, (0, 0, self.env.field_width, self.env.field_height), 2)
        pygame.draw.circle(self.screen, self.WHITE, 
                         (self.env.field_width//2, self.env.field_height//2), 
                         50, 2)
        
        # Draw goals
        goal_height = 0.3 * self.env.field_height
        pygame.draw.rect(self.screen, self.WHITE,
                        (0, self.env.field_height//2 - goal_height//2,
                         10, goal_height), 2)
        pygame.draw.rect(self.screen, self.WHITE,
                        (self.env.field_width-10,
                         self.env.field_height//2 - goal_height//2,
                         10, goal_height), 2)
        
        # Draw players
        for agent_id, pos in self.env.player_positions.items():
            color = self.RED if "team_1" in agent_id else self.BLUE
            pygame.draw.circle(self.screen, color, pos.astype(int), 10)
        
        # Draw ball
        pygame.draw.circle(self.screen, self.WHITE, self.env.ball_pos.astype(int), 5)
        
        # Draw score
        font = pygame.font.Font(None, 36)
        score_text = f"{self.env.score['team_1']} - {self.env.score['team_2']}"
        text_surface = font.render(score_text, True, self.BLACK)
        self.screen.blit(text_surface, (self.env.field_width//2 - 30, 10))
        
        pygame.display.flip()
        
    def close(self):
        pygame.quit()

def visualize_game(agents, num_episodes=5, steps_per_episode=1000):
    env = SoccerEnvironment(render_mode="human")
    renderer = SoccerRenderer(env)
    
    for episode in range(num_episodes):
        observations, _ = env.reset()
        episode_rewards = {agent: 0 for agent in env.agents}
        
        for step in range(steps_per_episode):
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    renderer.close()
                    return
            
            # Get actions from agents
            actions = {}
            for agent_id, obs in observations.items():
                action, _, _ = agents[agent_id].policy.get_action(obs, deterministic=True)
                actions[agent_id] = action
            
            # Environment step
            observations, rewards, terminateds, truncateds, infos = env.step(actions)
            
            # Update rewards
            for agent_id, reward in rewards.items():
                episode_rewards[agent_id] += reward
            
            # Render
            renderer.render()
            pygame.time.wait(50)  # Slow down the visualization
            
            if all(terminateds.values()) or all(truncateds.values()):
                break
        
        print(f"Episode {episode + 1} finished")
        print(f"Score: Team 1 {env.score['team_1']} - Team 2 {env.score['team_2']}")
    
    renderer.close()

def _simple_bot_action(agent_id, env: SoccerEnvironment):
    # Move toward the ball and kick if close
    pos = env.player_positions[agent_id]
    ball = env.ball_pos
    vec = ball - pos
    dist = np.linalg.norm(vec)
    move = np.zeros(2, dtype=np.float32)
    if dist > 1e-3:
        move = (vec / (dist + 1e-8)) * 0.8

    kick_power = 0.0
    kick_dir = 0.0
    if dist < 12:
        kick_power = 1.0
        # Kick toward opponent goal
        if "team_1" in agent_id:
            goal = np.array([env.field_width, env.field_height / 2])
        else:
            goal = np.array([0.0, env.field_height / 2])
        dir_vec = goal - pos
        kick_dir = math.atan2(dir_vec[1], dir_vec[0])

    return np.array([move[0], move[1], kick_power, kick_dir], dtype=np.float32)


class HumanController:
    """Simple human controller. Controls one selected player per team.

    Controls:
      - Team 1 (left, red): WASD to move, SPACE to kick toward mouse, Q/E to select player
      - Team 2 (right, blue): Arrow keys to move, RCTRL to kick toward mouse, U/I to select player
    """
    def __init__(self, env: SoccerEnvironment):
        self.env = env
        self.team1_idx = 0
        self.team2_idx = 0

    def selected_agent(self, team: str):
        if team == "team_1":
            return f"team_1_player_{self.team1_idx}"
        else:
            return f"team_2_player_{self.team2_idx}"

    def handle_event(self, event):
        # Switch controlled player indices
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_q:
                self.team1_idx = (self.team1_idx - 1) % self.env.num_players_per_team
            elif event.key == pygame.K_e:
                self.team1_idx = (self.team1_idx + 1) % self.env.num_players_per_team
            elif event.key == pygame.K_u:
                self.team2_idx = (self.team2_idx - 1) % self.env.num_players_per_team
            elif event.key == pygame.K_i:
                self.team2_idx = (self.team2_idx + 1) % self.env.num_players_per_team

    def get_action(self, agent_id):
        keys = pygame.key.get_pressed()
        mouse_pos = np.array(pygame.mouse.get_pos(), dtype=np.float32)
        mouse_buttons = pygame.mouse.get_pressed()

        team = "team_1" if "team_1" in agent_id else "team_2"
        selected = self.selected_agent(team)

        # If this agent isn't the selected one, return None to allow fallback bot
        if agent_id != selected:
            return None

        # Movement
        move = np.zeros(2, dtype=np.float32)
        if team == "team_1":
            if keys[pygame.K_w]:
                move[1] -= 1
            if keys[pygame.K_s]:
                move[1] += 1
            if keys[pygame.K_a]:
                move[0] -= 1
            if keys[pygame.K_d]:
                move[0] += 1
            kick_pressed = keys[pygame.K_SPACE]
        else:
            if keys[pygame.K_UP]:
                move[1] -= 1
            if keys[pygame.K_DOWN]:
                move[1] += 1
            if keys[pygame.K_LEFT]:
                move[0] -= 1
            if keys[pygame.K_RIGHT]:
                move[0] += 1
            # Right ctrl is sometimes mapped differently; check both
            kick_pressed = keys[pygame.K_RCTRL] or keys[pygame.K_LCTRL]

        # Normalize move to max magnitude 1
        mag = np.linalg.norm(move)
        if mag > 1e-6:
            move = move / (mag + 1e-8)

        kick_power = 1.0 if kick_pressed else 0.0
        if kick_power > 0.0:
            dir_vec = mouse_pos - self.env.player_positions[agent_id]
            kick_dir = math.atan2(dir_vec[1], dir_vec[0])
        else:
            kick_dir = 0.0

        return np.array([move[0], move[1], kick_power, kick_dir], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description="Visualize robot soccer with multiple modes")
    parser.add_argument("--mode", choices=["man_vs_man", "man_vs_bot", "bot_vs_bot"], default="bot_vs_bot")
    parser.add_argument("--trained", type=str, default=None, help="Path to trained_agents.pkl to use as bot policies")
    args = parser.parse_args()

    env = SoccerEnvironment(render_mode="human")
    renderer = SoccerRenderer(env)

    # Load trained agents if provided
    trained_agents = {}
    if args.trained and os.path.exists(args.trained):
        try:
            with open(args.trained, "rb") as f:
                trained_agents = pickle.load(f)
            print(f"Loaded trained agents from {args.trained}")
        except Exception as e:
            print(f"Failed to load trained agents: {e}")
            trained_agents = {}

    human = HumanController(env)

    observations, _ = env.reset()
    running = True
    clock = pygame.time.Clock()

    # Determine which teams are human-controlled
    human_team1 = args.mode in ("man_vs_man", "man_vs_bot")
    human_team2 = args.mode == "man_vs_man"

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            human.handle_event(event)

        actions = {}
        for agent_id in env.agents:
            is_team1 = "team_1" in agent_id
            # Human-controlled agent
            if (is_team1 and human_team1) or (not is_team1 and human_team2):
                h_action = human.get_action(agent_id)
                if h_action is not None:
                    actions[agent_id] = h_action
                    continue

            # Bot action: prefer trained agent if available
            if agent_id in trained_agents:
                try:
                    act, _, _ = trained_agents[agent_id].policy.get_action(observations[agent_id], deterministic=True)
                    actions[agent_id] = np.array(act, dtype=np.float32)
                    continue
                except Exception:
                    # Fall back to simple bot
                    pass

            # Simple heuristic bot
            actions[agent_id] = _simple_bot_action(agent_id, env)

        observations, rewards, terminateds, truncateds, infos = env.step(actions)
        renderer.render()

        # Cap to 60 FPS
        clock.tick(60)

    renderer.close()


if __name__ == "__main__":
    main()
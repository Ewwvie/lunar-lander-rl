import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import torch
from src.pilot import Pilot

# Settings
EPISODES = 500
TARGET_SCORE = 200
TARGET_UPDATE = 10

def plot_scores(scores):
    plt.figure(figsize=(10, 5))
    plt.plot(scores, alpha=0.4, color='blue', label='Score')
    moving_avg = [np.mean(scores[max(0, i-10):i+1]) for i in range(len(scores))]
    plt.plot(moving_avg, color='red', label='10-ep average')
    plt.xlabel('Episode')
    plt.ylabel('Score')
    plt.title('LunarLander Training Progress')
    plt.legend()
    plt.savefig('plots/training_progress.png')
    plt.close()
    print("📊 Plot saved to plots/training_progress.png")

def train():
    env = gym.make('LunarLander-v3')
    state_size = env.observation_space.shape[0]  # 8
    action_size = env.action_space.n              # 4

    pilot = Pilot(state_size, action_size)
    scores = []
    best_score = -float('inf')

    print("🚀 Flight school has started. Let's land this rocket!\n")

    for episode in range(1, EPISODES + 1):
        state, _ = env.reset()
        total_reward = 0
        done = False

        while not done:
            action = pilot.act(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            pilot.remember(state, action, reward, next_state, done)
            pilot.learn()

            state = next_state
            total_reward += reward

        pilot.update_epsilon()

        if episode % TARGET_UPDATE == 0:
            pilot.update_target_network()

        scores.append(total_reward)
        avg_score = np.mean(scores[-10:])

        # Save best model
        if avg_score > best_score:
            best_score = avg_score
            torch.save(pilot.policy_net.state_dict(), 'models/best_pilot.pth')

        print(f"Episode {episode:4d} | Score: {total_reward:8.1f} | "
              f"Avg(10): {avg_score:8.1f} | "
              f"Epsilon: {pilot.epsilon:.3f} | "
              f"Best: {best_score:.1f}")

        if avg_score >= TARGET_SCORE:
            print(f"\n🎉 Solved in {episode} episodes! Avg score: {avg_score:.1f}")
            break

    plot_scores(scores)
    env.close()

if __name__ == "__main__":
    train()
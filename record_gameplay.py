import gymnasium as gym
import imageio
import numpy as np
import cv2

from stable_baselines3 import DQN, PPO
from vlm_agent import play_episode
FPS = 30
def preprocess_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
    return resized
def record_rl_agent_full_episode(model_class, model_path, output_path, max_steps=10000):
    print(f"\nRecording {output_path} from {model_path} ...")
    model = model_class.load(model_path)
    env =gym.make("SpaceInvadersNoFrameskip-v4", render_mode="rgb_array")
    _, _ = env.reset()
    frame = env.render()
    processed = preprocess_frame(frame)
    frame_stack = [processed, processed, processed, processed]
    frames =[frame]
    total_reward =0.0
    terminated = False
    truncated =False

    for _ in range(max_steps):
        obs = np.stack(frame_stack, axis=0)[None, :, :, :]
        action, _ = model.predict(obs, deterministic=True)
        action = int(np.array(action).item())
        step_reward = 0.0
        for _ in range(4):
            _, reward, terminated, truncated, _ = env.step(action)
            step_reward += reward
            frame = env.render()
            frames.append(frame)
            if terminated or truncated:
                break
        total_reward += step_reward
        processed = preprocess_frame(frame)
        frame_stack.pop(0)
        frame_stack.append(processed)
        if terminated or truncated:
            break
    env.close()
    imageio.mimsave(output_path, frames, fps=FPS, macro_block_size=1)
    print(f"Saved {output_path}: {len(frames)} frames, reward={total_reward:.0f}")

def record_vlm_agent_full_episode(output_path, model_name):
    print(f"\nRecording {output_path} from VLM ({model_name}) ...")
    reward, frames = play_episode(
        model_name=model_name,
        max_steps=2000,
        return_frames=True
    )
    imageio.mimsave(output_path, frames, fps=FPS, macro_block_size=1)
    print(f"Saved {output_path}: {len(frames)} frames, reward={reward:.0f}")

if __name__ == "__main__":
    print("--- Recording DQN ---")
    record_rl_agent_full_episode(DQN, "best_dqn.zip", "dqn_gameplay.mp4")

    print("\n--- Recording PPO ---")
    record_rl_agent_full_episode(PPO, "best_ppo.zip", "ppo_gameplay.mp4")

    print("\n--- Recording VLM ---")
    record_vlm_agent_full_episode(
        "vlm_gameplay.mp4",
        "qwen3.5"
    )
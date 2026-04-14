import argparse
import base64
import io
import re
from collections import deque
from typing import List, Optional, Tuple
import gymnasium
import numpy as np
from openai import OpenAI
from PIL import Image, ImageDraw

OLLAMA_API_BASE = "http://localhost:11434/v1"

ACTION_MEANINGS = {
    0: "NOOP",
    1: "FIRE",
    2: "RIGHT",
    3: "LEFT",
    4: "RIGHTFIRE",
    5: "LEFTFIRE",
}

SYSTEM_PROMPT = """You are controlling Atari Space Invaders.

Choose exactly one action:
0 = NOOP
1 = FIRE
2 = RIGHT
3 = LEFT
4 = RIGHTFIRE
5 = LEFTFIRE

You are given 4 recent RGB frames in a 2x2 grid:
- top-left = oldest
- top-right = frame 2
- bottom-left = frame 3
- bottom-right = newest

Important rules:
- Staying alive is more important than shooting.
- If an enemy bullet is above or approaching the player, move LEFT or RIGHT.
- Do not keep repeating FIRE if movement is needed for survival.
- Use RIGHTFIRE or LEFTFIRE when you want to move and shoot together.
- Avoid standing still for many steps in a row.
- If the player ship is not aligned with enemies, move toward a better position.
- Prefer movement actions over NOOP unless the player is already safe and aligned.
- Output ONLY one integer from 0 to 5.
- Do not explain.
"""


class VLMAtariWrapper:

    def __init__(self, env_id: str = "SpaceInvadersNoFrameskip-v4", frame_skip: int = 4, stack_size: int = 4):
        self.env = gymnasium.make(env_id, render_mode="rgb_array")
        self.frame_skip = frame_skip
        self.stack_size = stack_size
        self.frame_buffer = deque(maxlen=stack_size)

    def _get_rgb_frame(self) -> np.ndarray:
        frame = self.env.render()
        return np.array(frame, copy=True)

    def reset(self, seed: Optional[int] = None):
        _, info = self.env.reset(seed=seed)

        first_frame = self._get_rgb_frame()
        self.frame_buffer.clear()
        self.frame_buffer.append(first_frame)

        for _ in range(self.stack_size - 1):
            terminated = False
            truncated = False

            for _ in range(self.frame_skip):
                _, _, terminated, truncated, info = self.env.step(0)
                if terminated or truncated:
                    _, info = self.env.reset(seed=seed)
                    break

            self.frame_buffer.append(self._get_rgb_frame())

        return list(self.frame_buffer), info

    def step(self, action: int):
        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}
        for _ in range(self.frame_skip):
            _, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            if terminated or truncated:
                break

        self.frame_buffer.append(self._get_rgb_frame())
        return list(self.frame_buffer), total_reward, terminated, truncated, info

    def close(self):
        self.env.close()


def tile_frames(frames: List[np.ndarray]) -> Image.Image:
    frames = frames[-4:]
    pil_frames = [Image.fromarray(f) for f in frames]
    w, h = pil_frames[0].size
    canvas = Image.new("RGB", (w * 2, h * 2), color=(0, 0, 0))
    positions = [(0, 0), (w, 0), (0, h), (w, h)]
    labels = ["oldest", "frame 2", "frame 3", "newest"]
    draw = ImageDraw.Draw(canvas)
    for img, (x, y), label in zip(pil_frames, positions, labels):
        canvas.paste(img, (x, y))
        draw.rectangle([x + 4, y + 4, x + 108, y + 24], fill=(0, 0, 0))
        draw.text((x + 8, y + 7), label, fill=(255, 255, 255))

    return canvas


def pil_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def parse_action(text: str) -> int:
    text = (text or "").strip()

    m = re.search(r"\b([0-5])\b", text)
    if m:
        return int(m.group(1))

    upper = text.upper()
    for action_id, name in ACTION_MEANINGS.items():
        if name in upper:
            return action_id

    return 4


class OllamaVLMPolicy:
    def __init__(self, model_name: str):
        self.client = OpenAI(
            base_url=OLLAMA_API_BASE,
            api_key="ollama",
        )
        self.model_name = model_name

    def act(self, frames: List[np.ndarray], recent_history: List[str]) -> int:
        tiled = tile_frames(frames)
        image_b64 = pil_to_base64(tiled)

        history_text = "\n".join(recent_history[-6:]) if recent_history else "None"

        response = self.client.chat.completions.create(
            model=self.model_name,
            temperature=0.0,
            max_tokens=8,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Choose one action for Atari Space Invaders.\n"
                                f"Recent action/reward history:\n{history_text}\n\n"
                                "Return ONLY one integer from 0 to 5."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                        },
                    ],
                },
            ],
        )

        content = response.choices[0].message.content
        return parse_action(content)


def build_policy(api_base: str, model_name: str):
    return OllamaVLMPolicy(model_name)


def play_episode(
    model_name: str,
    max_steps: int = 2000,
    seed: Optional[int] = None,
    return_frames: bool = False,
) -> Tuple[float, Optional[List[np.ndarray]]]:
    env = VLMAtariWrapper(frame_skip=4, stack_size=4)
    policy = OllamaVLMPolicy(model_name=model_name)

    frames, _ = env.reset(seed=seed)
    episode_reward = 0.0
    captured_frames = []
    history = []

    same_action_count = 0
    last_action = None

    for step in range(max_steps):
        if return_frames:
            captured_frames.append(frames[-1].copy())

        action = policy.act(frames, history)

        if action == last_action:
            same_action_count += 1
        else:
            same_action_count = 0
        last_action = action

        if same_action_count >= 6 and action in (0, 1):
            action = 4 if (step // 6) % 2 == 0 else 5
            same_action_count = 0

        next_frames, reward, terminated, truncated, _ = env.step(action)
        episode_reward += reward

        history.append(
            f"step={step}, action={action}({ACTION_MEANINGS[action]}), reward={reward:.1f}"
        )
        history = history[-8:]
        frames = next_frames

        if terminated or truncated:
            if return_frames:
                captured_frames.append(frames[-1].copy())
            break

    env.close()
    return episode_reward, captured_frames if return_frames else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--model", type=str, default="qwen3.5")
    parser.add_argument("--max-steps", type=int, default=2000)
    args = parser.parse_args()

    rewards = []
    for ep in range(1, args.episodes + 1):
        reward, _ = play_episode(
            model_name=args.model,
            max_steps=args.max_steps,
            seed=ep,
            return_frames=False,
        )
        rewards.append(reward)
        print(f"Episode {ep}: reward={reward}")

    mean_reward = float(np.mean(rewards)) if rewards else 0.0
    print(f"Mean reward: {mean_reward}")


if __name__ == "__main__":
    main()
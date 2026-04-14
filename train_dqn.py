import shutil
from pathlib import Path

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, CallbackList
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack


ENV_ID = "SpaceInvadersNoFrameskip-v4"
SCRIPT_DIR = Path(__file__).resolve().parent

LOG_DIR = SCRIPT_DIR / "logs_dqn"
CKPT_DIR = LOG_DIR / "checkpoints"
BEST_DIR = LOG_DIR / "best_model"
TENSORBOARD_DIR = LOG_DIR / "tb"

FINAL_BEST_PATH = SCRIPT_DIR / "best_dqn.zip"

TOTAL_TIMESTEPS = 2_000_000
N_ENVS = 2
SEED = 42


def make_env(n_envs: int, seed: int):
    env = make_atari_env(ENV_ID, n_envs=n_envs, seed=seed)
    env = VecFrameStack(env, n_stack=4)
    return env


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    BEST_DIR.mkdir(parents=True, exist_ok=True)
    TENSORBOARD_DIR.mkdir(parents=True, exist_ok=True)

    train_env = make_env(N_ENVS, SEED)
    eval_env = make_env(1, SEED + 1000)

    model = DQN(
        policy="CnnPolicy",
        env=train_env,
        learning_rate=1e-4,
        buffer_size=200_000,
        learning_starts=50_000,
        batch_size=32,
        gamma=0.99,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=10_000,
        exploration_fraction=0.20,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.01,
        tensorboard_log=str(TENSORBOARD_DIR),
        verbose=1,
        seed=SEED,
        optimize_memory_usage=True,
        replay_buffer_kwargs=dict(handle_timeout_termination=False),
        policy_kwargs=dict(net_arch=[512]),
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(BEST_DIR),
        log_path=str(LOG_DIR / "eval"),
        eval_freq=max(50_000 // N_ENVS, 1),
        n_eval_episodes=10,
        deterministic=True,
        render=False,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=max(250_000 // N_ENVS, 1),
        save_path=str(CKPT_DIR),
        name_prefix="dqn_spaceinvaders",
    )

    callbacks = CallbackList([eval_callback, checkpoint_callback])

    try:
        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=callbacks,
            tb_log_name="dqn_spaceinvaders",
            progress_bar=True,
        )
    finally:
        model.save(str(SCRIPT_DIR / "last_dqn"))

    best_model_zip = BEST_DIR / "best_model.zip"

    if best_model_zip.exists():
        shutil.copyfile(best_model_zip, FINAL_BEST_PATH)
        print(f"Saved best DQN model to: {FINAL_BEST_PATH}")
    else:
        model.save(str(SCRIPT_DIR / "best_dqn"))
        print(f"No eval best found, saved current model to: {FINAL_BEST_PATH}")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
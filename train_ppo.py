import shutil
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, CallbackList
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack

ENV_ID ="SpaceInvadersNoFrameskip-v4"
SCRIPT_DIR = Path(__file__).resolve().parent
LOG_DIR =SCRIPT_DIR / "logs_ppo"
CKPT_DIR =LOG_DIR / "checkpoints"
BEST_DIR =LOG_DIR / "best_model"
TENSORBOARD_DIR= LOG_DIR / "tb"

FINAL_BEST_PATH =SCRIPT_DIR / "best_ppo.zip"

TOTAL_TIMESTEPS =2_000_000
N_ENVS =4
SEED = 123


def make_env(n_envs: int, seed: int):
    env = make_atari_env(ENV_ID, n_envs=n_envs, seed=seed)
    env = VecFrameStack(env, n_stack=4)
    return env


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    BEST_DIR.mkdir(parents=True, exist_ok=True)
    TENSORBOARD_DIR.mkdir(parents=True, exist_ok=True)

    train_env= make_env(N_ENVS, SEED)
    eval_env= make_env(1, SEED + 1000)

    model = PPO(
        policy="CnnPolicy",
        env=train_env,
        learning_rate=2.5e-4,
        n_steps=128,
        batch_size=256,
        n_epochs=4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.1,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        target_kl=0.03,
        tensorboard_log=str(TENSORBOARD_DIR),
        verbose=1,
        seed=SEED,
        policy_kwargs=dict(net_arch=dict(pi=[512], vf=[512])),
    )
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(BEST_DIR),
        log_path=str(LOG_DIR /"eval"),
        eval_freq=max(50_000// N_ENVS, 1),
        n_eval_episodes=10,
        deterministic=True,
        render=False,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=max(250_000 // N_ENVS, 1),
        save_path=str(CKPT_DIR),
        name_prefix="ppo_spaceinvaders",
    )

    callbacks = CallbackList([eval_callback, checkpoint_callback])
    try:
        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=callbacks,
            tb_log_name="ppo_spaceinvaders",
            progress_bar=True,
        )
    finally:
        model.save(str(SCRIPT_DIR / "last_ppo"))

    best_model_zip = BEST_DIR / "best_model.zip"
    if best_model_zip.exists():
        shutil.copyfile(best_model_zip, FINAL_BEST_PATH)
        print(f"Saved best PPO model to: {FINAL_BEST_PATH}")
    else:
        model.save(str(SCRIPT_DIR /"best_ppo"))
        print(f"No eval best found, saved current model to: {FINAL_BEST_PATH}")
    train_env.close()
    eval_env.close()
if __name__ == "__main__":
    main()
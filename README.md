
# 👾 Space Invaders: Reinforcement Learning vs. Vision-Language Models

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Gymnasium](https://img.shields.io/badge/Gymnasium-Atari-orange.svg)
![Stable Baselines3](https://img.shields.io/badge/Stable_Baselines3-RL-brightgreen.svg)
![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-black.svg)

## 📌 Project Overview
This project explores the fundamental differences in how Artificial Intelligence agents process and react to dynamic, sequential environments. By using the classic Atari 2600 game **Space Invaders** as a testing ground, this repository pits traditional Deep Reinforcement Learning (RL) architectures against a modern, zero-shot Vision-Language Model (VLM). 

The goal is to analyze whether the generalized spatial reasoning of a frontier VLM can compete with the hyper-optimized, reward-driven reflexes of models trained specifically for the task.

---

## 🤖 The Agents

### 1. Deep Q-Network (DQN)
* **Architecture:** Value-based reinforcement learning.
* **Training:** 2,000,000 timesteps from scratch.
* **Result:** **Score of 655.0.** The DQN successfully learned to track targets and utilize the shields. The most crucial tuning step was implementing an `EvalCallback` to prevent catastrophic forgetting, capturing the model weights at their absolute peak before the policy degraded.

### 2. Proximal Policy Optimization (PPO)
* **Architecture:** Actor-Critic policy gradient method.
* **Training:** 2,000,000 timesteps using 8 parallel vector environments (`n_envs=8`).
* **Result:** **Score of 575.0.** PPO demonstrated incredible training efficiency, processing over 1,000 frames per second during training and rapidly developing a highly competent, stable survival policy.

### 3. Vision-Language Model (Qwen3.5-4B)
* **Architecture:** 4-Billion parameter multimodal foundation model.
* **Serving:** Hosted locally via Ollama.
* **Result:** **Score of 0.0.** The VLM was evaluated zero-shot, receiving 4 consecutive RGB frames per step. Despite its advanced visual reasoning, it lacked the temporal reaction speed and implicit reward understanding required to survive, often pacing aimlessly without firing.

---

## 🔬 Hardware & Technical Setup

To ensure fair evaluation and avoid API latency or costs, all inference was performed locally.

* **GPU:** NVIDIA GeForce RTX 5070 (Laptop GPU)
* **VLM Serving:** [Ollama](https://ollama.com/) 
* **VLM Engine:** Qwen3.5:4b (Prompted with `/no_think` to bypass chain-of-thought latency, achieving ~390ms per action step).

### Local VLM Deployment
To replicate the VLM agent on your own machine:
```bash
# 1. Pull the model
ollama pull qwen3.5:4b

# 2. Start the background server
ollama serve

# 3. Run the evaluation script
python vlm_agent.py --episodes 3 --api-base http://localhost:11434/v1 --model qwen3.5:4b

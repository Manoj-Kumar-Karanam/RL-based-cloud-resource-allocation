from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from cloud_env import CloudEnv
import os

LOG_DIR = "logs_negative/PPO"
MODEL_DIR = "models_negative"

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

def make_env():
    env = CloudEnv(n_pms=6, n_vms=12, max_steps=200)
    return Monitor(env, LOG_DIR)

env = DummyVecEnv([make_env])

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=3e-4,
    gamma=0.99
)

print("Training started...")
model.learn(total_timesteps=1_000_000)
print("Training finished.")

model.save(f"{MODEL_DIR}/ppo_final")

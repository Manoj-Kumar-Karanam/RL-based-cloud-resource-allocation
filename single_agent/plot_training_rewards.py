import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------
# Path to PPO monitor logs
# --------------------------------------------------
LOG_DIR = "logs_negative/PPO"
csv_path = os.path.join(LOG_DIR, "monitor.csv")

if not os.path.exists(csv_path):
    raise RuntimeError("monitor.csv not found. Did training complete successfully?")

# --------------------------------------------------
# Load monitor.csv (first row is a comment)
# --------------------------------------------------
data = pd.read_csv(csv_path, skiprows=1)

rewards = data["r"].values
episodes = np.arange(len(rewards))

# --------------------------------------------------
# Exponential Moving Average (EMA) smoothing
# --------------------------------------------------
def exponential_moving_average(x, alpha=0.01):
    ema = np.zeros_like(x, dtype=np.float32)
    ema[0] = x[0]
    for i in range(1, len(x)):
        ema[i] = alpha * x[i] + (1 - alpha) * ema[i - 1]
    return ema

smoothed_rewards = exponential_moving_average(rewards, alpha=0.01)

# --------------------------------------------------
# Plot
# --------------------------------------------------
plt.figure(figsize=(10, 5))

plt.plot(
    episodes,
    smoothed_rewards,
    label="PPO Training Reward (Smoothed)",
    linewidth=2,
    color='#2E86AB'
)

plt.xlabel("Episodes", fontsize=12)
plt.ylabel("Reward (Negative Cost)", fontsize=12)
plt.title("PPO Negative Reward Learning Curve - Cloud Resource Allocation", fontsize=14)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

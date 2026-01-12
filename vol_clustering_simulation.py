import numpy as np
import matplotlib.pyplot as plt
# parameters
omega = 0.01
alpha = 0.15
beta = 0.80
n_days = 1000
# inizialization
returns = np.zeros(n_days)
volatility = np.zeros(n_days)
V = omega / (1 - alpha - beta)  #Unconditional long term Variance
V_sigma = np.sqrt(V)  #Unconditional long term Volatility (st dev)
# recursion
current_vol_sq = V
for t in range(n_days):
    z_t = np.random.normal(0, 1)  # White Noise i.i.d.
    sigma_t = np.sqrt(current_vol_sq)
    eps_t = sigma_t * z_t
    returns[t] = eps_t
    volatility[t] = sigma_t
    # Updating
    current_vol_sq = omega + alpha * (eps_t ** 2) + beta * current_vol_sq
# Plotting
fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
ax[0].plot(returns, color='blue', lw=0.5)
ax[0].set_title("$r_t$")
ax[0].grid(True, alpha=0.2)
ax[1].plot(volatility, color='red', lw=1, label=r"$\sigma_t$")
ax[1].axhline(y=V_sigma, color='green', linestyle='--', lw=1.5, label=rf'V_$\sigma$: {V_sigma:.4f}')
ax[1].set_title(r"$\sigma_t$")
ax[1].legend(loc='upper right')
ax[1].grid(True, alpha=0.2)
plt.tight_layout()
plt.show()

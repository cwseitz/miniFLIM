import numpy as np
import matplotlib.pyplot as plt
from miniFLIM.models import MonoExp, MonoExpMLE

num_gates = 3
gate_width = 5.0
gate_step = 5.0
gate_reps = 100000 #10ms per gate
tshift = 5.0
zeta_true = 0.01
tau_true = 2.0  # ns


n_trials = 1000
tau_errors = []
zeta_errors = []

for n in range(n_trials):
    print(f'Trial {n}')
    sim = MonoExp(num_gates, gate_width, gate_step, gate_reps, tshift, zeta_true, tau_true)
    dcounts = sim.generate()

    model = MonoExpMLE(dcounts, num_gates, gate_width, gate_step, gate_reps)
    result = model.fit_mle(initial_tau=3.0, initial_tshift=1.0)
    
    if result is not None:
        tau_hat = result.x[0]
        zeta_hat = result.x[2]
        if np.abs(tau_hat-tau_true) < 2.0:
            tau_errors.append(tau_hat - tau_true)
            zeta_errors.append(zeta_hat - zeta_true)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
print(np.std(tau_errors))

axes[0].hist(tau_errors, bins=40, color='skyblue', edgecolor='black')
axes[0].axvline(0, color='red', linestyle='--')
axes[0].set_title("Error in lifetime $\\tau$")
axes[0].set_xlabel("Estimated $\\tau$ - True $\\tau$")
axes[0].set_ylabel("Count")

axes[1].hist(zeta_errors, bins=40, color='lightgreen', edgecolor='black')
axes[1].axvline(0, color='red', linestyle='--')
axes[1].set_title("Error in efficiency $\\zeta$")
axes[1].set_xlabel("Estimated $\\zeta$ - True $\\zeta$")
axes[1].set_ylabel("Count")

plt.tight_layout()
plt.show()

import numpy as np
import matplotlib.pyplot as plt
from miniFLIM.models import MonoExpMLE, MonoExp

num_gates = 1000
gate_width = 5.0
gate_step = 0.018
gate_reps = 100000
tshift = 5.0
zeta = 0.01
lifetime_true = 2.0  # ns

generator = MonoExp(
    num_gates=num_gates, 
    gate_width=gate_width, 
    gate_step=gate_step, 
    gate_reps=gate_reps, 
    tshift=tshift, 
    zeta=zeta, 
    lifetime_true=lifetime_true
    )

dcounts = generator.generate()

model = MonoExpMLE(
    dtrace=dcounts,
    num_gates=num_gates,
    gate_width=gate_width,
    gate_step=gate_step,
    gate_reps=gate_reps
)

result = model.fit_mle(initial_tau=3.0, initial_tshift=1.0)
model.plot_fit()
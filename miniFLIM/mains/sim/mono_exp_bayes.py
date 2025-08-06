import numpy as np
import matplotlib.pyplot as plt
from miniFLIM.models import MonoExp, MonoExpBayes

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

model = MonoExpBayes(
    dtrace=dcounts,
    tshift=tshift,
    num_gates=num_gates,
    gate_width=gate_width,
    gate_step=gate_step,
    gate_reps=gate_reps
)

samples = model.run_mcmc(nwalkers=32, nsteps=5000, burn=1000)
model.plot_corner()


import numpy as np
import matplotlib.pyplot as plt
from miniFLIM.models import BiExp, BiExpMLE
import corner

num_gates = 2000
gate_width = 5.0
gate_step = 0.018
gate_reps = 100000
tshift = 5.0
zeta1 = 0.01
zeta2 = 0.02
tau1 = 2.0
tau2 = 8.0

generator = BiExp(
    num_gates=num_gates, 
    gate_width=gate_width, 
    gate_step=gate_step, 
    gate_reps=gate_reps, 
    tshift=tshift, 
    zeta1=zeta1, 
    zeta2=zeta2, 
    tau1=tau1,
    tau2=tau2
)

dcounts = generator.generate()

model = BiExpMLE(
    dtrace=dcounts,
    num_gates=num_gates,
    gate_width=gate_width,
    gate_step=gate_step,
    gate_reps=gate_reps
)

model.fit_mle()
model.plot_fit()
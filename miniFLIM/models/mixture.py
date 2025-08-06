import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.optimize import minimize
from scipy.special import gammaln, betaln, softmax
from scipy.linalg import expm
from scipy.special import gammaln, expit
import emcee

class BiExp:
    def __init__(self, num_gates=1000, gate_width=0.02, gate_step=0.02, gate_reps=100000, 
                 tshift=1.0, zeta1=0.005, zeta2=0.005, tau1=1.0, tau2=4.0):
        self.num_gates = num_gates
        self.gate_width = gate_width
        self.gate_step = gate_step
        self.gate_reps = gate_reps
        self.tshift = tshift
        self.zeta1 = zeta1
        self.zeta2 = zeta2
        self.tau1 = tau1
        self.tau2 = tau2
        self.gate_starts = np.arange(0, num_gates, 1) * gate_step
        self.gate_stops = self.gate_starts + gate_width
        self.dcounts = np.zeros(num_gates, dtype=int)

    def generate(self):
        for k in range(self.num_gates):
            a = self.gate_starts[k] - self.tshift
            b = self.gate_stops[k] - self.tshift
            if b <= 0:
                continue
            a = max(a, 0)
            # Integrated biexponential decay over gate
            p1 = np.exp(-a / self.tau1) - np.exp(-b / self.tau1)
            p2 = np.exp(-a / self.tau2) - np.exp(-b / self.tau2)
            pk = self.zeta1 * p1 + self.zeta2 * p2
            pk = np.clip(pk, 0, 1)
            self.dcounts[k] = np.random.binomial(self.gate_reps, pk)
        return self.dcounts

    def plot_counts(self):
        fig,ax=plt.subplots(1,2)
        ax[0].plot(self.gate_starts, self.dcounts, 'o-', color='black', markersize=4)
        ax[0].set_xlabel("Gate start time (ns)")
        ax[0].set_ylabel("Counts")
        ax[1].plot(self.gate_starts, self.dcounts, 'o-', color='black', markersize=4)
        ax[1].set_xlabel("Gate start time (ns)")
        ax[1].set_ylabel("Counts")
        ax[1].set_yscale('log')
        plt.tight_layout()
        plt.show()


class BiExpMLE:
    def __init__(self, dtrace, num_gates=100, gate_width=1.0, gate_step=0.1, gate_reps=10000):
        self.dtrace = np.array(dtrace)
        self.gate_reps = gate_reps
        self.gate_width = gate_width
        self.gate_step = gate_step

        self.gate_starts = np.arange(0, num_gates, 1) * gate_step
        self.gate_stops = self.gate_starts + gate_width

    def integrate_single_exponential_over_gates(self, tau, tshift):
        lam = 1.0 / tau
        starts = np.maximum(self.gate_starts - tshift, 0)
        stops = np.maximum(self.gate_stops - tshift, 0)
        return np.exp(-lam * starts) - np.exp(-lam * stops)

    def neg_log_likelihood(self, params):
        tau1 = np.clip(params[0], 1e-3, 1e3)
        tau2 = np.clip(params[1], 1e-3, 1e3)
        tshift = np.clip(params[2], 0.0, 1e3)
        zeta1 = np.clip(params[3], 1e-6, 1.0)
        zeta2 = np.clip(params[4], 1e-6, 1.0)
        zeta_total = zeta1 + zeta2

        # Normalize so total zeta ≤ 1
        if zeta_total > 1.0:
            zeta1 /= zeta_total
            zeta2 /= zeta_total

        base1 = self.integrate_single_exponential_over_gates(tau1, tshift)
        base2 = self.integrate_single_exponential_over_gates(tau2, tshift)
        probs = zeta1 * base1 + zeta2 * base2
        probs = np.clip(probs, 1e-10, 1 - 1e-10)

        dtrace = self.dtrace
        N = self.gate_reps

        logL = (
            gammaln(N + 1)
            - gammaln(dtrace + 1)
            - gammaln(N - dtrace + 1)
            + dtrace * np.log(probs)
            + (N - dtrace) * np.log(1 - probs)
        )
        return -np.sum(logL)

    def fit_mle(self, initial_tau1=1.0, initial_tau2=4.0, initial_tshift=5.0,
                initial_zeta1=0.05, initial_zeta2=0.05):
        x0 = [initial_tau1, initial_tau2, initial_tshift, initial_zeta1, initial_zeta2]
        bounds = [(1e-3, 10.0), (1e-3, 10.0), (0.0, 10.0), (1e-6, 1.0), (1e-6, 1.0)]
        result = minimize(self.neg_log_likelihood, x0=x0, bounds=bounds)
        print(result)
        self.mle_result = result
        return result

    def plot_fit(self):
        if not hasattr(self, "mle_result") or not self.mle_result.success:
            raise RuntimeError("MLE fit must be run successfully before plotting.")

        tau1, tau2, tshift, zeta1, zeta2 = self.mle_result.x
        zeta_total = zeta1 + zeta2
        if zeta_total > 1.0:
            zeta1 /= zeta_total
            zeta2 /= zeta_total

        base1 = self.integrate_single_exponential_over_gates(tau1, tshift)
        base2 = self.integrate_single_exponential_over_gates(tau2, tshift)
        expected_counts = self.gate_reps * (zeta1 * base1 + zeta2 * base2)

        plt.figure(figsize=(8, 4))
        plt.plot(self.gate_starts, self.dtrace, 'o-', label='Observed counts')
        plt.plot(self.gate_starts, expected_counts, 'r-', label='Expected counts (biexp fit)')
        plt.xlabel('Gate start time')
        plt.ylabel('Counts')
        plt.legend()
        plt.title(
            f'Fit: tau1={tau1:.2f}, tau2={tau2:.2f}, tshift={tshift:.2f}, '
            + r'$\zeta_1 =$' + f'{zeta1:.2f}, ' + r'$\zeta_2 =$' + f'{zeta2:.2f}'
        )
        plt.tight_layout()
        plt.show()
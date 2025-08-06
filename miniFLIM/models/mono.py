import numpy as np
import emcee
from scipy.special import gammaln
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import corner

class MonoExp:
    def __init__(self, num_gates=1000, gate_width=0.02, gate_step=0.02, gate_reps=100000, 
                 tshift=1.0, zeta=0.01, lifetime_true=2.0):
        self.num_gates = num_gates
        self.gate_width = gate_width
        self.gate_step = gate_step
        self.gate_reps = gate_reps
        self.tshift = tshift
        self.zeta = zeta
        self.lifetime_true = lifetime_true
        self.gate_starts = np.arange(0,num_gates,1)*gate_step
        self.gate_stops = self.gate_starts + gate_width
        self.dcounts = np.zeros(num_gates, dtype=int)

    def generate(self):
        for k in range(self.num_gates):
            a = self.gate_starts[k] - self.tshift
            b = self.gate_stops[k] - self.tshift
            if b <= 0:
                continue
            a = max(a, 0)
            pk = np.exp(-a / self.lifetime_true) - np.exp(-b / self.lifetime_true)
            self.dcounts[k] = np.random.binomial(self.gate_reps, self.zeta * pk)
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


class MonoExpMLE:
    def __init__(self, dtrace, num_gates=100, gate_width=1.0, gate_step=0.1, gate_reps=10000):
        self.dtrace = np.array(dtrace)
        self.gate_reps = gate_reps
        self.gate_width = gate_width
        self.gate_step = gate_step

        self.gate_starts = np.arange(0, num_gates, 1)*gate_step
        self.gate_stops = self.gate_starts + gate_width

    def integrate_single_exponential_over_gates(self, tau, tshift):
        lam = 1.0 / tau
        starts = np.maximum(self.gate_starts - tshift, 0)
        stops = np.maximum(self.gate_stops - tshift, 0)
        return np.exp(-lam * starts) - np.exp(-lam * stops)

    def neg_log_likelihood(self, params):
        tau = np.clip(params[0], 1e-3, 1e3)
        tshift = np.clip(params[1], 0.0, 1e3)
        zeta = np.clip(params[2], 1e-6, 1.0)

        base_probs = self.integrate_single_exponential_over_gates(tau, tshift)
        probs = np.clip(zeta * base_probs, 1e-10, 1 - 1e-10)

        dtrace = self.dtrace
        N = self.gate_reps

        logL = (gammaln(N + 1)
                - gammaln(dtrace + 1)
                - gammaln(N - dtrace + 1)
                + dtrace * np.log(probs)
                + (N - dtrace) * np.log(1 - probs))
        return -np.sum(logL)

    def fit_mle(self, initial_tau=3.0, initial_tshift=5.0, initial_zeta=0.1):
        x0 = [initial_tau, initial_tshift, initial_zeta]
        bounds = [(1e-3, 10.0), (0.0, 10.0), (1e-6, 1.0)]
        result = minimize(self.neg_log_likelihood, x0=x0, bounds=bounds)
        print(result)
        self.mle_result = result
        return result

    def plot_fit(self):
        if not hasattr(self, "mle_result") or not self.mle_result.success:
            raise RuntimeError("MLE fit must be run successfully before plotting.")

        tau, tshift, amplitude = self.mle_result.x
        base_probs = self.integrate_single_exponential_over_gates(tau, tshift)
        expected_counts = self.gate_reps * amplitude * base_probs

        plt.figure(figsize=(8, 4))
        plt.plot(self.gate_starts, self.dtrace, 'o-', label='Observed counts')
        plt.plot(self.gate_starts, expected_counts, 'r-', label='Expected counts (fit)')
        plt.xlabel('Gate start time')
        plt.ylabel('Counts')
        plt.legend()
        plt.title(f'Fit: tau={tau:.2f}, tshift={tshift:.2f}, ' + r'$\zeta =$' + f'{amplitude:.2f}')
        plt.tight_layout()
        plt.show()

class MonoExpBayes:
    def __init__(self, dtrace, tshift=5.0, num_gates=100, 
                 gate_width=1.0, gate_step=0.1, gate_reps=10000):
        self.dtrace = np.array(dtrace)
        self.gate_reps = gate_reps
        self.gate_width = gate_width
        self.gate_step = gate_step
        self.tshift = tshift

        self.gate_starts = np.arange(0, num_gates, 1) * gate_step
        self.gate_stops = self.gate_starts + gate_width

    def integrate_single_exponential_over_gates(self, tau):
        lam = 1.0 / tau
        starts = np.maximum(self.gate_starts - self.tshift, 0)
        stops = np.maximum(self.gate_stops - self.tshift, 0)
        return np.exp(-lam * starts) - np.exp(-lam * stops)

    def log_likelihood(self, params):
        tau = np.clip(params[0], 1e-3, 1e3)
        zeta = np.clip(params[1], 1e-6, 1.0)

        base_probs = self.integrate_single_exponential_over_gates(tau)
        probs = np.clip(zeta * base_probs, 1e-10, 1 - 1e-10)

        dtrace = self.dtrace
        N = self.gate_reps

        logL = (gammaln(N + 1)
                - gammaln(dtrace + 1)
                - gammaln(N - dtrace + 1)
                + dtrace * np.log(probs)
                + (N - dtrace) * np.log(1 - probs))
        return np.sum(logL)

    def log_prior(self, params):
        tau, zeta = params
        if tau <= 0 or tau >= 10 or zeta <= 0 or zeta > 1:
            return -np.inf
        return 0.0

    def log_posterior(self, params):
        lp = self.log_prior(params)
        if not np.isfinite(lp):
            return -np.inf
        return lp + self.log_likelihood(params)

    def run_mcmc(self, nwalkers=32, nsteps=5000, burn=1000):
        ndim = 2
        init_tau = 3.0
        init_zeta = 0.1
        initial_pos = [np.array([init_tau, init_zeta]) + 1e-2 * np.random.randn(ndim)
                       for _ in range(nwalkers)]

        sampler = emcee.EnsembleSampler(nwalkers, ndim, self.log_posterior)
        sampler.run_mcmc(initial_pos, nsteps, progress=True)

        self.sampler = sampler
        self.samples = sampler.get_chain(discard=burn, flat=True)
        return self.samples

    def plot_corner(self):
        if not hasattr(self, 'samples'):
            raise ValueError("Run MCMC before plotting the corner plot.")
        fig = corner.corner(self.samples, labels=[r"$\tau$", r"$\zeta$"],
                            truths=None, show_titles=True, title_fmt=".3f",
                            quantiles=[0.16, 0.5, 0.84])
        plt.tight_layout()
        plt.show()

    def plot_fit(self):
        tau_post_avg = np.mean(self.samples[:,0])
        zeta_post_avg = np.mean(self.samples[:,1])
        base_probs = self.integrate_single_exponential_over_gates(tau_post_avg)
        expected_counts = self.gate_reps * zeta_post_avg * base_probs

        plt.figure(figsize=(8, 4))
        plt.plot(self.gate_starts, self.dtrace, 'o-', label='Observed counts')
        plt.plot(self.gate_starts, expected_counts, 'r-', label='Expected counts (fit)')
        plt.xlabel('Gate start time')
        plt.ylabel('Counts')
        plt.legend()
        plt.title(f'Fit: tau={tau_post_avg:.2f}, tshift={self.tshift:.2f}, ' + r'$\zeta =$' + f'{zeta_post_avg:.2f}')
        plt.tight_layout()
        plt.show()
        plt.show()

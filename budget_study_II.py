# %% importing everything 
from util import * 
from matplotlib.pyplot import * 

# Global Variable Settings
N_BUDGETS  = 7
BUDGETS    = jnp.logspace(jnp.log10(25), jnp.log10(1000), num = N_BUDGETS)
N_REPS     = 100
KEYS       = jrand.split(jrand.PRNGKey(42), N_REPS) 
COND       = 100.0 
F          = set([0,1,2,3]) # defining the set of models 
G          = nonempty_powerset(F) # returning a set of frozensets
# G          = [set([0,1,2,3]), set([0,1,2]), set([0,1]), set([0])] # nested sets
COSTS      = [1e-3, 1e-2, 1e-1, 1.0]
W          = [sum([COSTS[ind] for ind in list(inds)]) for inds in G]
L, K       = len(F), len(G) # extracting the number of levels of fidelity 
R          = [jnp.column_stack([jnp.eye(L)[:,j] for j in Si]).T for Si in G] 
GAMMA      = jnp.eye(L) * 1e-6
GAMMA_SQRT = jnp.diag(jnp.sqrt(jnp.diag(GAMMA)))
SOLVER_TOL = 1e-6 
MAX_ITER   = 1000 
SIGMA_0    = 1e-2*jnp.eye(L)
ALPHA      = jnp.array([0.25, 0.25, 0.25, 0.25]) # e3
SOCP_TOL   = 1e-10 
PIL_SPLITS = [0.3, 0.5, 0.7] # budget pilot sample split
# %% 
COST_PIL    = sum(COSTS)  # one pilot sample evaluates all four models
LAMBDA      = jnp.diag(jnp.linspace(1.0/COND, 1.0, L))
LAMBDA_SQRT = jnp.diag(jnp.sqrt(jnp.diag(LAMBDA)))
MAX_BATCH_ENTRIES = 2e7  # cap on sampled floats held at once across a lax.map batch

mu_mean, mu_conf = [], []
sigma_mean, sigma_conf = [], []
mlblue_mean, mlblue_conf = [], [] 
pil_mean = {s: [] for s in PIL_SPLITS}
pil_conf = {s: [] for s in PIL_SPLITS}
pil_n    = {s: [] for s in PIL_SPLITS}
pil_sig_mean = {s: [] for s in PIL_SPLITS}  # ||Sigma_pilot - Sigma||_2
pil_sig_conf = {s: [] for s in PIL_SPLITS}

def eigvecs(key):
    V, _ = jnp.linalg.qr(jrand.normal(key, shape = (L,L)), mode = 'complete')
    return V

def allocate(Sigma, budget):
    """Floored optimal allocation for a given (true or estimated) Sigma."""
    ns = mlblue_samples(ALPHA, R, Sigma, GAMMA, W, budget, tol = SOCP_TOL)
    return jnp.floor(jnp.stack(ns))

def pilot_sigma(key, n_pil):
    """Sigma estimated from n_pil all-model pilot samples (independent of the main data).
    The sample covariance estimates Sigma + Gamma, so Gamma is subtracted back out."""
    V = eigvecs(key)
    samp_key, noise_key = jrand.split(jrand.fold_in(key, 1), 2)
    Y = V @ LAMBDA_SQRT @ jrand.normal(samp_key, shape = (L, n_pil)) + GAMMA_SQRT @ jrand.normal(noise_key, shape = (L, n_pil))
    return matrix_cov(Y.T, Y.T) - GAMMA

for i, budget in tqdm(enumerate(BUDGETS), total = N_BUDGETS):
    budget = float(budget)

    # pass 1: every allocation, for every rep. These are traced under vmap, so they
    # cannot be array shapes; instead take a concrete per-group upper bound N_MAX.
    NS = vmap(lambda key: allocate((lambda V: V @ LAMBDA @ V.T)(eigvecs(key)), budget))(KEYS)

    # pilot splits: n_pil pilots cost n_pil * COST_PIL, the rest is reallocated with the
    # pilot Sigma. Fewer than L + 1 pilots gives a singular sample covariance, so those
    # splits are skipped (recorded as NaN) at this budget.
    SIGMAS = vmap(lambda key: (lambda V: V @ LAMBDA @ V.T)(eigvecs(key)))(KEYS)  # true Sigma per rep
    splits, SIG_PIL, NS_PIL = [], [], []
    for s in PIL_SPLITS:
        n_pil = int(s * budget // COST_PIL)
        pil_n[s].append(n_pil)
        if n_pil < L + 1:
            pil_sig_mean[s].append(jnp.nan)
            pil_sig_conf[s].append(jnp.nan)
            continue
        Sp = vmap(lambda key: pilot_sigma(key, n_pil))(KEYS)
        sig_err = vmap(lambda A: jnp.linalg.norm(A, ord = 2))(Sp - SIGMAS)
        pil_sig_mean[s].append(sig_err.mean())
        pil_sig_conf[s].append(sig_err.std()*2)
        splits.append(s)
        SIG_PIL.append(Sp)
        NS_PIL.append(vmap(lambda S: allocate(S, budget - n_pil * COST_PIL))(Sp))

    N_MAX = [int(m) for m in jnp.max(jnp.stack([NS] + NS_PIL), axis = (0, 1))]
    BATCH = max(1, int(MAX_BATCH_ENTRIES // ((2 + len(splits)) * L * max(1, sum(N_MAX)))))

    def run_rep(key, ns, sig_pils, ns_pils):
        # defining the target covariance (the true mean is zero)
        V = eigvecs(key)
        Sigma = V @ LAMBDA @ V.T

        # one draw of N_MAX[k] columns per group; each method keeps the first ns[k]
        # columns and zeros the rest. The estimators only use column sums and Y Y^T,
        # so zero columns contribute nothing and ns carries the true counts.
        full = []
        keys = jrand.split(key, K)
        for k, group in enumerate(G):
            samp_key, noise_key = jrand.split(keys[k], 2)
            full.append(R[k] @ (V @ LAMBDA_SQRT @ jrand.normal(samp_key, shape = (L, N_MAX[k])) + GAMMA_SQRT @ jrand.normal(noise_key, shape = (L, N_MAX[k]))))
        def masked(ns):
            return [full[k] * (jnp.arange(N_MAX[k]) < ns[k]) for k in range(K)]

        # EM-MLBLUE and exact-covariance MLBLUE, both with the optimal allocation
        data = masked(ns)
        mu_em, Sigma_em, _, _ = em_mlblue(
            data, ns, R, GAMMA, SIGMA_0, tol = SOLVER_TOL, max_iter = MAX_ITER
        )
        mu_mlblue = mlblue_solve(data, ns, R, Sigma, GAMMA)

        # Sigma error only over models that received samples (others are unidentifiable)
        sampled = (sum(ns[k] * R[k].sum(axis = 0) for k in range(K)) > 0).astype(Sigma.dtype)
        sigma_err = jnp.linalg.norm((Sigma_em - Sigma) * jnp.outer(sampled, sampled), ord = 2)

        # MLBLUE with pilot-estimated Sigma and the allocation computed from it
        pil_errs = [jnp.abs(ALPHA @ mlblue_solve(masked(n), n, R, S, GAMMA)) for S, n in zip(sig_pils, ns_pils)]
        pil_errs = jnp.stack(pil_errs) if pil_errs else jnp.zeros(0)

        return jnp.abs(ALPHA @ mu_em), jnp.abs(ALPHA @ mu_mlblue), sigma_err, pil_errs

    mu_errors, mlblue_errors, sigma_errors, pil_errors = lax.map(
        lambda a: run_rep(*a), (KEYS, NS, SIG_PIL, NS_PIL), batch_size = BATCH
    )

    mu_mean.append(mu_errors.mean()) 
    mu_conf.append(mu_errors.std()*2)

    sigma_mean.append(sigma_errors.mean())
    sigma_conf.append(sigma_errors.std()*2) 

    mlblue_mean.append(mlblue_errors.mean()) 
    mlblue_conf.append(mlblue_errors.std()*2)

    for s in PIL_SPLITS:
        j = splits.index(s) if s in splits else None
        pil_mean[s].append(pil_errors[:, j].mean() if j is not None else jnp.nan)
        pil_conf[s].append(pil_errors[:, j].std()*2 if j is not None else jnp.nan)

# %% 

figure(figsize=(8, 3.5), dpi = 400) 

subplot(1,2,1) 
# yscale('log')
xscale('log') 

plot(BUDGETS, mu_mean, color = 'blue', linestyle = 'dashed', marker = 's', label = "MLBLUE (EM) $\\pm 1 \\sigma$")
fill_between(BUDGETS, jnp.array(mu_mean) - jnp.array(mu_conf), jnp.array(mu_mean) + jnp.array(mu_conf), alpha = 0.6, color = 'lightblue')

plot(BUDGETS, mlblue_mean, color = 'orange', linestyle = 'dashed', marker = 's', label = "MLBLUE (exact) $\\pm 1 \\sigma$")
fill_between(BUDGETS, jnp.array(mlblue_mean) - jnp.array(mlblue_conf), jnp.array(mlblue_mean) + jnp.array(mlblue_conf), alpha = 0.6, color = 'orange')

PIL_COLORS = cm.Greens(jnp.linspace(0.4, 0.9, len(PIL_SPLITS)))
for s, c in zip(PIL_SPLITS, PIL_COLORS):
    plot(BUDGETS, pil_mean[s], color = c, linestyle = 'dotted', marker = 'o', markersize = 3, label = f"MLBLUE ({int(100*s)}% pilot)")
ylim(0, 0.08)
ylabel("$|\\alpha^\\top \\hat \\mu - \\alpha^\\top \\mu|$")
xlabel("Budget $B$")
legend(fontsize = 6)
title("Mean Error")

subplot(1,2,2) 
# yscale('log') 
xscale('log') 

plot(BUDGETS, sigma_mean, color = 'blue', linestyle = 'dashed', marker = 's', label = "MLBLUE (EM)")
fill_between(BUDGETS, jnp.array(sigma_mean) - jnp.array(sigma_conf), jnp.array(sigma_mean) + jnp.array(sigma_conf), alpha = 0.6, color = 'lightblue')
for s, c in zip(PIL_SPLITS, PIL_COLORS):
    plot(BUDGETS, pil_sig_mean[s], color = c, linestyle = 'dotted', marker = 'o', markersize = 3, label = f"Pilot ({int(100*s)}%)")
ylim(0, 1.5)
xlabel("Budget $B$")
ylabel("$||\\hat \\Sigma - \\Sigma||_2$")
legend(fontsize = 6)
title("Covariance Error")

tight_layout()
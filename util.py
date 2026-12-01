from itertools import chain, combinations
from elyza.util.imports import *  # jnp, jit, cho_solve, pi; also enables 64-bit JAX
from jax import lax
from jax.scipy.linalg import cho_factor, solve_triangular
from elyza.util.helpers import matrix_cov

# function for computing powersets excluding the empty set
def nonempty_powerset(input_set):
    s = list(input_set)
    return [set(combo) for combo in chain.from_iterable(combinations(s, r) for r in range(len(s) + 1))][1:]


def restriction_matrices(G, L):
    """R_i selects the rows of model group G[i] out of the L models."""
    return [jnp.eye(L)[jnp.array(sorted(Si))] for Si in G]


# ---------------------------------------------------------------------------
# Internal helpers. Everything is passed explicitly (no globals), and the
# loops over groups are plain Python loops, so they unroll at trace time.
# ---------------------------------------------------------------------------

def _sufficient_stats(data):
    """S1_i = sum_j y_ij and S2_i = sum_j y_ij y_ij^T for each group (data[i] is |G_i| x n_i)."""
    S1 = [Y.sum(axis = 1) for Y in data]
    S2 = [Y @ Y.T for Y in data]
    return S1, S2


def _group_terms(Sigma, Gamma, R):
    """Cholesky factor of C_i = R_i (Sigma + Gamma) R_i^T for every group."""
    return [cho_factor(Ri @ (Sigma + Gamma) @ Ri.T, lower = True) for Ri in R]


def _scatter(i, mu, ns, R, S1, S2):
    """sum_j (y_ij - R_i mu)(y_ij - R_i mu)^T from the sufficient statistics."""
    r = R[i] @ mu
    return S2[i] - jnp.outer(S1[i], r) - jnp.outer(r, S1[i]) + ns[i] * jnp.outer(r, r)


def _mlblue_mean(C, ns, R, S1):
    """mu = [sum_i n_i R_i^T C_i^{-1} R_i]^{-1} [sum_i R_i^T C_i^{-1} S1_i].

    A model with zero total samples has an all-zero row/column in Psi (and in gam),
    so Psi is singular. We put 1 on its diagonal entry: the estimate for the sampled
    models is unchanged (Psi is block diagonal across sampled/unsampled models) and
    the unsampled model gets the placeholder estimate 0.
    """
    Psi = sum(ns[i] * R[i].T @ cho_solve(C[i], R[i]) for i in range(len(R)))
    gam = sum(R[i].T @ cho_solve(C[i], S1[i]) for i in range(len(R)))
    sampled = sum(ns[i] * R[i].sum(axis = 0) for i in range(len(R))) > 0
    Psi = Psi + jnp.diag(jnp.where(sampled, 0.0, 1.0))
    return jnp.linalg.solve(Psi, gam)


def _em_step(Sigma_t, ns, R, Gamma, S1, S2):
    """One EM update. Returns (mu_hat, Sigma_next)."""
    C = _group_terms(Sigma_t, Gamma, R)

    # GLS / BLUE fixed point of the mean update
    mu_hat = _mlblue_mean(C, ns, R, S1)

    # Sigma^{t+1} = (1/N) sum_i [ n_i V_i + sum_j (m_ij - mu_hat)(m_ij - mu_hat)^T ]
    # with K_i = Sigma_t R_i^T C_i^{-1}, m_ij - mu_hat = K_i (y_ij - R_i mu_hat),
    # V_i = Sigma_t - K_i R_i Sigma_t.
    Sigma_next = jnp.zeros_like(Sigma_t)
    for i in range(len(R)):
        Ki = cho_solve(C[i], R[i] @ Sigma_t).T
        Vi = Sigma_t - Ki @ R[i] @ Sigma_t
        Sigma_next += ns[i] * Vi + Ki @ _scatter(i, mu_hat, ns, R, S1, S2) @ Ki.T
    Sigma_next = Sigma_next / jnp.sum(ns)
    return mu_hat, 0.5 * (Sigma_next + Sigma_next.T)  # symmetrize round-off


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

@jit
def mlblue_solve(data, ns, R, Sigma, Gamma):
    """MLBLUE mean estimate given a known covariance Sigma (e.g. the true one)."""
    S1, _ = _sufficient_stats(data)
    return _mlblue_mean(_group_terms(Sigma, Gamma, R), ns, R, S1)


@jit
def em_mlblue(data, ns, R, Gamma, Sigma_guess, tol = 1e-13, max_iter = 1000):
    """Joint EM estimate of (mu, Sigma), compiled end to end.

    data        : list of K arrays, data[i] has shape (|G_i|, n_i)
    ns          : (K,) array of sample sizes n_i
    R           : list of K restriction matrices, R[i] has shape (|G_i|, L)
    Gamma       : (L, L) known noise covariance
    Sigma_guess : (L, L) SPD initial covariance

    Returns (mu, Sigma, n_iter, rel_change).
    """
    S1, S2 = _sufficient_stats(data)  # computed once; each iteration is O(K L^3), not O(N)

    def cond(state):
        it, _, rel_change = state
        return (it < max_iter) & (rel_change >= tol)

    def body(state):
        it, Sigma_t, _ = state
        _, Sigma_next = _em_step(Sigma_t, ns, R, Gamma, S1, S2)
        rel_change = jnp.linalg.norm(Sigma_next - Sigma_t) / jnp.linalg.norm(Sigma_t)
        return it + 1, Sigma_next, rel_change

    init = (jnp.array(0), Sigma_guess, jnp.array(jnp.inf, dtype = Sigma_guess.dtype))
    n_iter, Sigma_hat, rel_change = lax.while_loop(cond, body, init)

    # final mean at the converged covariance
    mu_hat = _mlblue_mean(_group_terms(Sigma_hat, Gamma, R), ns, R, S1)
    return mu_hat, Sigma_hat, n_iter, rel_change


@jit
def log_marginal_likelihood(data, ns, R, Gamma, mu, Sigma):
    """Observed-data log-likelihood; EM must never decrease this."""
    S1, S2 = _sufficient_stats(data)
    C = _group_terms(Sigma, Gamma, R)
    ll = 0.0
    for i in range(len(R)):
        logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(C[i][0])))
        quad = jnp.trace(cho_solve(C[i], _scatter(i, mu, ns, R, S1, S2)))
        ll += -0.5 * (ns[i] * (logdet + R[i].shape[0] * jnp.log(2 * pi)) + quad)
    return ll


# ---------------------------------------------------------------------------
# Numerically stable sample allocation (Sec. "Numerically Stable Sample
# Allocation" of main.tex). Solves the SOCP
#
#     min_{u_1..u_K}  sum_i sqrt(w_i) || L_i^T u_i ||_2
#     s.t.            sum_i R_i^T u_i = alpha,
#
# with R_i (Sigma + Gamma) R_i^T = L_i L_i^T (L_i lower Cholesky), and recovers
#
#     n_i = B (||L_i^T u_i|| / sqrt(w_i)) / sum_j sqrt(w_j) ||L_j^T u_j||.
#
# The SOCP is solved with a log-barrier interior-point method in epigraph form,
# min sum_i c_i t_i s.t. ||L_i^T u_i|| <= t_i. The Newton KKT system is
# block-diagonal per group, so each step costs O(sum_i |S_i|^3 + L^3) through a
# Schur complement on the L equality constraints. Psi is never formed, and the
# Cholesky factors are only used through triangular solves.
# ---------------------------------------------------------------------------

def _soc_barrier(t, s):
    """Gradient and inverse Hessian of -log(t^2 - s^T s) w.r.t. x = (t, s).

    With J = diag(1, -I) and d = x^T J x: grad = -2 J x / d and
    hess^{-1} = x x^T - (d / 2) J  (closed form, no matrix inversion).
    d is formed as (t - |s|)(t + |s|) to avoid cancellation near the boundary.
    """
    ns = jnp.linalg.norm(s)
    d = (t - ns) * (t + ns)
    x = jnp.concatenate([t[None], s])
    g = jnp.concatenate([(-2.0 * t / d)[None], 2.0 * s / d])
    J = jnp.diag(jnp.concatenate([jnp.ones(1), -jnp.ones(s.size)]))
    return g, jnp.outer(x, x) - 0.5 * d * J


def _newton_direction(u, t, tau, alpha, R, A, c, pad):
    """Equality-constrained Newton step for the barrier problem at weight tau.

    Variables per group are (t_i, u_i). With s_i = A_i u_i the Hessian block is
    T_i^T H_i T_i, T_i = diag(1, A_i), whose inverse T_i^{-1} H_i^{-1} T_i^{-T} is
    applied with triangular solves against the upper-triangular A_i = L_i^T.
    The L equality constraints are eliminated through a Schur complement.
    """
    K = len(R)
    r = alpha - sum(R[i].T @ u[i] for i in range(K))     # feasibility residual
    S = jnp.diag(pad)                                    # pad rows no group covers
    EHg = jnp.zeros_like(alpha)
    grads, Hinvs = [], []
    for i in range(K):
        gb, M = _soc_barrier(t[i], A[i] @ u[i])
        g = jnp.concatenate([(gb[0] + tau * c[i])[None], A[i].T @ gb[1:]])
        M = M.at[1:, :].set(solve_triangular(A[i], M[1:, :], lower = False))
        M = M.at[:, 1:].set(solve_triangular(A[i], M[:, 1:].T, lower = False).T)
        M = 0.5 * (M + M.T)
        grads.append(g)
        Hinvs.append(M)
        S = S + R[i].T @ M[1:, 1:] @ R[i]
        EHg = EHg + R[i].T @ (M @ g)[1:]
    nu = jnp.linalg.solve(S, -EHg - r)

    du, dt, lam2 = [], [], 0.0
    for i in range(K):
        dx = -(Hinvs[i] @ (grads[i] + jnp.concatenate([jnp.zeros(1), R[i] @ nu])))
        dt.append(dx[0])
        du.append(dx[1:])
        lam2 = lam2 - grads[i] @ dx                      # Newton decrement^2
    return du, jnp.stack(dt), lam2


def _solve_stable_socp(alpha, R, A, c, tol, max_outer = 60, max_newton = 100):
    """Barrier method for min sum_i c_i ||A_i u_i|| s.t. sum_i R_i^T u_i = alpha.

    R[i] : (m_i, L) restriction matrix of group i
    A[i] : (m_i, m_i) upper-triangular invertible matrix (here L_i^T)
    Returns the list of optimal u_i.
    """
    K, dtype = len(R), alpha.dtype
    nu_b = 2.0 * K                                       # barrier parameter (2 per SOC)

    # Feasible start: split each entry of alpha evenly among the groups containing it.
    cnt = sum(Ri.sum(axis = 0) for Ri in R)
    pad = (cnt == 0).astype(dtype)
    split = jnp.where(cnt > 0, alpha / jnp.where(cnt > 0, cnt, 1.0), 0.0)
    u0 = [Ri @ split for Ri in R]
    t0 = jnp.stack([jnp.linalg.norm(A[i] @ u0[i]) + 1.0 for i in range(K)])

    def objective(u):
        return sum(c[i] * jnp.linalg.norm(A[i] @ u[i]) for i in range(K))

    def phi(tau, u, t):
        val = tau * (c @ t)
        for i in range(K):
            ns = jnp.linalg.norm(A[i] @ u[i])
            d = (t[i] - ns) * (t[i] + ns)
            val = jnp.where(t[i] > ns, val - jnp.log(jnp.maximum(d, jnp.finfo(dtype).tiny)), jnp.inf)
        return val

    def centre(tau, u, t):
        def cond(state):
            it, _, _, lam2, stalled = state
            return (it < max_newton) & (lam2 > 1e-14) & ~stalled

        def body(state):
            it, u, t, _, _ = state
            du, dt, lam2 = _newton_direction(u, t, tau, alpha, R, A, c, pad)
            f0 = phi(tau, u, t)

            # backtracking line search: stay inside the cones with Armijo decrease
            def ls_cond(step):
                un = [u[i] + step * du[i] for i in range(K)]
                return (step >= 1e-14) & ~(phi(tau, un, t + step * dt) <= f0 - 0.25 * step * lam2)
            step = lax.while_loop(ls_cond, lambda s: 0.5 * s, jnp.asarray(1.0, dtype))

            ok = step >= 1e-14
            step = jnp.where(ok, step, 0.0)
            u = [u[i] + step * du[i] for i in range(K)]
            return it + 1, u, t + step * dt, lam2, ~ok

        init = (jnp.array(0), u, t, jnp.asarray(jnp.inf, dtype), jnp.array(False))
        _, u, t, _, _ = lax.while_loop(cond, body, init)
        return u, t

    def outer_cond(state):
        k, _, _, _, done = state
        return (k < max_outer) & ~done

    def outer_body(state):
        k, tau, u, t, _ = state
        u, t = centre(tau, u, t)
        done = nu_b / tau <= tol * objective(u)          # duality gap <= tol * objective
        return k + 1, jnp.where(done, tau, 10.0 * tau), u, t, done

    init = (jnp.array(0), nu_b / (c @ t0), u0, t0, jnp.array(False))
    _, _, u, _, _ = lax.while_loop(outer_cond, outer_body, init)
    return u


@jit
def mlblue_samples(alpha, R, Sigma, Gamma, w = None, B = 1.0, tol = 1e-10):
    """Optimal (relaxed) MLBLUE sample allocation via the numerically stable SOCP.

    alpha : (L,) weights of the target linear combination alpha^T mu
    R     : list of K restriction matrices, R[i] has shape (|S_i|, L)
    Sigma : (L, L) model covariance
    Gamma : (L, L) noise covariance
    w     : (K,) cost of one sample of each group, strictly positive (default: all ones)
    B     : total budget, sum_i w_i n_i = B (default: 1)
    tol   : relative duality-gap tolerance of the interior-point solve

    Every model with nonzero weight in alpha must appear in at least one group
    (this cannot be checked under jit). Returns a list of K non-negative n_i.
    """
    K = len(R)
    w = jnp.ones(K) if w is None else jnp.asarray(w, dtype = Sigma.dtype)
    alpha = jnp.asarray(alpha, dtype = Sigma.dtype)

    # Scale-free internal problem: u* is invariant to scaling alpha, (Sigma+Gamma) and w
    # up to a common factor, and n* depends only on ratios.
    SG = Sigma + Gamma
    SG = 0.5 * (SG + SG.T)
    SG = SG / jnp.max(jnp.diag(SG))
    # R_i (Sigma + Gamma) R_i^T = L_i L_i^T with L_i lower; the SOCP uses ||L_i^T u_i||.
    A = [jnp.linalg.cholesky(Ri @ SG @ Ri.T).T for Ri in R]
    c = jnp.sqrt(w / jnp.max(w))

    u = _solve_stable_socp(alpha / jnp.linalg.norm(alpha), R, A, c, tol)

    norms = jnp.stack([jnp.linalg.norm(A[i] @ u[i]) for i in range(K)])
    n = B * (norms / jnp.sqrt(w)) / jnp.sum(jnp.sqrt(w) * norms)
    return [n[i] for i in range(K)]

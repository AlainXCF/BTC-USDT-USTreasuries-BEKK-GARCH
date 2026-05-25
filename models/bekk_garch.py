import numpy, pandas, matplotlib, scipy, statsmodels, arch, numba

for pkg in [numpy, pandas, matplotlib, scipy, statsmodels, arch, numba]:
    print(f"{pkg.__name__}: {pkg.__version__}")


import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import jarque_bera, chi2, norm
from statsmodels.tsa.stattools import adfuller, pacf
from statsmodels.stats.diagnostic import het_arch
from arch.unitroot import PhillipsPerron
from numba import njit


# 1. DATA LOADING & LOG RETURNS
DATA_PATH = "/Users/alainfocquet/Programs/Thesis - BTC GARCH/data/Merged_BTC_SHY_USDT_daily2_2020.csv"

df = pd.read_csv(DATA_PATH, parse_dates=["date"], index_col="date")
df = df.dropna()

# Log returns
returns = np.log(df).diff().dropna()
returns.columns = ["BTC", "SHY", "USDT"]

print("=" * 70)
print("BEKK-MGARCH ANALYSIS: BTC, SHY, USDT")
print("Following Katsiampa et al. (2019)")
print("=" * 70)
print(f"\nSample period: {returns.index[0].date()} to {returns.index[-1].date()}")
print(f"Number of observations: {len(returns)}")


# 2. DESCRIPTIVE STATISTICS LOG RETURNS
def arch_lm_test(y, nlags):
    """Engle's ARCH-LM test."""
    stat, pval, _, _ = het_arch(y, nlags=nlags)
    return stat, pval


def signif_stars(pval):
    if pval < 0.01:
        return "***"
    elif pval < 0.05:
        return "**"
    elif pval < 0.1:
        return "*"
    return ""


print("\n" + "=" * 70)
print("TABLE 1: DESCRIPTIVE STATISTICS LOG RETURNS")
print("=" * 70)

stats_data = {}
for col in ["BTC", "SHY", "USDT"]:
    r = returns[col].values
    jb_stat, jb_pval = jarque_bera(r)
    arch1_stat, arch1_pval = arch_lm_test(r, 1)
    arch5_stat, arch5_pval = arch_lm_test(r, 5)

    stats_data[col] = {
        "Mean": np.mean(r),
        "Median": np.median(r),
        "Maximum": np.max(r),
        "Minimum": np.min(r),
        "Std. Dev.": np.std(r, ddof=1),
        "Skewness": pd.Series(r).skew(),
        "Kurtosis": pd.Series(r).kurtosis() + 3,
        "JB": f"{jb_stat:.3f}{signif_stars(jb_pval)}",
        "  (p-value)": f"({jb_pval:.4f})",
        "ARCH(1)": f"{arch1_stat:.4f}{signif_stars(arch1_pval)}",
        "  ARCH(1) p": f"({arch1_pval:.4f})",
        "ARCH(5)": f"{arch5_stat:.4f}{signif_stars(arch5_pval)}",
        "  ARCH(5) p": f"({arch5_pval:.4f})",
    }

stats_df = pd.DataFrame(stats_data)
print(stats_df.to_string())


# 3. UNIT ROOT TESTS
print("\n" + "=" * 70)
print("TABLE 2: UNIT ROOT TESTS")
print("=" * 70)

for panel_name, regression, trend in [
    ("Panel A: Constant", "c", "c"),
    ("Panel B: Constant and Linear Trend", "ct", "ct"),
]:
    print(f"\n{panel_name}")
    print(f"{'':>8} {'BTC':>22} {'SHY':>22} {'USDT':>22}")

    adf_results = {}
    for col in ["BTC", "SHY", "USDT"]:
        stat, pval, *_ = adfuller(returns[col].values, regression=regression)
        adf_results[col] = (stat, pval)
    print(f"{'ADF':>8}", end="")
    for col in ["BTC", "SHY", "USDT"]:
        stat, pval = adf_results[col]
        print(f"  {stat:>12.5f}{signif_stars(pval):>3}", end="     ")
    print()
    print(f"{'':>8}", end="")
    for col in ["BTC", "SHY", "USDT"]:
        _, pval = adf_results[col]
        print(f"  {'(' + f'{pval:.4f}' + ')':>15}", end="    ")
    print()

    pp_results = {}
    for col in ["BTC", "SHY", "USDT"]:
        pp = PhillipsPerron(returns[col].values, trend=trend)
        pp_results[col] = (pp.stat, pp.pvalue)
    print(f"{'PP':>8}", end="")
    for col in ["BTC", "SHY", "USDT"]:
        stat, pval = pp_results[col]
        print(f"  {stat:>12.5f}{signif_stars(pval):>3}", end="     ")
    print()
    print(f"{'':>8}", end="")
    for col in ["BTC", "SHY", "USDT"]:
        _, pval = pp_results[col]
        print(f"  {'(' + f'{pval:.4f}' + ')':>15}", end="    ")
    print()


# 4. CORRELATION MATRIX
print("\n" + "=" * 70)
print("TABLE 3: PEARSON CORRELATION MATRIX")
print("=" * 70)

corr = returns.corr()
print(corr.to_string(float_format=lambda x: f"{x:.6f}"))


# 5. BIVARIATE BEKK-GARCH(1,1) MODEL - NUMBA-ACCELERATED
@njit(cache=True)
def _bekk_negloglik(
    mu0, mu1, c11, c12, c22, a11, a12, a21, a22, b11, b12, b21, b22, Y, H0
):

    T = Y.shape[0]

    # Build constant matrix C'C (C is upper triangular)
    ctc00 = c11 * c11
    ctc01 = c11 * c12
    ctc11 = c12 * c12 + c22 * c22

    # Current H
    h00 = H0[0, 0]
    h01 = H0[0, 1]
    h11 = H0[1, 1]

    loglik = 0.0

    for t in range(1, T):
        e0 = Y[t - 1, 0] - mu0
        e1 = Y[t - 1, 1] - mu1

        # outer product: ee' = [[e0*e0, e0*e1], [e0*e1, e1*e1]]
        ee00 = e0 * e0
        ee01 = e0 * e1
        ee11 = e1 * e1

        # A' (ee') A — expand manually for 2x2
        # A' = [[a11, a21], [a12, a22]]
        # (A' ee')_{ij} = sum_k A'_{ik} ee_{kj}
        # Then (A' ee' A)_{ij} = sum_k (A' ee')_{ik} A_{kj}
        tmp00 = a11 * ee00 + a21 * ee01
        tmp01 = a11 * ee01 + a21 * ee11
        tmp10 = a12 * ee00 + a22 * ee01
        tmp11 = a12 * ee01 + a22 * ee11

        aea00 = tmp00 * a11 + tmp01 * a21
        aea01 = tmp00 * a12 + tmp01 * a22
        aea11 = tmp10 * a12 + tmp11 * a22

        # B' H_{t-1} B
        tmp00 = b11 * h00 + b21 * h01
        tmp01 = b11 * h01 + b21 * h11
        tmp10 = b12 * h00 + b22 * h01
        tmp11 = b12 * h01 + b22 * h11

        bhb00 = tmp00 * b11 + tmp01 * b21
        bhb01 = tmp00 * b12 + tmp01 * b22
        bhb11 = tmp10 * b12 + tmp11 * b22

        # H_t = C'C + A'ee'A + B'HB
        h00 = ctc00 + aea00 + bhb00
        h01 = ctc01 + aea01 + bhb01
        h11 = ctc11 + aea11 + bhb11

        # Check positive definiteness: det > 0 and h00 > 0
        det = h00 * h11 - h01 * h01
        if det <= 1e-14 or h00 <= 1e-14:
            return 1e10

        # Log-likelihood contribution for observation t
        et0 = Y[t, 0] - mu0
        et1 = Y[t, 1] - mu1

        # inv(H) @ e using 2x2 formula
        inv_det = 1.0 / det
        q = (h11 * et0 * et0 - 2.0 * h01 * et0 * et1 + h00 * et1 * et1) * inv_det
        log_det = np.log(det)

        loglik += -0.5 * (2.0 * np.log(2.0 * np.pi) + log_det + q)

    return -loglik  # negative for minimization


def pack_params(mu, C, A, B):
    return np.concatenate([mu, [C[0, 0], C[0, 1], C[1, 1]], A.ravel(), B.ravel()])


def unpack_params(theta):
    mu = theta[0:2]
    C = np.array([[theta[2], theta[3]], [0.0, theta[4]]])
    A = theta[5:9].reshape(2, 2)
    B = theta[9:13].reshape(2, 2)
    return mu, C, A, B


def bekk_negloglik_wrapper(theta, Y, H0):
    return _bekk_negloglik(
        theta[0],
        theta[1],
        theta[2],
        theta[3],
        theta[4],
        theta[5],
        theta[6],
        theta[7],
        theta[8],
        theta[9],
        theta[10],
        theta[11],
        theta[12],
        Y,
        H0,
    )


def bekk_H_series(theta, Y):
    """Compute full conditional covariance series for plotting."""
    mu, C, A, B = unpack_params(theta)
    T = Y.shape[0]
    eps = Y - mu

    H0 = np.cov(eps.T)
    H_all = np.zeros((T, 2, 2))
    H_all[0] = H0
    CtC = C.T @ C

    h00, h01, h11 = H0[0, 0], H0[0, 1], H0[1, 1]

    for t in range(1, T):
        e = eps[t - 1]
        ee = np.outer(e, e)
        H_prev = np.array([[h00, h01], [h01, h11]])
        H_new = CtC + A.T @ ee @ A + B.T @ H_prev @ B
        h00, h01, h11 = H_new[0, 0], H_new[0, 1], H_new[1, 1]
        H_all[t] = H_new

    return H_all


def estimate_bekk(Y, pair_name, n_restarts=8):
    T = Y.shape[0]
    eps_init = Y - Y.mean(axis=0)
    H0 = np.cov(eps_init.T)

    # Warm up JIT
    _ = _bekk_negloglik(
        0.0,
        0.0,
        0.01,
        0.0,
        0.01,
        0.3,
        0.0,
        0.0,
        0.3,
        0.9,
        0.0,
        0.0,
        0.9,
        Y[:10].copy(),
        H0.copy(),
    )

    best_result = None
    best_val = np.inf

    for restart in range(n_restarts):
        mu0 = Y.mean(axis=0)
        if restart == 0:
            S = np.cov(Y.T)
            L = np.linalg.cholesky(S * 0.05 + np.eye(2) * 1e-8)
            C0 = np.triu(L.T)
            A0 = np.eye(2) * 0.3
            B0 = np.eye(2) * 0.9
        else:
            scale = np.sqrt(np.diag(np.cov(Y.T)))
            C0 = np.triu(np.diag(scale * (0.1 + 0.1 * np.random.rand(2))))
            C0[0, 1] = np.random.randn() * scale.mean() * 0.02
            A0 = (
                np.eye(2) * (0.15 + 0.25 * np.random.rand())
                + np.random.randn(2, 2) * 0.05
            )
            B0 = (
                np.eye(2) * (0.75 + 0.2 * np.random.rand())
                + np.random.randn(2, 2) * 0.02
            )

        theta0 = pack_params(mu0, C0, A0, B0)

        try:
            result = minimize(
                bekk_negloglik_wrapper,
                theta0,
                args=(Y, H0),
                method="Nelder-Mead",
                options={
                    "maxiter": 80000,
                    "maxfev": 200000,
                    "xatol": 1e-10,
                    "fatol": 1e-10,
                },
            )
            if result.fun < best_val:
                best_val = result.fun
                best_result = result
        except Exception:
            continue

    if best_result is None:
        raise RuntimeError(f"Optimization failed for {pair_name}")

    # Refine with L-BFGS-B
    try:
        refined = minimize(
            bekk_negloglik_wrapper,
            best_result.x,
            args=(Y, H0),
            method="L-BFGS-B",
            options={"maxiter": 20000, "ftol": 1e-14},
        )
        if refined.fun <= best_result.fun + 1e-6:
            best_result = refined
    except Exception:
        pass

    # Second refinement with Powell
    try:
        refined2 = minimize(
            bekk_negloglik_wrapper,
            best_result.x,
            args=(Y, H0),
            method="Powell",
            options={"maxiter": 20000, "ftol": 1e-14},
        )
        if refined2.fun <= best_result.fun + 1e-6:
            best_result = refined2
    except Exception:
        pass

    return best_result


def compute_std_errors(theta, Y, H0):
    """Numerical Hessian via central finite differences."""
    n = len(theta)
    eps_fd = 1e-5
    H = np.zeros((n, n))

    for i in range(n):
        for j in range(i, n):
            t_pp = theta.copy()
            t_pp[i] += eps_fd
            t_pp[j] += eps_fd
            t_pm = theta.copy()
            t_pm[i] += eps_fd
            t_pm[j] -= eps_fd
            t_mp = theta.copy()
            t_mp[i] -= eps_fd
            t_mp[j] += eps_fd
            t_mm = theta.copy()
            t_mm[i] -= eps_fd
            t_mm[j] -= eps_fd

            H[i, j] = (
                bekk_negloglik_wrapper(t_pp, Y, H0)
                - bekk_negloglik_wrapper(t_pm, Y, H0)
                - bekk_negloglik_wrapper(t_mp, Y, H0)
                + bekk_negloglik_wrapper(t_mm, Y, H0)
            ) / (4 * eps_fd**2)
            H[j, i] = H[i, j]

    try:
        H_inv = np.linalg.inv(H)
        se = np.sqrt(np.abs(np.diag(H_inv)))
    except np.linalg.LinAlgError:
        se = np.full(n, np.nan)
    return se


def print_bekk_results(theta, se, Y, pair_name, asset_names):
    T = Y.shape[0]
    eps_init = Y - Y.mean(axis=0)
    H0 = np.cov(eps_init.T)

    ll = -bekk_negloglik_wrapper(theta, Y, H0)
    n_params = len(theta)
    aic = -2 * ll / T + 2 * n_params / T
    sic = -2 * ll / T + n_params * np.log(T) / T
    hq = -2 * ll / T + 2 * n_params * np.log(np.log(T)) / T

    param_names = [
        f"mu1 ({asset_names[0]})",
        f"mu2 ({asset_names[1]})",
        "c11",
        "c12",
        "c22",
        "a11",
        "a12",
        "a21",
        "a22",
        "b11",
        "b12",
        "b21",
        "b22",
    ]

    print(f"\n{'─' * 60}")
    print(f"  BEKK-GARCH(1,1) Results: {pair_name}")
    print(f"{'─' * 60}")
    print(f"  {'Parameter':>15}  {'Estimate':>12}  {'Std.Err':>10}  {'p-value':>10}")
    print(f"  {'─' * 55}")

    for name, val, stderr in zip(param_names, theta, se):
        if np.isnan(stderr) or stderr < 1e-15:
            pval_str = "   N/A"
            sig = ""
        else:
            z = abs(val / stderr)
            pval = 2 * (1 - norm.cdf(z))
            sig = signif_stars(pval)
            pval_str = f"{pval:.4f}"
        print(f"  {name:>15}  {val:>12.6f}  {stderr:>10.6f}  {pval_str:>8} {sig}")

    print(f"\n  {'Log-Likelihood':>15}  {ll:>12.3f}")
    print(f"  {'AIC':>15}  {aic:>12.6f}")
    print(f"  {'SIC':>15}  {sic:>12.6f}")
    print(f"  {'HQ':>15}  {hq:>12.6f}")

    # LR test: H0: a12 = a21 = b12 = b21 = 0
    theta_diag = theta.copy()
    theta_diag[6] = 0.0  # a12
    theta_diag[7] = 0.0  # a21
    theta_diag[10] = 0.0  # b12
    theta_diag[11] = 0.0  # b21
    ll_restricted = -bekk_negloglik_wrapper(theta_diag, Y, H0)
    lr_stat = 2 * (ll - ll_restricted)
    if lr_stat < 0:
        lr_stat = 0.0
    lr_pval = 1 - chi2.cdf(lr_stat, df=4)
    print(f"  {'LR statistic':>15}  {lr_stat:>12.4f}{signif_stars(lr_pval)}")
    print(f"  {'':>15}  {'(' + f'{lr_pval:.4f}' + ')':>12}")

    return ll, aic, sic, hq


# 6. ESTIMATE ALL THREE PAIR-WISE MODELS
pairs = [
    ("BTC-SHY", ["BTC", "SHY"]),
    ("BTC-USDT", ["BTC", "USDT"]),
    ("SHY-USDT", ["SHY", "USDT"]),
]

results = {}

print("\n" + "=" * 70)
print("TABLE 4: BEKK MODEL PARAMETER ESTIMATES")
print("=" * 70)

for pair_name, (asset1, asset2) in pairs:
    print(f"\nEstimating {pair_name}...", flush=True)
    Y = returns[[asset1, asset2]].values
    eps_init = Y - Y.mean(axis=0)
    H0 = np.cov(eps_init.T)

    result = estimate_bekk(Y, pair_name, n_restarts=8)
    se = compute_std_errors(result.x, Y, H0)
    print_bekk_results(result.x, se, Y, pair_name, [asset1, asset2])

    H_series = bekk_H_series(result.x, Y)
    results[pair_name] = {
        "theta": result.x,
        "H_series": H_series,
        "assets": (asset1, asset2),
        "loglik": -result.fun,
    }


# 7. CONDITIONAL CORRELATION PLOTS
print("\n" + "=" * 70)
print("GENERATING CONDITIONAL CORRELATION PLOTS")
print("=" * 70)

fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
dates = returns.index

for idx, (pair_name, res) in enumerate(results.items()):
    H = res["H_series"]
    h11 = H[:, 0, 0]
    h22 = H[:, 1, 1]
    h12 = H[:, 0, 1]
    cond_corr = h12 / np.sqrt(h11 * h22)

    ax = axes[idx]
    ax.plot(dates, cond_corr, linewidth=0.5, color="black")
    ax.set_title(f"Conditional Correlation: {pair_name}", fontsize=13)
    ax.set_ylabel("Correlation")
    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
    ax.grid(True, alpha=0.3)

    print(f"\n{pair_name} conditional correlation:")
    print(f"  Mean: {np.nanmean(cond_corr):.4f}")
    print(f"  Std:  {np.nanstd(cond_corr):.4f}")
    print(f"  Min:  {np.nanmin(cond_corr):.4f}")
    print(f"  Max:  {np.nanmax(cond_corr):.4f}")

axes[-1].set_xlabel("Date")
plt.tight_layout()
plt.savefig(
    "/Users/alainfocquet/Programs/Thesis - BTC GARCH/models/bekk_conditional_correlations.png",
    dpi=200,
    bbox_inches="tight",
)
print("\nPlot saved to models/bekk_conditional_correlations.png")


# 7b. EXPORT CONDITIONAL CORRELATIONS WITH PEAK DETECTION
print("\n" + "=" * 70)
print("EXPORTING CONDITIONAL CORRELATION CSVs WITH PEAKS")
print("=" * 70)

for pair_name, res in results.items():
    H = res["H_series"]
    h11 = H[:, 0, 0]
    h22 = H[:, 1, 1]
    h12 = H[:, 0, 1]
    cond_corr = h12 / np.sqrt(h11 * h22)

    # Detect sudden big peaks: day-over-day absolute change exceeding 2 std devs
    diff = np.abs(np.diff(cond_corr, prepend=cond_corr[0]))
    threshold = np.mean(diff) + 2 * np.std(diff)
    peaks = np.where(diff > threshold, cond_corr, np.nan)

    export_df = pd.DataFrame(
        {
            "date": dates,
            "conditional_correlation": cond_corr,
            "peak": peaks,
        }
    )

    filename = f"bekk_corr_{pair_name.replace('-', '_')}.csv"
    filepath = f"/Users/alainfocquet/Programs/Thesis - BTC GARCH/models/{filename}"
    export_df.to_csv(filepath, index=False)

    n_peaks = np.sum(~np.isnan(peaks))
    print(f"\n{pair_name}: saved to models/{filename}")
    print(f"  Peak threshold (|delta_corr|): {threshold:.4f}")
    print(f"  Number of peaks detected: {int(n_peaks)}")


# 8. CONDITIONAL VARIANCE PLOTS
fig, axes = plt.subplots(3, 2, figsize=(16, 12))

for idx, (pair_name, res) in enumerate(results.items()):
    H = res["H_series"]
    a1, a2 = res["assets"]

    axes[idx, 0].plot(dates, H[:, 0, 0], linewidth=0.5, color="steelblue")
    axes[idx, 0].set_title(
        f"Conditional Variance: {a1} (pair: {pair_name})", fontsize=11
    )
    axes[idx, 0].set_ylabel("Variance")
    axes[idx, 0].grid(True, alpha=0.3)

    axes[idx, 1].plot(dates, H[:, 1, 1], linewidth=0.5, color="steelblue")
    axes[idx, 1].set_title(
        f"Conditional Variance: {a2} (pair: {pair_name})", fontsize=11
    )
    axes[idx, 1].set_ylabel("Variance")
    axes[idx, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(
    "/Users/alainfocquet/Programs/Thesis - BTC GARCH/models/bekk_conditional_variances.png",
    dpi=200,
    bbox_inches="tight",
)
print("Plot saved to models/bekk_conditional_variances.png")


# 8b. EXPORT CONDITIONAL VARIANCES WITH PEAK DETECTION
print("\n" + "=" * 70)
print("EXPORTING CONDITIONAL VARIANCE CSVs WITH PEAKS")
print("=" * 70)

for pair_name, res in results.items():
    H = res["H_series"]
    a1, a2 = res["assets"]

    for asset_idx, asset_name in enumerate([a1, a2]):
        cond_var = H[:, asset_idx, asset_idx]

        diff = np.abs(np.diff(cond_var, prepend=cond_var[0]))
        threshold = np.mean(diff) + 2 * np.std(diff)
        peaks = np.where(diff > threshold, cond_var, np.nan)

        export_df = pd.DataFrame(
            {
                "date": dates,
                "conditional_variance": cond_var,
                "peak": peaks,
            }
        )

        filename = f"bekk_var_{asset_name}_{pair_name.replace('-', '_')}.csv"
        filepath = f"/Users/alainfocquet/Programs/Thesis - BTC GARCH/models/{filename}"
        export_df.to_csv(filepath, index=False)

        n_peaks = np.sum(~np.isnan(peaks))
        print(f"\n{asset_name} (pair {pair_name}): saved to models/{filename}")
        print(f"  Peak threshold (|delta_var|): {threshold:.6f}")
        print(f"  Number of peaks detected: {int(n_peaks)}")


# 9. SUMMARY OF SPILLOVER EFFECTS
print("\n" + "=" * 70)
print("SUMMARY OF VOLATILITY SPILLOVER EFFECTS")
print("=" * 70)

for pair_name, res in results.items():
    theta = res["theta"]
    mu, C, A, B = unpack_params(theta)
    a1, a2 = res["assets"]

    print(f"\n{pair_name}:")
    print(f"  Own ARCH effects:  a11={A[0, 0]:.4f} ({a1}), a22={A[1, 1]:.4f} ({a2})")
    print(f"  Own GARCH effects: b11={B[0, 0]:.4f} ({a1}), b22={B[1, 1]:.4f} ({a2})")
    print(
        f"  Shock spillovers:  a12={A[0, 1]:.4f} ({a1}->{a2}), a21={A[1, 0]:.4f} ({a2}->{a1})"
    )
    print(
        f"  Vol. spillovers:   b12={B[0, 1]:.4f} ({a1}->{a2}), b21={B[1, 0]:.4f} ({a2}->{a1})"
    )
    print(
        f"  |aii| < |bii|: {abs(A[0, 0]) < abs(B[0, 0])} ({a1}), {abs(A[1, 1]) < abs(B[1, 1])} ({a2})"
    )

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)

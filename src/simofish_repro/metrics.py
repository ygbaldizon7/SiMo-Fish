"""Descriptor-level statistics used for the reported analysis.

Sample variances/covariance (ddof=1); finite paired observations only.
A constant identical pair has undefined CCC (0/0), represented by NaN.
"""
import numpy as np

EPS = 1e-9
INDIVIDUAL = ('mean_speed_px_s', 'speed_std_px_s', 'cumulative_distance_px',
              'net_displacement_px', 'path_efficiency', 'mean_abs_turn_rate_rad_s')
GROUP = ('mean_nnd_px', 'dispersion_px', 'convex_hull_area_px2',
         'mean_group_speed_px_s', 'polarization')


def agreement(reference, predicted, clusters=None, bootstrap=2000, seed=42):
    x, y = np.asarray(reference, float), np.asarray(predicted, float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    n = len(x)
    if not n:
        raise ValueError('No finite paired observations')
    d = y - x
    sd = np.std(d, ddof=1) if n > 1 else np.nan
    den = (np.var(x, ddof=1) + np.var(y, ddof=1) + (x.mean()-y.mean())**2) if n > 1 else np.nan
    ccc = 2*np.cov(x, y, ddof=1)[0, 1]/den if n > 1 and den > 0 else np.nan
    result = dict(n=n, MAE=float(np.abs(d).mean()), RMSE=float(np.sqrt(np.mean(d*d))),
                  sMAPE_percent=float(np.mean(200*np.abs(d)/(np.abs(x)+np.abs(y)+EPS))),
                  CCC=float(ccc), BA_bias=float(d.mean()),
                  BA_LoA_low=float(d.mean()-1.96*sd), BA_LoA_high=float(d.mean()+1.96*sd))
    if clusters is not None:
        labels = np.asarray(clusters)[valid]
        unique = np.unique(labels)
        count = np.array([np.sum(labels == c) for c in unique])
        abs_sum = np.array([np.abs(d[labels == c]).sum() for c in unique])
        signed_sum = np.array([d[labels == c].sum() for c in unique])
        # Sample complete clips with replacement; observations retain their weights.
        indices = np.random.default_rng(seed).integers(0, len(unique), size=(bootstrap, len(unique)))
        denominator = count[indices].sum(axis=1)
        for prefix, sums in [('MAE', abs_sum), ('bias', signed_sum)]:
            lo, hi = np.percentile(sums[indices].sum(axis=1)/denominator, [2.5, 97.5])
            result[prefix+'_CI_low'], result[prefix+'_CI_high'] = float(lo), float(hi)
    return result


def perturbation_statistics(reference, perturbed):
    x, y = np.asarray(reference, float), np.asarray(perturbed, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    d = y-x
    smape = 200*np.abs(d)/(np.abs(x)+np.abs(y)+EPS)
    return dict(n=len(x), MAE=float(np.abs(d).mean()), RMSE=float(np.sqrt(np.mean(d*d))),
                mean_sMAPE_percent=float(smape.mean()), median_sMAPE_percent=float(np.median(smape)),
                bias=float(d.mean()), p95_abs_error=float(np.percentile(np.abs(d), 95)))

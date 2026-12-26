"""Beam centre and size, and the common pattern grid."""
import numpy as np
S, HALF = 48, 1.14            # grid size; half-width in beam radii
def disk(mean):
    """centre and radius of the bright-field disk; radius = sub-pixel half-height of the azimuthal profile.
    (Counting pixels above a threshold was wrong by up to 0.8 %, enough for a model to tell files apart.)"""
    n = mean.shape[0]; m = mean > 0.5 * np.percentile(mean, 99.5 if n > 64 else 90); yy, xx = np.mgrid[:n, :n]
    for _ in range(6):
        w = m * 1.0; cy, cx, R = (yy * w).sum() / w.sum(), (xx * w).sum() / w.sum(), np.sqrt(w.sum() / np.pi)
        rr = np.hypot(yy - cy, xx - cx); plate = mean[rr < .7 * R].mean(); m = (mean > .5 * plate) & (rr < 1.3 * R)
    e = np.abs(rr - R) < .25 * R; r = np.linspace(.8 * R, 1.13 * R, 200); h = .35          # local-linear smoothing of the edge
    prof = np.array([np.average(mean[e], weights=np.exp(-.5 * ((rr[e] - q) / h) ** 2)) for q in r])
    k = np.nonzero(prof < .5 * plate)[0]; assert len(k) and k[0] > 0, "no clear disk edge"; k = k[0]
    return cy, cx, r[k - 1] + (prof[k - 1] - .5 * plate) / (prof[k - 1] - prof[k]) * (r[k] - r[k - 1])

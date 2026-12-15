"""Toy checks for the Inkling/Sonnet critique of the capability-relationships handoff.
Illustrations of mechanisms, NOT evidence about Gemma. numpy only. Seeds fixed."""
import numpy as np, json, math
rng = np.random.default_rng(7)
out = {}

# ---------- Toy 1: variance trap (PCA finds numerals, not the operator) ----------
D, n, k_nuis = 64, 60, 8
Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
N = Q[:, :k_nuis]; c = Q[:, k_nuis]
def numeral_resp(m): return (rng.standard_normal((m, k_nuis)) * 3.0) @ N.T   # big, variable
noise = lambda m: rng.standard_normal((m, D)) * 0.15
R_phys = numeral_resp(n) + 0.8 * c + noise(n)     # +Δd arm: numeral part + small coherent operator part
R_irr  = numeral_resp(n) + 0.0 * c + noise(n)     # irrelevant-numeral arm: numeral part only
Xc = R_phys - R_phys.mean(0)
_, S, Vt = np.linalg.svd(Xc, full_matrices=False)
cos_pca = abs(Vt[0] @ c)
dm = R_phys.mean(0) - R_irr.mean(0); dm /= np.linalg.norm(dm); cos_dm = abs(dm @ c)
def coherence(R): return float(np.sum(R.mean(0)**2) / np.mean(np.sum(R**2, 1)))
# deflate nuisance subspace estimated from the irrelevant arm only
Ui, Si, Vti = np.linalg.svd(R_irr - R_irr.mean(0), full_matrices=False)
sig2 = np.median(Si**2) / n
edge = sig2 * (1 + math.sqrt(D / n))**2            # Marchenko-Pastur bulk edge, no tuned constant
k_hat = int(np.sum(Si**2 / n > edge))
P = np.eye(D) - Vti[:k_hat].T @ Vti[:k_hat]
rho_full, rho_defl = coherence(R_phys), coherence(R_phys @ P)
# sign-flip permutation null for coherence (deflated)
Rd = R_phys @ P
null = [coherence(Rd * rng.choice([-1, 1], size=(n, 1))) for _ in range(2000)]
dmd = (R_phys @ P).mean(0); dmd /= np.linalg.norm(dmd)
out['toy1'] = dict(cos_deflated_mean_with_operator=round(float(abs(dmd @ c)), 3), cos_top_pc_with_operator=round(float(cos_pca), 3), cos_mean_difference_with_operator=round(float(cos_dm), 3),
                   nuisance_dims_found=k_hat, true_nuisance_dims=k_nuis, chance_coherence=round(1 / n, 4),
                   coherence_full=round(rho_full, 4), coherence_deflated=round(rho_defl, 4),
                   perm_null_max=round(float(max(null)), 4))

# ---------- Toy 2: relational L2 is dominated by nuisance variance ----------
a = (rng.standard_normal(k_nuis) * 3.0) @ N.T
R_ref = 0.8 * c + a
R_A = -0.8 * c + a            # matches numerals exactly, FLIPS the operator
R_B = 0.8 * c + 0.7 * a       # keeps the operator, mis-scales numerals by 30%
l2 = lambda x: float(np.sum((x - R_ref)**2))
out['toy2'] = dict(L2_A_flipped_operator=round(l2(R_A), 2), L2_B_correct_operator=round(l2(R_B), 2),
                   L2_prefers='A (broken rule)' if l2(R_A) < l2(R_B) else 'B',
                   deflated_L2_A=round(float(np.sum(((R_A - R_ref) @ P)**2)), 2),
                   deflated_L2_B=round(float(np.sum(((R_B - R_ref) @ P)**2)), 2))

# ---------- Toy 3: what a flip-vs-no-flip contrast can and cannot find ----------
p, T = 64, 60000
g = rng.standard_normal(p); g /= np.linalg.norm(g)             # margin gradient (readout axis)
cap = np.linalg.qr(rng.standard_normal((p, 4)))[0]             # hidden 'capability' subspace, margin-irrelevant
m = 0.0; flips = []; nofl_match = []
for t in range(T):
    dw = rng.standard_normal(p) * 0.3 + cap @ (rng.standard_normal(4) * 1.5)   # big capability-subspace motion
    m_new = m + g @ dw
    u = -np.sign(m if m != 0 else 1.0) * dw          # orient: positive g-component = moving toward/through the boundary
    if (m > 0) != (m_new > 0): flips.append(u)
    elif abs(m) < 0.15: nofl_match.append(u)         # margin-matched controls, same orientation
    m = m_new if abs(m_new) < 1.0 else 0.0           # keep it on a knife-edge
def unit(v): return v / np.linalg.norm(v)
contrast = unit(np.mean(flips, 0) - np.mean(nofl_match, 0))
allu = np.array(flips + nofl_match); Sig = np.cov(allu.T); sg = unit(Sig @ g)
out['toy3_extra'] = dict(cos_contrast_with_Sigma_g=round(float(abs(contrast @ sg)), 3),
                         cos_g_with_Sigma_g=round(float(abs(g @ sg)), 3),
                         cap_share_of_Sigma_g=round(float(np.linalg.norm(cap.T @ sg)), 3))
out['toy3'] = dict(n_flips=len(flips), n_matched_noflip=len(nofl_match),
                   cos_flip_minus_control_with_margin_gradient=round(float(abs(contrast @ g)), 3),
                   norm_of_projection_onto_hidden_capability_subspace=round(float(np.linalg.norm(cap.T @ contrast)), 3),
                   hidden_subspace_share_of_total_update_variance=round(float(np.sum((cap.T).dot(np.cov(np.array(flips).T)).dot(cap).diagonal()) / np.trace(np.cov(np.array(flips).T))), 3))

# ---------- Toy 4: detectability (BBP) and the RMS-radius dead zone ----------
def bbp(Dm, nn): return round(1 + math.sqrt(Dm / nn), 3)    # spike variance must exceed noise variance by this factor-1
out['bbp_threshold_total_variance_ratio'] = {f'D=1536,n={nn}': bbp(1536, nn) for nn in (540, 5400, 54000)}
frac = {}
for het in (0.1, 0.5, 1.0):
    s = np.exp(rng.standard_normal(20000) * het)                       # per-step spread heterogeneity
    d = s * np.sqrt(rng.chisquare(1536, 20000) / 1536)                 # LOO hull distance, 1536-D concentration
    frac[f'lognormal_sigma={het}'] = round(float(np.mean(d > math.sqrt(np.mean(d**2)))), 3)
out['fraction_of_spotless_steps_above_RMS_radius(illustration)'] = frac
print(json.dumps(out, indent=1))
json.dump(out, open('/tmp/inkling_toys/toy_checks_output.json', 'w'), indent=1)

# ---------- hand-written SVG for Toy 1 ----------
Wd, Ht = 880, 392
def sc(x, lo, hi, a, b): return a + (x - lo) / (hi - lo) * (b - a)
px = lambda R: R @ N[:, 0]                     # a nuisance axis
py = lambda R: R @ c                           # the operator axis
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{Wd}" height="{Ht}" font-family="sans-serif" font-size="12">',
       '<rect width="100%" height="100%" fill="#fbfaf7"/>']
for i, (title, X, Y, ylab) in enumerate([
        ('What variance-ranking sees', px, lambda R: R @ Vt[1], 'PC2'),
        ('What a nuisance-controlled contrast sees', px, py, 'operator axis')]):
    ox = 40 + i * 430
    svg.append(f'<text x="{ox}" y="22" font-weight="bold">{title}</text>')
    svg.append(f'<rect x="{ox}" y="34" width="400" height="290" fill="none" stroke="#bbb"/>')
    for R, col in ((R_irr, '#8a8f98'), (R_phys, '#c9582b')):
        xs, ys = X(R), Y(R)
        for u, v in zip(xs, ys):
            svg.append(f'<circle cx="{sc(u,-10,10,ox+6,ox+394):.1f}" cy="{(sc(v,-12,12,318,40) if i==0 else sc(v,-5,5,318,40)):.1f}" r="3" fill="{col}" fill-opacity="0.75"/>')
    svg.append(f'<text x="{ox}" y="344">x: a numeral-encoding axis (wide, uninformative)   y: {ylab}</text>')
svg.append('<text x="40" y="372" fill="#c9582b">physics perturbation (+descent)</text><text x="300" y="372" fill="#666">irrelevant-numeral perturbation</text>')
svg.append('</svg>')
open('/tmp/inkling_toys/variance_trap.svg', 'w').write('\n'.join(svg))

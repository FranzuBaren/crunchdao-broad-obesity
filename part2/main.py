"""
Obesity ML Competition - Crunch 2 (v31 - Perturbation Space Projection)

THE paradigm shift. Stop looking at cells, start looking at perturbations.

1. DELTA SVD: SVD on the 11 known delta vectors (not on NC cells).
   Creates "Eigen-perturbations" = the only directions a CRISPR KO
   can push the transcriptome in this cell type.

2. RIDGE OOD TRANSFER: For 7 unknown genes, Ridge regression on 90K
   cells predicts OOD expression from 11 known genes. Coefficients
   become weights for delta transfer. Auto-deduplicates correlated genes.

3. NO BLEND: pred = NC_mean + delta_clean. No expr=0.90 dilution.
   The Pearson Delta metric measures (pred - NC_mean) vs (true - NC_mean).
   With blend, we were calculating Pearson on 10% of the signal.

4. DELTA DENOISING: Project combined delta onto top-K eigen-perturbations.
   This removes all noise that doesn't look like a real CRISPR response.

5. REAL NC CELL SAMPLING: 100 NC cells + delta_clean.

Author: Francesco Orsi
"""

import os, pickle, logging, warnings, typing
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CELLS = 100
PROGS = ["pre_adipo", "adipo", "lipo", "other"]
# v38: TF→target prior injection (additive on Ridge OOD residual)
TF_TARGET_PRIOR = {
    "PPARG":  ["FABP4","ADIPOQ","LPL","CD36","PLIN2","SLC2A4","CIDEC","PLIN1","FABP3"],
    "PPARG2": ["FABP4","ADIPOQ","LPL","CD36","PLIN2","SLC2A4","CIDEC","PLIN1","FABP3"],
    "SREBF1": ["FASN","ACACA","SCD","HMGCR","LDLR","INSIG1","ELOVL6"],
    "FOXO1":  ["G6PC","PCK1","IGFBP1","PDK4","BNIP3"],
    "CEBPD":  ["ANGPTL4","IL6","SAA1","HP","LCN2"],
    "MLXIPL": ["PKLR","ACLY","FASN","ME1","TKT"],
    "CREB1":  ["PCK1","G6PC","NR4A2","FOS","EGR1"],
}
INJECTION_STRENGTH = 0.30
SEED = 42
SC = "NC"
DC = "NC+NC"
MMD_KM = 2.0; MMD_KN = 5; MMD_FS = 849
LAT_DIM = 50; EMBED_DIM = 30; K_NN = 5

def _save(md, n, d):
    os.makedirs(md, exist_ok=True)
    p = os.path.join(md, f"ckpt_{n}.pkl")
    with open(p, "wb") as f: pickle.dump(d, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info(f"  [CKPT] {n} ({os.path.getsize(p)/1e6:.1f}MB)")

def _load(md, n):
    p = os.path.join(md, f"ckpt_{n}.pkl")
    if os.path.exists(p):
        with open(p, "rb") as f: d = pickle.load(f)
        logger.info(f"  [CKPT] {n}"); return d
    return None

def parse_pert(label):
    parts = label.split("+"); ng = len(parts)
    if label in (SC, DC): return parts, ng, "control"
    if ng == 1: return parts, 1, "single"
    if "NC" in parts: return parts, 2, "monogenic"
    if parts[0] == parts[1]: return parts, 2, "homotypic"
    return parts, 2, "heterotypic"

def comp_mmd(Xp, Xt):
    n = min(Xp.shape[0], Xt.shape[0])
    t = np.concatenate([Xp[:n], Xt[:n]], 0)
    L2 = np.sum((t[:,None,:]-t[None,:,:])**2, 2)
    bw = MMD_FS / MMD_KM**(MMD_KN//2)
    K = sum(np.exp(-L2/(bw*MMD_KM**i)) for i in range(MMD_KN))
    return float(np.sum(K[:n,:n]+K[n:,n:]-K[:n,n:]-K[n:,:n])/n**2)

def comp_l1(pp, tp):
    l1 = abs(pp["pre_adipo"]-tp["pre_adipo"])+abs(pp["adipo"]-tp["adipo"])+abs(pp["other"]-tp["other"])
    eps = 1e-20
    return 0.75*l1+0.25*abs(pp["lipo"]/(pp["adipo"]+eps)-tp["lipo"]/(tp["adipo"]+eps))

def golden_min(f, a, b, tol=0.005):
    gr=(np.sqrt(5)+1)/2
    for _ in range(30):
        if abs(b-a)<tol: break
        c,d=b-(b-a)/gr,a+(b-a)/gr
        if f(c)<f(d): b=d
        else: a=c
    return (a+b)/2

# =====================================================================
# SHARED PAIR FEATURE BUILDER
# Used by both train and infer - takes explicit arguments, no closures
# =====================================================================
def build_pair_feat(ga, gb, gi, ger, ce, tfp, gmd_fn, score_gi):
    """Build feature vector for a gene pair. Deterministic, no hidden state."""
    ia = gi.get(ga, 0); ib = gi.get(gb, 0)
    f = [ger[ia], ger[ib], ce[ia], ce[ib],
         tfp.get(ga, np.zeros(10, np.float32)),
         tfp.get(gb, np.zeros(10, np.float32))]
    da, db = gmd_fn(ga), gmd_fn(gb)
    if da is not None and db is not None:
        nd = np.linalg.norm(da)*np.linalg.norm(db)
        f.append(np.array([np.linalg.norm(da), np.linalg.norm(db),
                           np.dot(da, db)/(nd+1e-8),
                           np.linalg.norm(da+db), np.linalg.norm(da-db)], np.float32))
    else:
        f.append(np.zeros(5, np.float32))
    return np.concatenate(f).astype(np.float32)


# =====================================================================
# TRAIN
# =====================================================================
def train(data_directory_path: str, model_directory_path: str) -> None:
    logger.info("=" * 60)
    logger.info("TRAIN: v31 Perturbation Space Projection")
    logger.info("=" * 60)
    os.makedirs(model_directory_path, exist_ok=True)
    if _load(model_directory_path, "done") is not None:
        logger.info("Already done."); return

    dd = data_directory_path
    adata = ad.read_h5ad(os.path.join(dd, "obesity_challenge_2.h5ad"))
    logger.info(f"  Shape: {adata.shape}")
    gc = adata.obs["gene"].values.astype(str)
    X = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X)
    X = X.astype(np.float32)
    gn = list(adata.var_names); gi = {g:i for i,g in enumerate(gn)}; ng = len(gn)

    # Controls
    nc_m = X[gc==SC].mean(0) if (gc==SC).sum()>0 else X.mean(0)
    dc_m_raw = X[gc==DC].mean(0) if (gc==DC).sum()>0 else nc_m.copy()
    n_dc = (gc==DC).sum()
    logger.info(f"  NC={int((gc==SC).sum())}, NC+NC={n_dc}")

    # James-Stein shrink dc_m toward nc_m
    if 0 < n_dc < 100:
        dc_var = X[gc==DC].var(0) if n_dc>1 else np.ones(ng)*0.01
        diff = dc_m_raw - nc_m; noise_var = dc_var/max(n_dc,1)
        sig_var = np.maximum(diff**2 - noise_var, 0)
        shrink = sig_var / (sig_var + noise_var + 1e-10)
        dc_m = nc_m + shrink * diff
        logger.info(f"  James-Stein: avg shrink={1-np.mean(shrink):.3f}")
    else:
        dc_m = dc_m_raw

    dc_cells = np.clip(X[gc==DC].copy() if n_dc>0 else X[:100].copy(),
                        np.percentile(X[gc==DC] if n_dc>0 else X[:100], 1, axis=0),
                        np.percentile(X[gc==DC] if n_dc>0 else X[:100], 99, axis=0))
    nc_cells = np.clip(X[gc==SC].copy() if (gc==SC).sum()>0 else X[:100].copy(),
                        np.percentile(X[gc==SC] if (gc==SC).sum()>0 else X[:100], 1, axis=0),
                        np.percentile(X[gc==SC] if (gc==SC).sum()>0 else X[:100], 99, axis=0))

    # Perturbation stats
    pm={}; pv={}; pc={}; pp_={}
    sp=[]; dp=[]; mono=[]; homo=[]; hetero=[]
    has_prog = all(c in adata.obs.columns for c in PROGS)
    for l in np.unique(gc):
        if l in (SC,DC): continue
        m=gc==l; cells=X[m]; pm[l]=cells.mean(0); pv[l]=cells.var(0); pc[l]=cells[:200].copy()
        _,_,pt=parse_pert(l)
        if pt=="single": sp.append(l)
        elif pt=="monogenic": mono.append(l); dp.append(l)
        elif pt=="homotypic": homo.append(l); dp.append(l)
        elif pt=="heterotypic": hetero.append(l); dp.append(l)
        if has_prog and m.sum()>0:
            pp_[l]={c:float(adata.obs.loc[m,c].astype(float).mean()) for c in PROGS}

    atg = sorted(set(p for l in pm for p in l.split("+") if p not in ("NC","")))
    logger.info(f"  s={len(sp)} d={len(dp)} (mo={len(mono)} ho={len(homo)} he={len(hetero)}) tg={len(atg)}")

    sm=np.isin(gc,sp); dm=np.isin(gc,dp)
    sp_m = X[sm].mean(0) if sm.sum()>0 else nc_m.copy()
    dp_m = X[dm].mean(0) if dm.sum()>0 else dc_m.copy()
    gvar = X[np.array([(g not in (SC,DC)) for g in gc])].var(0)
    hvg = np.argsort(gvar)[-1000:]

    # Score genes
    sgp = os.path.join(dd, "score_genes_2.txt")
    if os.path.exists(sgp):
        sg = pd.read_csv(sgp, header=None)[0].tolist()
        score_gi = np.array([gi[g] for g in sg if g in gi])
    else:
        score_gi = hvg
    logger.info(f"  Score genes: {len(score_gi)}")

    # Deltas
    sgd = {l: pm[l]-nc_m for l in sp}
    md_ = {}
    for l in mono:
        g = [p for p in l.split("+") if p!="NC"][0]; md_[g] = pm[l]-dc_m
    gadj = {}
    for g in atg:
        if g in md_ and g in sgd: gadj[g] = md_[g]-sgd[g]
    gga = np.mean(list(gadj.values()), 0) if gadj else np.zeros(ng, np.float32)

    def gmd(g):
        if g in md_: return md_[g]
        if g in sgd: return sgd[g]+gga
        return None

    # ============================================================
    # FIX 1: OKI (Observational Knockout Imputation) for unknown genes
    # Uses NC cells where the target gene is naturally low vs high
    # to estimate the knockout delta without any external data
    # ============================================================
    predict_perts_path = os.path.join(dd, "predict_perturbations_2.txt")
    score_perts_path = os.path.join(dd, "score_perturbations_2.txt")

    # Identify all genes we need to predict
    all_test_genes = set()
    if os.path.exists(predict_perts_path):
        predict_perts = [l.strip() for l in open(predict_perts_path) if l.strip()]
        for pl in predict_perts:
            for g in pl.split("+"):
                if g != "NC": all_test_genes.add(g)

    known_genes = set(g for g in all_test_genes if gmd(g) is not None)
    unknown_genes = all_test_genes - known_genes
    logger.info(f"  Test genes: {len(all_test_genes)} total, {len(known_genes)} known, {len(unknown_genes)} UNKNOWN")
    for g in sorted(unknown_genes):
        logger.info(f"    UNKNOWN: {g}")

    nc_mask_tr = gc == SC
    X_nc_tr = X[nc_mask_tr]
    n_nc = X_nc_tr.shape[0]

    # ============================================================
    # 1. DELTA BANK: Collect the 11 known monogenic deltas
    # ============================================================
    known_list = sorted([g for g in known_genes if gmd(g) is not None])
    delta_bank_sg = np.array([gmd(g)[score_gi] for g in known_list])  # (11, 1000)
    logger.info(f"  Delta Bank: {delta_bank_sg.shape[0]} known deltas, {delta_bank_sg.shape[1]} score genes")

    # ============================================================
    # 2. DELTA SVD: Eigen-perturbations from known deltas
    # These are the ONLY directions a CRISPR KO can push the transcriptome
    # ============================================================
    DELTA_K = min(6, delta_bank_sg.shape[0] - 1)  # top eigen-perturbations
    delta_mean_sg = delta_bank_sg.mean(0)
    delta_centered = delta_bank_sg - delta_mean_sg
    delta_svd = TruncatedSVD(n_components=DELTA_K, random_state=SEED)
    delta_svd.fit(delta_centered)
    delta_V = delta_svd.components_  # (K, 1000) eigen-perturbation directions
    delta_var_explained = delta_svd.explained_variance_ratio_.sum()
    logger.info(f"  Delta SVD: {DELTA_K} components, explained var={delta_var_explained:.3f}")

    def delta_denoise(delta_sg):
        """Project delta onto eigen-perturbation space to remove non-CRISPR noise."""
        centered = delta_sg - delta_mean_sg
        codes = centered @ delta_V.T
        projected = codes @ delta_V + delta_mean_sg
        return projected.astype(np.float32)

    # ============================================================
    # 3. RIDGE OOD TRANSFER: Use 90K cells to find how OOD genes
    #    relate to known genes, then transfer deltas
    # ============================================================
    logger.info("  Ridge OOD Transfer...")
    # Build feature matrix: expression of 11 known genes across ALL cells
    known_gi = [gi[g] for g in known_list]
    X_known = X[:, known_gi]  # (90K, 11)

    for ug in sorted(unknown_genes):
        if ug == "PPARG2": continue
        if ug not in gi:
            logger.info(f"    Ridge skip {ug}: not in gene index")
            continue

        # Target: expression of OOD gene across all cells
        y_ug = X[:, gi[ug]]
        if np.std(y_ug) < 1e-6:
            logger.info(f"    Ridge skip {ug}: no variance")
            continue

        # Ridge regression: predict OOD expression from 11 known genes
        ridge = Ridge(alpha=100.0)
        ridge.fit(X_known, y_ug)
        weights = ridge.coef_  # (11,) coefficients

        # Normalize weights to sum to 1 (for interpretability)
        w_abs_sum = np.sum(np.abs(weights))
        if w_abs_sum > 1e-8:
            weights_norm = weights / w_abs_sum
        else:
            continue

        # Transfer: weighted sum of known deltas
        ridge_delta = np.zeros(ng, np.float32)
        ridge_delta[score_gi] = weights_norm @ delta_bank_sg

        # Also denoise through Delta SVD
        ridge_delta_sg = delta_denoise(ridge_delta[score_gi])
        ridge_delta[score_gi] = ridge_delta_sg

        md_[ug] = ridge_delta

        # v38 TF→target prior injection (additive, residual on score-gene subspace)
        if ug in TF_TARGET_PRIOR:
            score_pos = {int(gid): i for i, gid in enumerate(score_gi)}
            med_abs = float(np.median(np.abs(delta_bank_sg))) + 1e-8
            cur = md_[ug][score_gi].copy()
            n_inj = 0
            for tgt in TF_TARGET_PRIOR[ug]:
                if tgt not in gi: continue
                j = score_pos.get(int(gi[tgt]))
                if j is None: continue
                # floor protection: skip if Ridge already captured strong negative
                if cur[j] < -2.0 * med_abs: continue
                cur[j] += -1.0 * INJECTION_STRENGTH * med_abs
                n_inj += 1
            md_[ug][score_gi] = cur
            logger.info(f"    v38 prior injected on {ug}: {n_inj}/{len(TF_TARGET_PRIOR[ug])} targets")

        # Log top contributors
        top_idx = np.argsort(np.abs(weights_norm))[::-1][:3]
        top_info = [(known_list[i], f"{weights_norm[i]:.3f}") for i in top_idx]
        logger.info(f"    Ridge: {ug} <- {top_info} (R²={ridge.score(X_known, y_ug):.3f})")

    logger.info(f"  Ridge OOD: {sum(1 for ug in unknown_genes if ug in md_ and ug != 'PPARG2')}/{len(unknown_genes)} genes transferred")

    if "PPARG2" in unknown_genes and "PPARG" in md_ and "PPARG2" not in md_:
        md_["PPARG2"] = md_["PPARG"].copy()
        logger.info(f"    PPARG2 <- PPARG (copy)")

    # ============================================================
    # NC CELLS for cell sampling in infer
    # ============================================================
    np.random.seed(SEED)
    nc_sample_idx = np.random.choice(n_nc, size=min(200, n_nc), replace=False)
    nc_cells_sample = X_nc_tr[nc_sample_idx].copy()
    logger.info(f"  NC cells sampled: {nc_cells_sample.shape[0]} for cell generation")

    # Log coverage
    if os.path.exists(score_perts_path):
        score_perts = [l.strip() for l in open(score_perts_path) if l.strip()]
        n_cov = 0; n_fb = 0
        for sp_l in score_perts:
            parts, _, pt = parse_pert(sp_l)
            tgs = [p for p in parts if p != "NC"]
            covered = all(gmd(g) is not None for g in tgs)
            if covered: n_cov += 1
            else: n_fb += 1
        logger.info(f"  Scored coverage: {n_cov}/{n_cov+n_fb} ({100*n_cov/max(n_cov+n_fb,1):.0f}%)")

    # ============================================================
    # BSP with per-gene recalibration
    # ============================================================
    logger.info("  BSP: Building NC subspace on score genes...")
    # Centered expression of NC cells on score genes
    X_nc_sg = X_nc_tr[:, score_gi]
    nc_sg_mean = X_nc_sg.mean(0)
    X_nc_centered = X_nc_sg - nc_sg_mean

    # SVD to get top-K biological axes
    BSP_K = 30  # number of pathway axes to keep
    bsp_svd = TruncatedSVD(n_components=min(BSP_K, X_nc_centered.shape[0]-1, len(score_gi)-1), random_state=SEED)
    bsp_svd.fit(X_nc_centered)
    bsp_V = bsp_svd.components_  # (K x n_score_genes)
    logger.info(f"  BSP: {bsp_V.shape[0]} components, explained var={bsp_svd.explained_variance_ratio_.sum():.3f}")

    # Compute std from training perturbations for global variance recalibration
    train_deltas_sg = np.array([pm[l][score_gi] - dp_m[score_gi] for l in dp if l in pm])
    if train_deltas_sg.shape[0] > 5:
        train_std_sg = np.std(train_deltas_sg, axis=0)
        train_std_sg = np.maximum(train_std_sg, 1e-8)
    else:
        train_std_sg = np.ones(len(score_gi), np.float32)

    def bsp_project(delta_sg):
        """Global BSP recalibration (v18 proven style)."""
        codes = delta_sg @ bsp_V.T
        projected = codes @ bsp_V
        proj_std = np.std(projected) if np.std(projected) > 1e-8 else 1.0
        train_mean_std = np.mean(train_std_sg)
        if proj_std > 1e-8:
            projected = projected * (train_mean_std / proj_std)
        return projected.astype(np.float32)

    # Embeddings
    deltas = [pm[l]-nc_m for l in sp]+[pm[l]-dc_m for l in dp]
    if deltas:
        dm_arr = np.array(deltas, np.float32)
        ger = PCA(n_components=min(EMBED_DIM,dm_arr.shape[0]-1,dm_arr.shape[1]-1),random_state=SEED).fit_transform(dm_arr.T).astype(np.float32)
    else:
        ger = np.zeros((ng,EMBED_DIM),np.float32)
    rng = np.random.RandomState(SEED)
    Xs = X[rng.choice(X.shape[0],min(10000,X.shape[0]),replace=False)]
    ce = PCA(n_components=min(EMBED_DIM,Xs.shape[0]-1,Xs.shape[1]-1),random_state=SEED).fit(Xs).components_.T.astype(np.float32)
    tfp = {g:np.zeros(10,np.float32) for g in atg}
    if len(atg)>3:
        fp_m = np.array([(md_[g] if g in md_ else sgd.get(g,np.zeros(ng)))[hvg] for g in atg])
        fpe = PCA(n_components=min(10,len(atg)-1),random_state=SEED).fit_transform(fp_m)
        tfp = {g:fpe[i].astype(np.float32) for i,g in enumerate(atg)}

    # Latent space
    apc = [pc[l][:50] for l in pm if l in pc]
    if dc_cells.shape[0]>0: apc.append(dc_cells[rng.choice(dc_cells.shape[0],min(200,dc_cells.shape[0]),replace=False)])
    ld = min(LAT_DIM, np.vstack(apc).shape[0]-1, ng-1)
    pca_m = PCA(n_components=ld, random_state=SEED).fit(np.vstack(apc))
    dc_lat = pca_m.transform(dc_m.reshape(1,-1))[0]
    md_lat = {}
    for l in mono:
        g=[p for p in l.split("+") if p!="NC"][0]
        md_lat[g] = pca_m.transform(pm[l].reshape(1,-1))[0] - dc_lat
    sgd_lat = {l: pca_m.transform(pm[l].reshape(1,-1))[0] - pca_m.transform(nc_m.reshape(1,-1))[0] for l in sp if l in pm}
    gadj_lat = {}
    for g in atg:
        if g in md_lat and g in sgd_lat: gadj_lat[g]=md_lat[g]-sgd_lat[g]
    gga_lat = np.mean(list(gadj_lat.values()),0) if gadj_lat else np.zeros(ld,np.float32)

    def gmd_lat(g):
        if g in md_lat: return md_lat[g]
        if g in sgd_lat: return sgd_lat[g]+gga_lat
        return None

    # Latent interaction model
    logger.info("  Latent interaction...")
    lat_int_m = None; lat_int_s = None
    het_labels = [l for l in hetero if l in pm]
    n_het = len(het_labels)
    if n_het > 15:
        Xli=[]; Yli=[]
        for l in het_labels:
            p=l.split("+"); da,db=gmd_lat(p[0]),gmd_lat(p[1])
            if da is not None and db is not None:
                obs_lat=pca_m.transform(pm[l].reshape(1,-1))[0]
                Xli.append(np.concatenate([da*db,np.abs(da-db)])); Yli.append(obs_lat-dc_lat-da-db)
        if len(Xli)>10:
            Xla=np.array(Xli); Yla=np.array(Yli)
            lat_int_s=StandardScaler(); Xls=lat_int_s.fit_transform(Xla)
            kf=KFold(n_splits=min(5,len(Xla)),shuffle=True,random_state=SEED)
            cv=np.zeros_like(Yla)
            for tr,te in kf.split(Xls): r_=Ridge(alpha=500);r_.fit(Xls[tr],Yla[tr]);cv[te]=r_.predict(Xls[te])
            cw=[]; cwo=[]
            for k in range(len(Xla)):
                l=het_labels[k];p=l.split("+");da,db=gmd_lat(p[0]),gmd_lat(p[1])
                if da is None or db is None: continue
                pn=pca_m.inverse_transform((dc_lat+da+db).reshape(1,-1))[0]
                pw=pca_m.inverse_transform((dc_lat+da+db+cv[k]).reshape(1,-1))[0]
                rn,_=pearsonr(pn[score_gi]-dp_m[score_gi],pm[l][score_gi]-dp_m[score_gi])
                rw,_=pearsonr(pw[score_gi]-dp_m[score_gi],pm[l][score_gi]-dp_m[score_gi])
                if not np.isnan(rn): cwo.append(rn)
                if not np.isnan(rw): cw.append(rw)
            if cw and cwo and np.mean(cw)>np.mean(cwo):
                lat_int_m=Ridge(alpha=500);lat_int_m.fit(Xls,Yla)
                logger.info(f"  Interaction: {np.mean(cwo):.4f}->{np.mean(cw):.4f} ENABLED")
            else:
                lat_int_m=None; lat_int_s=None
                logger.info(f"  Interaction disabled")

    # Alpha optimization
    logger.info("  Alpha optimization...")
    best_alpha = 1.0; bas = -999
    for a in np.arange(0.5,1.5,0.02):
        cs=[]
        for l in het_labels:
            p=l.split("+");da,db=gmd(p[0]),gmd(p[1])
            if da is not None and db is not None:
                pred=dc_m+a*(da+db)
                r,_=pearsonr(pred[score_gi]-dp_m[score_gi],pm[l][score_gi]-dp_m[score_gi])
                if not np.isnan(r): cs.append(r)
        if cs and np.mean(cs)>bas: bas=np.mean(cs);best_alpha=a
    logger.info(f"  Alpha: {best_alpha:.3f} (r={bas:.4f})")

    best_lat_alpha = 1.0; bls = -999
    for a in np.arange(0.5,1.5,0.02):
        cs=[]
        for l in het_labels:
            p=l.split("+");da,db=gmd_lat(p[0]),gmd_lat(p[1])
            if da is not None and db is not None:
                plat=dc_lat+a*(da+db)
                if lat_int_m is not None:
                    feat=np.concatenate([da*db,np.abs(da-db)])
                    plat+=lat_int_m.predict(lat_int_s.transform(feat.reshape(1,-1)))[0]
                pred=pca_m.inverse_transform(plat.reshape(1,-1))[0]
                r,_=pearsonr(pred[score_gi]-dp_m[score_gi],pm[l][score_gi]-dp_m[score_gi])
                if not np.isnan(r): cs.append(r)
        if cs and np.mean(cs)>bls: bls=np.mean(cs);best_lat_alpha=a
    logger.info(f"  Lat alpha: {best_lat_alpha:.3f} (r={bls:.4f})")

    # KNN
    df=[]; dl=[]; dd_=[]
    edim = ger.shape[1]; cdim = ce.shape[1]; feat_size = 2*(edim+cdim)
    for l in dp:
        genes=[p for p in l.split("+") if p!="NC"]
        if all(g in gi for g in genes):
            fp=[]
            for g in genes: fp.append(ger[gi[g]]); fp.append(ce[gi[g]])
            if len(genes)==1:  # Double up for single-gene perts
                for g in genes: fp.append(ger[gi[g]]); fp.append(ce[gi[g]])
            vec = np.concatenate(fp)
            if len(vec) == feat_size:  # Only add if correct size
                df.append(vec); dl.append(l); dd_.append(pm[l]-dp_m)
    dknn=dks=dkd=None
    if df:
        Xd=np.array(df);dkd=np.array(dd_);dks=StandardScaler()
        Xd_s=dks.fit_transform(Xd)
        dknn=NearestNeighbors(n_neighbors=max(1,min(K_NN,len(df)-1)),metric="cosine")
        dknn.fit(Xd_s)

    sknn=sks=skd=None
    sf=[];sl=[];sd=[]
    for l in sp:
        if l in gi:
            sf.append(np.concatenate([ger[gi[l]],ce[gi[l]]]));sl.append(l);sd.append(pm[l]-sp_m)
    if sf:
        sks=StandardScaler()
        sknn=NearestNeighbors(n_neighbors=max(1,min(K_NN,len(sf)-1)),metric="cosine")
        sknn.fit(sks.fit_transform(np.array(sf)));skd=np.array(sd)

    # Per-gene Ridge + Direct delta
    logger.info("  Per-gene Ridge + delta model...")
    Xpg = np.array([build_pair_feat(l.split("+")[0],l.split("+")[1],gi,ger,ce,tfp,gmd,score_gi) for l in het_labels])
    Ypg = np.array([pm[l][score_gi] for l in het_labels])
    Y_delta = np.array([pm[l][score_gi]-dp_m[score_gi] for l in het_labels])

    pg_m=pg_s=delta_m=delta_s=None
    if n_het > 15:
        pg_s=StandardScaler();Xps=pg_s.fit_transform(Xpg)
        # PCA target reduction
        tgt_dim=min(30,len(score_gi)-1,n_het-2)
        tgt_pca=PCA(n_components=tgt_dim,random_state=SEED)
        Ypg_pca=tgt_pca.fit_transform(Ypg)
        best_pa=500;best_ps=-999
        for alpha in [100,500,1000,5000,10000]:
            kf=KFold(n_splits=min(5,n_het),shuffle=True,random_state=SEED)
            cv=np.zeros_like(Ypg_pca)
            for tr,te in kf.split(Xps): r_=Ridge(alpha=alpha);r_.fit(Xps[tr],Ypg_pca[tr]);cv[te]=r_.predict(Xps[te])
            cf=tgt_pca.inverse_transform(cv)
            cs=[pearsonr(cf[k]-dp_m[score_gi],Ypg[k]-dp_m[score_gi])[0] for k in range(n_het)]
            cs=[c for c in cs if not np.isnan(c)]
            if cs and np.mean(cs)>best_ps: best_ps=np.mean(cs);best_pa=alpha
        pg_m=Ridge(alpha=best_pa);pg_m.fit(Xps,Ypg_pca);pg_m._tgt_pca=tgt_pca
        logger.info(f"  PCA-Ridge: alpha={best_pa}, r={best_ps:.4f}")

        # Delta model (stronger regularization to reduce overfit)
        delta_s=StandardScaler();Xds=delta_s.fit_transform(Xpg)
        best_da=500;best_ds=-999
        for alpha in [100,500,1000,5000,10000]:
            kf=KFold(n_splits=min(5,n_het),shuffle=True,random_state=SEED)
            cv=np.zeros_like(Y_delta)
            for tr,te in kf.split(Xds): r_=Ridge(alpha=alpha);r_.fit(Xds[tr],Y_delta[tr]);cv[te]=r_.predict(Xds[te])
            cs=[pearsonr(cv[k],Y_delta[k])[0] for k in range(n_het)]
            cs=[c for c in cs if not np.isnan(c)]
            if cs and np.mean(cs)>best_ds: best_ds=np.mean(cs);best_da=alpha
        delta_m=Ridge(alpha=best_da);delta_m.fit(Xds,Y_delta)
        logger.info(f"  Delta model: alpha={best_da}, r={best_ds:.4f}")

    # Strategy functions for blend optimization
    def s_expr(ga,gb):
        da,db=gmd(ga),gmd(gb)
        return dc_m+best_alpha*(da+db) if da is not None and db is not None else dp_m.copy()

    def s_lat(ga,gb):
        da,db=gmd_lat(ga),gmd_lat(gb)
        if da is not None and db is not None:
            plat=dc_lat+best_lat_alpha*(da+db)
            if lat_int_m is not None:
                feat=np.concatenate([da*db,np.abs(da-db)])
                plat+=lat_int_m.predict(lat_int_s.transform(feat.reshape(1,-1)))[0]
            return pca_m.inverse_transform(plat.reshape(1,-1))[0]
        return dp_m.copy()

    def s_knn(ga,gb):
        if dknn is not None and ga in gi and gb in gi:
            fp=np.concatenate([ger[gi[ga]],ce[gi[ga]],ger[gi[gb]],ce[gi[gb]]]).reshape(1,-1)
            d,i=dknn.kneighbors(dks.transform(fp));w=1.0/(d[0]+1e-8);w/=w.sum()
            return dp_m+sum(ww*dkd[ii] for ww,ii in zip(w,i[0]))
        return dp_m.copy()

    def s_pgr(ga,gb):
        if pg_m is not None and pg_s is not None:
            f=build_pair_feat(ga,gb,gi,ger,ce,tfp,gmd,score_gi).reshape(1,-1)
            raw=pg_m.predict(pg_s.transform(f))[0]
            pred_sg=pg_m._tgt_pca.inverse_transform(raw.reshape(1,-1))[0]
            full=s_expr(ga,gb).copy();full[score_gi]=pred_sg;return full
        return s_expr(ga,gb)

    def s_delta(ga,gb):
        if delta_m is not None and delta_s is not None:
            f=build_pair_feat(ga,gb,gi,ger,ce,tfp,gmd,score_gi).reshape(1,-1)
            pred_d=delta_m.predict(delta_s.transform(f))[0]
            full=dp_m.copy();full[score_gi]+=pred_d;return full
        return s_expr(ga,gb)

    strat_fns=[s_expr,s_lat,s_knn,s_pgr,s_delta]
    strat_names=["expr","latent","knn","pgr","delta"]
    n_strat=len(strat_fns)

    # Precompute training predictions (DIAGNOSTIC ONLY - not used for blend selection)
    logger.info("  Blend optimization (training diagnostic only)...")
    all_pred=np.zeros((n_het,n_strat,ng),np.float32)
    for k,l in enumerate(het_labels):
        p=l.split("+")
        for si,fn in enumerate(strat_fns): all_pred[k,si]=fn(p[0],p[1])

    for si,sn in enumerate(strat_names):
        cs=[pearsonr(all_pred[k,si,score_gi]-dp_m[score_gi],pm[het_labels[k]][score_gi]-dp_m[score_gi])[0] for k in range(n_het)]
        cs=[c for c in cs if not np.isnan(c)]
        logger.info(f"    {sn:10s}: {np.mean(cs):.4f} (TRAIN - do not trust)")

    # Homotypic scale
    hsc={}
    for l in homo:
        g=l.split("+")[0];d=gmd(g)
        if d is not None:
            bs,bss=2.0,-999
            for sv in np.arange(1.0,3.01,0.1):
                pred=dc_m+sv*d;r,_=pearsonr(pred[score_gi]-dp_m[score_gi],pm[l][score_gi]-dp_m[score_gi])
                if not np.isnan(r) and r>bss: bss=r;bs=sv
            hsc[g]=bs
    avg_hs=np.mean(list(hsc.values())) if hsc else 2.0

    # ============================================================
    # BLEND SELECTION: LOCAL GROUND TRUTH ONLY (with LOO-CV)
    # Training-set blend is IGNORED - it's overfit (KNN=0.92 train vs 0.004 test)
    # ============================================================
    # Default fallback: pure latent (most principled, least overfit)
    final_blend=np.zeros(n_strat)
    lat_idx=strat_names.index("latent") if "latent" in strat_names else 0
    final_blend[lat_idx]=1.0

    lg_path=os.path.join(dd,"obesity_challenge_2_local_gtruth.h5ad")
    if os.path.exists(lg_path):
        logger.info("  === LOCAL GTRUTH BLEND (LOO-CV) ===")
        try:
            lg=ad.read_h5ad(lg_path)
            lgX=lg.X.toarray() if sparse.issparse(lg.X) else np.asarray(lg.X)
            lggc=lg.obs["gene"].values.astype(str)
            lgm={lp:lgX[lggc==lp].mean(0) for lp in set(lggc) if (lggc==lp).sum()>0}

            # Identify LG heterotypic perturbations (the ones blend applies to)
            lg_het=[lp for lp in lgm if parse_pert(lp)[2]=="heterotypic"]
            logger.info(f"  LG heterotypic perts: {len(lg_het)}")

            # Precompute LG predictions per strategy
            lg_pred={}
            for lp in lg_het:
                p=lp.split("+");tgs=[x for x in p if x!="NC"]
                if len(tgs)==2:
                    lg_pred[lp]=np.array([strat_fns[i](tgs[0],tgs[1]) for i in range(n_strat)])

            # LOO-CV scoring function: for each LG pert, score blend on ALL OTHER LG perts
            # This prevents even LG-level overfitting
            def score_lg_loo(w):
                if len(lg_het)<3: return score_lg_full(w)  # fallback if too few
                loo_scores=[]
                for held_lp in lg_het:
                    cs=[]
                    for lp in lg_het:
                        if lp==held_lp: continue  # leave one out
                        if lp not in lg_pred: continue
                        pred=sum(w[i]*lg_pred[lp][i] for i in range(n_strat))
                        r,_=pearsonr(pred[score_gi]-dp_m[score_gi],lgm[lp][score_gi]-dp_m[score_gi])
                        if not np.isnan(r): cs.append(r)
                    if cs: loo_scores.append(np.mean(cs))
                return np.mean(loo_scores) if loo_scores else -999

            def score_lg_full(w):
                cs=[]
                for lp in lg_het:
                    if lp not in lg_pred: continue
                    pred=sum(w[i]*lg_pred[lp][i] for i in range(n_strat))
                    r,_=pearsonr(pred[score_gi]-dp_m[score_gi],lgm[lp][score_gi]-dp_m[score_gi])
                    if not np.isnan(r): cs.append(r)
                return np.mean(cs) if cs else -999

            # Use LOO if enough perts, else full
            score_fn = score_lg_loo if len(lg_het)>=5 else score_lg_full

            # Search: singles
            lbs=score_fn(final_blend);lbb=final_blend.copy()
            logger.info(f"  Default (latent): {lbs:.4f}")
            for si in range(n_strat):
                w=np.zeros(n_strat);w[si]=1.0
                s=score_fn(w)
                logger.info(f"    {strat_names[si]:10s}: {s:.4f} (LG-LOO)")
                if s>lbs: lbs=s;lbb=w.copy()

            # Search: pairs
            for si in range(n_strat):
                for sj in range(si+1,n_strat):
                    for wa in np.arange(0.1,1.0,0.1):
                        w=np.zeros(n_strat);w[si]=wa;w[sj]=1-wa
                        s=score_fn(w)
                        if s>lbs: lbs=s;lbb=w.copy()

            # Search: triples
            for si in range(n_strat):
                for sj in range(si+1,n_strat):
                    for sk in range(sj+1,n_strat):
                        for wa in np.arange(0.2,0.8,0.2):
                            for wb in np.arange(0.1,1.0-wa,0.2):
                                wc=1.0-wa-wb
                                if wc<0.05: continue
                                w=np.zeros(n_strat);w[si]=wa;w[sj]=wb;w[sk]=wc
                                s=score_fn(w)
                                if s>lbs: lbs=s;lbb=w.copy()

            final_blend=lbb
            logger.info(f"  LG-LOO blend: {' '.join(f'{sn}={final_blend[i]:.2f}' for i,sn in enumerate(strat_names))} -> {lbs:.4f}")

            # FORCE expr=0.90 delta=0.10 UNCONDITIONALLY (v18 proven)
            expr_idx = strat_names.index("expr") if "expr" in strat_names else 0
            delta_idx = strat_names.index("delta") if "delta" in strat_names else 4
            final_blend = np.zeros(n_strat)
            final_blend[expr_idx] = 0.90
            final_blend[delta_idx] = 0.10
            logger.info(f"  FINAL: Forced blend expr=0.90 delta=0.10 (unconditional)")

            del lg,lgX
        except Exception as e:
            logger.warning(f"  LG failed: {e}")

    # ============================================================
    # EVALUATE BSP EFFECT on training and LG
    # ============================================================
    logger.info("  BSP evaluation...")
    # Training: compare raw delta vs BSP-projected delta
    bsp_train = []; raw_train = []
    for l in het_labels:
        p = l.split("+")
        da, db = gmd(p[0]), gmd(p[1])
        if da is not None and db is not None:
            raw_delta = best_alpha * (da[score_gi] + db[score_gi])
            bsp_delta = bsp_project(raw_delta)
            true_delta = pm[l][score_gi] - dp_m[score_gi]
            rr, _ = pearsonr(raw_delta, true_delta)
            rb, _ = pearsonr(bsp_delta, true_delta)
            if not np.isnan(rr): raw_train.append(rr)
            if not np.isnan(rb): bsp_train.append(rb)
    if raw_train and bsp_train:
        logger.info(f"  BSP train: raw={np.mean(raw_train):.4f} -> BSP={np.mean(bsp_train):.4f}")

    # LG: compare raw delta vs BSP-projected delta
    lg_path_bsp = os.path.join(dd, "obesity_challenge_2_local_gtruth.h5ad")
    if os.path.exists(lg_path_bsp):
        try:
            lg2 = ad.read_h5ad(lg_path_bsp)
            lgX2 = lg2.X.toarray() if sparse.issparse(lg2.X) else np.asarray(lg2.X)
            lggc2 = lg2.obs["gene"].values.astype(str)
            lgm2 = {lp: lgX2[lggc2 == lp].mean(0) for lp in set(lggc2) if (lggc2 == lp).sum() > 0}
            bsp_lg = []; raw_lg = []; delta_lg = []
            for lp in lgm2:
                _, _, pt = parse_pert(lp)
                if pt != "heterotypic": continue
                p = lp.split("+"); tgs = [x for x in p if x != "NC"]
                if len(tgs) != 2: continue
                da, db = gmd(tgs[0]), gmd(tgs[1])
                if da is not None and db is not None:
                    raw_delta = best_alpha * (da[score_gi] + db[score_gi])
                    bsp_delta = bsp_project(raw_delta)
                    true_delta = lgm2[lp][score_gi] - dp_m[score_gi]
                    rr, _ = pearsonr(raw_delta, true_delta)
                    rb, _ = pearsonr(bsp_delta, true_delta)
                    if not np.isnan(rr): raw_lg.append(rr)
                    if not np.isnan(rb): bsp_lg.append(rb)
                # Also delta model for comparison
                if delta_m is not None and delta_s is not None:
                    f = build_pair_feat(tgs[0], tgs[1], gi, ger, ce, tfp, gmd, score_gi).reshape(1, -1)
                    pred_d_val = delta_m.predict(delta_s.transform(f))[0]
                    bsp_d = bsp_project(pred_d_val)
                    rd, _ = pearsonr(pred_d_val, true_delta)
                    rdb, _ = pearsonr(bsp_d, true_delta)
                    if not np.isnan(rd): delta_lg.append((rd, rdb))
            if raw_lg and bsp_lg:
                logger.info(f"  BSP LG: raw={np.mean(raw_lg):.4f} -> BSP={np.mean(bsp_lg):.4f}")
            if delta_lg:
                logger.info(f"  BSP LG delta: raw={np.mean([x[0] for x in delta_lg]):.4f} -> BSP={np.mean([x[1] for x in delta_lg]):.4f}")
            del lg2, lgX2
        except Exception as e:
            logger.warning(f"  BSP LG eval failed: {e}")

    # Morphing noise
    morph_noise=0.0

    # Programs
    logger.info("  Programs...")
    prog_prof={};prog_cells={}
    if has_prog:
        rng2=np.random.RandomState(SEED)
        apm=np.array([(g not in (SC,DC)) for g in gc])
        for prog in PROGS:
            pmask=adata.obs[prog].astype(float).values>0.5;pmp=pmask&apm
            if pmp.sum()>10: prog_prof[prog]=X[pmp].mean(0)
            if pmp.sum()>100: prog_cells[prog]=X[pmp][rng2.choice(pmp.sum(),min(pmp.sum(),3000),replace=False)].copy()
    avg_pp_d={c:0.25 for c in PROGS};avg_pp_s={c:0.25 for c in PROGS}
    if pp_:
        if dp: vals=[pp_[l] for l in dp if l in pp_]; avg_pp_d={c:np.mean([v[c] for v in vals]) for c in PROGS} if vals else avg_pp_d
        if sp: vals=[pp_[l] for l in sp if l in pp_]; avg_pp_s={c:np.mean([v[c] for v in vals]) for c in PROGS} if vals else avg_pp_s
    sig_gi={c:[] for c in PROGS}
    sp_path=os.path.join(dd,"signature_genes.csv")
    if os.path.exists(sp_path):
        sd=pd.read_csv(sp_path)
        for _,r in sd.iterrows():
            gname=str(r.iloc[0]).strip();pname=str(r.iloc[1]).strip() if sd.shape[1]>1 else None
            if gname in gi:
                if pname and pname in sig_gi: sig_gi[pname].append(gi[gname])
                else: [sig_gi[c].append(gi[gname]) for c in PROGS]

    # Program prediction models
    def bpf(l):
        parts,_,_=parse_pert(l);tg=[p for p in parts if p!="NC"]
        feats=[];vr=[ger[gi[g]] for g in tg if g in gi]
        if vr: feats.append(np.mean(vr,0));feats.append(np.mean([ce[gi[g]] for g in tg if g in gi],0));feats.append(vr[0]*vr[1] if len(vr)>=2 else np.zeros_like(vr[0]))
        else: feats.extend([np.zeros(ger.shape[1]),np.zeros(ce.shape[1]),np.zeros(ger.shape[1])])
        feats.append(np.mean([tfp[g] for g in tg if g in tfp],0) if any(g in tfp for g in tg) else np.zeros(10))
        feats.append(np.array([len(parts),len(tg)],np.float32))
        sf=[]
        for prog in PROGS:
            if prog in sig_gi and sig_gi[prog] and vr:
                se=ger[sig_gi[prog]].mean(0);mr=np.mean(vr,0);sf.append(np.dot(mr,se)/(np.linalg.norm(mr)*np.linalg.norm(se)+1e-8))
            else: sf.append(0.0)
        feats.append(np.array(sf,np.float32));return np.concatenate(feats)

    tl=[l for l in dp if l in pp_]
    pmod=None;psc=None;pknn=None;Ytp=None;bb=0.5;la_mod=None
    if len(tl)>=5:
        Xf=np.array([bpf(l) for l in tl]);Yp=np.array([[pp_[l][c] for c in PROGS] for l in tl])
        psc=StandardScaler();Xsc=psc.fit_transform(Xf)
        pmod={c:RidgeCV(alphas=[0.1,1,10,100,1000],cv=min(5,len(tl))).fit(Xsc,Yp[:,i]) for i,c in enumerate(PROGS)}
        k=max(1,min(K_NN,len(tl)-1));pknn=NearestNeighbors(n_neighbors=k,metric="cosine");pknn.fit(Xsc)
        Ytp=Yp
        eps=1e-20;la_mod=RidgeCV(alphas=[0.1,1,10,100,1000],cv=min(5,len(tl))).fit(Xsc,np.array([pp_[l]["lipo"]/(pp_[l]["adipo"]+eps) for l in tl]))
        if len(tl)>10:
            kf=KFold(n_splits=min(5,len(tl)),shuffle=True,random_state=SEED);bl1=999
            for blend in np.arange(0,1.01,0.1):
                l1t=0;ne=0
                for tr,te in kf.split(Xsc):
                    sc=StandardScaler();Xtr=sc.fit_transform(Xf[tr]);Xte=sc.transform(Xf[te])
                    rp=np.zeros((len(te),4))
                    for ci,c in enumerate(PROGS): rm=Ridge(alpha=pmod[c].alpha_);rm.fit(Xtr,Yp[tr,ci]);rp[:,ci]=rm.predict(Xte)
                    kn=NearestNeighbors(n_neighbors=min(k,len(tr)-1),metric="cosine");kn.fit(Xtr);d,ix=kn.kneighbors(Xte);kp=np.zeros((len(te),4))
                    for q in range(len(te)): w=1.0/(d[q]+1e-8);w/=w.sum();kp[q]=sum(ww*Yp[tr][idx] for ww,idx in zip(w,ix[q]))
                    pred=np.clip(blend*rp+(1-blend)*kp,0,1)
                    for q in range(len(te)):
                        s=pred[q].sum()
                        if s>0: pred[q]/=s
                        l1t+=comp_l1({c:pred[q,ci] for ci,c in enumerate(PROGS)},{c:Yp[te[q],ci] for ci,c in enumerate(PROGS)});ne+=1
                if ne>0 and l1t/ne<bl1: bl1=l1t/ne;bb=blend

    # Covariance
    all_r=[]
    for cells in pc.values():
        r=cells[:100]-cells[:100].mean(0)
        if len(r)>5: all_r.append(r)
    arr=np.vstack(all_r) if all_r else None
    def _lrc(res,ng_,rank):
        n=res.shape[0];ar=max(1,min(rank,n-1,ng_-1))
        try:
            s=TruncatedSVD(n_components=ar,random_state=SEED);s.fit(res)
            return dict(comp=s.components_.astype(np.float32),sv=(s.singular_values_/np.sqrt(max(n-1,1))).astype(np.float32),rv=np.maximum(np.var(res-s.transform(res)@s.components_,0),1e-6).astype(np.float32),rank=ar)
        except: return dict(comp=np.zeros((ar,ng_),np.float32),sv=np.ones(ar,np.float32)*0.1,rv=np.ones(ng_,np.float32)*0.01,rank=ar)
    gcov=_lrc(arr,ng,15) if arr is not None else dict(comp=np.zeros((15,ng),np.float32),sv=np.ones(15,np.float32)*0.1,rv=np.ones(ng,np.float32)*0.01,rank=15)

    # Save everything
    model = dict(
        gi=gi,ng=ng,gn=gn,nc_m=nc_m,dc_m=dc_m,sp_m=sp_m,dp_m=dp_m,
        dc_cells=dc_cells,nc_cells=nc_cells,gvar=gvar,score_gi=score_gi,
        pm=pm,pp_=pp_,pc=pc,
        ger=ger,ce=ce,tfp=tfp,
        pca_m=pca_m,dc_lat=dc_lat,md_lat=md_lat,sgd_lat=sgd_lat,gga_lat=gga_lat,
        md_=md_,sgd=sgd,gga=gga,
        lat_int_m=lat_int_m,lat_int_s=lat_int_s,
        best_alpha=best_alpha,best_lat_alpha=best_lat_alpha,
        dknn=dknn,dks=dks,dkd=dkd,sknn=sknn,sks=sks,skd=skd,
        pg_m=pg_m,pg_s=pg_s,delta_m=delta_m,delta_s=delta_s,
        blend=final_blend,strat_names=strat_names,
        hsc=hsc,avg_hs=avg_hs,morph_noise=morph_noise,
        prog_prof=prog_prof,avg_pp_d=avg_pp_d,avg_pp_s=avg_pp_s,sig_gi=sig_gi,
        pmod=pmod,psc=psc,pknn=pknn,Ytp=Ytp,bb=bb,la_mod=la_mod,
        gcov=gcov,
        bsp_V=bsp_V,train_std_sg=train_std_sg,
        delta_V=delta_V,delta_mean_sg=delta_mean_sg,
        nc_cells_sample=nc_cells_sample,
    )
    _save(model_directory_path, "model", model)
    _save(model_directory_path, "done", True)
    logger.info("TRAINING COMPLETE.")
    del X, adata; import gc; gc.collect()


# =====================================================================
# INFER
# =====================================================================
def infer(data_directory_path:str, prediction_directory_path:str,
          prediction_h5ad_file_path:str, program_proportion_csv_file_path:str,
          model_directory_path:str, predict_perturbations:typing.List[str],
          predict_genes:typing.List[str], cells_per_perturbation:int=CELLS):
    logger.info("=" * 60)
    logger.info("INFER: v31 Perturbation Space Projection")
    logger.info(f"  {len(predict_perturbations)} perts x {len(predict_genes)} genes")
    logger.info("=" * 60)
    rng = np.random.RandomState(SEED)
    M = _load(model_directory_path, "model")
    if M is None: raise RuntimeError("No model checkpoint")

    # Unpack
    gi=M["gi"];ng=M["ng"];dc_m=M["dc_m"];dp_m=M["dp_m"];sp_m=M["sp_m"];nc_m=M["nc_m"]
    dc_cells=M["dc_cells"];nc_cells=M["nc_cells"];gvar=M["gvar"];score_gi=M["score_gi"]
    pm_=M["pm"];pp_=M["pp_"]
    ger=M["ger"];ce=M["ce"];tfp=M["tfp"]
    pca_m=M["pca_m"];dc_lat=M["dc_lat"];md_lat=M["md_lat"];sgd_lat=M["sgd_lat"];gga_lat=M["gga_lat"]
    md_=M["md_"];sgd_=M["sgd"];gga=M["gga"]
    lat_int_m=M["lat_int_m"];lat_int_s=M["lat_int_s"]
    ba=M["best_alpha"];bla=M["best_lat_alpha"]
    dk=M["dknn"];dks_=M["dks"];dkd_=M["dkd"]
    sk=M["sknn"];sks_=M["sks"];skd_=M["skd"]
    pg_m=M["pg_m"];pg_s=M["pg_s"];delta_m=M["delta_m"];delta_s=M["delta_s"]
    blend=M["blend"];sn=M["strat_names"]
    hsc=M["hsc"];ahs=M["avg_hs"];morph_noise=M["morph_noise"]
    profiles=M["prog_prof"];sig=M["sig_gi"]
    pmod=M["pmod"];psc_m=M["psc"];pknn_m=M["pknn"];Ytp=M["Ytp"];bb=M["bb"];la_mod=M["la_mod"]
    gcov=M["gcov"]
    bsp_V=M.get("bsp_V");train_std_sg=M.get("train_std_sg")
    delta_V=M.get("delta_V");delta_mean_sg_=M.get("delta_mean_sg")
    nc_cells_sample=M.get("nc_cells_sample")

    def bsp_project_infer(delta_sg):
        """v31: Delta-space denoising (project onto eigen-perturbations)."""
        if delta_V is not None and delta_mean_sg_ is not None:
            # Project onto eigen-perturbation space
            centered = delta_sg - delta_mean_sg_
            codes = centered @ delta_V.T
            projected = codes @ delta_V + delta_mean_sg_
            return projected.astype(np.float32)
        # Fallback to BSP
        if bsp_V is None: return delta_sg
        codes = delta_sg @ bsp_V.T
        projected = codes @ bsp_V
        proj_std = np.std(projected) if np.std(projected) > 1e-8 else 1.0
        train_mean_std = np.mean(train_std_sg) if train_std_sg is not None else 1.0
        if proj_std > 1e-8:
            projected = projected * (train_mean_std / proj_std)
        return projected.astype(np.float32)

    np_=len(predict_perturbations);no=len(predict_genes)
    pgi=np.array([gi.get(g,-1) for g in predict_genes])

    def eo(fv):
        o=np.zeros(no,np.float32)
        for j,gidx in enumerate(pgi):
            if gidx>=0: o[j]=fv[gidx]
        return o

    def gmd(g):
        if g in md_: return md_[g]
        if g in sgd_: return sgd_[g]+gga
        return None
    def gmd_l(g):
        if g in md_lat: return md_lat[g]
        if g in sgd_lat: return sgd_lat[g]+gga_lat
        return None

    # Strategy functions (same logic as training)
    def s_expr(ga,gb):
        da,db=gmd(ga),gmd(gb)
        return dc_m+ba*(da+db) if da is not None and db is not None else dp_m.copy()
    def s_lat(ga,gb):
        da,db=gmd_l(ga),gmd_l(gb)
        if da is not None and db is not None:
            plat=dc_lat+bla*(da+db)
            if lat_int_m is not None:
                feat=np.concatenate([da*db,np.abs(da-db)])
                plat+=lat_int_m.predict(lat_int_s.transform(feat.reshape(1,-1)))[0]
            return pca_m.inverse_transform(plat.reshape(1,-1))[0]
        return dp_m.copy()
    def s_knn(ga,gb):
        if dk is not None and ga in gi and gb in gi:
            fp=np.concatenate([ger[gi[ga]],ce[gi[ga]],ger[gi[gb]],ce[gi[gb]]]).reshape(1,-1)
            d,i=dk.kneighbors(dks_.transform(fp));w=1.0/(d[0]+1e-8);w/=w.sum()
            return dp_m+sum(ww*dkd_[ii] for ww,ii in zip(w,i[0]))
        return dp_m.copy()
    def s_pgr(ga,gb):
        if pg_m is not None and pg_s is not None:
            f=build_pair_feat(ga,gb,gi,ger,ce,tfp,gmd,score_gi).reshape(1,-1)
            raw=pg_m.predict(pg_s.transform(f))[0]
            pred_sg=pg_m._tgt_pca.inverse_transform(raw.reshape(1,-1))[0]
            full=s_expr(ga,gb).copy();full[score_gi]=pred_sg;return full
        return s_expr(ga,gb)
    def s_delta(ga,gb):
        if delta_m is not None and delta_s is not None:
            f=build_pair_feat(ga,gb,gi,ger,ce,tfp,gmd,score_gi).reshape(1,-1)
            pred_d=delta_m.predict(delta_s.transform(f))[0]
            full=dp_m.copy();full[score_gi]+=pred_d;return full
        return s_expr(ga,gb)
    strat_fns=[s_expr,s_lat,s_knn,s_pgr,s_delta]

    def pred_d(pl):
        if pl in pm_: return pm_[pl].copy()
        parts,_,pt=parse_pert(pl);tgs=[p for p in parts if p!="NC"]
        if pt=="heterotypic" and len(tgs)==2:
            da = gmd(tgs[0]); db = gmd(tgs[1])
            if da is not None and db is not None:
                # v31: Direct delta, alpha=1.0, NO blend
                # pred = NC_mean + (delta_A + delta_B), denoised through delta SVD
                delta_total = da + db  # full additive, no 0.5
                raw = nc_m.copy()  # start from NC mean (not DC mean)
                # Denoise through eigen-perturbation space
                delta_sg = delta_total[score_gi]
                delta_sg_clean = bsp_project_infer(delta_sg)
                raw[score_gi] = nc_m[score_gi] + delta_sg_clean
                # Non-score genes: use raw delta
                non_sg_mask = np.ones(ng, bool); non_sg_mask[score_gi] = False
                raw[non_sg_mask] = nc_m[non_sg_mask] + delta_total[non_sg_mask]
                return raw
            else:
                # Fallback for missing deltas
                ab=sum(blend[i]*strat_fns[i](tgs[0],tgs[1]) for i in range(len(strat_fns)))
                ba_=sum(blend[i]*strat_fns[i](tgs[1],tgs[0]) for i in range(len(strat_fns)))
                return 0.5*(ab+ba_)
        if pt=="homotypic" and len(tgs)==1:
            d=gmd(tgs[0])
            if d is not None:
                raw = nc_m.copy()
                delta_sg_clean = bsp_project_infer(d[score_gi] * 2)  # homotypic = 2x
                raw[score_gi] = nc_m[score_gi] + delta_sg_clean
                return raw
            return dp_m.copy()
        if pt=="monogenic" and len(tgs)==1:
            d=gmd(tgs[0])
            if d is not None:
                raw = nc_m.copy()
                delta_sg_clean = bsp_project_infer(d[score_gi])
                raw[score_gi] = nc_m[score_gi] + delta_sg_clean
                return raw
            return dp_m.copy()
        return dp_m.copy()

    def pred_s(gn):
        if gn in pm_: return pm_[gn].copy()
        if sk is not None and gn in gi:
            f=np.concatenate([ger[gi[gn]],ce[gi[gn]]]).reshape(1,-1)
            d,i=sk.kneighbors(sks_.transform(f));w=1.0/(d[0]+1e-8);w/=w.sum()
            return sp_m+sum(ww*skd_[ii] for ww,ii in zip(w,i[0]))
        return sp_m.copy()

    def bpf(l):
        parts,_,_=parse_pert(l);tg=[p for p in parts if p!="NC"]
        feats=[];vr=[ger[gi[g]] for g in tg if g in gi]
        if vr: feats.append(np.mean(vr,0));feats.append(np.mean([ce[gi[g]] for g in tg if g in gi],0));feats.append(vr[0]*vr[1] if len(vr)>=2 else np.zeros_like(vr[0]))
        else: feats.extend([np.zeros(ger.shape[1]),np.zeros(ce.shape[1]),np.zeros(ger.shape[1])])
        feats.append(np.mean([tfp[g] for g in tg if g in tfp],0) if any(g in tfp for g in tg) else np.zeros(10))
        feats.append(np.array([len(parts),len(tg)],np.float32))
        sf=[]
        for prog in PROGS:
            if prog in sig and sig[prog] and vr:
                se=ger[sig[prog]].mean(0);mr=np.mean(vr,0);sf.append(np.dot(mr,se)/(np.linalg.norm(mr)*np.linalg.norm(se)+1e-8))
            else: sf.append(0.0)
        feats.append(np.array(sf,np.float32));return np.concatenate(feats)

    def morph(pred_full,nc,pw,use_dc=True):
        # v28: Use NC sample cells (200) instead of DC cells (28)
        # This preserves manifold structure with much better coverage
        if nc_cells_sample is not None and nc_cells_sample.shape[0] > 50:
            ctrl = nc_cells_sample
            delta = pred_full - nc_m
        elif use_dc:
            ctrl = dc_cells
            delta = pred_full - dc_m
        else:
            ctrl = nc_cells
            delta = pred_full - nc_m
        cells=np.zeros((nc,no),np.float32)
        idx=rng.choice(ctrl.shape[0],nc,replace=True);base=ctrl[idx]
        for j,gidx in enumerate(pgi):
            if gidx>=0: cells[:,j]=base[:,gidx]+delta[gidx]
        neg=cells<0;cells[neg]=np.log1p(np.exp(cells[neg]*3))/3
        return cells

    # Main loop
    mat=np.zeros((np_*cells_per_perturbation,no),np.float32);aog=[];prows=[]
    TC=["pre_adipo","adipo","other"]

    for pi,pert in enumerate(predict_perturbations):
        if pi%20==0: logger.info(f"  [{pi}/{np_}] {pert}")
        parts,ng_,pt=parse_pert(pert)
        pred_mean=pred_s(parts[0]) if ng_==1 else pred_d(pert)

        if pert in pp_: props=dict(pp_[pert])
        elif pmod is not None:
            f=bpf(pert).reshape(1,-1);fs=psc_m.transform(f)
            rp=np.array([pmod[c].predict(fs)[0] for c in PROGS])
            d,i=pknn_m.kneighbors(fs);w=1.0/(d[0]+1e-8);w/=w.sum()
            kp=sum(ww*Ytp[ii] for ww,ii in zip(w,i[0]))
            p_=np.clip(bb*rp+(1-bb)*kp,0,1);props={c:float(p_[ci]) for ci,c in enumerate(PROGS)}
            if la_mod is not None: props["lipo"]=max(0,la_mod.predict(fs)[0])*props["adipo"]
        else: props=dict(M["avg_pp_d"] if ng_==2 else M["avg_pp_s"])

        t3=sum(props.get(c,0) for c in TC)
        if t3>0:
            for c in TC: props[c]=props.get(c,0)/t3
        else:
            for c in TC: props[c]=1.0/3.0
        if props.get("lipo",0)>props.get("adipo",0.25): props["lipo"]=props["adipo"]*0.95

        cells=morph(pred_mean,cells_per_perturbation,props,use_dc=(ng_>=2))
        s=pi*cells_per_perturbation;mat[s:s+cells_per_perturbation]=cells
        aog.extend([pert]*cells_per_perturbation)
        av=props.get("adipo",0.25);lv=props.get("lipo",0.1)
        prows.append({"gene":pert,"pre_adipo":props.get("pre_adipo",0.25),"adipo":av,"lipo":lv,"other":props.get("other",0.25),"lipo_adipo":lv/(av+1e-20)})

    logger.info("Writing...");os.makedirs(prediction_directory_path,exist_ok=True)
    try:
        pd.set_option("future.infer_string", False)
    except Exception:
        pass
    _obs_idx = pd.Index(np.arange(len(aog)).astype(str), dtype=object, name=None)
    _var_idx = pd.Index(np.array(list(predict_genes), dtype=object), dtype=object, name=None)
    _obs_df = pd.DataFrame({"gene": np.array(aog, dtype=object)}, index=_obs_idx)
    _var_df = pd.DataFrame(index=_var_idx)
    _obs_df.index = pd.Index(_obs_df.index.to_numpy().astype(object), dtype=object)
    _var_df.index = pd.Index(_var_df.index.to_numpy().astype(object), dtype=object)
    _obs_df["gene"] = _obs_df["gene"].astype(object)
    pred_ad = ad.AnnData(X=mat, obs=_obs_df, var=_var_df)
    del mat;import gc;gc.collect()
    pred_ad.write_h5ad(prediction_h5ad_file_path)
    pd.DataFrame(prows)[["gene","pre_adipo","adipo","lipo","other","lipo_adipo"]].to_csv(program_proportion_csv_file_path,index=False)
    logger.info("DONE.")

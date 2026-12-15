"""
feature_engineering.py — GazeTrack ASD/TD screening feature extraction.

Self-contained. Section 1 is the validated session/trial feature extractor.
Section 2 adds the calibration-invariant feature families introduced in this
study: a revised data-sufficiency score, temporal/pupillometric/blink/head
dynamics, subject-normalised grid entropy, and random convolutional kernel
(ROCKET) channels.

No feature in Section 2 reads absolute Point-of-Regard coordinates except the
grid-entropy family, whose bin edges are derived from each participant's own
observed range, rendering it invariant to the per-session affine calibration
transform.
"""

"""
Trial-wise, calibration-invariant gaze feature engineering for ASD/TD screening.

v5: adds evidence-backed calibration-invariant biomarkers on top of v4 + Tier-2:
  BCEA (fixation stability; Bast 2021, Crossland), saccade-amplitude CV & main-
  sequence residual SD (dysmetria; Bast 2021, Schmitt 2014), fixation-sequence
  RQA recurrence/determinism (stereotyped scanning), fixation-direction entropy,
  and tonic pupil diameter (Anderson & Colombo 2009).

Design principles (driven by the data audit):
- The real cohort has 275-870 px calibration error, so ABSOLUTE gaze position is
  unreliable -> we use NO spatial / AOI / social-region features. Everything here is
  either temporal (durations, rates), a within-trial RATIO, or a self-normalised
  amplitude (scale/offset of a calibration affine cancels out).
- Features are computed both per SESSION (whole file) and per TRIAL (each Trial value),
  using the *same* function, so the trial-wise model is consistent with the session one.
- Each feature is tagged ROBUST vs FRAGILE. FRAGILE = absolute counts/rates that
  collapse when data is lost (these are what made Aarush look TD). ROBUST = proportions,
  central tendencies and self-normalised quantities that survive low-quality recordings.
"""
import re, os, glob
import numpy as np
import pandas as pd

# ── column names ──────────────────────────────────────────────────────────────
POR_RX="Point of Regard Right X [px]"; POR_RY="Point of Regard Right Y [px]"
POR_LX="Point of Regard Left X [px]";  POR_LY="Point of Regard Left Y [px]"
PUP_R="Pupil Diameter Right [mm]";     PUP_L="Pupil Diameter Left [mm]"
TRACK="Tracking Ratio [%]"; PITCH="Head Pitch [deg]"; YAW="Head Yaw [deg]"
TIME="RecordingTime [ms]";  CAT_R="Category Right"
TRIAL="Trial"; IDX_R="Index Right"; STIM="Stimulus"

PROLONGED_MS = 800.0   # "sticky"/sustained fixation threshold (ASD-associated)
VERYLONG_MS  = 1500.0
SHORT_MS     = 180.0

def _num(df,c):
    if c not in df.columns: return pd.Series(np.nan,index=df.index,dtype=float)
    return pd.to_numeric(df[c],errors="coerce")
def _safe(x,d=0.0):
    try: x=float(x)
    except: return d
    return x if np.isfinite(x) else d

def _is_video(name):
    n=str(name).lower()
    return n.endswith((".mp4",".avi",".wmv",".mov",".mkv",".m4v"))

# ── header parse (calibration error, screen size, group, trials) ──────────────
def parse_header(path):
    meta={"screen_w":1280.0,"screen_h":720.0,"group":None,"val_err":np.nan}
    pts=[]
    with open(path,"r",errors="ignore") as fh:
        for line in fh:
            if not line.startswith("#"): break
            for k in ("screen_w","screen_h"):
                m=re.search(rf"{k}=([^\s|]+)",line)
                if m:
                    try: meta[k]=float(m.group(1))
                    except ValueError: pass
            m=re.search(r"group=([^\s|]+)",line)
            if m: meta["group"]=m.group(1)
            m=re.search(r"mean_val_err_px=([0-9.]+)",line)
            if m: meta["val_err"]=float(m.group(1))
            mv=re.search(r"VAL_PT.*tx=([-\d.]+).*ty=([-\d.]+).*gx=([-\d.]+).*gy=([-\d.]+)",line)
            if mv: pts.append(tuple(map(float,mv.groups())))  # (tx,ty,gx,gy)
    return meta,pts

# ── load one file once (gaze averaged, period estimated) ──────────────────────
def load_record(path):
    meta,_=parse_header(path)
    df=pd.read_csv(path,comment="#",engine="c",on_bad_lines="skip",low_memory=False)
    df.columns=[c.strip() for c in df.columns]
    t=_num(df,TIME)
    dt=t.diff(); gd=dt[(dt>0)&(dt<200)]
    period_ms=float(gd.median()) if len(gd)>5 else 72.0
    if not np.isfinite(period_ms) or period_ms<=0: period_ms=72.0
    rx,ry=_num(df,POR_RX),_num(df,POR_RY); lx,ly=_num(df,POR_LX),_num(df,POR_LY)
    gx=pd.concat([rx,lx],axis=1).mean(axis=1); gy=pd.concat([ry,ly],axis=1).mean(axis=1)
    cat=df[CAT_R].astype(str).str.strip() if CAT_R in df.columns else pd.Series("",index=df.index)
    return dict(df=df, gx=gx, gy=gy, cat=cat, period_ms=period_ms,
               sw=meta["screen_w"], sh=meta["screen_h"], meta=meta)

# ── core feature computation over an arbitrary row mask ────────────────────────
def compute_features(rec, mask=None):
    df=rec["df"]; gx=rec["gx"]; gy=rec["gy"]; cat=rec["cat"]; period_ms=rec["period_ms"]
    if mask is None: mask=pd.Series(True,index=df.index)
    df=df[mask]; gx=gx[mask]; gy=gy[mask]; cat=cat[mask]
    n_rows=len(df); f={}

    # ---- quality (ROBUST: proportions) ----
    cc=cat.value_counts(normalize=True) if n_rows else pd.Series(dtype=float)
    valid=gx.notna()&gy.notna()
    track=_num(df,TRACK)
    f["frac_facelost"]=_safe(cc.get("FaceLost",0.0))
    f["frac_unclassified"]=_safe(cc.get("Unclassified",0.0))
    f["frac_valid_gaze"]=_safe(valid.mean())
    f["track_ratio_mean"]=_safe(track.mean())
    f["track_ratio_std"]=_safe(track.std())
    f["n_samples"]=float(n_rows)
    f["n_valid"]=float(valid.sum())

    is_fix=cat=="Fixation"; is_sac=cat=="Saccade"
    f["frac_fixation"]=_safe(is_fix.mean())
    f["frac_saccade"]=_safe(is_sac.mean())
    f["sacc_fix_ratio"]=_safe(is_sac.sum()/max(is_fix.sum(),1))      # ROBUST ratio

    span=(n_rows*period_ms)/1000.0; span=span if (np.isfinite(span) and span>0) else np.nan

    # ---- fixation durations via sample-count x period (calibration-invariant) ----
    durs=[]; nspf=[]
    if TRIAL in df.columns and IDX_R in df.columns and is_fix.any():
        sub=df.loc[is_fix,[TRIAL,IDX_R]].copy()
        for _,g in sub.groupby([TRIAL,IDX_R]):
            d=len(g)*period_ms
            if 0<d<60000: durs.append(d); nspf.append(len(g))
    durs=np.array(durs,float)
    if durs.size:
        f["fix_dur_mean"]=_safe(durs.mean())                         # ROBUST
        f["fix_dur_median"]=_safe(np.median(durs))                   # ROBUST
        f["fix_dur_std"]=_safe(durs.std())
        f["fix_dur_cv"]=_safe(durs.std()/max(durs.mean(),1e-6))      # ROBUST (irregularity)
        f["prolonged_fix_frac"]=_safe(np.mean(durs>PROLONGED_MS))    # ROBUST (sticky attention)
        f["verylong_fix_frac"]=_safe(np.mean(durs>VERYLONG_MS))      # ROBUST
        f["short_fix_frac"]=_safe(np.mean(durs<SHORT_MS))            # ROBUST
        f["mean_samples_per_fix"]=_safe(np.mean(nspf))
        f["n_fixations"]=float(durs.size)                            # FRAGILE (count)
        f["fix_rate_per_s"]=_safe(durs.size/span) if np.isfinite(span) else 0.0  # FRAGILE
    else:
        for k in ["fix_dur_mean","fix_dur_median","fix_dur_std","fix_dur_cv","prolonged_fix_frac",
                  "verylong_fix_frac","short_fix_frac","mean_samples_per_fix","n_fixations","fix_rate_per_s"]:
            f[k]=0.0

    # ---- self-normalised saccade amplitude (scale/offset invariant) ----
    if valid.sum()>5:
        gspread=float(np.hypot(gx[valid].std(),gy[valid].std()))
    else:
        gspread=1.0
    gspread=gspread if gspread>1 else 1.0
    amps=[]
    if TRIAL in df.columns and IDX_R in df.columns and is_sac.any():
        ss=df.loc[is_sac,[TRIAL,IDX_R]].copy(); ss["gx"]=gx[is_sac]; ss["gy"]=gy[is_sac]
        for _,g in ss.groupby([TRIAL,IDX_R]):
            v=g.dropna(subset=["gx","gy"])
            if len(v)>=2:
                amps.append(np.hypot(v["gx"].iloc[-1]-v["gx"].iloc[0],
                                     v["gy"].iloc[-1]-v["gy"].iloc[0])/gspread)
    f["sacc_amp_mean"]=_safe(np.mean(amps)) if amps else 0.0         # ROBUST (self-norm)
    f["sacc_amp_std"]=_safe(np.std(amps)) if amps else 0.0

    # ---- pupil (mm; unaffected by gaze calibration) ----
    pup=pd.concat([_num(df,PUP_R),_num(df,PUP_L)],axis=1).mean(axis=1).dropna()
    if len(pup)>5:
        f["pupil_mean"]=_safe(pup.mean()); f["pupil_cv"]=_safe(pup.std()/max(pup.mean(),1e-6))
    else:
        f["pupil_mean"]=f["pupil_cv"]=0.0

    # ---- head / blink ----
    pit,ya=_num(df,PITCH).dropna(),_num(df,YAW).dropna()
    f["head_pitch_std"]=_safe(pit.std()) if len(pit)>2 else 0.0
    f["head_yaw_std"]=_safe(ya.std()) if len(ya)>2 else 0.0
    f["head_pitch_range"]=_safe(pit.max()-pit.min()) if len(pit)>2 else 0.0
    f["head_yaw_range"]=_safe(ya.max()-ya.min()) if len(ya)>2 else 0.0
    blink=_num(df,"Blink ID"); nb=int(blink[blink>0].nunique()) if blink.notna().any() else 0
    f["blink_rate_per_min"]=_safe(nb/span*60.0) if np.isfinite(span) else 0.0

    # ---- stimulus context (transferable: dynamic vs static) ----
    if STIM in df.columns and n_rows:
        vid=df[STIM].map(_is_video)
        f["frac_video"]=_safe(vid.mean())
    else:
        f["frac_video"]=0.0

    # ═══ TIER 2 add-on features (calibration-invariant) ═══════════════════════
    # Reuses the masked frame already in scope: df, gx, gy, cat, period_ms,
    # valid, is_sac, gspread. All quantities are timing / shape / ratio based,
    # hence invariant to a gaze offset+scale (affine calibration error).
    t2 = {}

    # --- velocity dynamics (self-normalised by gaze spread -> scale-invariant) ---
    if valid.sum() > 6:
        xv = gx[valid].to_numpy(); yv = gy[valid].to_numpy()
        if len(xv) > 6:
            dx = np.diff(xv); dy = np.diff(yv)
            vel = np.hypot(dx, dy) / (period_ms/1000.0)      # px/s
            veln = vel / gspread                              # scale-invariant
            veln = veln[np.isfinite(veln)]
            if len(veln) > 4:
                h,_ = np.histogram(veln, bins=16)
                p = h/(h.sum()+1e-9); p = p[p>0]
                t2["vel_entropy"]  = _safe(-(p*np.log(p)).sum())
                t2["vel_norm_p95"] = _safe(np.percentile(veln, 95))
    t2.setdefault("vel_entropy", 0.0); t2.setdefault("vel_norm_p95", 0.0)

    # --- saccade main-sequence: slope of log(peak velocity) vs log(amplitude) ---
    ms_amp=[]; ms_pv=[]
    if TRIAL in df.columns and IDX_R in df.columns and is_sac.any():
        ss2 = df.loc[is_sac, [TRIAL, IDX_R]].copy()
        ss2["gx"]=gx[is_sac]; ss2["gy"]=gy[is_sac]
        for _,g in ss2.groupby([TRIAL, IDX_R]):
            v=g.dropna(subset=["gx","gy"])
            if len(v) >= 2:
                a = np.hypot(v["gx"].iloc[-1]-v["gx"].iloc[0],
                             v["gy"].iloc[-1]-v["gy"].iloc[0]) / gspread
                step = np.hypot(np.diff(v["gx"].to_numpy()), np.diff(v["gy"].to_numpy()))
                pv = (np.max(step)/(period_ms/1000.0))/gspread if len(step) else 0.0
                if a > 0 and pv > 0: ms_amp.append(a); ms_pv.append(pv)
    if len(ms_amp) >= 5:
        t2["main_seq_slope"] = _safe(np.polyfit(np.log(np.array(ms_amp)+1e-6),
                                                np.log(np.array(ms_pv)+1e-6), 1)[0])
    else:
        t2["main_seq_slope"] = 0.0

    # --- inter-saccadic interval regularity (uses real timestamps) ---
    tt = _num(df, TIME).to_numpy()
    sac_arr = is_sac.to_numpy().astype(int)
    if len(sac_arr) > 1:
        onsets = np.where(np.diff(sac_arr) == 1)[0]
        if len(onsets) >= 3 and len(tt) > int(onsets.max())+1:
            isi = np.diff(tt[onsets]); isi = isi[np.isfinite(isi) & (isi>0)]
            if len(isi) >= 2:
                t2["isi_cv"]        = _safe(np.std(isi)/(np.mean(isi)+1e-6))
                t2["isi_median_ms"] = _safe(np.median(isi))
    t2.setdefault("isi_cv", 0.0); t2.setdefault("isi_median_ms", 0.0)

    # --- pupil DYNAMICS (tonic slope + phasic SD), beyond the static CV above ---
    pupd = pd.concat([_num(df, PUP_R), _num(df, PUP_L)], axis=1).mean(axis=1)
    tt_p = _num(df, TIME)
    good = pupd.notna() & tt_p.notna()
    if int(good.sum()) >= 6:
        tp = tt_p[good].to_numpy(); pp = pupd[good].to_numpy()
        t2["pupil_slope"]    = _safe(np.polyfit(tp, pp, 1)[0])
        t2["pupil_deriv_sd"] = _safe(np.std(np.diff(pp)))
    else:
        t2["pupil_slope"]=0.0; t2["pupil_deriv_sd"]=0.0

    # --- gaze-cloud shape (offset-corrected -> partial central/social-bias proxy) ---
    if valid.sum() > 6:
        xc = gx[valid].to_numpy(); yc = gy[valid].to_numpy()
        xc = xc - np.median(xc); yc = yc - np.median(yc)     # remove absolute offset
        r = np.hypot(xc, yc); sig = np.std(r) + 1e-6
        t2["gaze_conc_50"] = _safe(np.percentile(r,50)/sig)
        t2["gaze_conc_90"] = _safe(np.percentile(r,90)/sig)
        cov = np.cov(np.vstack([xc, yc]))
        t2["gaze_area_log"] = _safe(np.log(abs(np.linalg.det(cov))+1e-6)) if cov.shape==(2,2) else 0.0
    else:
        t2["gaze_conc_50"]=0.0; t2["gaze_conc_90"]=0.0; t2["gaze_area_log"]=0.0

    f.update(t2)

    # ═══ TIER A/B evidence-backed features (calibration-invariant) ════════════
    # Each tagged with the literature that motivates it. All are offset/scale
    # invariant (BCEA log, CVs, sequence-recurrence, mm pupil) or sequence-structural.
    t3 = {}

    # --- BCEA: bivariate contour ellipse area of gaze (Crossland; gold-standard
    #     fixation stability). Autistic children show POORER fixation stability
    #     (Bast 2021; Wilkes 2020). log form is scale-invariant. ---
    if valid.sum() > 8:
        xb = gx[valid].to_numpy(); yb = gy[valid].to_numpy()
        sx = np.nanstd(xb); sy = np.nanstd(yb)
        if sx > 0 and sy > 0:
            rxy = np.corrcoef(xb, yb)[0,1]
            rxy = 0.0 if not np.isfinite(rxy) else np.clip(rxy, -0.999, 0.999)
            # BCEA at 68% (k=1): area = 2*pi*k*sx*sy*sqrt(1-r^2). Report LOG (scale-free-ish).
            bcea = 2*np.pi*1.0*sx*sy*np.sqrt(max(1-rxy**2, 1e-6))
            t3["bcea_log"] = _safe(np.log(bcea + 1e-6))
            t3["bcea_aspect"] = _safe(min(sx,sy)/max(sx,sy))   # ellipse roundness (shape, scale-free)
    t3.setdefault("bcea_log", 0.0); t3.setdefault("bcea_aspect", 0.0)

    # --- Saccade-amplitude CV: increased saccade-amplitude variability /
    #     dysmetria in ASD (Bast 2021; Wilkes 2020). Scale-invariant ratio. ---
    if 'amps' in dir() and amps and len(amps) >= 3:
        am = np.asarray(amps, float)
        t3["sacc_amp_cv"] = _safe(np.std(am)/(np.mean(am)+1e-6))
    else:
        t3["sacc_amp_cv"] = 0.0

    # --- Main-sequence residual variability: scatter around the peak-vel~amplitude
    #     relationship indexes saccade-control consistency (Bast 2021; Schmitt 2014). ---
    if 'ms_amp' in dir() and len(ms_amp) >= 6:
        la = np.log(np.asarray(ms_amp)+1e-6); lp = np.log(np.asarray(ms_pv)+1e-6)
        try:
            b1, b0 = np.polyfit(la, lp, 1)
            resid = lp - (b1*la + b0)
            t3["main_seq_resid_sd"] = _safe(np.std(resid))     # consistency of saccade dynamics
        except Exception:
            t3["main_seq_resid_sd"] = 0.0
    else:
        t3["main_seq_resid_sd"] = 0.0

    # --- Fixation-sequence RECURRENCE (RQA-style) on the fixation centroids.
    #     Captures stereotyped/repetitive re-visiting (RRB theme; Vabalas; gaze-RQA
    #     autism work). Computed on the SEQUENCE of fixation centroids, offset-removed
    #     -> calibration-invariant. Best at session level (more fixations). ---
    fix_cx=[]; fix_cy=[]
    if TRIAL in df.columns and IDX_R in df.columns and is_fix.any():
        fsub = df.loc[is_fix, [TRIAL, IDX_R]].copy()
        fsub["gx"]=gx[is_fix]; fsub["gy"]=gy[is_fix]
        for _,g in fsub.groupby([TRIAL, IDX_R]):
            v=g.dropna(subset=["gx","gy"])
            if len(v) >= 1:
                fix_cx.append(float(v["gx"].mean())); fix_cy.append(float(v["gy"].mean()))
    fcx=np.asarray(fix_cx); fcy=np.asarray(fix_cy)
    if len(fcx) >= 5:
        fcx = fcx - np.median(fcx); fcy = fcy - np.median(fcy)   # remove absolute offset
        sc = (np.std(np.hypot(fcx, fcy)) + 1e-6)
        P = np.vstack([fcx/sc, fcy/sc]).T                        # scale-normalised
        n = len(P)
        D = np.sqrt(((P[:,None,:]-P[None,:,:])**2).sum(-1))      # pairwise distances
        thr = 0.5                                                # recurrence radius (norm units)
        R = (D < thr).astype(int)
        np.fill_diagonal(R, 0)
        rr = R.sum() / (n*(n-1) + 1e-9)                          # recurrence rate
        t3["rqa_recurrence"] = _safe(rr)
        # determinism: fraction of recurrent points on diagonal lines length>=2
        diaglen=[]
        for k in range(1, n-1):
            d = np.diag(R, k); 
            run=0
            for val in d:
                if val: run+=1
                else:
                    if run>=2: diaglen.append(run)
                    run=0
            if run>=2: diaglen.append(run)
        det = (sum(diaglen)/ (R.sum()+1e-9)) if R.sum()>0 else 0.0
        t3["rqa_determinism"] = _safe(det)
    else:
        t3["rqa_recurrence"]=0.0; t3["rqa_determinism"]=0.0

    # --- Fixation transition entropy: entropy of fixation-to-fixation displacement
    #     directions (stereotyped scanning -> low entropy). Direction is offset-free. ---
    if len(fix_cx) >= 4:
        ang = np.arctan2(np.diff(fix_cy), np.diff(fix_cx))       # displacement angles
        ang = ang[np.isfinite(ang)]
        if len(ang) >= 3:
            h,_ = np.histogram(ang, bins=8, range=(-np.pi, np.pi))
            p = h/(h.sum()+1e-9); p = p[p>0]
            t3["fix_dir_entropy"] = _safe(-(p*np.log(p)).sum())
        else:
            t3["fix_dir_entropy"]=0.0
    else:
        t3["fix_dir_entropy"]=0.0

    # --- Tonic pupil (mm): larger baseline pupil in young autistic children
    #     (Anderson & Colombo 2009; LC-NE reviews). Uses raw mean diameter (mm,
    #     calibration-invariant). Distinct from pupil_cv. ---
    pup_mm = pd.concat([_num(df,PUP_R),_num(df,PUP_L)],axis=1).mean(axis=1).dropna()
    if len(pup_mm) > 5:
        t3["pupil_tonic_mm"] = _safe(np.median(pup_mm))         # robust tonic estimate
    else:
        t3["pupil_tonic_mm"] = 0.0

    f.update(t3)
    # ═══ end Tier A/B ═════════════════════════════════════════════════════════

    # ═══ end Tier 2 ═══════════════════════════════════════════════════════════

    return f

# ── quality score (0-1): how much to trust this trial / session ───────────────
def quality_score(f):
    """Transparent composite. High unclassified / facelost / low valid gaze -> low score."""
    valid=f.get("frac_valid_gaze",0.0)
    uncl =f.get("frac_unclassified",0.0)
    flost=f.get("frac_facelost",0.0)
    enough=min(f.get("n_valid",0.0)/150.0,1.0)          # want >=150 valid samples
    structure=min((f.get("n_fixations",0.0))/8.0,1.0)   # want >=8 fixations to characterise
    q = valid*(1.0-uncl)*(1.0-0.5*flost)*(0.5+0.5*enough)*(0.5+0.5*structure)
    return float(np.clip(q,0,1))

# ── builders ──────────────────────────────────────────────────────────────────
def _label_from(meta, folder):
    lab=(meta.get("group") or folder or "").upper()
    return "ASD" if "ASD" in lab else ("TD" if "TD" in lab else None)

def extract_session(path, folder=None):
    rec=load_record(path); f=compute_features(rec, None)
    f["quality"]=quality_score(f); f["val_err_px"]=rec["meta"].get("val_err",np.nan)
    return f, _label_from(rec["meta"], folder)

def extract_trials(path, folder=None):
    rec=load_record(path); df=rec["df"]; rows=[]
    lab=_label_from(rec["meta"], folder)
    if TRIAL not in df.columns:
        f=compute_features(rec,None); f["quality"]=quality_score(f)
        f.update(trial="all", label=lab, stimuli="", val_err_px=rec["meta"].get("val_err",np.nan))
        return [f]
    for tv,idx in df.groupby(df[TRIAL].astype(str)).groups.items():
        mask=df.index.isin(idx)
        f=compute_features(rec, pd.Series(mask,index=df.index))
        f["quality"]=quality_score(f)
        stim=""
        if STIM in df.columns:
            s=[str(x).strip() for x in pd.unique(df.loc[mask,STIM]) if str(x).strip() and str(x).strip().lower()!="nan"]
            stim=", ".join(s)
        f.update(trial=str(tv), label=lab, stimuli=stim, val_err_px=rec["meta"].get("val_err",np.nan))
        rows.append(f)
    return rows

def build_session_table(base):
    rows=[]
    for cls in ("asd","td"):
        for fp in sorted(glob.glob(os.path.join(base,cls,"*.csv"))):
            f,lab=extract_session(fp,cls); f["label"]=lab; f["file"]=os.path.basename(fp); rows.append(f)
    return pd.DataFrame(rows)

def build_trial_table(base):
    rows=[]
    for cls in ("asd","td"):
        for fp in sorted(glob.glob(os.path.join(base,cls,"*.csv"))):
            child=os.path.basename(fp)
            for f in extract_trials(fp,cls):
                f["file"]=child; rows.append(f)
    return pd.DataFrame(rows)

# feature groups (everything except meta cols)
META_COLS=["label","file","trial","stimuli","quality","val_err_px","n_samples","n_valid"]
FRAGILE=["n_fixations","fix_rate_per_s"]   # absolute counts/rates -> collapse on data loss
def feature_columns(df, drop_fragile=False):
    cols=[c for c in df.columns if c not in META_COLS]
    if drop_fragile: cols=[c for c in cols if c not in FRAGILE]
    return cols



# =============================================================================
# SECTION 2 — calibration-invariant feature families (this study)
# =============================================================================

def quality_score_v6(f):
    """Data-sufficiency score.

    Revised from the original composite by removing the (1 - frac_unclassified)
    term. 'Unclassified' denotes samples the I-DT classifier did not assign to a
    fixation or saccade; those samples still carry valid gaze coordinates, so the
    term double-counted data loss already captured by frac_valid_gaze and
    frac_facelost. In the development cohort frac_unclassified additionally
    differed by group (ASD 0.195, TD 0.041), so retaining it would have made the
    sufficiency criterion label-dependent.
    """
    valid = f.get('frac_valid_gaze', 0.0)
    flost = f.get('frac_facelost', 0.0)
    enough = min(f.get('n_valid', 0.0) / 150.0, 1.0)
    structure = min(f.get('n_fixations', 0.0) / 8.0, 1.0)
    return float(np.clip(valid * (1 - .5 * flost) * (.5 + .5 * enough) * (.5 + .5 * structure), 0, 1))


# --- small numeric helpers -----------------------------------------------------
def _tnum(s):
    return pd.to_numeric(s, errors='coerce')

def _cv(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    if len(a) < 3 or np.mean(np.abs(a)) < 1e-9: return np.nan
    return np.std(a) / (np.abs(np.mean(a)) + 1e-9)

def _acf1(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    if len(a) < 5 or np.std(a) < 1e-9: return np.nan
    return float(np.corrcoef(a[:-1], a[1:])[0, 1])

def _skew(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    if len(a) < 4 or np.std(a) < 1e-9: return np.nan
    return float(np.mean(((a - a.mean()) / a.std()) ** 3))

def _kurt(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    if len(a) < 4 or np.std(a) < 1e-9: return np.nan
    return float(np.mean(((a - a.mean()) / a.std()) ** 4) - 3)

def _entropy(a, bins=10):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    if len(a) < 5: return np.nan
    h, _ = np.histogram(a, bins=bins)
    p = h / max(h.sum(), 1); p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(bins))

def _dfa(a, scales=(4, 8, 16, 32)):
    """Detrended fluctuation analysis exponent. Scale-invariant by construction."""
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    if len(a) < 40 or np.std(a) < 1e-9: return np.nan
    y = np.cumsum(a - a.mean())
    S = [s for s in scales if s < len(a) // 4]
    if len(S) < 3: return np.nan
    F = []
    for s in S:
        n = len(y) // s
        if n < 2:
            F.append(np.nan); continue
        segs = y[:n * s].reshape(n, s); t = np.arange(s)
        F.append(np.mean([np.sqrt(np.mean((sg - np.polyval(np.polyfit(t, sg, 1), t)) ** 2))
                          for sg in segs]))
    F = np.array(F, float); S = np.array(S, float)
    ok = np.isfinite(F) & (F > 0)
    if ok.sum() < 3: return np.nan
    return float(np.polyfit(np.log(S[ok]), np.log(F[ok]), 1)[0])


def temporal_pupil_blink_features(df):
    """Temporal, pupillometric, blink and head-pose dynamics.

    None of these read Point-of-Regard coordinates, so all are invariant to the
    per-session calibration affine.
    """
    f = {}
    t   = _tnum(df['RecordingTime [ms]']).to_numpy()
    cat = df['Category Right'].astype(str).to_numpy()
    pl  = _tnum(df['Pupil Diameter Left [mm]']).to_numpy()
    pr  = _tnum(df['Pupil Diameter Right [mm]']).to_numpy()
    bid = _tnum(df['Blink ID']).to_numpy()
    hp  = _tnum(df['Head Pitch [deg]']).to_numpy()
    hy  = _tnum(df['Head Yaw [deg]']).to_numpy()
    tstart = _tnum(df['TrialStartMs']).to_numpy()

    # -- fixation-duration series -------------------------------------------
    isfix = (cat == 'Fixation'); durs, starts = [], []
    if isfix.any():
        d = np.diff(np.r_[0, isfix.astype(int), 0])
        for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if b > a and b <= len(t):
                durs.append(t[min(b, len(t) - 1)] - t[a]); starts.append(t[a])
    durs = np.array(durs, float); starts = np.array(starts, float)
    f['tf_fixdur_skew']    = _skew(durs)
    f['tf_fixdur_kurt']    = _kurt(durs)
    f['tf_fixdur_acf1']    = _acf1(durs)
    f['tf_fixdur_entropy'] = _entropy(durs)
    f['tf_fixdur_dfa']     = _dfa(durs)
    if len(durs) > 4:
        hi = durs > np.median(durs); run = mx = 0
        for v in hi:
            run = run + 1 if v else 0; mx = max(mx, run)
        f['tf_longfix_run_max'] = mx / len(durs)
        z = (durs - durs.mean()) / (durs.std() + 1e-9)
        f['tf_fixdur_trend'] = float(np.polyfit(np.arange(len(z)), z, 1)[0])
    else:
        f['tf_longfix_run_max'] = np.nan; f['tf_fixdur_trend'] = np.nan

    # -- orienting: latency from trial onset to first fixation ---------------
    lat, fd = [], []
    for ts in np.unique(tstart[np.isfinite(tstart)]):
        m = tstart == ts
        if not m.any(): continue
        tt, ff = t[m], isfix[m]
        if ff.any():
            i = int(np.argmax(ff)); lat.append(tt[i] - tt[0]); j = i
            while j < len(ff) and ff[j]: j += 1
            fd.append(tt[min(j, len(tt) - 1)] - tt[i])
    f['tf_first_fix_latency_med'] = np.median(lat) if lat else np.nan
    f['tf_first_fix_latency_cv']  = _cv(lat)
    f['tf_first_fix_dur_med']     = np.median(fd) if fd else np.nan

    # -- inter-fixation intervals -------------------------------------------
    if len(starts) > 4:
        isi = np.diff(starts)
        f['tf_isi_skew'] = _skew(isi); f['tf_isi_acf1'] = _acf1(isi)
        f['tf_isi_entropy'] = _entropy(isi)
    else:
        f['tf_isi_skew'] = f['tf_isi_acf1'] = f['tf_isi_entropy'] = np.nan
    f['tf_fix_onset_rate'] = len(starts) / max((t[-1] - t[0]) / 60000.0, 1e-6) if len(t) > 1 else np.nan

    # -- pupillometry --------------------------------------------------------
    ok = np.isfinite(pl) & np.isfinite(pr)
    pm = np.where(ok, (pl + pr) / 2.0, np.nan); pmv = pm[np.isfinite(pm)]
    if len(pmv) > 20:
        med = np.median(pmv) + 1e-9
        f['tf_pupil_range_norm'] = float((np.percentile(pmv, 95) - np.percentile(pmv, 5)) / med)
        f['tf_pupil_iqr_norm']   = float((np.percentile(pmv, 75) - np.percentile(pmv, 25)) / med)
        f['tf_pupil_acf1'] = _acf1(pmv); f['tf_pupil_dfa'] = _dfa(pmv)
        f['tf_pupil_skew'] = _skew(pmv); f['tf_pupil_entropy'] = _entropy(pmv)
        dp = np.diff(pmv)
        f['tf_pupil_unrest'] = float(np.mean(np.abs(dp)) / med)
        f['tf_pupil_deriv_skew'] = _skew(dp)
    else:
        for k in ['tf_pupil_range_norm','tf_pupil_iqr_norm','tf_pupil_acf1','tf_pupil_dfa',
                  'tf_pupil_skew','tf_pupil_entropy','tf_pupil_unrest','tf_pupil_deriv_skew']:
            f[k] = np.nan

    # binocular coordination and asymmetry
    if ok.sum() > 20:
        a, b = pl[ok], pr[ok]
        f['tf_pupil_lr_corr'] = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-9 and b.std() > 1e-9 else np.nan
        asym = np.abs(a - b) / (0.5 * (a + b) + 1e-9)
        f['tf_pupil_asym_med'] = float(np.median(asym)); f['tf_pupil_asym_cv'] = _cv(asym)
    else:
        f['tf_pupil_lr_corr'] = f['tf_pupil_asym_med'] = f['tf_pupil_asym_cv'] = np.nan

    # -- blink dynamics ------------------------------------------------------
    bv = bid[np.isfinite(bid)]
    if len(bv) > 0:
        bdur, bst = [], []
        for u in np.unique(bv):
            m = bid == u
            if m.sum() > 0:
                tt = t[m]; bdur.append(tt.max() - tt.min()); bst.append(tt.min())
        bdur = np.array(bdur, float); bst = np.array(sorted(bst), float)
        f['tf_blink_dur_med'] = float(np.median(bdur)) if len(bdur) else np.nan
        f['tf_blink_dur_cv']  = _cv(bdur)
        if len(bst) > 3:
            ibi = np.diff(bst)
            f['tf_ibi_cv'] = _cv(ibi); f['tf_ibi_skew'] = _skew(ibi)
            f['tf_blink_burst_frac'] = float(np.mean(ibi < 1000))
        else:
            f['tf_ibi_cv'] = f['tf_ibi_skew'] = f['tf_blink_burst_frac'] = np.nan
    else:
        for k in ['tf_blink_dur_med','tf_blink_dur_cv','tf_ibi_cv','tf_ibi_skew','tf_blink_burst_frac']:
            f[k] = np.nan

    # -- head pose (derived from the face mesh, not the gaze mapping) --------
    hpv, hyv = hp[np.isfinite(hp)], hy[np.isfinite(hy)]
    f['tf_head_pitch_dfa'] = _dfa(hpv); f['tf_head_yaw_dfa'] = _dfa(hyv)
    f['tf_head_pitch_acf1'] = _acf1(hpv); f['tf_head_yaw_acf1'] = _acf1(hyv)
    if len(hpv) > 20 and len(hyv) > 20:
        n = min(len(hpv), len(hyv)); dh = np.hypot(np.diff(hpv[:n]), np.diff(hyv[:n]))
        f['tf_head_still_frac'] = float(np.mean(dh < np.percentile(dh, 25)))
        f['tf_head_move_cv'] = _cv(dh)
    else:
        f['tf_head_still_frac'] = f['tf_head_move_cv'] = np.nan
    return f


def grid_entropy_features(df, G=5):
    """Subject-normalised spatial and transition entropy.

    Bin edges are taken from each participant's own observed gaze range, so any
    affine map (alpha*x + beta) assigns samples to identical cells. The resulting
    entropies are therefore invariant to the unknown per-session calibration.
    """
    x = _tnum(df.get('Point of Regard Right X [px]')).to_numpy()
    y = _tnum(df.get('Point of Regard Right Y [px]')).to_numpy()
    m = np.isfinite(x) & np.isfinite(y); x, y = x[m], y[m]
    keys = ['ge_state_ent', 'ge_trans_ent', 'ge_selftrans', 'ge_occ_gini', 'ge_n_states_used']
    if len(x) < 50 or np.ptp(x) < 1e-6 or np.ptp(y) < 1e-6:
        return {k: np.nan for k in keys}
    xb = np.clip(((x - x.min()) / (np.ptp(x) + 1e-9) * G).astype(int), 0, G - 1)
    yb = np.clip(((y - y.min()) / (np.ptp(y) + 1e-9) * G).astype(int), 0, G - 1)
    s = yb * G + xb; K = G * G
    p = np.bincount(s, minlength=K).astype(float); p /= p.sum(); nz = p[p > 0]
    T = np.zeros((K, K))
    for a, b in zip(s[:-1], s[1:]):
        T[a, b] += 1
    rs = T.sum(1, keepdims=True)
    P = np.divide(T, rs, out=np.zeros_like(T), where=rs > 0)
    ent = sum(p[i] * (-(P[i][P[i] > 0] * np.log2(P[i][P[i] > 0])).sum())
              for i in range(K) if rs[i, 0] > 0)
    return {'ge_state_ent': float(-(nz * np.log2(nz)).sum() / np.log2(K)),
            'ge_trans_ent': float(ent / np.log2(K)),
            'ge_selftrans': float(np.trace(T) / max(T.sum(), 1)),
            'ge_occ_gini':  float(1 - (p ** 2).sum()),
            'ge_n_states_used': float((p > 0).sum() / K)}


# --- ROCKET --------------------------------------------------------------------
def rocket_channels(df):
    """Seven calibration-invariant channels for the convolutional transform.

    Per-axis position differences remove the translation term; z-scoring removes
    the per-axis gain. Pupil and head channels never enter the gaze mapping.
    """
    g = lambda c: _tnum(df.get(c)).to_numpy()
    x, y = g('Point of Regard Right X [px]'), g('Point of Regard Right Y [px]')
    pl, pr = g('Pupil Diameter Left [mm]'), g('Pupil Diameter Right [mm]')
    hp, hy = g('Head Pitch [deg]'), g('Head Yaw [deg]')
    pu = np.nanmean(np.vstack([pl, pr]), axis=0)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 200: return None
    x, y, pu, hp, hy = x[m], y[m], pu[m], hp[m], hy[m]
    def z(a):
        a = pd.Series(a).interpolate(limit_direction='both').to_numpy()
        a = np.nan_to_num(a, nan=0.0)
        return (a - a.mean()) / (a.std() + 1e-9)
    dx, dy = np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])
    return np.vstack([z(dx), z(dy), z(np.abs(dx) + np.abs(dy)), z(pu),
                      z(np.diff(pu, prepend=pu[0])), z(hp), z(hy)])


def make_kernels(n_ch, n_kern=800, seed=0):
    rng = np.random.default_rng(seed); K = []
    for _ in range(n_kern):
        L = int(rng.choice([7, 9, 11])); c = int(rng.integers(0, n_ch))
        w = rng.normal(0, 1, L); w -= w.mean(); b = float(rng.uniform(-1, 1))
        mx = int(np.log2((2000 - 1) / (L - 1))) if L > 1 else 1
        d = int(2 ** rng.uniform(0, max(mx, 1)))
        K.append((w, b, d, c))
    return K


def apply_kernels(ch, kernels, cap=6000):
    """Proportion-of-positive-values and max pooling per kernel."""
    if ch.shape[1] > cap:
        ch = ch[:, np.linspace(0, ch.shape[1] - 1, cap).astype(int)]
    out = np.zeros(len(kernels) * 2, dtype=np.float32)
    for i, (w, b, d, c) in enumerate(kernels):
        s = ch[c]; L = len(w); span = (L - 1) * d
        if span >= len(s): continue
        n = len(s) - span; acc = np.zeros(n)
        for j in range(L):
            acc += w[j] * s[j * d: j * d + n]
        acc += b
        out[2 * i] = (acc > 0).mean(); out[2 * i + 1] = acc.max()
    return out


def extract_participant_features(csv_path):
    """Full feature dictionary for one session CSV."""
    rec = load_record(csv_path)
    df = rec['df']
    f = compute_features(rec, None)
    f['quality'] = quality_score_v6(f)
    f.update(temporal_pupil_blink_features(df))
    f.update(grid_entropy_features(df))
    return f, df


QUALITY_PROXY_COLS = ['frac_facelost', 'frac_unclassified', 'frac_valid_gaze',
                      'track_ratio_mean', 'track_ratio_std', 'n_samples', 'n_valid',
                      'quality', 'quality_v5', 'val_err_px']

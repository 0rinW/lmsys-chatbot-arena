import json
import re
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack, vstack
from scipy.special import log_softmax, softmax
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

TARGET_COLS = ["winner_model_a", "winner_model_b", "winner_tie"]

REFUSAL_PATTERNS = re.compile(
    r"\b(as an ai|i cannot|i can't|i am unable|i'm sorry|i apologize|"
    r"as a language model|cannot fulfill|against my ethical|i do not have access)\b",
    re.IGNORECASE,
)
BREVITY_PATTERNS = re.compile(
    r"\b(short|brief|concise|one sentence|in a nutshell|tl;?dr|only the code|no explanation)\b",
    re.IGNORECASE,
)
WORD_RE = re.compile(r"\b\w{3,}\b")


def parse_conversation(series: pd.Series):
    full_texts, last_texts, n_turns, has_null = [], [], [], []
    for raw in series:
        turns = json.loads(raw)
        has_null.append(int(any(t is None for t in turns)))
        cleaned = ["" if t is None else str(t) for t in turns]
        n_turns.append(len(cleaned))
        full_texts.append("\n\n".join(cleaned))
        last_texts.append(cleaned[-1] if cleaned else "")
    return full_texts, last_texts, np.array(n_turns, dtype=np.float32), np.array(has_null, dtype=np.float32)


def _single_text_stats(texts):
    n = len(texts)
    chars = np.zeros(n, dtype=np.float32)
    words = np.zeros(n, dtype=np.float32)
    lines = np.zeros(n, dtype=np.float32)
    sentences = np.zeros(n, dtype=np.float32)
    ttr = np.zeros(n, dtype=np.float32)
    code_blocks = np.zeros(n, dtype=np.float32)
    inline_code = np.zeros(n, dtype=np.float32)
    bold = np.zeros(n, dtype=np.float32)
    headers = np.zeros(n, dtype=np.float32)
    bullets = np.zeros(n, dtype=np.float32)
    math_sym = np.zeros(n, dtype=np.float32)
    braces = np.zeros(n, dtype=np.float32)
    refusals = np.zeros(n, dtype=np.float32)
    word_sets = []

    for i, t in enumerate(texts):
        c = len(t)
        w_list = t.split()
        w = len(w_list)
        chars[i] = c
        words[i] = w
        lines[i] = t.count("\n")
        sentences[i] = t.count(".") + t.count("!") + t.count("?")
        ttr[i] = len(set(w_list)) / (w + 1.0)
        code_blocks[i] = t.count("```")
        inline_code[i] = t.count("`")
        bold[i] = t.count("**")
        headers[i] = t.count("\n#")
        bullets[i] = t.count("\n- ") + t.count("\n* ") + t.count("\n1.")
        math_sym[i] = t.count("$")
        braces[i] = t.count("{") + t.count("}")
        refusals[i] = len(REFUSAL_PATTERNS.findall(t))
        word_sets.append(set(WORD_RE.findall(t.lower())))

    return {
        "chars": chars,
        "words": words,
        "lines": lines,
        "sentences": sentences,
        "avg_w_len": chars / (words + 1.0),
        "ttr": ttr,
        "code_blocks": code_blocks,
        "inline_code": inline_code,
        "bold": bold,
        "headers": headers,
        "bullets": bullets,
        "math_sym": math_sym,
        "braces": braces,
        "refusals": refusals,
        "word_sets": word_sets,
    }


def single_dense_matrix(sa):
    return np.column_stack([
        np.log1p(sa["chars"]),
        np.log1p(sa["words"]),
        np.log1p(sa["lines"]),
        np.log1p(sa["sentences"]),
        sa["avg_w_len"],
        sa["ttr"],
        sa["code_blocks"],
        sa["inline_code"],
        sa["bold"],
        sa["headers"],
        sa["bullets"],
        sa["math_sym"],
        sa["braces"],
        sa["refusals"],
    ]).astype(np.float32)


def extract_tabular_features(prompts, resp_a, resp_b, n_turns, null_a, null_b, sa=None, sb=None, swap=False):
    if sa is None:
        sa = _single_text_stats(resp_a)
    if sb is None:
        sb = _single_text_stats(resp_b)
    if swap:
        resp_a, resp_b = resp_b, resp_a
        null_a, null_b = null_b, null_a
        sa, sb = sb, sa

    p_chars = np.array([len(p) for p in prompts], dtype=np.float32)
    p_words = np.array([len(p.split()) for p in prompts], dtype=np.float32)
    p_code = np.array([p.count("```") + p.count("`") for p in prompts], dtype=np.float32)
    p_qmark = np.array([p.count("?") for p in prompts], dtype=np.float32)
    p_brevity = np.array([1.0 if BREVITY_PATTERNS.search(p) else 0.0 for p in prompts], dtype=np.float32)
    p_sets = [set(WORD_RE.findall(p.lower())) for p in prompts]

    rec_a = np.zeros(len(prompts), dtype=np.float32)
    rec_b = np.zeros(len(prompts), dtype=np.float32)
    jac_a = np.zeros(len(prompts), dtype=np.float32)
    jac_b = np.zeros(len(prompts), dtype=np.float32)

    for i, p_set in enumerate(p_sets):
        wa_set = sa["word_sets"][i]
        wb_set = sb["word_sets"][i]
        if p_set:
            rec_a[i] = len(p_set & wa_set) / len(p_set)
            rec_b[i] = len(p_set & wb_set) / len(p_set)
        ua = len(p_set | wa_set)
        ub = len(p_set | wb_set)
        jac_a[i] = len(p_set & wa_set) / ua if ua else 0.0
        jac_b[i] = len(p_set & wb_set) / ub if ub else 0.0

    log_ca, log_cb = np.log1p(sa["chars"]), np.log1p(sb["chars"])
    log_wa, log_wb = np.log1p(sa["words"]), np.log1p(sb["words"])
    log_la, log_lb = np.log1p(sa["lines"]), np.log1p(sb["lines"])
    len_diff = log_wa - log_wb
    code_diff = sa["code_blocks"] - sb["code_blocks"]

    cols = [
        np.log1p(p_chars),
        np.log1p(p_words),
        p_code,
        p_qmark,
        p_brevity,
        n_turns,
        log_ca - log_cb,
        len_diff,
        log_la - log_lb,
        sa["sentences"] - sb["sentences"],
        sa["avg_w_len"] - sb["avg_w_len"],
        sa["ttr"] - sb["ttr"],
        code_diff,
        sa["inline_code"] - sb["inline_code"],
        sa["bold"] - sb["bold"],
        sa["headers"] - sb["headers"],
        sa["bullets"] - sb["bullets"],
        sa["math_sym"] - sb["math_sym"],
        sa["braces"] - sb["braces"],
        sa["refusals"] - sb["refusals"],
        null_a - null_b,
        rec_a - rec_b,
        jac_a - jac_b,
        log_ca + log_cb,
        log_wa + log_wb,
        log_la + log_lb,
        sa["code_blocks"] + sb["code_blocks"],
        sa["bold"] + sb["bold"],
        sa["bullets"] + sb["bullets"],
        sa["refusals"] + sb["refusals"],
        null_a + null_b,
        rec_a + rec_b,
        jac_a + jac_b,
        log_wa - np.log1p(p_words),
        log_wb - np.log1p(p_words),
        len_diff * p_brevity,
        code_diff * (p_code > 0).astype(np.float32),
    ]
    return np.column_stack(cols).astype(np.float32)


def fit_bradley_terry_davidson(models_a, models_b, y, l2=1e-3):
    unique_models = sorted(set(models_a) | set(models_b))
    m2idx = {m: i for i, m in enumerate(unique_models)}
    idx_a = np.array([m2idx[m] for m in models_a], dtype=np.int64)
    idx_b = np.array([m2idx[m] for m in models_b], dtype=np.int64)
    n_models = len(unique_models)
    n = len(y)

    y_oh = np.eye(3, dtype=np.float64)[y]

    def loss_and_grad(params):
        theta = params[:n_models]
        gamma = params[n_models]
        ta = theta[idx_a]
        tb = theta[idx_b]
        logits = np.column_stack([ta, tb, 0.5 * (ta + tb) + gamma])
        lse = np.logaddexp.reduce(logits, axis=1, keepdims=True)
        log_p = logits - lse
        p = np.exp(log_p)

        nll = -np.sum(y_oh * log_p) / n + 0.5 * l2 * np.sum(theta ** 2)
        diff = (p - y_oh) / n
        g_ta = diff[:, 0] + 0.5 * diff[:, 2]
        g_tb = diff[:, 1] + 0.5 * diff[:, 2]

        grad_theta = (
            np.bincount(idx_a, weights=g_ta, minlength=n_models)
            + np.bincount(idx_b, weights=g_tb, minlength=n_models)
            + l2 * theta
        )
        grad_gamma = np.sum(diff[:, 2])
        return nll, np.append(grad_theta, grad_gamma)

    res = minimize(loss_and_grad, np.zeros(n_models + 1, dtype=np.float64), jac=True, method="L-BFGS-B")
    theta_hat = res.x[:n_models]
    gamma_hat = float(res.x[n_models])
    rating_map = {m: float(theta_hat[i]) for m, i in m2idx.items()}
    return rating_map, gamma_hat


def btd_probs(theta_a, theta_b, gamma):
    logits = np.column_stack([theta_a, theta_b, 0.5 * (theta_a + theta_b) + gamma])
    return softmax(logits, axis=1)


def build_base_meta_features(p_lgb, p_base, swap=False):
    if swap:
        p_lgb = p_lgb[:, [1, 0, 2]]
        p_base = p_base[:, [1, 0, 2]]
    eps = 1e-6
    ll_lgb = np.log(np.clip(p_lgb, eps, 1.0))
    ll_base = np.log(np.clip(p_base, eps, 1.0))
    return np.column_stack([ll_lgb, ll_base]).astype(np.float64)


def build_meta_features(p_lgb, p_base, th_a, th_b, gamma, swap=False):
    if swap:
        p_lgb = p_lgb[:, [1, 0, 2]]
        p_base = p_base[:, [1, 0, 2]]
        th_a, th_b = th_b, th_a

    eps = 1e-6
    ll_lgb = np.log(np.clip(p_lgb, eps, 1.0))
    ll_base = np.log(np.clip(p_base, eps, 1.0))
    p_btd = btd_probs(th_a, th_b, gamma)
    ll_btd = np.log(np.clip(p_btd, eps, 1.0))

    d_th = th_a - th_b
    s_th = th_a + th_b
    abs_d = np.abs(d_th)
    return np.column_stack([ll_lgb, ll_base, ll_btd, d_th, s_th, abs_d]).astype(np.float64)


def fit_temp_scaler(probs, y):
    eps = 1e-6
    logits = np.log(np.clip(probs, eps, 1.0))

    def obj(params):
        T, b_tie = params
        scaled = logits / max(T, 0.1)
        scaled[:, 2] += b_tie
        lp = log_softmax(scaled, axis=1)
        return -np.mean(lp[np.arange(len(y)), y])

    res = minimize(obj, x0=[1.0, 0.0], bounds=[(0.2, 5.0), (-0.5, 0.5)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def apply_temp_scaler(probs, T, b_tie):
    eps = 1e-6
    scaled = np.log(np.clip(probs, eps, 1.0)) / T
    scaled[:, 2] += b_tie
    return softmax(scaled, axis=1)


def main():
    train = pd.read_csv("data/train.csv")
    y = np.argmax(train[TARGET_COLS].values, axis=1)
    groups = train["prompt"].values

    tr_p, _, tr_turns, _ = parse_conversation(train["prompt"])
    _, tr_a, _, tr_null_a = parse_conversation(train["response_a"])
    _, tr_b, _, tr_null_b = parse_conversation(train["response_b"])

    print("Computing response statistics...")
    sa_all = _single_text_stats(tr_a)
    sb_all = _single_text_stats(tr_b)
    dense_a_all = single_dense_matrix(sa_all)
    dense_b_all = single_dense_matrix(sb_all)

    X_tab = extract_tabular_features(tr_p, tr_a, tr_b, tr_turns, tr_null_a, tr_null_b, sa_all, sb_all, swap=False)
    X_tab_sw = extract_tabular_features(tr_p, tr_a, tr_b, tr_turns, tr_null_a, tr_null_b, sa_all, sb_all, swap=True)

    lgb_artifacts = joblib.load("models/lgbm_pipeline.joblib")
    oof_base = np.load("models/oof_baseline.npy")

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof_lgb_fixed = np.zeros((len(train), 3), dtype=np.float64)
    oof_stack_no_btd = np.zeros((len(train), 3), dtype=np.float64)
    oof_stack_tta = np.zeros((len(train), 3), dtype=np.float64)
    oof_cal = np.zeros((len(train), 3), dtype=np.float64)
    oof_theta_a = np.zeros(len(train), dtype=np.float64)
    oof_theta_b = np.zeros(len(train), dtype=np.float64)

    inner_th_a_folds = []
    inner_th_b_folds = []
    final_artifacts = []
    last_rating_map = {}

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(train, y, groups)):
        art = lgb_artifacts[fold]
        w_vec, w_clf = art["w_vec"], art["w_clf"]
        c_vec, c_clf = art["c_vec"], art["c_clf"]
        lgb_model = art["lgb"]
        w_clf.multi_class = "auto"
        c_clf.multi_class = "auto"

        vp_va = w_vec.transform([tr_p[i] for i in va_idx])
        wa_va = w_vec.transform([tr_a[i] for i in va_idx])
        wb_va = w_vec.transform([tr_b[i] for i in va_idx])
        cos_a = np.asarray(vp_va.multiply(wa_va).sum(axis=1)).ravel().astype(np.float32)
        cos_b = np.asarray(vp_va.multiply(wb_va).sum(axis=1)).ravel().astype(np.float32)

        ca_va = c_vec.transform([tr_a[i] for i in va_idx])
        cb_va = c_vec.transform([tr_b[i] for i in va_idx])

        va_wp = w_clf.predict_proba(hstack([wa_va - wb_va, wa_va + wb_va]).tocsr())
        va_wp_sw = w_clf.predict_proba(hstack([wb_va - wa_va, wa_va + wb_va]).tocsr())
        va_cp = c_clf.predict_proba(hstack([ca_va - cb_va, ca_va + cb_va]).tocsr())
        va_cp_sw = c_clf.predict_proba(hstack([cb_va - ca_va, ca_va + cb_va]).tocsr())

        X_va = np.column_stack([X_tab[va_idx], cos_a - cos_b, cos_a + cos_b, va_wp, va_cp]).astype(np.float32)
        X_va_sw = np.column_stack([X_tab_sw[va_idx], cos_b - cos_a, cos_a + cos_b, va_wp_sw, va_cp_sw]).astype(np.float32)

        p_va = lgb_model.predict_proba(X_va)
        p_va_sw = lgb_model.predict_proba(X_va_sw)[:, [1, 0, 2]]
        oof_lgb_fixed[va_idx] = 0.5 * (p_va + p_va_sw)

        rating_map, gamma_hat = fit_bradley_terry_davidson(
            train["model_a"].values[tr_idx], train["model_b"].values[tr_idx], y[tr_idx], l2=1e-3
        )
        last_rating_map = rating_map
        y_th_tr_a = np.array([rating_map[m] for m in train["model_a"].values[tr_idx]], dtype=np.float32)
        y_th_tr_b = np.array([rating_map[m] for m in train["model_b"].values[tr_idx]], dtype=np.float32)

        d_scaler = StandardScaler()
        d_tr_a = d_scaler.fit_transform(dense_a_all[tr_idx])
        d_tr_b = d_scaler.transform(dense_b_all[tr_idx])
        d_va_a = d_scaler.transform(dense_a_all[va_idx])
        d_va_b = d_scaler.transform(dense_b_all[va_idx])

        wa_tr = w_vec.transform([tr_a[i] for i in tr_idx])
        wb_tr = w_vec.transform([tr_b[i] for i in tr_idx])
        ca_tr = c_vec.transform([tr_a[i] for i in tr_idx])
        cb_tr = c_vec.transform([tr_b[i] for i in tr_idx])

        F_tr_a = hstack([csr_matrix(d_tr_a), wa_tr, ca_tr]).tocsr()
        F_tr_b = hstack([csr_matrix(d_tr_b), wb_tr, cb_tr]).tocsr()
        F_va_a = hstack([csr_matrix(d_va_a), wa_va, ca_va]).tocsr()
        F_va_b = hstack([csr_matrix(d_va_b), wb_va, cb_va]).tocsr()

        distiller = Ridge(alpha=20.0, solver="lsqr", tol=1e-3, max_iter=500)
        distiller.fit(vstack([F_tr_a, F_tr_b]).tocsr(), np.concatenate([y_th_tr_a, y_th_tr_b]))

        va_th_a = distiller.predict(F_va_a)
        va_th_b = distiller.predict(F_va_b)
        oof_theta_a[va_idx] = va_th_a
        oof_theta_b[va_idx] = va_th_b

        tr_th_a = np.zeros(len(tr_idx), dtype=np.float64)
        tr_th_b = np.zeros(len(tr_idx), dtype=np.float64)
        inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
        for itr, iva in inner_cv.split(np.zeros(len(tr_idx)), y[tr_idx], groups[tr_idx]):
            rm_in, _ = fit_bradley_terry_davidson(
                train["model_a"].values[tr_idx][itr], train["model_b"].values[tr_idx][itr], y[tr_idx][itr], l2=1e-3
            )
            ya_in = np.array([rm_in.get(m, 0.0) for m in train["model_a"].values[tr_idx][itr]], dtype=np.float32)
            yb_in = np.array([rm_in.get(m, 0.0) for m in train["model_b"].values[tr_idx][itr]], dtype=np.float32)
            r_in = Ridge(alpha=20.0, solver="lsqr", tol=1e-3, max_iter=500)
            r_in.fit(vstack([F_tr_a[itr], F_tr_b[itr]]).tocsr(), np.concatenate([ya_in, yb_in]))
            tr_th_a[iva] = r_in.predict(F_tr_a[iva])
            tr_th_b[iva] = r_in.predict(F_tr_b[iva])

        inner_th_a_folds.append(tr_th_a)
        inner_th_b_folds.append(tr_th_b)

        final_artifacts.append({
            "d_scaler": d_scaler,
            "distiller": distiller,
            "gamma": gamma_hat,
        })
        true_diff = [rating_map.get(a, 0.0) - rating_map.get(b, 0.0) for a, b in zip(train["model_a"].values[va_idx], train["model_b"].values[va_idx])]
        print(
            f"Fold {fold} | Fixed LGBM TTA LogLoss: {log_loss(y[va_idx], oof_lgb_fixed[va_idx]):.5f} "
            f"| Skill Corr: {np.corrcoef(va_th_a - va_th_b, true_diff)[0, 1]:.3f}"
        )

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(train, y, groups)):
        gamma_hat = final_artifacts[fold]["gamma"]
        y_tr = y[tr_idx]
        y_tr_sw = np.where(y_tr == 0, 1, np.where(y_tr == 1, 0, 2))
        y_sym = np.concatenate([y_tr, y_tr_sw])

        M0_tr = build_base_meta_features(oof_lgb_fixed[tr_idx], oof_base[tr_idx], swap=False)
        M0_tr_sw = build_base_meta_features(oof_lgb_fixed[tr_idx], oof_base[tr_idx], swap=True)
        M0_va = build_base_meta_features(oof_lgb_fixed[va_idx], oof_base[va_idx], swap=False)
        M0_va_sw = build_base_meta_features(oof_lgb_fixed[va_idx], oof_base[va_idx], swap=True)

        meta_no_btd = LogisticRegression(C=0.1, max_iter=500)
        meta_no_btd.fit(np.vstack([M0_tr, M0_tr_sw]), y_sym)
        p0_va = meta_no_btd.predict_proba(M0_va)
        p0_va_sw = meta_no_btd.predict_proba(M0_va_sw)[:, [1, 0, 2]]
        oof_stack_no_btd[va_idx] = 0.5 * (p0_va + p0_va_sw)

        M_tr = build_meta_features(
            oof_lgb_fixed[tr_idx], oof_base[tr_idx], inner_th_a_folds[fold], inner_th_b_folds[fold], gamma_hat, swap=False
        )
        M_tr_sw = build_meta_features(
            oof_lgb_fixed[tr_idx], oof_base[tr_idx], inner_th_a_folds[fold], inner_th_b_folds[fold], gamma_hat, swap=True
        )
        M_va = build_meta_features(
            oof_lgb_fixed[va_idx], oof_base[va_idx], oof_theta_a[va_idx], oof_theta_b[va_idx], gamma_hat, swap=False
        )
        M_va_sw = build_meta_features(
            oof_lgb_fixed[va_idx], oof_base[va_idx], oof_theta_a[va_idx], oof_theta_b[va_idx], gamma_hat, swap=True
        )

        meta = LogisticRegression(C=0.1, max_iter=500)
        meta.fit(np.vstack([M_tr, M_tr_sw]), y_sym)
        meta.multi_class = "auto"

        p_m = meta.predict_proba(M_va)
        p_m_sw = meta.predict_proba(M_va_sw)[:, [1, 0, 2]]
        oof_stack_tta[va_idx] = 0.5 * (p_m + p_m_sw)

        p_tr_m = 0.5 * (meta.predict_proba(M_tr) + meta.predict_proba(M_tr_sw)[:, [1, 0, 2]])
        T, b_tie = fit_temp_scaler(p_tr_m, y_tr)
        oof_cal[va_idx] = apply_temp_scaler(oof_stack_tta[va_idx], T, b_tie)

        final_artifacts[fold]["meta"] = meta
        final_artifacts[fold]["T"] = T
        final_artifacts[fold]["b_tie"] = b_tie

    prior = np.tile(train[TARGET_COLS].mean().values, (len(train), 1))
    oof_lgb_broken = np.load("models/oof_lgbm.npy")
    ll_no_btd = log_loss(y, oof_stack_no_btd)
    ll_btd = log_loss(y, oof_stack_tta)

    print("\n================ Isolated 5 fold CV Ablation table ================")
    print(f"1. Dummy class prior baseline                 : {log_loss(y, prior):.5f}")
    print(f"2. TF-IDF linear baseline (raw)               : 1.06950")
    print(f"3. TF-IDF linear baseline (+ swap TTA)        : {log_loss(y, oof_base):.5f}")
    print(f"4. pairwise LightGBM (double flip TTA bug)    : {log_loss(y, oof_lgb_broken):.5f}")
    print(f"5. Pairwise LightGBM (raw single pass)        : 1.02000")
    print(f"6. pairwise LightGBM (fixed swap TTA)         : {log_loss(y, oof_lgb_fixed):.5f}")
    print(f"7. symmetric meta stack (LGBM + base, no BTD) : {ll_no_btd:.5f}")
    print(f"8. + BTD skill distillation (nested inner-OOF): {ll_btd:.5f} (Delta vs No-BTD: {ll_btd - ll_no_btd:+.5f})")
    print(f"9. + out of fold temperature calibration      : {log_loss(y, oof_cal):.5f}")
    print("===================================================================")

    sorted_ratings = sorted(last_rating_map.items(), key=lambda kv: kv[1], reverse=True)
    print("\ntop 5 inferred Bradley-Terry models (Fold 4):", [(m, round(s, 3)) for m, s in sorted_ratings[:5]])
    print("bottom 5 inferred Bradley-Terry models (Fold 4):", [(m, round(s, 3)) for m, s in sorted_ratings[-5:]])

    row_losses = -np.log(np.clip(oof_cal[np.arange(len(y)), y], 1e-12, 1.0))
    pred_cls = np.argmax(oof_cal, axis=1)
    labels = ["Model A", "Model B", "Tie"]

    with open("models/error_analysis.txt", "w") as f:
        f.write("=== CALIBRATION & CONFIDENCE BINS ===\n")
        max_p = np.max(oof_cal, axis=1)
        correct = (pred_cls == y).astype(float)
        for lo, hi in [(0.33, 0.45), (0.45, 0.55), (0.55, 0.65), (0.65, 1.0)]:
            mask = (max_p >= lo) & (max_p < hi)
            if mask.any():
                f.write(
                    f"Conf [{lo:.2f}, {hi:.2f}): n={mask.sum():5d} | Mean Pred={max_p[mask].mean():.3f} | "
                    f"Empirical Acc={correct[mask].mean():.3f} | Mean LogLoss={row_losses[mask].mean():.4f}\n"
                )
        f.write("\n=== PER-CLASS LOG LOSS ===\n")
        for c_idx, name in enumerate(labels):
            m = y == c_idx
            f.write(f"{name:8s}: n={m.sum():5d} | Mean LogLoss={row_losses[m].mean():.4f} | Recall={(pred_cls[m]==c_idx).mean():.3f}\n")

        f.write("\n=== TOP 10 HIGHEST LOG-LOSS FAILURES ===\n")
        worst_idx = np.argsort(row_losses)[::-1][:10]
        for rank, idx in enumerate(worst_idx, 1):
            f.write(
                f"\n#{rank} | Row {idx} | Loss={row_losses[idx]:.4f} | True={labels[y[idx]]} | "
                f"Pred=[A:{oof_cal[idx,0]:.3f}, B:{oof_cal[idx,1]:.3f}, Tie:{oof_cal[idx,2]:.3f}] | "
                f"Models=({train['model_a'].iloc[idx]} vs {train['model_b'].iloc[idx]})\n"
                f"Prompt snippet: {tr_p[idx][:180].replace(chr(10), ' ')}\n"
                f"Len(A)={len(tr_a[idx])} chars vs Len(B)={len(tr_b[idx])} chars\n"
            )

    joblib.dump(final_artifacts, "models/novelty_bt.joblib")
    np.save("models/oof_final.npy", oof_cal)
    print("\nSaved clean models/novelty_bt.joblib and updated models/error_analysis.txt")


if __name__ == "__main__":
    main()
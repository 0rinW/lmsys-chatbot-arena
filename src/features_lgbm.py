import json
import re
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold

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

    avg_w_len = chars / (words + 1.0)
    return {
        "chars": chars,
        "words": words,
        "lines": lines,
        "sentences": sentences,
        "avg_w_len": avg_w_len,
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


def extract_tabular_features(prompts, resp_a, resp_b, n_turns, null_a, null_b, swap=False):
    if swap:
        resp_a, resp_b = resp_b, resp_a
        null_a, null_b = null_b, null_a

    p_chars = np.array([len(p) for p in prompts], dtype=np.float32)
    p_words = np.array([len(p.split()) for p in prompts], dtype=np.float32)
    p_code = np.array([p.count("```") + p.count("`") for p in prompts], dtype=np.float32)
    p_qmark = np.array([p.count("?") for p in prompts], dtype=np.float32)
    p_brevity = np.array([1.0 if BREVITY_PATTERNS.search(p) else 0.0 for p in prompts], dtype=np.float32)
    p_sets = [set(WORD_RE.findall(p.lower())) for p in prompts]

    sa = _single_text_stats(resp_a)
    sb = _single_text_stats(resp_b)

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
        # Prompt context (invariant under swap)
        np.log1p(p_chars),
        np.log1p(p_words),
        p_code,
        p_qmark,
        p_brevity,
        n_turns,
        # Anti-symmetric pairwise differences (A - B)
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
        # Symmetric sums (A + B) for tie & magnitude calibration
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
        # Prompt-response length ratios & interactions
        log_wa - np.log1p(p_words),
        log_wb - np.log1p(p_words),
        len_diff * p_brevity,
        code_diff * (p_code > 0).astype(np.float32),
    ]
    return np.column_stack(cols).astype(np.float32)


def sparse_cosine(vec, prompts, resp_a, resp_b):
    vp = vec.transform(prompts)
    va = vec.transform(resp_a)
    vb = vec.transform(resp_b)
    cos_a = np.asarray(vp.multiply(va).sum(axis=1)).ravel().astype(np.float32)
    cos_b = np.asarray(vp.multiply(vb).sum(axis=1)).ravel().astype(np.float32)
    return cos_a, cos_b, va, vb


def main():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    y = np.argmax(train[TARGET_COLS].values, axis=1)
    groups = train["prompt"].values

    tr_p, _, tr_turns, _ = parse_conversation(train["prompt"])
    _, tr_a, _, tr_null_a = parse_conversation(train["response_a"])
    _, tr_b, _, tr_null_b = parse_conversation(train["response_b"])

    te_p, _, te_turns, _ = parse_conversation(test["prompt"])
    _, te_a, _, te_null_a = parse_conversation(test["response_a"])
    _, te_b, _, te_null_b = parse_conversation(test["response_b"])

    print("Extracting pairwise & prompt-alignment tabular features...")
    X_tab_tr = extract_tabular_features(tr_p, tr_a, tr_b, tr_turns, tr_null_a, tr_null_b, swap=False)
    X_tab_tr_sw = extract_tabular_features(tr_p, tr_a, tr_b, tr_turns, tr_null_a, tr_null_b, swap=True)
    X_tab_te = extract_tabular_features(te_p, te_a, te_b, te_turns, te_null_a, te_null_b, swap=False)
    X_tab_te_sw = extract_tabular_features(te_p, te_a, te_b, te_turns, te_null_a, te_null_b, swap=True)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof_raw = np.zeros((len(train), 3), dtype=np.float64)
    oof_tta = np.zeros((len(train), 3), dtype=np.float64)
    test_preds = np.zeros((len(test), 3), dtype=np.float64)
    artifacts = []

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(train, y, groups)):
        # 1. Word TF-IDF (cosine alignment + linear meta-features)
        w_vec = TfidfVectorizer(max_features=35000, ngram_range=(1, 2), sublinear_tf=True, min_df=3)
        w_vec.fit([tr_p[i] for i in tr_idx] + [tr_a[i] for i in tr_idx] + [tr_b[i] for i in tr_idx])

        tr_cos_a, tr_cos_b, tr_wa, tr_wb = sparse_cosine(
            w_vec, [tr_p[i] for i in tr_idx], [tr_a[i] for i in tr_idx], [tr_b[i] for i in tr_idx]
        )
        va_cos_a, va_cos_b, va_wa, va_wb = sparse_cosine(
            w_vec, [tr_p[i] for i in va_idx], [tr_a[i] for i in va_idx], [tr_b[i] for i in va_idx]
        )
        te_cos_a, te_cos_b, te_wa, te_wb = sparse_cosine(w_vec, te_p, te_a, te_b)

        w_clf = LogisticRegression(C=0.4, max_iter=500)
        w_clf.fit(hstack([tr_wa - tr_wb, tr_wa + tr_wb]).tocsr(), y[tr_idx])

        va_w_p = w_clf.predict_proba(hstack([va_wa - va_wb, va_wa + va_wb]).tocsr())
        va_w_p_sw = w_clf.predict_proba(hstack([va_wb - va_wa, va_wa + va_wb]).tocsr())[:, [1, 0, 2]]
        te_w_p = w_clf.predict_proba(hstack([te_wa - te_wb, te_wa + te_wb]).tocsr())
        te_w_p_sw = w_clf.predict_proba(hstack([te_wb - te_wa, te_wa + te_wb]).tocsr())[:, [1, 0, 2]]

        # 2. Char-wb TF-IDF (captures style, punctuation, code syntax)
        c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=40000, sublinear_tf=True, min_df=5)
        c_vec.fit([tr_a[i] for i in tr_idx] + [tr_b[i] for i in tr_idx])

        tr_ca = c_vec.transform([tr_a[i] for i in tr_idx])
        tr_cb = c_vec.transform([tr_b[i] for i in tr_idx])
        va_ca = c_vec.transform([tr_a[i] for i in va_idx])
        va_cb = c_vec.transform([tr_b[i] for i in va_idx])
        te_ca = c_vec.transform(te_a)
        te_cb = c_vec.transform(te_b)

        c_clf = LogisticRegression(C=0.4, max_iter=500)
        c_clf.fit(hstack([tr_ca - tr_cb, tr_ca + tr_cb]).tocsr(), y[tr_idx])

        va_c_p = c_clf.predict_proba(hstack([va_ca - va_cb, va_ca + va_cb]).tocsr())
        va_c_p_sw = c_clf.predict_proba(hstack([va_cb - va_ca, va_ca + va_cb]).tocsr())[:, [1, 0, 2]]
        te_c_p = c_clf.predict_proba(hstack([te_ca - te_cb, te_ca + te_cb]).tocsr())
        te_c_p_sw = c_clf.predict_proba(hstack([te_cb - te_ca, te_ca + te_cb]).tocsr())[:, [1, 0, 2]]

        # Out-of-fold meta-features for training rows via inner 3-fold split (zero leakage)
        tr_w_p = np.zeros((len(tr_idx), 3), dtype=np.float32)
        tr_c_p = np.zeros((len(tr_idx), 3), dtype=np.float32)
        inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
        X_w_tr_all = hstack([tr_wa - tr_wb, tr_wa + tr_wb]).tocsr()
        X_c_tr_all = hstack([tr_ca - tr_cb, tr_ca + tr_cb]).tocsr()
        for itr, iva in inner_cv.split(np.zeros(len(tr_idx)), y[tr_idx], groups[tr_idx]):
            m_w = LogisticRegression(C=0.4, max_iter=500).fit(X_w_tr_all[itr], y[tr_idx][itr])
            tr_w_p[iva] = m_w.predict_proba(X_w_tr_all[iva])
            m_c = LogisticRegression(C=0.4, max_iter=500).fit(X_c_tr_all[itr], y[tr_idx][itr])
            tr_c_p[iva] = m_c.predict_proba(X_c_tr_all[iva])

        def assemble(tab, cos_a, cos_b, wp, cp):
            return np.column_stack([tab, cos_a - cos_b, cos_a + cos_b, wp, cp]).astype(np.float32)

        X_tr_f = assemble(X_tab_tr[tr_idx], tr_cos_a, tr_cos_b, tr_w_p, tr_c_p)
        X_va_f = assemble(X_tab_tr[va_idx], va_cos_a, va_cos_b, va_w_p, va_c_p)
        X_va_f_sw = assemble(X_tab_tr_sw[va_idx], va_cos_b, va_cos_a, va_w_p_sw, va_c_p_sw)
        X_te_f = assemble(X_tab_te, te_cos_a, te_cos_b, te_w_p, te_c_p)
        X_te_f_sw = assemble(X_tab_te_sw, te_cos_b, te_cos_a, te_w_p_sw, te_c_p_sw)

        model = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=1500,
            learning_rate=0.03,
            num_leaves=31,
            colsample_bytree=0.7,
            subsample=0.8,
            subsample_freq=1,
            min_child_samples=40,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=42 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_tr_f,
            y[tr_idx],
            eval_set=[(X_va_f, y[va_idx])],
            callbacks=[lgb.early_stopping(75, verbose=False)],
        )

        p_va = model.predict_proba(X_va_f)
        p_va_sw = model.predict_proba(X_va_f_sw)[:, [1, 0, 2]]
        oof_raw[va_idx] = p_va
        oof_tta[va_idx] = 0.5 * (p_va + p_va_sw)

        p_te = model.predict_proba(X_te_f)
        p_te_sw = model.predict_proba(X_te_f_sw)[:, [1, 0, 2]]
        test_preds += 0.5 * (p_te + p_te_sw) / 5.0

        artifacts.append({"w_vec": w_vec, "w_clf": w_clf, "c_vec": c_vec, "c_clf": c_clf, "lgb": model})
        print(f"Fold {fold} | Raw LogLoss: {log_loss(y[va_idx], p_va):.5f} | TTA LogLoss: {log_loss(y[va_idx], oof_tta[va_idx]):.5f}")

    print("\n=== STAGE 3 SUMMARY ===")
    print(f"LGBM OOF Raw LogLoss : {log_loss(y, oof_raw):.5f}")
    print(f"LGBM OOF TTA LogLoss : {log_loss(y, oof_tta):.5f}")

    oof_base = np.load("models/oof_baseline.npy")
    for w in [0.0, 0.2, 0.3, 0.5, 1.0]:
        blend = w * oof_base + (1.0 - w) * oof_tta
        print(f"Blend ({w:.1f} Base + {1-w:.1f} LGBM) LogLoss: {log_loss(y, blend):.5f}")

    np.save("models/oof_lgbm.npy", oof_tta)
    joblib.dump(artifacts, "models/lgbm_pipeline.joblib")


if __name__ == "__main__":
    main()
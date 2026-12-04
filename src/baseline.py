import json
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

TARGET_COLS = ["winner_model_a", "winner_model_b", "winner_tie"]


def parse_conversation(series: pd.Series):
    full_texts, last_texts, n_turns, has_null = [], [], [], []
    for raw in series:
        turns = json.loads(raw)
        has_null.append(int(any(t is None for t in turns)))
        cleaned = ["" if t is None else str(t) for t in turns]
        n_turns.append(len(cleaned))
        full_texts.append("\n\n".join(cleaned))
        last_texts.append(cleaned[-1] if cleaned else "")
    return full_texts, last_texts, np.array(n_turns), np.array(has_null)


def build_dense_features(resp_a, resp_b, null_a, null_b, swap=False):
    if swap:
        resp_a, resp_b = resp_b, resp_a
        null_a, null_b = null_b, null_a

    def stats(texts):
        chars = np.array([len(t) for t in texts], dtype=np.float32)
        words = np.array([len(t.split()) for t in texts], dtype=np.float32)
        lines = np.array([t.count("\n") for t in texts], dtype=np.float32)
        code = np.array([t.count("```") for t in texts], dtype=np.float32)
        bold = np.array([t.count("**") for t in texts], dtype=np.float32)
        bullets = np.array(
            [t.count("\n- ") + t.count("\n* ") + t.count("\n1.") for t in texts],
            dtype=np.float32,
        )
        return chars, words, lines, code, bold, bullets

    ca, wa, la, cda, ba, bua = stats(resp_a)
    cb, wb, lb, cdb, bb, bub = stats(resp_b)

    feats = np.column_stack([
        # Anti-symmetric difference features (flip sign when A and B swap)
        np.log1p(ca) - np.log1p(cb),
        np.log1p(wa) - np.log1p(wb),
        np.log1p(la) - np.log1p(lb),
        cda - cdb,
        ba - bb,
        bua - bub,
        null_a - null_b,
        # Symmetric sum features (invariant when A and B swap; helpful for tie class)
        np.log1p(ca) + np.log1p(cb),
        np.log1p(wa) + np.log1p(wb),
        cda + cdb,
        ba + bb,
        bua + bub,
        null_a + null_b,
    ])
    return feats


def main():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    y = np.argmax(train[TARGET_COLS].values, axis=1)
    groups = train["prompt"].values

    _, tr_a, _, tr_null_a = parse_conversation(train["response_a"])
    _, tr_b, _, tr_null_b = parse_conversation(train["response_b"])

    _, te_a, _, te_null_a = parse_conversation(test["response_a"])
    _, te_b, _, te_null_b = parse_conversation(test["response_b"])

    X_dense_tr = build_dense_features(tr_a, tr_b, tr_null_a, tr_null_b, swap=False)
    X_dense_tr_swap = build_dense_features(tr_a, tr_b, tr_null_a, tr_null_b, swap=True)
    X_dense_te = build_dense_features(te_a, te_b, te_null_a, te_null_b, swap=False)
    X_dense_te_swap = build_dense_features(te_a, te_b, te_null_a, te_null_b, swap=True)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof_raw = np.zeros((len(train), 3), dtype=np.float64)
    oof_tta = np.zeros((len(train), 3), dtype=np.float64)
    test_preds = np.zeros((len(test), 3), dtype=np.float64)
    artifacts = []

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(train, y, groups)):
        scaler = StandardScaler()
        d_tr = scaler.fit_transform(X_dense_tr[tr_idx])
        d_va = scaler.transform(X_dense_tr[va_idx])
        d_va_sw = scaler.transform(X_dense_tr_swap[va_idx])
        d_te = scaler.transform(X_dense_te)
        d_te_sw = scaler.transform(X_dense_te_swap)

        vec = TfidfVectorizer(
            max_features=25000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=3,
        )
        vec.fit([tr_a[i] for i in tr_idx] + [tr_b[i] for i in tr_idx])

        va_a_tf = vec.transform([tr_a[i] for i in va_idx])
        va_b_tf = vec.transform([tr_b[i] for i in va_idx])
        tr_a_tf = vec.transform([tr_a[i] for i in tr_idx])
        tr_b_tf = vec.transform([tr_b[i] for i in tr_idx])
        te_a_tf = vec.transform(te_a)
        te_b_tf = vec.transform(te_b)

        X_tr = hstack([csr_matrix(d_tr), tr_a_tf - tr_b_tf, tr_a_tf + tr_b_tf]).tocsr()
        X_va = hstack([csr_matrix(d_va), va_a_tf - va_b_tf, va_a_tf + va_b_tf]).tocsr()
        X_va_sw = hstack([csr_matrix(d_va_sw), va_b_tf - va_a_tf, va_a_tf + va_b_tf]).tocsr()

        clf = LogisticRegression(C=0.3, max_iter=500)
        clf.fit(X_tr, y[tr_idx])

        p_va = clf.predict_proba(X_va)
        p_va_sw = clf.predict_proba(X_va_sw)[:, [1, 0, 2]]
        oof_raw[va_idx] = p_va
        oof_tta[va_idx] = 0.5 * (p_va + p_va_sw)

        X_te = hstack([csr_matrix(d_te), te_a_tf - te_b_tf, te_a_tf + te_b_tf]).tocsr()
        X_te_sw = hstack([csr_matrix(d_te_sw), te_b_tf - te_a_tf, te_a_tf + te_b_tf]).tocsr()
        p_te = clf.predict_proba(X_te)
        p_te_sw = clf.predict_proba(X_te_sw)[:, [1, 0, 2]]
        test_preds += 0.5 * (p_te + p_te_sw) / 5.0

        artifacts.append({"scaler": scaler, "vec": vec, "clf": clf})
        print(f"Fold {fold} | Raw LogLoss: {log_loss(y[va_idx], p_va):.5f} | TTA LogLoss: {log_loss(y[va_idx], oof_tta[va_idx]):.5f}")

    prior = np.tile(train[TARGET_COLS].mean().values, (len(train), 1))
    print("\n=== BENCHMARK SUMMARY ===")
    print(f"Dummy Prior LogLoss : {log_loss(y, prior):.5f}")
    print(f"OOF Raw LogLoss     : {log_loss(y, oof_raw):.5f}")
    print(f"OOF TTA LogLoss     : {log_loss(y, oof_tta):.5f}")

    np.save("models/oof_baseline.npy", oof_tta)
    joblib.dump(artifacts, "models/baseline.joblib")

    sub = pd.DataFrame({
        "id": test["id"],
        "winner_model_a": test_preds[:, 0],
        "winner_model_b": test_preds[:, 1],
        "winner_tie": test_preds[:, 2],
    })
    sub.to_csv("submission.csv", index=False)
    print("\nSample test predictions:\n", sub)


if __name__ == "__main__":
    main()
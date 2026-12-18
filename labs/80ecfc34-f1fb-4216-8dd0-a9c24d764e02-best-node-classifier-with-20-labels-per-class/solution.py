import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


def _softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    return exp_l / exp_l.sum(axis=1, keepdims=True)


def _row_normalize(M):
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return M / norms


def _spectral_embedding(A, k):
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_sqrt_deg = np.zeros(n, dtype=np.float64)
    pos = deg > 0
    inv_sqrt_deg[pos] = 1.0 / np.sqrt(deg[pos])
    D_inv = sparse.diags(inv_sqrt_deg, format="csr")
    A_norm = D_inv @ A.astype(np.float64) @ D_inv

    k_eff = min(k, n - 2)
    if k_eff <= 0:
        return np.zeros((n, 1), dtype=np.float64)

    # 'LM' captures both homophilic (+1) and heterophilic/bipartite (-1) modes
    vals, vecs = eigsh(A_norm, k=k_eff, which="LM", tol=1e-4, maxiter=2000)
    # Weight eigenvectors by |eigenvalue| so strong structural modes dominate
    order = np.argsort(-np.abs(vals))
    vals = vals[order]
    vecs = vecs[:, order]
    # Keep non-trivial eigenvectors (exclude degenerate tiny eigenvalues)
    emb = vecs * np.abs(vals)[None, :]
    return _row_normalize(emb)


def _cv_logreg_probs(F, train_idx, y_train, C_grid=(0.1, 0.5, 2.0, 10.0)):
    F_tr = F[train_idx]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    best_c = C_grid[0]
    best_score = -1.0

    for c_val in C_grid:
        correct = 0
        for tr_i, va_i in skf.split(F_tr, y_train):
            clf = LogisticRegression(C=c_val, max_iter=500, random_state=0)
            clf.fit(F_tr[tr_i], y_train[tr_i])
            preds = clf.predict(F_tr[va_i])
            correct += int((preds == y_train[va_i]).sum())
        score = correct / len(y_train)
        if score > best_score:
            best_score = score
            best_c = c_val

    clf = LogisticRegression(C=best_c, max_iter=1000, random_state=0)
    clf.fit(F_tr, y_train)
    return clf.predict_proba(F), best_score


def _em_csbm(A, X_std, Q_init, train_idx, y_train, n_classes,
             n_iter=35, damp=0.5, use_features=True, use_graph=True):
    n, p = X_std.shape
    Q = Q_init.copy().astype(np.float64)
    Q_train = np.zeros((len(train_idx), n_classes), dtype=np.float64)
    Q_train[np.arange(len(train_idx)), y_train] = 1.0
    Q[train_idx] = Q_train

    eps_b = 1e-6
    A_f = A.astype(np.float64)

    for it in range(n_iter):
        # Class counts & prior
        N_c = Q.sum(axis=0)  # (C,)
        pi = (N_c + 1.0) / (n + n_classes)
        logits = np.log(pi)[None, :]  # (1, C)

        # --- SBM Graph Log-Likelihood (works for homophily, heterophily, or noise) ---
        if use_graph:
            AQ = A_f @ Q  # (N, C)
            edge_counts = Q.T @ AQ  # (C, C)
            pair_counts = np.outer(N_c, N_c)
            # Laplace-smoothed block connection probabilities
            B = (edge_counts + 1.0) / (pair_counts + 2.0)
            B = np.clip(B, eps_b, 1.0 - eps_b)

            log_B = np.log(B)
            log_1mB = np.log(1.0 - B)
            # Expected log-likelihood for assigning node i to class c
            graph_ll = AQ @ (log_B - log_1mB).T + (N_c @ log_1mB.T)[None, :]
            logits = logits + graph_ll

        # --- Isotropic Gaussian Feature Log-Likelihood ---
        if use_features:
            denom = np.maximum(N_c[:, None], 1e-6)
            mu = (Q.T @ X_std) / denom  # (C, p)

            # Pooled residual variance estimated across all nodes
            # E[||x_i - mu_c||^2] = sum_j x_ij^2 - 2 x_i . mu_c + ||mu_c||^2
            mu_norm2 = (mu * mu).sum(axis=1)  # (C,)
            x_norm2 = (X_std * X_std).sum(axis=1)  # (N,)
            dot_x_mu = X_std @ mu.T  # (N, C)
            sq_dist = x_norm2[:, None] - 2.0 * dot_x_mu + mu_norm2[None, :]
            sq_dist = np.maximum(sq_dist, 0.0)

            var = float((Q * sq_dist).sum()) / max(n * p, 1.0)
            var = max(var, 1e-4)

            feat_ll = -0.5 * sq_dist / var
            logits = logits + feat_ll

        Q_new = _softmax(logits)
        Q = (1.0 - damp) * Q + damp * Q_new
        Q[train_idx] = Q_train

    # Compute final variational free energy / log-likelihood for model selection
    return Q


def predict(A, X, train_idx, y_train, n_classes):
    n, p = X.shape
    X_f = X.astype(np.float64)

    # Standardize features globally (transductive, zero mean & unit variance)
    x_mean = X_f.mean(axis=0, keepdims=True)
    x_std = X_f.std(axis=0, keepdims=True)
    x_std = np.where(x_std < 1e-8, 1.0, x_std)
    X_std = (X_f - x_mean) / x_std

    # 1. Feature-only probability initialization
    X_norm = _row_normalize(X_std)
    Q_feat, cv_feat = _cv_logreg_probs(X_norm, train_idx, y_train, C_grid=(0.1, 0.5, 2.0, 10.0))

    # 2. Graph-only spectral probability initialization (handles arbitrary SBM patterns)
    k_spec = min(2 * n_classes + 4, 24)
    emb = _spectral_embedding(A, k_spec)
    Q_graph, cv_graph = _cv_logreg_probs(emb, train_idx, y_train, C_grid=(0.2, 1.0, 5.0, 20.0))

    # 3. Run CSBM mean-field EM from the strongest initialization(s)
    candidates = []

    # Combined soft init weighted by CV quality
    w_f = max(cv_feat - 1.0 / n_classes, 0.01)
    w_g = max(cv_graph - 1.0 / n_classes, 0.01)
    Q_blend = (w_f * Q_feat + w_g * Q_graph) / (w_f + w_g)

    Q_em_blend = _em_csbm(A, X_std, Q_blend, train_idx, y_train, n_classes,
                          n_iter=40, damp=0.5, use_features=True, use_graph=True)
    candidates.append((Q_em_blend, w_f + w_g))

    if cv_feat >= cv_graph:
        Q_em_feat = _em_csbm(A, X_std, Q_feat, train_idx, y_train, n_classes,
                             n_iter=40, damp=0.5, use_features=True, use_graph=True)
        # Score by agreement with the CV-selected view on unlabeled nodes
        best_Q = Q_em_feat
        # Also blend with pure EM from blend
        if cv_feat - cv_graph > 0.15:
            best_Q = Q_em_feat
        else:
            best_Q = Q_em_blend
    else:
        Q_em_graph = _em_csbm(A, X_std, Q_graph, train_idx, y_train, n_classes,
                              n_iter=40, damp=0.5, use_features=True, use_graph=True)
        if cv_graph - cv_feat > 0.15:
            best_Q = Q_em_graph
        else:
            best_Q = Q_em_blend

    return best_Q.argmax(axis=1).astype(np.int64)
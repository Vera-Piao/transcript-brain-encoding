from pathlib import Path
import json
import hashlib
import joblib
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
M2 = ROOT.parent / "preprocessing"
M3 = ROOT.parent / "reference"
DATA = M2 / "data/processed"
OUT = ROOT / "outputs/reference"
MODELS = ROOT / "models/reference"
OUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

GRID = np.array([1., 10., 100., 1000., 1e4, 1e5, 1e6])
DELAYS = [2, 3, 4, 5]

acoustic = np.load(DATA / "acoustic_design.npz")["X"]
lexical = np.load(DATA / "lexical_design.npz")["X"]
metadata = json.loads((ROOT / "outputs/qwen_extraction_metadata.json").read_text())
assert metadata["split_audit_passed"] and metadata["hidden_state_index"] == 19
assert metadata["no_pca_fitted"] and metadata["no_encoder_fitted"]
assert metadata["extraction_batch_size"] == 1 and not metadata["padding"]
qwen_path = ROOT / "data/processed/qwen_reference.npz"
with np.load(qwen_path) as source:
    assert str(source["identity"].item()) == metadata["extraction_identity"]
    E = source["tr_vectors"].copy()
    frames = source["word_frames"].copy()
    counts = source["tr_word_counts"].copy()
assert E.shape == (1040, 2048) and np.isfinite(E).all()
with np.load(DATA / "glove_reference.npz") as source:
    assert np.array_equal(frames, source["word_frames"])
    assert np.array_equal(counts, source["tr_word_counts"])
embeddings = {"Q": E}
BASE = {"Q": np.column_stack([acoustic, lexical])}
old_configuration = json.loads((M3 / "outputs/reference/configuration.json").read_text())
assert old_configuration["penalties"] == GRID.tolist()
assert old_configuration["delays"] == DELAYS
assert old_configuration["pca_components"] == 32
assert old_configuration["pca_seed"] == 0
split_paths = sorted((M3 / "splits").glob("sub-*_fold-*.npz"))
assert len(split_paths) == 105
split_hash = hashlib.sha256()
for path in split_paths:
    split_hash.update(path.name.encode())
    split_hash.update(path.read_bytes())

config = {
    "penalties": GRID.tolist(),
    "delays": DELAYS,
    "pca_components": 32,
    "pca_seed": 0,
    "split_source": "reference/splits",
    "models": ["Q"],
    "qwen_extraction": metadata,
    "split_files_sha256": split_hash.hexdigest(),
    "development_note": "Post-presentation exploratory extension. Fixed layer 19, no selection on Qwen BOLD test scores.",
    "source_trainer_sha256": hashlib.sha256((M3 / "train_final_reference.py").read_bytes()).hexdigest(),
    "penalty_groups": ["nuisance", "all_stimulus"],
}
(OUT / "configuration.json").write_text(json.dumps(config, indent=2))


def prepare(name, train, test, C, Y):
    pca = None
    X = BASE[name]

    if name in embeddings:
        E = embeddings[name]
        source = np.unique(np.concatenate([
            train - delay for delay in DELAYS
        ]))
        pca = PCA(
            n_components=32, svd_solver="randomized", random_state=0
        ).fit(E[source])
        reduced = pca.transform(E)

        delayed = np.full((len(E), 128), np.nan)
        for j, delay in enumerate(DELAYS):
            delayed[delay:, j * 32:(j + 1) * 32] = reduced[:-delay]
        X = np.column_stack([X, delayed])

    cs = StandardScaler().fit(C[train])
    xs = StandardScaler().fit(X[train])
    ztrain = np.column_stack([
        cs.transform(C[train]), xs.transform(X[train])
    ])
    ztest = np.column_stack([
        cs.transform(C[test]), xs.transform(X[test])
    ])
    assert np.isfinite(ztrain).all() and np.isfinite(ztest).all()

    zmean = ztrain.mean(axis=0)
    ztrain = ztrain - zmean
    ztest = ztest - zmean

    ymean = Y[train].mean(axis=0)
    ysd = Y[train].std(axis=0)
    assert np.all(ysd > 1e-8)
    ytrain = (Y[train] - ymean) / ysd

    return {
        "gram": ztrain.T @ ztrain,
        "rhs": ztrain.T @ ytrain,
        "ztest": ztest,
        "zmean": zmean,
        "ymean": ymean,
        "ysd": ysd,
        "n_confounds": C.shape[1],
        "pca": pca,
        "confound_scaler": cs,
        "stimulus_scaler": xs,
    }


def solve(prepared, c, x=None):
    nc = prepared["n_confounds"]
    width = nc if x is None else prepared["gram"].shape[0]

    matrix = prepared["gram"][:width, :width].copy()
    penalty = np.full(width, c)
    if x is not None:
        penalty[nc:] = x
    matrix[np.diag_indices(width)] += penalty

    factor = cho_factor(matrix, lower=True, check_finite=False)
    beta = cho_solve(
        factor, prepared["rhs"][:width], check_finite=False
    )
    prediction = (
        prepared["ztest"][:, :width] @ beta
    ) * prepared["ysd"] + prepared["ymean"]
    assert np.isfinite(prediction).all()
    return prediction, beta


def corr(y, p):
    if np.std(y) < 1e-12 or np.std(p) < 1e-12:
        return np.nan
    return float(np.corrcoef(y, p)[0, 1])


def run():
    scores, parameters = [], []
    candidates = [(c, x) for c in GRID for x in GRID]
    files = sorted(DATA.glob("sub-*_model_inputs.npz"))
    assert len(files) == 21

    for name in ["Q"]:
        folder = MODELS / name
        folder.mkdir(exist_ok=True)
        predictions = []

        for number, path in enumerate(files, 1):
            subject = path.name.split("_")[0]
            inputs = np.load(path)
            Y, C = inputs["Y"], inputs["C"]
            rois = inputs["roi_names"].astype(str)
            sse = np.zeros(4)
            nuisance_sse = np.zeros(4)
            denominator = np.zeros(4)
            actual_parts, prediction_parts = [], []

            for fold in range(1, 6):
                split = np.load(
                    M3 / "splits" / f"{subject}_fold-{fold}.npz"
                )
                train, test = split["train"], split["test"]
                full_loss = np.zeros((len(candidates), 4))
                nuisance_loss = np.zeros((len(GRID), 4))

                for inner in range(int(split["n_inner"])):
                    itr = split[f"inner_train_{inner}"]
                    iva = split[f"inner_validation_{inner}"]
                    prepared = prepare(name, itr, iva, C, Y)

                    for k, c in enumerate(GRID):
                        pred, _ = solve(prepared, c)
                        nuisance_loss[k] += (
                            (Y[iva] - pred) ** 2
                        ).sum(axis=0)

                    for k, (c, x) in enumerate(candidates):
                        pred, _ = solve(prepared, c, x)
                        full_loss[k] += (
                            (Y[iva] - pred) ** 2
                        ).sum(axis=0)

                best = full_loss.argmin(axis=0)
                best_nuisance = nuisance_loss.argmin(axis=0)
                prepared = prepare(name, train, test, C, Y)
                full = np.empty_like(Y[test])
                nuisance = np.empty_like(Y[test])
                fitted = []

                for j, roi in enumerate(rois):
                    c, x = candidates[best[j]]
                    nc = GRID[best_nuisance[j]]
                    pred, beta = solve(prepared, c, x)
                    npred, _ = solve(prepared, nc)
                    full[:, j] = pred[:, j]
                    nuisance[:, j] = npred[:, j]
                    fitted.append({
                        "roi": roi,
                        "beta": beta[:, j],
                        "nuisance_penalty": c,
                        "stimulus_penalty": x,
                    })
                    parameters.append({
                        "model": name, "subject": subject,
                        "fold": fold, "roi": roi,
                        "nuisance_penalty": c,
                        "stimulus_penalty": x,
                        "baseline_nuisance_penalty": nc,
                    })

                # Verify the saved coefficient representation reproduces
                # the predictions that will be reported.
                for j, fitted_roi in enumerate(fitted):
                    reproduced = (
                        prepared["ztest"] @ fitted_roi["beta"]
                    ) * prepared["ysd"][j] + prepared["ymean"][j]
                    assert np.allclose(
                        reproduced, full[:, j], rtol=1e-7, atol=1e-7
                    )

                frozen = {
                    key: prepared[key] for key in [
                        "pca", "confound_scaler", "stimulus_scaler",
                        "zmean", "ymean", "ysd",
                    ]
                }
                frozen.update({
                    "model": name, "subject": subject, "fold": fold,
                    "roi_names": rois, "roi_models": fitted,
                    "train_frames": train, "test_frames": test,
                    "delays": DELAYS,
                    "reference_prediction": full,
                })
                joblib.dump(
                    frozen, folder / f"{subject}_fold-{fold}.joblib"
                )

                sse += ((Y[test] - full) ** 2).sum(axis=0)
                nuisance_sse += ((Y[test] - nuisance) ** 2).sum(axis=0)
                denominator += (
                    (Y[test] - Y[train].mean(axis=0)) ** 2
                ).sum(axis=0)

                actual_parts.append(Y[test])
                prediction_parts.append(full)
                table = pd.DataFrame({
                    "subject": subject, "fold": fold, "frame": test
                })
                for j, roi in enumerate(rois):
                    table[f"{roi}_actual"] = Y[test, j]
                    table[f"{roi}_predicted"] = full[:, j]
                    table[f"{roi}_nuisance"] = nuisance[:, j]
                predictions.append(table)

            actual = np.concatenate(actual_parts)
            predicted = np.concatenate(prediction_parts)
            for j, roi in enumerate(rois):
                scores.append({
                    "model": name, "subject": subject, "roi": roi,
                    "r2": 1 - sse[j] / denominator[j],
                    "r2_nuisance": 1 - nuisance_sse[j] / denominator[j],
                    "pearson_r": corr(actual[:, j], predicted[:, j]),
                    "n_test": len(actual),
                })

            pd.DataFrame(scores).to_csv(OUT / "scores.csv", index=False)
            pd.DataFrame(parameters).to_csv(
                OUT / "parameters.csv", index=False
            )
            print(f"{name}: {number}/21, {subject} finished", flush=True)

        pd.concat(predictions, ignore_index=True).to_csv(
            OUT / f"predictions_{name}.csv", index=False
        )

    scores = pd.DataFrame(scores)
    print("\n=== Median reference scores ===")
    print(scores.groupby(["model", "roi"])[
        ["r2", "r2_nuisance", "pearson_r"]
    ].median().round(4).to_string())
    print("\nSaved final reference pipelines and predictions.")



def compare_reference():
    old = pd.read_csv(M3 / "outputs/reference/scores.csv")
    new = pd.read_csv(OUT / "scores.csv")
    assert len(new) == 84 and set(new.model) == {"Q"}
    assert len(list((MODELS / "Q").glob("sub-*_fold-*.joblib"))) == 105
    all_scores = pd.concat([old, new], ignore_index=True)
    assert not all_scores.duplicated(["subject", "roi", "model"]).any()
    assert (all_scores.groupby(["subject", "roi"]).n_test.nunique() == 1).all()
    qpred = pd.read_csv(OUT / "predictions_Q.csv").sort_values(["subject", "fold", "frame"]).reset_index(drop=True)
    assert not qpred.duplicated(["subject", "fold", "frame"]).any()
    for name in ["A", "AL", "G", "T"]:
        pred = pd.read_csv(M3 / f"outputs/reference/predictions_{name}.csv").sort_values(["subject", "fold", "frame"]).reset_index(drop=True)
        assert qpred[["subject", "fold", "frame"]].equals(pred[["subject", "fold", "frame"]])
        actual_columns = [c for c in qpred if c.endswith("_actual")]
        assert np.allclose(qpred[actual_columns], pred[actual_columns], rtol=1e-7, atol=1e-7)
    nuisance = all_scores.pivot(index=["subject","roi"], columns="model", values="r2_nuisance")
    assert np.allclose(nuisance["Q"], nuisance["AL"], rtol=1e-6, atol=1e-7)
    paired = all_scores.pivot(index=["subject", "roi"],columns="model",values="r2").reset_index()
    contrasts = []
    for other in ["AL", "G", "T"]:
        name = f"Q_minus_{other}"
        paired[name] = paired["Q"] - paired[other]
        contrasts.append(name)
    paired.to_csv(OUT / "paired_comparisons.csv",index=False)
    all_scores.to_csv(OUT / "all_reference_scores.csv",index=False)
    print("\nAll five models use identical test frames and actual BOLD values.")
    print("Nuisance baseline scores reproduce the existing baseline.")
    print("\n=== Median reference R2 ===")
    print(paired.groupby("roi")[["A", "AL", "G", "T", "Q"]].median().round(5).to_string())
    print("\n=== Median participant-paired Qwen gains ===")
    print(paired.groupby("roi")[contrasts].median().round(6).to_string())
    print("\n=== Positive paired gains: participants out of 21 ===")
    print(paired.groupby("roi")[contrasts].agg(lambda x: int((x>0).sum())).to_string())
    parameters = pd.read_csv(OUT / "parameters.csv")
    print("\n=== Selected Qwen stimulus penalties ===")
    print(parameters.stimulus_penalty.value_counts().sort_index().to_string())
    print("\nReference comparison complete. No corruption experiments or new layer search performed.")


if __name__ == "__main__":
    # Avoid excessive parallel BLAS threads for many small systems.
    with threadpool_limits(limits=1):
        run()
        compare_reference()

"""Local CPU only. Run with python -B -m scripts.run_v13_prediction_dev from the project root."""

import json
import platform
import sys
import time
from collections import Counter
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from backend.infrastructure.eval import dev_v13 as dev
from backend.infrastructure.ml.explain import _tree_explanation

SEED = 20261224
SPECS = {
    "mean": "joint",
    "ridge": "joint",
    "rf": "joint",
    "xgb": "joint",
    "rf_material": "material",
    "rf_conditions": "conditions",
    "rf_before": "joint",
}
CELLS = ("half", "full", "unknown")


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)


def training_inputs(data, train):
    elements = sorted({k for i in train for k in data[i]["elements"]})
    mat = np.array([[r["elements"].get(k, 0.0) for k in elements] for r in data])
    features = {}
    for mode in ["before", "after"]:
        cond = np.array(
            [[r[mode][k] for k in dev.FIELDS] + [int(r["cell"] == c) for c in CELLS] for r in data],
            dtype=float,
        )
        names = list(dev.FIELDS) + ["cell_" + c for c in CELLS]
        features[mode] = {
            "conditions": (cond, names),
            "material": (mat, elements),
            "joint": (np.column_stack([mat, cond]), elements + names),
        }
    return features


def regressor(name):
    if name == "mean":
        return DummyRegressor()
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if name == "xgb":
        return XGBRegressor(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.05,
            n_jobs=1,
            random_state=SEED,
            device="cpu",
        )
    return RandomForestRegressor(n_estimators=160, min_samples_leaf=2, n_jobs=1, random_state=SEED)


def score(y, pred, papers):
    # Resample papers with replacement, then recompute the row-weighted MAE.
    err = np.abs(y - pred)
    groups = sorted(set(papers))
    sums = np.array([err[papers == p].sum() for p in groups])
    counts = np.array([(papers == p).sum() for p in groups])
    idx = np.random.default_rng(SEED).integers(len(groups), size=(10000, len(groups)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return dict(
        mae=mean_absolute_error(y, pred),
        rmse=root_mean_squared_error(y, pred),
        r2=r2_score(y, pred) if np.ptp(y) > 0 else None,
        paper_macro_mae=float(np.mean(sums / counts)),
        paper_bootstrap_mae_95=np.percentile(boot, [2.5, 97.5]).tolist()
        if len(groups) > 1
        else None,
    )


def evaluate(data, axis):
    other = "composition" if axis == "paper" else "paper"
    groups = np.array([r[axis] for r in data])
    papers = np.array([r["paper"] for r in data])
    y = np.array([r["y"] for r in data])
    predictions = {k: np.full(len(y), np.nan) for k in SPECS}
    ledger = [dict(id=r["id"], fold=None) for r in data]
    folds = []
    contributions = Counter()
    for fold, (train, test) in enumerate(GroupKFold(5).split(y, y, groups)):
        dev.check(set(groups[train]).isdisjoint(groups[test]), axis)
        features = training_inputs(data, train)
        secondary = {data[i][other] for i in train}
        overlap = [i for i in test if data[i][other] in secondary]
        folds.append(
            dict(
                fold=fold,
                training=len(train),
                held_out=len(test),
                overlap_axis=other,
                overlap_rows=len(overlap),
                overlap_groups=len({data[i][other] for i in overlap}),
                feature_names=features["after"]["joint"][1],
            )
        )
        for i in test:
            dev.check(ledger[i]["fold"] is None, "overlap")
            ledger[i].update(fold=fold, other_axis_seen=i in overlap)
        for name, subset in SPECS.items():
            X, columns = features["before" if name == "rf_before" else "after"][subset]
            imputer = SimpleImputer(strategy="median", keep_empty_features=True)
            X_train = imputer.fit_transform(X[train])
            X_test = imputer.transform(X[test])
            model = regressor(name).fit(X_train, y[train])
            predictions[name][test] = model.predict(X_test)
            if name == "rf":
                _, exp = _tree_explanation(model, X_test)
                for i, values, base in zip(test, exp.values, exp.base_values, strict=True):
                    sv = dict(zip(columns, values.tolist(), strict=True))
                    ledger[i].update(shap_base=float(base), shap=sv)
                    contributions.update({k: abs(v) for k, v in sv.items()})
    for i, r in enumerate(ledger):
        r["pred"] = {k: float(v[i]) for k, v in predictions.items()}
        dev.check(
            r["fold"] is not None
            and np.isclose(r["shap_base"] + sum(r["shap"].values()), r["pred"]["rf"]),
            "shap",
        )
    return dict(
        folds=folds,
        metrics={k: score(y, v, papers) for k, v in predictions.items()},
        shap_mean_abs={k: v / len(y) for k, v in contributions.most_common()},
    ), ledger


def prepare(all_rows, prop):
    records = [d for d in all_rows if d["property"] == prop]
    data = [dict(d, elements=el) for d in records if (el := dev.composition(d["formula"]))]
    for row, group in zip(data, dev.composition_groups(data), strict=True):
        row["composition"] = group
    return data, dict(
        total=len(records),
        eligible=len(data),
        coverage=len(data) / len(records) if records else None,
        eligible_papers=len({r["paper"] for r in data}),
        composition_groups=len({r["composition"] for r in data}),
        excluded_ids=[r["id"] for r in records if not dev.composition(r["formula"])],
        changes=dict(Counter(k for d in records for k in d["changes"])),
        eligible_changes=dict(Counter(k for d in data for k in d["changes"])),
        numeric_changes=sum(r["before"] != r["after"] for r in data),
    )


def main():
    start = time.monotonic()
    now = datetime.now().astimezone()
    out = dev.ROOT / "outputs/eval/v1.3/G5-G7" / now.strftime("dev-A-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    try:
        manifest, nodes = dev.graph_files()
        files = [
            Path(__file__).resolve(),
            Path(dev.__file__),
            dev.P0 / "pools.csv",
            dev.P0 / "freeze.json",
            dev.PROFILE,
            dev.REGISTRY,
            *dev.GOLD,
            manifest,
            nodes,
            *[
                dev.ROOT / ("backend/infrastructure/" + name + ".py")
                for name in ("graph/formula", "ml/explain", "ingestion/llm_extraction/schemas")
            ],
        ]
        protocol = dict(
            scope="A only, PDF extraction labels, exploratory",
            started=now.isoformat(),
            seed=SEED,
            cmd="python -B -m scripts.run_v13_prediction_dev",
            python=sys.version,
            platform=platform.platform(),
            packages={
                k: version(k) for k in ("numpy", "scikit-learn", "xgboost", "shap", "pymatgen")
            },
            inputs={str(p.relative_to(dev.ROOT)): dev.sha(p) for p in files},
            folds=5,
            axes=["paper", "composition"],
            specs=SPECS,
            conditions=dev.FIELDS,
            cells=CELLS,
            fee_cny=0,
            external_calls=0,
            online_registration=False,
        )
        write(out / "protocol.json", protocol)
        registry = dev.sources()
        pairs = list(dev.measurements(registry, nodes))
        write(out / "pairs.json", pairs)
        result = {
            "papers": sorted(registry),
            "missing": sorted(set(registry) - {x["paper"] for x in pairs}),
        }
        for prop in dev.PROPS:
            data, summary = prepare(pairs, prop)
            result[prop] = summary
            write(out / (prop + ".json"), data)
            if prop == "capacity_retention":
                summary["status"] = "coverage only, limited development sources"
                continue
            for axis in protocol["axes"]:
                summary[axis], ledger = evaluate(data, axis)
                write(out / (axis + ".json"), ledger)
                print(axis, summary[axis]["metrics"]["rf"], flush=True)
        result["seconds"] = time.monotonic() - start
        write(out / "report.json", result)
        write(out / "sha256.json", {p.name: dev.sha(p) for p in out.iterdir()})
    except Exception as exc:
        write(out / "failed.json", dict(seconds=time.monotonic() - start, error=repr(exc)))
        raise


if __name__ == "__main__":
    main()

import os
import glob
import json
import pickle
import warnings
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

# ============================================================
# CONFIGURACION GENERAL
# ============================================================

DEFAULT_MONITORING_THRESHOLDS = {
    "psi_low": 0.10,
    "psi_high": 0.25,
    "shap_top_n": 20,
    "shap_rank_delta_alert": 5,
    "shap_importance_pct_delta_alert": 0.30,
}

# ============================================================
# LECTURA Y UTILIDADES
# ============================================================

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def read_csv_files(DIR_RAWDATA):
    csv_files = glob.glob(f"{DIR_RAWDATA}/*.csv")
    df_list = []
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            df_list.append(df)
        except Exception as e:
            print(f"Error reading {csv_file}: {e}")
    if df_list:
        df = pd.concat(df_list, ignore_index=True)
        print("Successfully unified dataframes.")
    else:
        df = pd.DataFrame()
        print("No CSV files found or read errors occurred.")
    return df


def read_table(path):
    if path is None or not os.path.exists(path):
        raise FileNotFoundError(f"No existe el archivo: {path}")
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    if path.endswith(".txt"):
        return pd.read_csv(path, sep="|")
    return pd.read_csv(path)


def get_raw_path(dir_rawdata, partition):
    matches = glob.glob(os.path.join(dir_rawdata, f"p{partition}_extrac.csv"))
    return matches[0] if matches else None


def find_latest_model_folder(base_dir):
    latest_folder = None
    latest_timestamp = None
    for item in os.listdir(base_dir):
        item_path = os.path.join(base_dir, item)
        if os.path.isdir(item_path):
            try:
                folder_timestamp = datetime.strptime(item, "%Y-%m-%d_%H-%M-%S")
                if latest_timestamp is None or folder_timestamp > latest_timestamp:
                    latest_timestamp = folder_timestamp
                    latest_folder = item_path
            except ValueError:
                continue
    if latest_folder is None:
        raise FileNotFoundError(f"No se encontró modelo en {base_dir}")
    return latest_folder


def load_latest_model_and_metadata(models_dir):
    latest_folder_path = find_latest_model_folder(models_dir)
    model_path = glob.glob(f"{latest_folder_path}/*.pkl")[0]
    metadata_path = glob.glob(f"{latest_folder_path}/*.json")[0]
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(metadata_path, "r") as f:
        metadata = json.load(f)
    return model, metadata, latest_folder_path


def normalize_numeric_dataframe(df):
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == "bool":
            out[col] = out[col].astype(int)
        elif pd.api.types.is_numeric_dtype(out[col]):
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out

# ============================================================
# DATA DRIFT
# ============================================================

def _safe_distribution(values, bins):
    counts = np.histogram(values, bins=bins)[0].astype(float)
    if counts.sum() == 0:
        return np.ones(len(counts)) / len(counts)
    pct = counts / counts.sum()
    return np.where(pct == 0, 1e-6, pct)


def calculate_drift(dd_metric, df_ref, df_actual, quantils=10):
    ref = pd.Series(df_ref).dropna().astype(float).values
    act = pd.Series(df_actual).dropna().astype(float).values
    if len(ref) == 0 or len(act) == 0:
        return (np.nan, np.array([]), np.array([]), np.array([]), np.array([]))

    breakpoints = np.percentile(ref, np.linspace(0, 100, quantils + 1))
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) <= 2:
        vmin = min(np.min(ref), np.min(act))
        vmax = max(np.max(ref), np.max(act))
        if vmin == vmax:
            vmax = vmin + 1
        breakpoints = np.linspace(vmin, vmax, quantils + 1)

    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    ref_counts = _safe_distribution(ref, breakpoints)
    actual_counts = _safe_distribution(act, breakpoints)

    dd_metric = dd_metric.upper()
    if dd_metric == "PSI":
        dd_values = (actual_counts - ref_counts) * np.log(actual_counts / ref_counts)
    elif dd_metric == "KL":
        dd_values = ref_counts * np.log(ref_counts / actual_counts)
    else:
        raise ValueError("dd_metric debe ser 'PSI' o 'KL'")

    return (float(np.sum(dd_values)), dd_values, ref_counts, actual_counts, breakpoints)


def calculate_categorical_psi(ref_series, actual_series):
    ref = ref_series.fillna("__MISSING__").astype(str)
    act = actual_series.fillna("__MISSING__").astype(str)
    categories = sorted(set(ref.unique()).union(set(act.unique())))
    ref_pct = ref.value_counts(normalize=True).reindex(categories, fill_value=1e-6)
    act_pct = act.value_counts(normalize=True).reindex(categories, fill_value=1e-6)
    ref_pct = ref_pct.replace(0, 1e-6)
    act_pct = act_pct.replace(0, 1e-6)
    psi = ((act_pct - ref_pct) * np.log(act_pct / ref_pct)).sum()
    return float(psi)


def interpret_psi(value):
    if pd.isna(value):
        return "no_calculable"
    if value < DEFAULT_MONITORING_THRESHOLDS["psi_low"]:
        return "sin_drift_relevante"
    if value < DEFAULT_MONITORING_THRESHOLDS["psi_high"]:
        return "drift_moderado"
    return "drift_alto"


def data_drift(dd_metric, df_actual, df_ref, quantils=10):
    results = []
    common_cols = [c for c in df_actual.columns if c in df_ref.columns]
    for col in common_cols:
        if pd.api.types.is_numeric_dtype(df_actual[col]) and pd.api.types.is_numeric_dtype(df_ref[col]):
            value = calculate_drift(dd_metric, df_ref[col], df_actual[col], quantils)[0]
            dtype = "numeric"
        else:
            if dd_metric.upper() != "PSI":
                continue
            value = calculate_categorical_psi(df_ref[col], df_actual[col])
            dtype = "categorical"
        results.append({
            "feature": col,
            "metric": dd_metric.upper(),
            "metric_value": value,
            "feature_type": dtype,
            "status": interpret_psi(value),
        })
    if not results:
        return pd.DataFrame(columns=["feature", "metric", "metric_value", "feature_type", "status"])
    return pd.DataFrame(results).sort_values("metric_value", ascending=False)


def compute_stage_drift(stage_name, ref_path, actual_path, output_dir, dd_metric="PSI", quantils=10,
                        ref_partition=None, actual_partition=None):
    df_ref = read_table(ref_path)
    df_actual = read_table(actual_path)
    df_ref = normalize_numeric_dataframe(df_ref)
    df_actual = normalize_numeric_dataframe(df_actual)
    drift_df = data_drift(dd_metric, df_actual, df_ref, quantils)
    drift_df.insert(0, "stage", stage_name)
    drift_df.insert(1, "ref_partition", ref_partition)
    drift_df.insert(2, "actual_partition", actual_partition)
    drift_df.insert(3, "created_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    ensure_dir(output_dir)
    out_path = os.path.join(output_dir, f"drift_{stage_name}_ref_{ref_partition}_actual_{actual_partition}.csv")
    drift_df.to_csv(out_path, index=False)
    return drift_df, out_path


def compute_all_stage_drifts(stage_paths, output_dir, dd_metric="PSI", quantils=10,
                             ref_partition=None, actual_partition=None, n_workers=2):
    ensure_dir(output_dir)
    jobs = []
    results = []
    n_workers = max(2, int(n_workers))
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        for stage_name, paths in stage_paths.items():
            if not paths.get("ref") or not paths.get("actual"):
                continue
            jobs.append(executor.submit(
                compute_stage_drift,
                stage_name,
                paths["ref"],
                paths["actual"],
                output_dir,
                dd_metric,
                quantils,
                ref_partition,
                actual_partition,
            ))
        for job in as_completed(jobs):
            drift_df, path = job.result()
            results.append(drift_df)
            print(f"Drift guardado: {path}")
    if results:
        summary = pd.concat(results, ignore_index=True)
    else:
        summary = pd.DataFrame()
    summary_path = os.path.join(output_dir, f"drift_summary_ref_{ref_partition}_actual_{actual_partition}.csv")
    summary.to_csv(summary_path, index=False)
    return summary, summary_path

# ============================================================
# SHAP / CONCEPT DRIFT POR IMPORTANCIA DE VARIABLES
# ============================================================

def _predict_shap_tree_chunk(args):
    model, x_chunk = args
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(x_chunk)
        if isinstance(values, list):
            values = values[-1]
        return np.asarray(values)
    except Exception as e:
        raise RuntimeError(f"Error calculando SHAP en chunk: {e}")


def compute_shap_importance(model, X, sample_size=5000, n_workers=2, random_state=42):
    try:
        import shap  # noqa: F401
    except ImportError as exc:
        raise ImportError("Instala SHAP antes de ejecutar monitoreo: pip install shap") from exc

    X = X.copy()
    X = normalize_numeric_dataframe(X)
    X = X.select_dtypes(include=[np.number])
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    if len(X) > sample_size:
        X = X.sample(sample_size, random_state=random_state)

    n_workers = max(2, int(n_workers))
    chunks = np.array_split(X, n_workers)
    chunks = [c for c in chunks if len(c) > 0]

    if len(chunks) == 1:
        shap_values = _predict_shap_tree_chunk((model, chunks[0]))
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            shap_values = list(executor.map(_predict_shap_tree_chunk, [(model, c) for c in chunks]))
        shap_values = np.vstack(shap_values)

    importance = np.abs(shap_values).mean(axis=0)
    imp_df = pd.DataFrame({
        "feature": X.columns,
        "mean_abs_shap": importance,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    total = imp_df["mean_abs_shap"].sum()
    imp_df["importance_pct"] = np.where(total > 0, imp_df["mean_abs_shap"] / total, 0)
    imp_df["rank"] = np.arange(1, len(imp_df) + 1)
    return imp_df


def compare_shap_importance(ref_shap_df, actual_shap_df):
    ref = ref_shap_df[["feature", "mean_abs_shap", "importance_pct", "rank"]].rename(columns={
        "mean_abs_shap": "ref_mean_abs_shap",
        "importance_pct": "ref_importance_pct",
        "rank": "ref_rank",
    })
    act = actual_shap_df[["feature", "mean_abs_shap", "importance_pct", "rank"]].rename(columns={
        "mean_abs_shap": "actual_mean_abs_shap",
        "importance_pct": "actual_importance_pct",
        "rank": "actual_rank",
    })
    cmp_df = ref.merge(act, on="feature", how="outer")
    max_rank = len(cmp_df) + 1
    cmp_df["ref_rank"] = cmp_df["ref_rank"].fillna(max_rank)
    cmp_df["actual_rank"] = cmp_df["actual_rank"].fillna(max_rank)
    cmp_df["rank_delta"] = cmp_df["actual_rank"] - cmp_df["ref_rank"]
    cmp_df["importance_pct_delta"] = cmp_df["actual_importance_pct"].fillna(0) - cmp_df["ref_importance_pct"].fillna(0)
    cmp_df["importance_pct_relative_delta"] = cmp_df["importance_pct_delta"] / cmp_df["ref_importance_pct"].replace(0, np.nan)
    cmp_df["concept_drift_alert"] = (
        cmp_df["rank_delta"].abs() >= DEFAULT_MONITORING_THRESHOLDS["shap_rank_delta_alert"]
    ) | (
        cmp_df["importance_pct_relative_delta"].abs() >= DEFAULT_MONITORING_THRESHOLDS["shap_importance_pct_delta_alert"]
    )
    return cmp_df.sort_values(["concept_drift_alert", "rank_delta"], ascending=[False, False])


def compute_shap_monitoring(model, ref_preprocessed_path, actual_preprocessed_path, output_dir,
                            ref_partition=None, actual_partition=None, sample_size=5000, n_workers=2):
    ensure_dir(output_dir)
    ref_df = read_table(ref_preprocessed_path)
    actual_df = read_table(actual_preprocessed_path)

    # Si viene target en primera columna, se elimina. En inferencia normalmente no viene target.
    if ref_df.columns[0].lower() in ["target", "label", "y"]:
        ref_X = ref_df.drop(columns=[ref_df.columns[0]])
    else:
        ref_X = ref_df

    if actual_df.columns[0].lower() in ["target", "label", "y"]:
        actual_X = actual_df.drop(columns=[actual_df.columns[0]])
    else:
        actual_X = actual_df

    common_cols = [c for c in ref_X.columns if c in actual_X.columns]
    ref_X = ref_X[common_cols]
    actual_X = actual_X[common_cols]

    ref_imp = compute_shap_importance(model, ref_X, sample_size=sample_size, n_workers=n_workers)
    actual_imp = compute_shap_importance(model, actual_X, sample_size=sample_size, n_workers=n_workers)
    comparison = compare_shap_importance(ref_imp, actual_imp)
    comparison.insert(0, "ref_partition", ref_partition)
    comparison.insert(1, "actual_partition", actual_partition)
    comparison.insert(2, "created_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    ref_path = os.path.join(output_dir, f"shap_importance_ref_{ref_partition}.csv")
    actual_path = os.path.join(output_dir, f"shap_importance_actual_{actual_partition}.csv")
    cmp_path = os.path.join(output_dir, f"shap_monthly_variation_ref_{ref_partition}_actual_{actual_partition}.csv")
    ref_imp.to_csv(ref_path, index=False)
    actual_imp.to_csv(actual_path, index=False)
    comparison.to_csv(cmp_path, index=False)
    return comparison, cmp_path

# ============================================================
# DASHBOARD HTML E2E
# ============================================================

def build_monitoring_dashboard(drift_summary_path, shap_variation_path, dashboard_path,
                               title="Tablero de monitoreo E2E del modelo"):
    drift_df = pd.read_csv(drift_summary_path) if os.path.exists(drift_summary_path) else pd.DataFrame()
    shap_df = pd.read_csv(shap_variation_path) if os.path.exists(shap_variation_path) else pd.DataFrame()

    def table_html(df, cols=None, n=20):
        if df.empty:
            return "<p>Sin datos disponibles.</p>"
        if cols:
            df = df[[c for c in cols if c in df.columns]]
        return df.head(n).to_html(index=False, border=0, classes="table")

    if not drift_df.empty:
        drift_kpi = drift_df.groupby("stage").agg(
            variables=("feature", "count"),
            psi_max=("metric_value", "max"),
            psi_mean=("metric_value", "mean"),
            drift_alto=("status", lambda s: int((s == "drift_alto").sum())),
            drift_moderado=("status", lambda s: int((s == "drift_moderado").sum())),
        ).reset_index()
        top_drift = drift_df.sort_values("metric_value", ascending=False)
    else:
        drift_kpi = pd.DataFrame()
        top_drift = pd.DataFrame()

    if not shap_df.empty:
        top_shap = shap_df.sort_values("importance_pct_delta", key=lambda s: s.abs(), ascending=False)
        shap_alerts = int(shap_df.get("concept_drift_alert", pd.Series(dtype=bool)).fillna(False).sum())
    else:
        top_shap = pd.DataFrame()
        shap_alerts = 0

    html = f"""
    <html>
    <head>
    <meta charset='utf-8'>
    <title>{title}</title>
    <style>
      body {{ font-family: Arial, sans-serif; margin: 24px; background: #f7f7f7; color: #222; }}
      h1, h2 {{ color: #1f2937; }}
      .card {{ background: white; border-radius: 10px; padding: 18px; margin-bottom: 18px; box-shadow: 0 1px 4px rgba(0,0,0,.08); }}
      .kpi {{ display: inline-block; background: #f0f2f5; padding: 12px; margin: 8px; border-radius: 8px; min-width: 160px; }}
      .table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
      .table th {{ background: #e5e7eb; text-align: left; padding: 8px; }}
      .table td {{ padding: 7px; border-bottom: 1px solid #eee; }}
      .note {{ color: #555; font-size: 13px; }}
    </style>
    </head>
    <body>
      <h1>{title}</h1>
      <div class='card'>
        <h2>Resumen ejecutivo</h2>
        <div class='kpi'><b>Etapas monitoreadas</b><br>{drift_df['stage'].nunique() if not drift_df.empty else 0}</div>
        <div class='kpi'><b>Variables con drift alto</b><br>{int((drift_df['status'] == 'drift_alto').sum()) if not drift_df.empty else 0}</div>
        <div class='kpi'><b>Variables con drift moderado</b><br>{int((drift_df['status'] == 'drift_moderado').sum()) if not drift_df.empty else 0}</div>
        <div class='kpi'><b>Alertas SHAP</b><br>{shap_alerts}</div>
        <p class='note'>PSI &lt; 0.10: estable; 0.10–0.25: drift moderado; &gt;= 0.25: drift alto.</p>
      </div>
      <div class='card'>
        <h2>Drift E2E por etapa</h2>
        {table_html(drift_kpi)}
      </div>
      <div class='card'>
        <h2>Top variables con mayor data drift</h2>
        {table_html(top_drift, ['stage','feature','feature_type','metric_value','status'], 30)}
      </div>
      <div class='card'>
        <h2>Variación mes a mes de importancia de variables SHAP</h2>
        {table_html(top_shap, ['feature','ref_rank','actual_rank','rank_delta','ref_importance_pct','actual_importance_pct','importance_pct_delta','concept_drift_alert'], 30)}
      </div>
    </body>
    </html>
    """
    ensure_dir(os.path.dirname(dashboard_path))
    with open(dashboard_path, "w", encoding="utf-8") as f:
        f.write(html)
    return dashboard_path

# ============================================================
# ORQUESTADOR DE MONITOREO PARA USAR DESDE PREFECT
# ============================================================

def run_e2e_monitoring(payload, dir_pre_processed, dir_pos_processed, score_file_path,
                       output_score_path=None, ref_partition=None, actual_partition=None,
                       n_workers=2, quantils=10, shap_sample_size=5000):
    actual_partition = actual_partition or payload["params"]["partition"]
    ref_partition = ref_partition if ref_partition is not None else int(actual_partition) - 1

    monitoring_dir = ensure_dir(payload.get("MONITORING_DIR", os.path.join(payload["DIR_OUTPUT"], "monitoring")))
    drift_dir = ensure_dir(os.path.join(monitoring_dir, "drift"))
    shap_dir = ensure_dir(os.path.join(monitoring_dir, "shap"))
    dashboard_dir = ensure_dir(os.path.join(monitoring_dir, "dashboard"))

    model_name = payload["params"]["model_name"]
    raw_ref = get_raw_path(payload["DIR_RAWDATA"], ref_partition)
    raw_actual = get_raw_path(payload["DIR_RAWDATA"], actual_partition)

    pre_ref = os.path.join(payload["DIR_PROCESSED"], "preprocessed", f"vars_{ref_partition}_{model_name}.csv")
    pre_actual = dir_pre_processed

    score_ref = os.path.join(payload["SCORE_DIR"], f"inference_{model_name}_{ref_partition}.csv")
    score_actual = score_file_path

    post_ref = os.path.join(payload["DIR_OUTPUT"], f"scr_{model_name}_{ref_partition}.txt")
    post_actual = output_score_path or os.path.join(payload["DIR_OUTPUT"], f"scr_{model_name}_{actual_partition}.txt")

    stage_paths = {
        "raw": {"ref": raw_ref, "actual": raw_actual},
        "preprocessed": {"ref": pre_ref, "actual": pre_actual},
        "score_puro": {"ref": score_ref, "actual": score_actual},
        "score_posprocesado": {"ref": post_ref, "actual": post_actual},
    }

    missing = []
    for stage, paths in stage_paths.items():
        for kind, path in paths.items():
            if not path or not os.path.exists(path):
                missing.append({"stage": stage, "kind": kind, "path": path})
    if missing:
        warnings.warn("Hay archivos faltantes; esas etapas no podrán monitorearse: " + str(missing))
        stage_paths = {
            s: p for s, p in stage_paths.items()
            if p.get("ref") and p.get("actual") and os.path.exists(p["ref"]) and os.path.exists(p["actual"])
        }

    drift_summary, drift_summary_path = compute_all_stage_drifts(
        stage_paths=stage_paths,
        output_dir=drift_dir,
        dd_metric="PSI",
        quantils=quantils,
        ref_partition=ref_partition,
        actual_partition=actual_partition,
        n_workers=n_workers,
    )

    model, metadata, model_folder = load_latest_model_and_metadata(payload["MODEL_DIR"])
    shap_variation, shap_variation_path = compute_shap_monitoring(
        model=model,
        ref_preprocessed_path=pre_ref,
        actual_preprocessed_path=pre_actual,
        output_dir=shap_dir,
        ref_partition=ref_partition,
        actual_partition=actual_partition,
        sample_size=shap_sample_size,
        n_workers=n_workers,
    )

    dashboard_path = os.path.join(dashboard_dir, f"monitoring_ref_{ref_partition}_actual_{actual_partition}.html")
    build_monitoring_dashboard(drift_summary_path, shap_variation_path, dashboard_path)

    summary = {
        "monitoring_dir": monitoring_dir,
        "drift_summary_path": drift_summary_path,
        "shap_variation_path": shap_variation_path,
        "dashboard_path": dashboard_path,
        "model_folder": model_folder,
        "ref_partition": ref_partition,
        "actual_partition": actual_partition,
        "n_workers": max(2, int(n_workers)),
    }
    with open(os.path.join(monitoring_dir, f"monitoring_run_ref_{ref_partition}_actual_{actual_partition}.json"), "w") as f:
        json.dump(summary, f, indent=4)
    return summary

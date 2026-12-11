"""Prepare the hourly station data and run the Milestone 1 checks on the UCI archive.

Run from the project root:
python src/milestone1.py --input data/raw/beijing+multi+site+air+quality+data.zip
"""
from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import platform
import sys
import zipfile
from importlib import metadata
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
POLLUTANTS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
WEATHER = ["TEMP", "PRES", "DEWP", "RAIN", "wd", "WSPM"]
NUMERIC = POLLUTANTS + [x for x in WEATHER if x != "wd"]
SCHEMA = ["No", "year", "month", "day", "hour"] + POLLUTANTS + WEATHER + ["station"]
STATIONS = sorted(["Aotizhongxin", "Changping", "Dingling", "Dongsi", "Guanyuan",
                   "Gucheng", "Huairou", "Nongzhanguan", "Shunyi", "Tiantan",
                   "Wanliu", "Wanshouxigong"])
WIND = {"N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str, allow_nan=False) + "\n", encoding="utf-8")


def archive_csvs(payload, prefix=""):
    """Read only original PRSA station files, including the nested UCI ZIP."""
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        for name in sorted(z.namelist()):
            if name.endswith(".zip"):
                yield from archive_csvs(z.read(name), prefix + name + "::")
            elif Path(name).name.startswith("PRSA_Data_") and name.endswith(".csv"):
                yield prefix + name, z.read(name)


def load_raw(source):
    if source.is_dir():
        entries = [(str(p.relative_to(source)), p.read_bytes()) for p in sorted(source.rglob("PRSA_Data_*.csv"))]
    else:
        entries = list(archive_csvs(source.read_bytes()))
    if len(entries) != 12:
        raise ValueError(f"Expected 12 original station CSVs; found {len(entries)}. Use the full UCI archive.")
    frames, sources = [], []
    for name, payload in entries:
        d = pd.read_csv(io.BytesIO(payload), na_values=["NA"])
        if d.columns.tolist() != SCHEMA:
            raise ValueError(f"Unexpected schema in {name}: {d.columns.tolist()}")
        frames.append(d)
        sources.append({"file": name, "rows": len(d), "sha256": hashlib.sha256(payload).hexdigest()})
    return pd.concat(frames, ignore_index=True), sources


def longest_run(mask):
    a = np.asarray(mask, dtype=bool)
    change = np.diff(np.r_[False, a, False].astype(int))
    lengths = np.flatnonzero(change == -1) - np.flatnonzero(change == 1)
    return int(lengths.max()) if len(lengths) else 0


def clean_and_audit(raw, config):
    """Keep measurement NAs; remove exact duplicates; fail on conflicting keys."""
    d = raw.copy()
    exact = int(d.duplicated().sum())
    d = d.drop_duplicates().copy()
    d["station"] = d["station"].astype("string").str.strip()
    d["wd"] = d["wd"].astype("string").str.strip()
    coerced = {}
    for col in ["No", "year", "month", "day", "hour"] + NUMERIC:
        before = d[col].notna()
        d[col] = pd.to_numeric(d[col], errors="coerce")
        coerced[col] = int((before & d[col].isna()).sum())
    if sum(coerced.values()):
        raise ValueError(f"Unexpected nonnumeric entries: {coerced}")
    d["timestamp"] = pd.to_datetime(d[["year", "month", "day", "hour"]], errors="raise")
    if d[["station", "timestamp"]].isna().any().any():
        raise ValueError("Missing station or timestamp")
    conflicts = int(d.duplicated(["station", "timestamp"]).sum())
    if conflicts:
        raise ValueError(f"{conflicts} conflicting station-hour duplicates require review")
    if sorted(d.station.unique()) != STATIONS:
        raise ValueError("Station names differ from the 12 original PRSA stations")
    invalid_wind = sorted(set(d.wd.dropna()) - WIND)
    if invalid_wind:
        raise ValueError(f"Unexpected wind labels: {invalid_wind}")
    invalid = {c: int((d[c] < 0).sum()) for c in POLLUTANTS + ["RAIN", "WSPM"]}
    invalid["nonpositive_pressure"] = int((d.PRES <= 0).sum())
    if sum(invalid.values()):
        raise ValueError(f"Physically invalid measurements require review: {invalid}")
    for c in NUMERIC:
        if not np.isfinite(d[c].dropna()).all():
            raise ValueError(f"Infinite measurement in {c}")
    index = pd.date_range(config["fitting"][0], config["test"][1], freq="h", inclusive="left")
    grid = pd.MultiIndex.from_product([STATIONS, index], names=["station", "timestamp"])
    outside_grid = int((~pd.MultiIndex.from_frame(d[["station", "timestamp"]]).isin(grid)).sum())
    if outside_grid:
        raise ValueError("Records outside the prespecified four-year grid")
    missing_grid = len(grid) - len(d)
    d = d.set_index(["station", "timestamp"]).reindex(grid).reset_index()
    # Calendar fields are derived, so inserted grid rows retain valid timestamps.
    for field in ["year", "month", "day", "hour"]:
        d[field] = getattr(d.timestamp.dt, field)
    d = d.drop(columns="No")
    qa = {"raw_rows": len(raw), "raw_columns": len(raw.columns), "clean_rows": len(d),
          "stations": STATIONS, "hours_per_station": len(index), "timestamp_min": str(index[0]),
          "timestamp_max": str(index[-1]), "exact_duplicates_removed": exact,
          "conflicting_key_duplicates": conflicts, "missing_grid_rows_inserted": missing_grid,
          "outside_grid_rows": outside_grid, "numeric_conversion_failures": coerced,
          "invalid_nonnegative_measurements": invalid, "wind_categories": sorted(d.wd.dropna().unique().tolist()),
          "input_missing_cells": int(raw.isna().sum().sum()),
          "missing_pm25": int(d["PM2.5"].isna().sum()),
          "pm25_missing_rate_percent": float(d["PM2.5"].isna().mean() * 100)}
    return d, qa


def make_features(pm, stations, config):
    """At origin t use only selected stations at t and earlier. Never interpolate."""
    if len(stations) != len(set(stations)) or not set(stations) <= set(STATIONS):
        raise ValueError("Invalid station list")
    values = pd.DataFrame(index=pm.index)
    for station in stations:
        for lag in config["lags_hours"]:
            values[f"{station}_lag{lag:02d}"] = pm[station].shift(lag)
    value_cols = values.columns.tolist()
    flags = values.isna().astype("int8").add_suffix("_missing")
    calendar = pd.DataFrame(index=pm.index)
    calendar["hour_sin"] = np.sin(2 * np.pi * pm.index.hour / 24)
    calendar["hour_cos"] = np.cos(2 * np.pi * pm.index.hour / 24)
    calendar["month_sin"] = np.sin(2 * np.pi * (pm.index.month - 1) / 12)
    calendar["month_cos"] = np.cos(2 * np.pi * (pm.index.month - 1) / 12)
    return pd.concat([values, flags, calendar], axis=1), value_cols, flags.columns.tolist(), calendar.columns.tolist()


def origin_mask(index, block, config):
    # Drop only the first 24 global hours. History from earlier blocks is available live.
    first = pd.Timestamp(config["fitting"][0]) + pd.Timedelta(hours=max(config["lags_hours"]))
    target_time = index + pd.Timedelta(hours=config["horizon_hours"])
    return (index >= max(first, pd.Timestamp(block[0]))) & (target_time < pd.Timestamp(block[1]))


def make_pipeline(values, flags, calendar, alpha=1.0):
    preprocess = ColumnTransformer([
        ("values", Pipeline([("median", SimpleImputer(strategy="median", keep_empty_features=True)),
                             ("scale", StandardScaler())]), values),
        ("missing", "passthrough", flags),
        ("calendar", "passthrough", calendar),
    ], verbose_feature_names_out=False)
    return Pipeline([("preprocess", preprocess), ("ridge", Ridge(alpha=alpha))])


def save_charts(d, fit, pm, out, config):
    sns.set_theme(style="whitegrid", font_scale=.88)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold", "savefig.dpi": 240})
    # Full-archive chart shows availability only; concentration summaries use fitting year.
    missing = d[NUMERIC + ["wd"]].isna().mean().sort_values() * 100
    fig, ax = plt.subplots(1, 3, figsize=(10.7, 3.0), gridspec_kw={"width_ratios": [1, 1.05, 1.05]})
    ax[0].hist(fit["PM2.5"].dropna(), bins=np.arange(0, 876, 25), color="#2f6589", edgecolor="white", linewidth=.25)
    ax[0].set(xlabel="PM2.5 (µg/m³)", ylabel="Observed station-hours", title="A  Fitting-year distribution")
    ax[0].ticklabel_format(axis="y", style="sci", scilimits=(3, 3))
    monthly = fit.groupby(fit.timestamp.dt.to_period("M"))["PM2.5"].median()
    ax[1].plot(range(12), monthly.values, marker="o", color="#9a5826", linewidth=1.7)
    ax[1].set(xticks=range(12), xticklabels=[x.strftime("%b") for x in monthly.index], ylabel="Median PM2.5 (µg/m³)", title="B  March 2013 to February 2014")
    ax[1].tick_params(axis="x", rotation=60)
    ax[2].barh(missing.index, missing.values, color="#467c64")
    ax[2].set(xlabel="Missing entries (%)", title="C  Full-archive availability", xlim=(0,5.5))
    ax[2].grid(axis="y", visible=False)
    fig.tight_layout(pad=1.1, w_pad=1.5)
    fig.savefig(out / "figure1_overview.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10.7, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
    trainpm = pm.loc[config["fitting"][0]:pd.Timestamp(config["fitting"][1])-pd.Timedelta(hours=1)]
    corr = trainpm.corr(min_periods=100)
    labels = ["Aoti", "Chang", "Ding", "Dong", "Guan", "Guch", "Huai", "Nong", "Shun", "Tian", "Wanl", "Wans"]
    sns.heatmap(corr, vmin=.5, vmax=1, cmap="YlGnBu", ax=ax[0], xticklabels=labels, yticklabels=labels,
                cbar_kws={"label":"Pearson r", "shrink":.8}, square=True)
    ax[0].set(title="A  Fitting-year station correlations", xlabel="Station abbreviations", ylabel="")
    ax[0].tick_params(axis="x", rotation=45, labelsize=7.5)
    ax[0].tick_params(axis="y", rotation=0, labelsize=7.5)
    pair = fit[["WSPM", "PM2.5"]].dropna()
    hb = ax[1].hexbin(pair.WSPM, pair["PM2.5"], gridsize=45, mincnt=1, bins="log", cmap="viridis", linewidths=0)
    ax[1].set(xlabel="Wind speed (m/s)", ylabel="PM2.5 (µg/m³)", title="B  Fitting-year paired observations")
    fig.colorbar(hb, ax=ax[1], label="Count per hexagon (log scale)", shrink=.8)
    fig.tight_layout(pad=1.1, w_pad=1.5)
    fig.savefig(out / "figure2_relationships.png", bbox_inches="tight")
    plt.close(fig)
    return corr, monthly


def run(source, out, config):
    out.mkdir(parents=True, exist_ok=True)
    figures = out / "figures"; figures.mkdir(exist_ok=True)
    tables = out / "tables"; tables.mkdir(exist_ok=True)
    processed = ROOT / "data" / "processed"; processed.mkdir(parents=True, exist_ok=True)
    artifacts = out / "artifacts"; artifacts.mkdir(exist_ok=True)
    raw, sources = load_raw(source)
    d, qa = clean_and_audit(raw, config)
    qa["source_files"] = sources
    if source.is_file(): qa["source_archive_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    fit = d[(d.timestamp >= config["fitting"][0]) & (d.timestamp < config["fitting"][1])].copy()
    pm = d.pivot(index="timestamp", columns="station", values="PM2.5").sort_index()
    # The descriptive pollutant EDA below uses fitting data exclusively.
    missing = pd.DataFrame({"missing_count":raw.isna().sum(),"missing_percent":raw.isna().mean()*100,"raw_dtype":raw.dtypes.astype(str)})
    missing.to_csv(tables / "missingness_and_types.csv", index_label="attribute")
    fit[NUMERIC].describe(percentiles=[.25,.5,.75,.9,.95,.99]).T.to_csv(tables / "fitting_numeric_summary.csv", index_label="attribute")
    station_rows=[]
    for s in STATIONS:
        a=d.loc[d.station==s,"PM2.5"]
        b=fit.loc[fit.station==s,"PM2.5"]
        q=float(b.quantile(config["event_quantile"]))
        station_rows.append({"station":s,"total_hours":len(a),"missing_pm25":int(a.isna().sum()),
                             "missing_percent":float(a.isna().mean()*100),"longest_missing_run_hours":longest_run(a.isna()),
                             "fit_observed":int(b.notna().sum()),"fit_median":float(b.median()),
                             "fit_p90":q,"fit_events_strictly_above_p90":int((b>q).sum())})
    station_table=pd.DataFrame(station_rows)
    station_table.to_csv(tables / "station_availability_and_fit_events.csv",index=False)
    # Cross-station availability at each hour, using NAs only.
    observed_count=pm.notna().sum(axis=1)
    qa["hours_all12_pm25_observed"]=int((observed_count==12).sum())
    qa["hours_all12_pm25_missing"]=int((observed_count==0).sum())
    qa["pm25_longest_missing_run_hours"]=int(station_table.longest_missing_run_hours.max())
    qa["rows_lost_if_dropna_all_measurements"]=int(d[NUMERIC+["wd"]].isna().any(axis=1).sum())
    pd.crosstab(d.station, d.timestamp.dt.to_period("M"), values=d["PM2.5"].isna().astype(int), aggfunc="sum").to_csv(tables/"pm25_missing_by_station_month.csv")
    corr, monthly=save_charts(d,fit,pm,figures,config)
    corr.to_csv(tables / "fitting_station_correlation.csv")
    fit[NUMERIC].corr().to_csv(tables / "fitting_measurement_correlation.csv")
    monthly.to_csv(tables / "fitting_monthly_pm25_median.csv",header=["pm25_median"])
    x=fit["PM2.5"].dropna();q1,q3=x.quantile([.25,.75]);fence=float(q3+1.5*(q3-q1))
    upper=corr.to_numpy()[np.triu_indices(len(corr),k=1)]
    eda={"scope":"Fitting block only, 2013-03-01 through 2014-02-28; full archive used for structural and availability audits only",
         "fit_station_hours":len(fit),"fit_pm25_observed":len(x),"fit_pm25_missing":int(fit["PM2.5"].isna().sum()),
         "pm25":{k:float(v) for k,v in x.describe(percentiles=[.25,.5,.75,.9,.95,.99]).items()},
         "iqr_upper_fence":fence,"iqr_upper_count":int((x>fence).sum()),"iqr_upper_percent":float((x>fence).mean()*100),
         "station_correlation_min":float(upper.min()),"station_correlation_median":float(np.median(upper)),"station_correlation_max":float(upper.max()),
         "pm25_wind_pearson":float(fit[["PM2.5","WSPM"]].corr().iloc[0,1]),
         "pm25_pm10_pearson":float(fit[["PM2.5","PM10"]].corr().iloc[0,1]),
         "pm25_greater_than_pm10_paired_count":int((fit["PM2.5"]>fit.PM10).sum()),
         "pm25_pm10_paired_count":int(fit[["PM2.5","PM10"]].dropna().shape[0]),
         "monthly_medians":{str(k):float(v) for k,v in monthly.items()}}
    write_json(out/"quality_audit.json",qa)
    write_json(out/"eda_summary.json",eda)
    # Persist clean measurements with original NAs. Inputs are imputed only inside the estimator.
    d.to_csv(processed/"clean_hourly_panel.csv.gz",index=False,compression="gzip")
    pm.to_csv(processed/"pm25_hourly_panel.csv.gz",index_label="timestamp",compression="gzip")
    thresholds=fit.groupby("station")["PM2.5"].quantile(config["event_quantile"])
    thresholds.rename("fit_p90_ug_m3").to_csv(artifacts/"fitting_event_thresholds.csv")
    splits=[]
    for name in ["fitting","calibration","selection","test"]:
        idx=pm.index[(pm.index>=config[name][0]) & (pm.index<config[name][1])]
        eligible=pm.index[origin_mask(pm.index,config[name],config)]
        splits.append({"block":name,"start_inclusive":config[name][0],"end_exclusive":config[name][1],
                       "raw_hours":len(idx),"raw_station_hours":len(idx)*12,"eligible_origin_hours":len(eligible),
                       "eligible_origin_station_pairs":len(eligible)*12,"first_origin":str(eligible[0]),"last_origin":str(eligible[-1]),
                       "first_target":str(eligible[0]+pd.Timedelta(hours=6)),"last_target":str(eligible[-1]+pd.Timedelta(hours=6))})
    pd.DataFrame(splits).to_csv(tables/"temporal_splits.csv",index=False)
    triples=list(itertools.combinations(STATIONS,3))
    rng=np.random.default_rng(config["random_seed"])
    picks=sorted(rng.choice(len(triples),size=config["random_triples_count"],replace=False).tolist())
    write_json(artifacts/"candidate_networks.json",{"station_order":STATIONS,"candidate_count":len(triples),"triples":triples,"random_baseline_indices":picks,"random_baseline_triples":[triples[i] for i in picks]})
    # One deterministic plumbing check only. This is not network selection or evaluation.
    selected=STATIONS[:3]; target="Dongsi"  # Target is deliberately inactive.
    X,values,flags,calendar=make_features(pm,selected,config)
    y=pm[target].shift(-config["horizon_hours"])
    train=origin_mask(pm.index,config["fitting"],config)&y.notna()
    cal=origin_mask(pm.index,config["calibration"],config)
    check_idx=pm.index[cal][:48]
    model=make_pipeline(values,flags,calendar,alpha=config["smoke_alpha"])
    model.fit(X.loc[train],y.loc[train])
    transformed=model.named_steps["preprocess"].transform(X.loc[train])
    value_pipe=model.named_steps["preprocess"].named_transformers_["values"]
    pd.DataFrame({"feature":values,"training_missing_count":X.loc[train,values].isna().sum().to_numpy(),
                  "training_median":value_pipe.named_steps["median"].statistics_,
                  "mean_after_imputation":value_pipe.named_steps["scale"].mean_,
                  "scale_after_imputation":value_pipe.named_steps["scale"].scale_}).to_csv(tables/"smoke_preprocessing_parameters.csv",index=False)
    pred=model.predict(X.loc[check_idx])
    artifact_path=artifacts/"smoke_pipeline.joblib"
    joblib.dump({"pipeline":model,"selected_stations":selected,"target_station":target,"config":config},artifact_path)
    restored=joblib.load(artifact_path)["pipeline"].predict(X.loc[check_idx])
    checks={}
    checks["complete_hourly_grid"]=len(d)==12*len(pm) and len(pm)==35064
    checks["unique_station_timestamp"]=not d.duplicated(["station","timestamp"]).any()
    checks["raw_missing_pm25_preserved"]=int(d["PM2.5"].isna().sum())==int(raw["PM2.5"].isna().sum())
    checks["exactly_40_features_for_3_stations"]=X.shape[1]==40
    checks["inactive_target_not_in_predictors"]=not any(target in c for c in X.columns)
    checks["lag24_matches_previous_day"]=X[values[5]].equals(pm[selected[0]].shift(24).rename(values[5]))
    checks["missing_flags_match_nas"]=np.array_equal(X[flags].to_numpy(),X[values].isna().to_numpy())
    checks["median_fitted_on_training_only"]=bool(np.allclose(model.named_steps["preprocess"].named_transformers_["values"].named_steps["median"].statistics_,X.loc[train,values].median().to_numpy()))
    checks["all_transformed_inputs_finite"]=bool(np.isfinite(transformed).all())
    checks["standardized_value_columns_centered"]=bool(np.allclose(transformed[:,:len(values)].mean(axis=0),0,atol=1e-10))
    checks["training_targets_observed"]=bool(y.loc[train].notna().all())
    checks["training_targets_before_calibration"]=bool((pm.index[train]+pd.Timedelta(hours=6)<pd.Timestamp(config["calibration"][0])).all())
    checks["predictions_finite"]=bool(np.isfinite(pred).all())
    checks["saved_model_predictions_identical"]=bool(np.array_equal(pred,restored))
    checks["test_not_fitted_or_scored"]=bool(pm.index[train].max()<pd.Timestamp(config["test"][0]) and check_idx.max()<pd.Timestamp(config["selection"][0]))
    for name in ["fitting","calibration","selection","test"]:
        idx=pm.index[origin_mask(pm.index,config[name],config)]
        checks[f"{name}_targets_stay_in_block"]=bool(((idx+pd.Timedelta(hours=6))<pd.Timestamp(config[name][1])).all())
    if not all(checks.values()):raise AssertionError(checks)
    pd.DataFrame({"forecast_origin":check_idx,"target_time":check_idx+pd.Timedelta(hours=6),"predicted_pm25":pred}).to_csv(artifacts/"smoke_predictions_48_calibration_hours.csv",index=False)
    validation={"all_passed":all(checks.values()),"check_count":len(checks),"checks":checks,"smoke_selected_stations":selected,
                "smoke_target":target,"smoke_alpha":config["smoke_alpha"],"training_rows":int(train.sum()),
                "training_missing_target_rows_excluded":int(origin_mask(pm.index,config["fitting"],config).sum()-train.sum()),
                "features":X.shape[1],"transformed_shape":list(transformed.shape),"calibration_predictions_checked":len(pred),
                "missing_predictor_cells_imputed_in_smoke_training":int(X.loc[train,values].isna().sum().sum()),
                "total_numeric_predictor_cells_in_smoke_training":int(train.sum()*len(values)),
                "model_sha256":hashlib.sha256(artifact_path.read_bytes()).hexdigest(),
                "scope":"One unscored smoke model. No hyperparameter tuning, 220-network search, warning calibration, final test scoring, or bootstrap performed."}
    write_json(out/"validation_results.json",validation)
    packages={p:metadata.version(p) for p in ["numpy","pandas","scipy","scikit-learn","matplotlib","seaborn","joblib"]}
    env={"python":platform.python_version(),"python_executable":sys.executable,"platform":platform.platform(),
         "virtual_environment_active":sys.prefix!=sys.base_prefix,"packages":packages,"gpu_required":False}
    write_json(out/"environment.json",env)
    print(json.dumps({"rows":len(d),"stations":len(STATIONS),"pm25_missing":qa["missing_pm25"],"checks_passed":len(checks),
                      "smoke_training_rows":int(train.sum()),"output":str(out)},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True,help="Full UCI ZIP, inner PRSA ZIP, or directory of 12 PRSA CSVs")
    parser.add_argument("--output",type=Path,default=ROOT/"outputs")
    args=parser.parse_args()
    config_global=json.loads((ROOT/"config.json").read_text(encoding="utf-8"))
    run(args.input,args.output,config_global)

from datetime import datetime
import inspect
import pandas as pd
import numpy as np

import os 
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


from fntk_ivs.data import load_spx_as_dataset
from fntk_ivs.train import rolling_train_predict
from fntk_ivs.ntk import TrainConfig
import inspect

def _rolling_predict_bridge(ds, cfg, horizon, is_call: bool, extra=None):
    """
    Calls rolling_train_predict with the correct option flag name.
    Tries: is_call | option_type | kind ; maps ds/cfg vs dataset/config.
    Filters extra kwargs against the real signature.
    """
    f = rolling_train_predict
    try:
        sig = inspect.signature(f)
        params = set(sig.parameters.keys())
    except Exception:
        params = set()

    # Base kwargs
    ex = dict(extra or {})
    # Honor horizon if the function accepts it
    if "horizon" in params:
        ex["horizon"] = horizon

    # Option flag variant
    if "is_call" in params:
        ex["is_call"] = is_call
    elif "option_type" in params:
        ex["option_type"] = "call" if is_call else "put"
    elif "kind" in params:
        ex["kind"] = "call" if is_call else "put"
    # else: no explicit flag supported → fine

    # Filter extra strictly to signature
    ex = {k: v for k, v in ex.items() if k in params}

    # Dataset/config parameter names
    if {"ds", "cfg"} <= params:
        return f(ds=ds, cfg=cfg, **ex)
    if {"dataset", "config"} <= params:
        return f(dataset=ds, config=cfg, **ex)

    # Fallbacks (positional ds, cfg)
    try:
        return f(ds, cfg, **ex)
    except TypeError:
        try:
            # maybe positional horizon-only
            return f(ds, cfg, horizon, **{k: v for k, v in (extra or {}).items() if k in params})
        except TypeError:
            # last resort: without horizon
            return f(ds, cfg, **{k: v for k, v in (extra or {}).items() if k in params})

def make_grid(m_min=-2.5, m_max=2.5, m_points=41,
              tau_min=1.0, tau_max=280.0, tau_points=40):
    """Create a moneyness–maturity grid."""
    m_grid = np.linspace(m_min, m_max, m_points)
    tau_grid = np.linspace(tau_min, tau_max, tau_points)
    M, T = np.meshgrid(m_grid, tau_grid, indexing="ij")  # shape (m_points, tau_points)
    return m_grid, tau_grid, M, T


def surface_to_df(m_grid, tau_grid, Z):
    """Convert a surface (matrix Z) into a DataFrame with m and tau axes."""
    df = pd.DataFrame(Z, index=np.round(m_grid, 4), columns=np.round(tau_grid, 2))
    df.index.name = "m"
    df.columns.name = "tau_days"
    return df

def _filter_kwargs(callable_obj, kwargs):
    """Garde uniquement les kwargs compatibles avec la signature de callable_obj."""
    try:
        sig = inspect.signature(callable_obj)
        return {k: v for k, v in (kwargs or {}).items() if k in sig.parameters}
    except Exception:
        return {}

def _build_train_config(train_cfg: dict):
    """Construit TrainConfig en ne passant que les args supportés (fallback: sans args)."""
    try:
        init = getattr(TrainConfig, "__init__", None)
        if init is not None:
            filtered = _filter_kwargs(init, train_cfg or {})
            return TrainConfig(**filtered)
        # Si pas d'__init__ explicite
        return TrainConfig()
    except Exception:
        # Dernier recours: essayer sans argument
        return TrainConfig()

def _call_rolling(ds, cfg, is_call: bool, extra_kwargs: dict):
    """
    Appelle rolling_train_predict en s’adaptant aux noms de paramètres possibles
    ('call' / 'is_call' / 'option_type' / 'kind', 'ds' vs 'dataset', 'cfg' vs 'config', etc.).
    """
    f = rolling_train_predict
    try:
        sig = inspect.signature(f)
        params = set(sig.parameters.keys())
    except Exception:
        params = set()

    # Mapper le type d’option vers le nom attendu
    call_kwargs = {}
    if "call" in params:
        call_kwargs["call"] = bool(is_call)
    elif "is_call" in params:
        call_kwargs["is_call"] = bool(is_call)
    elif "option_type" in params:
        call_kwargs["option_type"] = "call" if is_call else "put"
    elif "kind" in params:
        call_kwargs["kind"] = "call" if is_call else "put"

    # Arguments additionnels (bornes de dates, etc.) filtrés
    extra_filtered = _filter_kwargs(f, extra_kwargs or {})

    # Essayer différentes variantes de noms pour ds/cfg
    if {"ds", "cfg"} <= params:
        return f(ds=ds, cfg=cfg, **call_kwargs, **extra_filtered)
    if {"dataset", "config"} <= params:
        return f(dataset=ds, config=cfg, **call_kwargs, **extra_filtered)
    if {"data", "config"} <= params:
        return f(data=ds, config=cfg, **call_kwargs, **extra_filtered)
    # Par défaut: positionnels
    return f(ds, cfg, **call_kwargs, **extra_filtered)

def main(
    out: str = "ivs_export.xlsx",
    # Fenêtre/entraînement (adapter selon ton projet ; tout est filtré automatiquement)
    window: int = 50,
    horizon: int = 1, 
    data_path_: str | None = None,
    # Grille moneyness/maturité
    m_min: float = -2.5,
    m_max: float = 2.5,
    m_points: int = 41,
    tau_min: float = 1.0,
    tau_max: float = 280.0,
    tau_points: int = 40,
    # Bornes temporelles optionnelles (YYYY-MM-DD)
    start_date: str | None = None,
    end_date: str | None = None,
    # Configs avancées passées au TrainConfig et à rolling_train_predict
    train_cfg: dict | None = None,
    rolling_kwargs: dict | None = None,
):
    """
    Exporte des surfaces IV (observées & prédites) dans un Excel, en s’adaptant
    aux signatures réelles de TrainConfig et rolling_train_predict.
    """

    # 1) Grille
    m_grid, tau_grid, M, T = make_grid(
        m_min=m_min, m_max=m_max, m_points=m_points,
        tau_min=tau_min, tau_max=tau_max, tau_points=tau_points
    )

    # 2) Données
    ds = load_spx_as_dataset(data_path_)

    # Déterminer les dates disponibles
    days = getattr(ds, "dates", getattr(ds, "days", []))
    if start_date:
        start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
    else:
        start_dt = min(days) if days else None
    if end_date:
        end_dt = datetime.strptime(end_date, "%Y-%m-%d").date()
    else:
        end_dt = max(days) if days else None

    # 3) Config d’entraînement (filtrée dynamiquement)
    merged_train_cfg = {"window": window, **(train_cfg or {})}
    cfg = _build_train_config(merged_train_cfg)

    # 4) Entraînement rolling + prédictions (appel robuste)
    extra = {**(rolling_kwargs or {})}
    if start_dt is not None:
        extra.setdefault("start_date", start_dt)
    if end_dt is not None:
        extra.setdefault("end_date", end_dt)

    # preds_call = rolling_train_predict(ds, cfg, horizon=horizon, call=True,  **extra)
    # preds_put  = rolling_train_predict(ds, cfg, horizon=horizon, call=False, **extra)
    preds_call = _rolling_predict_bridge(ds, cfg, horizon=horizon, is_call=True,  extra=extra)
    preds_put  = _rolling_predict_bridge(ds, cfg, horizon=horizon, is_call=False, extra=extra)
    # preds_call = _rolling_predict_bridge(ds, cfg, horizon=horizon, is_call=True,  **extra)
    # preds_put  = _rolling_predict_bridge(ds, cfg, horizon=horizon, is_call=False, **extra)


    # 5) Export Excel
    with pd.ExcelWriter(out) as writer:
        # Feuille SUMMARY (si possible)
        summary_rows = []
        iterable_days = sorted(days) if days else []
        for d in iterable_days:
            if (start_dt and d < start_dt) or (end_dt and d > end_dt):
                continue
            ok_call = int(d in getattr(ds, "call_coeffs", {}))
            ok_put  = int(d in getattr(ds, "put_coeffs", {}))
            summary_rows.append(dict(date=d.isoformat(), has_call=ok_call, has_put=ok_put))

        if summary_rows:
            pd.DataFrame(summary_rows).to_excel(writer, sheet_name="SUMMARY", index=False)
        else:
            pd.DataFrame([{"info": "No dates available in selected range"}]).to_excel(
                writer, sheet_name="SUMMARY", index=False
            )

        # Surfaces observées/prédites
        for d in iterable_days:
            if (start_dt and d < start_dt) or (end_dt and d > end_dt):
                continue
            date_str = d.strftime("%Y%m%d")

            # CALL
            call_coeffs = getattr(ds, "call_coeffs", {})
            if d in (preds_call or {}) and d in call_coeffs:
                coeff_pred = preds_call[d]
                coeff_obs  = call_coeffs[d]
                Z_pred = ds.basis.reconstruct(M.ravel(), T.ravel(), coeff_pred).reshape(M.shape)
                Z_obs  = ds.basis.reconstruct(M.ravel(), T.ravel(), coeff_obs ).reshape(M.shape)
                surface_to_df(m_grid, tau_grid, Z_pred).to_excel(writer, sheet_name=f"{date_str}_CALL_PRED")
                surface_to_df(m_grid, tau_grid, Z_obs ).to_excel(writer, sheet_name=f"{date_str}_CALL_OBS")

            # PUT
            put_coeffs = getattr(ds, "put_coeffs", {})
            if d in (preds_put or {}) and d in put_coeffs:
                coeff_pred = preds_put[d]
                coeff_obs  = put_coeffs[d]
                Z_pred = ds.basis.reconstruct(M.ravel(), T.ravel(), coeff_pred).reshape(M.shape)
                Z_obs  = ds.basis.reconstruct(M.ravel(), T.ravel(), coeff_obs ).reshape(M.shape)
                surface_to_df(m_grid, tau_grid, Z_pred).to_excel(writer, sheet_name=f"{date_str}_PUT_PRED")
                surface_to_df(m_grid, tau_grid, Z_obs ).to_excel(writer, sheet_name=f"{date_str}_PUT_OBS")

    print(f"Exported Excel to: {out}")


if __name__ == "__main__":
    # 👉 Modifie simplement les valeurs ci-dessous :
    main(
        out="ivs_export.xlsx",
        data_path_ = "data/SPX.data", 
        window=50,
        horizon=1,
        m_min=-2.5, m_max=2.5, m_points=41,
        tau_min=1.0, tau_max=280.0, tau_points=40,
        start_date="2018-01-01",   # ex: "2018-01-01"
        end_date="2020-12-31",     # ex: "2020-12-31"
        # Paramètres supplémentaires pour TrainConfig (facultatifs)
        train_cfg={
            # "lambda_reg": 1e-4, "lr": 0.01, ...
        },
        # Paramètres supplémentaires passés à rolling_train_predict (facultatifs)
        rolling_kwargs={
            # "stride": 1, "horizon": 1, ...
        },
    )

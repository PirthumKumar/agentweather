"""Explainability: SHAP (global) and LIME (local) for the Random Forest of every target.
 
Stored in the Feature Store table `explainability`, which the dashboard plots.
"""
from __future__ import annotations
 
import logging
 
import numpy as np
import pandas as pd
 
from .. import config as C
from ..features.engineering import FEATURE_COLS
from ..models.base import train_origins
 
log = logging.getLogger(__name__)
 
 
def explain_models(store, df, train_end, origins, rf_models: dict, now) -> None:
    import shap
    from lime.lime_tabular import LimeTabularExplainer
 
    rows = []
    for metric, m in rf_models.items():
        tr = train_origins(df, metric, train_end)
        Xtr = tr[FEATURE_COLS].fillna(m.medians)
        Xv = df.loc[origins, FEATURE_COLS].fillna(m.medians)
        # ---- SHAP: mean |SHAP value| over validation rows (TreeExplainer is exact for forests)
        sample = Xv.sample(min(150, len(Xv)), random_state=C.SEED)
        sv = shap.TreeExplainer(m.model).shap_values(sample.values)
        imp = pd.Series(np.abs(np.asarray(sv)).mean(axis=0), index=FEATURE_COLS).nlargest(15)
        for f, v in imp.items():
            rows.append({"explain_id": f"{now:%Y%m%dT%H%M%S}_{metric}_shap_{f}", "trained_at": now,
                         "metric_name": metric, "method": "shap", "feature_name": f, "weight": float(v)})
        # ---- LIME: explain the newest validation forecast
        lime = LimeTabularExplainer(Xtr.values, feature_names=FEATURE_COLS, mode="regression",
                                    random_state=C.SEED, discretize_continuous=True)
        exp = lime.explain_instance(Xv.values[-1], m.model.predict, num_features=10)
        for f, w in exp.as_list():
            rows.append({"explain_id": f"{now:%Y%m%dT%H%M%S}_{metric}_lime_{f}", "trained_at": now,
                         "metric_name": metric, "method": "lime", "feature_name": f, "weight": float(w)})
    store.append(C.FG_EXPLAIN, pd.DataFrame(rows))
    log.info("Stored %d explanation rows", len(rows))

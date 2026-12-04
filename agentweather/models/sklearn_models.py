"""Classical ML family: Ridge regression and Random Forest on the engineered features."""
from __future__ import annotations
 
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
 
from .. import config as C
from ..features.engineering import FEATURE_COLS
from .base import BaseModel, clip_pred, train_origins
 
 
class _SkModel(BaseModel):
    family = "classical_ml"
 
    def _make(self):
        raise NotImplementedError
 
    def fit(self, df, train_end):
        tr = train_origins(df, self.metric, train_end)
        self.medians = tr[FEATURE_COLS].median()
        self.model = self._make().fit(tr[FEATURE_COLS].values, tr[f"target_{self.metric}"].values)
        return self
 
    def predict_origins(self, df, origins):
        X = df.loc[origins, FEATURE_COLS].fillna(self.medians)
        return pd.Series(clip_pred(self.metric, self.model.predict(X.values)), index=origins, name=self.metric)
 
 
class RidgeModel(_SkModel):
    name = "ridge"
 
    def _make(self):
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12)))
 
 
class RandomForestModel(_SkModel):
    name = "random_forest"
 
    def _make(self):
        return RandomForestRegressor(n_estimators=150, min_samples_leaf=5, max_features=0.5,
                                     max_depth=16, n_jobs=-1, random_state=C.SEED)

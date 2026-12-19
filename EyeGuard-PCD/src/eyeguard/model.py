"""Tahap 5: klasifikasi status mata dengan SVM RBF + grid search C dan gamma."""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from .config import SEED

PARAM_GRID = {"svm__C": [1, 10, 100], "svm__gamma": ["scale", 1e-3, 1e-2]}


def build_svm():
    return Pipeline([("scaler", StandardScaler()),
                     ("svm", SVC(kernel="rbf", random_state=SEED))])


def fit_svm(X, y, cv=3, n_jobs=-1, grid=PARAM_GRID):
    gs = GridSearchCV(build_svm(), grid, cv=StratifiedKFold(cv, shuffle=True, random_state=SEED),
                      scoring="f1", n_jobs=n_jobs, refit=True)
    gs.fit(X, y)
    return gs.best_estimator_, gs.best_params_

import logging
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from src.config.settings import COST_FALSE_POSITIVE, COST_FALSE_NEGATIVE

logger = logging.getLogger(__name__)


def cost_analysis(y_true, y_proba, thresholds=None) -> pd.DataFrame:
    if thresholds is None:
        thresholds = np.arange(0.1, 0.91, 0.05)

    rows = []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        cost_fp = int(fp) * COST_FALSE_POSITIVE
        cost_fn = int(fn) * COST_FALSE_NEGATIVE
        rows.append({
            "threshold":  round(float(t), 2),
            "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
            "cost_FP":    cost_fp,
            "cost_FN":    cost_fn,
            "total_cost": cost_fp + cost_fn,
        })

    df = pd.DataFrame(rows)
    best = df.loc[df["total_cost"].idxmin()]
    logger.info(
        "Threshold ótimo: %.2f | FP=%d | FN=%d | custo total: R$%d",
        best["threshold"], best["FP"], best["FN"], best["total_cost"],
    )
    return df


def compare_models(results: dict) -> pd.DataFrame:
    rows = [{"model": name, **data["metrics"]} for name, data in results.items()]
    df = pd.DataFrame(rows).set_index("model").sort_values("roc_auc", ascending=False)
    logger.info("Comparação de modelos:\n%s", df.to_string())
    return df
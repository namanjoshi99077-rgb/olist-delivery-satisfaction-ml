"""
Olist E-Commerce: Delivery Time and Customer Satisfaction
MITS SIP 2026 | Project 4 | Streamlit demo

Folder layout:
    project/
      app.py
      data/   <- the nine Kaggle CSV files

Install and run:
    pip install streamlit pandas numpy scikit-learn
    streamlit run app.py
"""

import math
import warnings
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import OrdinalEncoder

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Olist Delivery & Satisfaction", page_icon="📦", layout="wide")

_here = Path(__file__).resolve().parent
DATA_DIR = _here / "data" if (_here / "data").exists() else Path("data")

FILES = {
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "translation": "product_category_name_translation.csv",
}

REGION = {
    **dict.fromkeys(["AC", "AM", "AP", "PA", "RO", "RR", "TO"], "North"),
    **dict.fromkeys(["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"], "Northeast"),
    **dict.fromkeys(["DF", "GO", "MT", "MS"], "Center-West"),
    **dict.fromkeys(["ES", "MG", "RJ", "SP"], "Southeast"),
    **dict.fromkeys(["PR", "RS", "SC"], "South"),
}

NUMERIC_FEATURES = [
    "item_count", "n_sellers", "total_price", "total_freight", "freight_ratio",
    "total_weight_g", "total_volume_cm3", "customer_seller_distance_km",
    "promised_delivery_days", "purchase_hour", "purchase_dayofweek",
    "purchase_month", "purchase_is_weekend", "payment_installments",
    "seller_hist_n", "seller_hist_avg_days", "seller_hist_late_rate", "seller_hist_poor_rate",
]
CATEGORICAL_FEATURES = ["product_category", "payment_type", "seller_state", "customer_state"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_NOTES = pd.DataFrame(
    [
        ("item_count, n_sellers", "More items and more sellers mean more packages to consolidate and ship."),
        ("total_price, total_freight, freight_ratio", "Freight is quoted at checkout and reflects size, weight and distance."),
        ("total_weight_g, total_volume_cm3", "Heavy or bulky goods go through slower carrier services."),
        ("customer_seller_distance_km", "Haversine distance between seller and customer zip-prefix centres; longer routes take longer."),
        ("promised_delivery_days", "The estimated delivery date is shown at checkout, so the promised window is known at purchase."),
        ("purchase_hour / dayofweek / month / is_weekend", "Weekend, evening and peak-season orders are handled differently (for example Black Friday)."),
        ("payment_installments, payment_type", "Chosen at checkout. Boleto payments need to clear before shipping."),
        ("product_category, seller_state, customer_state", "Category and region drive handling time and carrier coverage."),
        ("seller_hist_*", "Seller track record (past delivery days, late rate, poor-review rate), computed only from orders whose outcome was already known on the purchase date."),
    ],
    columns=["Feature(s)", "Why it is useful"],
)

EXCLUDED_NOTES = pd.DataFrame(
    [
        ("order_approved_at", "Approval comes after purchase."),
        ("order_delivered_carrier_date", "Known only when the seller hands the parcel to the carrier."),
        ("order_delivered_customer_date, delivery_days", "This is the Target A label itself."),
        ("review_score, review comment, review dates", "This is the Target B label. It exists only after delivery."),
        ("order_status", "The final status is not known at purchase time."),
        ("shipping_limit_date", "Set by the platform after the order is processed."),
    ],
    columns=["Excluded field", "Why it was excluded"],
)


# --------------------------------------------------------------------------------------
# Data loading and integration
# --------------------------------------------------------------------------------------
def read_csv(key):
    path = DATA_DIR / FILES[key]
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path, encoding="utf-8-sig")


def to_dt(df, cols):
    for c in cols:
        df[c] = pd.to_datetime(df[c], errors="coerce").astype("datetime64[ns]")
    return df


@st.cache_data(show_spinner="Joining the nine tables ...")
def load_and_prepare_data():
    raw = {k: read_csv(k) for k in FILES}
    orders, items, payments, reviews = raw["orders"], raw["items"], raw["payments"], raw["reviews"]
    customers, sellers, products = raw["customers"].copy(), raw["sellers"].copy(), raw["products"]
    geo, translation = raw["geolocation"], raw["translation"]
    translation.columns = [c.strip("\ufeff") for c in translation.columns]

    n_orders = len(orders)
    join_checks = []

    def check(name, before, after, expect_same=True):
        ok = (before == after) if expect_same else True
        join_checks.append({"Join step": name, "Rows before": before, "Rows after": after,
                            "Rows preserved": "✅" if ok else "❌"})

    # --- geolocation: many rows per zip prefix -> one centre point per prefix --------------
    geo = geo.copy()
    geo["zip"] = geo["geolocation_zip_code_prefix"].astype(str).str.zfill(5)
    geo_small = geo.groupby("zip", as_index=False).agg(lat=("geolocation_lat", "median"),
                                                      lng=("geolocation_lng", "median"))
    customers["zip"] = customers["customer_zip_code_prefix"].astype(str).str.zfill(5)
    sellers["zip"] = sellers["seller_zip_code_prefix"].astype(str).str.zfill(5)
    n = len(customers)
    customers = customers.merge(geo_small.rename(columns={"lat": "customer_lat", "lng": "customer_lng"}),
                                on="zip", how="left")
    check("customers + geolocation (1 row per zip prefix)", n, len(customers))
    n = len(sellers)
    sellers = sellers.merge(geo_small.rename(columns={"lat": "seller_lat", "lng": "seller_lng"}),
                            on="zip", how="left")
    check("sellers + geolocation (1 row per zip prefix)", n, len(sellers))

    # --- items + products + translation + sellers ------------------------------------------
    item_detail = items.copy()
    n = len(item_detail)
    item_detail = item_detail.merge(
        products[["product_id", "product_category_name", "product_weight_g",
                  "product_length_cm", "product_height_cm", "product_width_cm"]],
        on="product_id", how="left")
    check("order_items + products", n, len(item_detail))
    item_detail = item_detail.merge(translation, on="product_category_name", how="left")
    check("order_items + category translation", n, len(item_detail))
    item_detail = item_detail.merge(
        sellers[["seller_id", "seller_state", "seller_lat", "seller_lng"]], on="seller_id", how="left")
    check("order_items + sellers", n, len(item_detail))
    item_detail["category"] = (item_detail["product_category_name_english"]
                               .fillna(item_detail["product_category_name"]).fillna("unknown"))
    item_detail["volume"] = (item_detail["product_length_cm"] * item_detail["product_height_cm"]
                             * item_detail["product_width_cm"])

    # --- collapse items to one row per order -------------------------------------------------
    item_agg = item_detail.groupby("order_id").agg(
        item_count=("order_item_id", "count"),
        n_sellers=("seller_id", "nunique"),
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        total_weight_g=("product_weight_g", "sum"),
        total_volume_cm3=("volume", "sum"),
    ).reset_index()
    main_item = (item_detail.sort_values(["order_id", "price"], ascending=[True, False])
                 .drop_duplicates("order_id")
                 [["order_id", "seller_id", "seller_state", "seller_lat", "seller_lng", "category"]]
                 .rename(columns={"seller_id": "main_seller_id", "category": "product_category"}))

    # --- payments: one row per order -----------------------------------------------------
    pay_agg = payments.groupby("order_id").agg(payment_installments=("payment_installments", "max")).reset_index()
    pay_main = (payments.sort_values(["order_id", "payment_value"], ascending=[True, False])
                .drop_duplicates("order_id")[["order_id", "payment_type"]])

    # --- reviews: keep the most recent review per order ----------------------------------------
    reviews = to_dt(reviews.copy(), ["review_creation_date", "review_answer_timestamp"])
    reviews_per_order = reviews.groupby("order_id").size()
    review_one = (reviews.sort_values(["review_creation_date", "review_answer_timestamp"])
                  .drop_duplicates("order_id", keep="last")
                  [["order_id", "review_score", "review_creation_date"]])

    # --- build the one-row-per-order table ----------------------------------------------------
    data = orders.copy()
    for name, right, cols in [
        ("orders + customers", customers, ["customer_id", "customer_state", "customer_lat", "customer_lng"]),
        ("orders + item aggregate", item_agg, None),
        ("orders + main item / seller", main_item, None),
        ("orders + payment aggregate", pay_agg, None),
        ("orders + main payment type", pay_main, None),
        ("orders + latest review", review_one, None),
    ]:
        before = len(data)
        right = right[cols] if cols else right
        key = "customer_id" if cols else "order_id"
        data = data.merge(right, on=key, how="left")
        check(name, before, len(data))

    # --- dates and labels ---------------------------------------------------------------------
    data = to_dt(data, ["order_purchase_timestamp", "order_estimated_delivery_date",
                        "order_delivered_customer_date"])
    delivered_ok = (data["order_status"] == "delivered") & data["order_delivered_customer_date"].notna()
    raw_days = (data["order_delivered_customer_date"] - data["order_purchase_timestamp"]).dt.total_seconds() / 86400
    data["delivery_days"] = raw_days.where(delivered_ok & (raw_days >= 0))
    data["promised_delivery_days"] = (
        data["order_estimated_delivery_date"] - data["order_purchase_timestamp"]).dt.total_seconds() / 86400
    data["days_late"] = ((data["order_delivered_customer_date"] - data["order_estimated_delivery_date"])
                         .dt.total_seconds() / 86400).where(data["delivery_days"].notna())
    data["is_late"] = (data["days_late"] > 0).astype(float).where(data["delivery_days"].notna())
    data["poor_review"] = (data["review_score"] <= 2).astype(float).where(data["review_score"].notna())

    # --- features known at purchase time ----------------------------------------------------------
    la1, lo1 = np.radians(data["customer_lat"]), np.radians(data["customer_lng"])
    la2, lo2 = np.radians(data["seller_lat"]), np.radians(data["seller_lng"])
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    data["customer_seller_distance_km"] = 6371 * 2 * np.arcsin(np.sqrt(a.clip(0, 1)))
    ts = data["order_purchase_timestamp"]
    data["purchase_hour"] = ts.dt.hour
    data["purchase_dayofweek"] = ts.dt.dayofweek
    data["purchase_month"] = ts.dt.month
    data["purchase_is_weekend"] = ts.dt.dayofweek.isin([5, 6]).astype(float)
    data["freight_ratio"] = (data["total_freight"] / data["total_price"]).replace([np.inf, -np.inf], np.nan)
    data["region"] = data["customer_state"].map(REGION).fillna("Unknown")
    for c in CATEGORICAL_FEATURES:
        data[c] = data[c].fillna("unknown")
    data = add_seller_history(data)
    data = data.sort_values("order_purchase_timestamp").reset_index(drop=True)

    # --- data-quality log ---------------------------------------------------------------------
    status = data["order_status"]
    delivered_status = status == "delivered"
    quality = pd.DataFrame([
        ("Order not delivered (shipped, processing, invoiced, ...)",
         int((~delivered_status & ~status.isin(["canceled", "unavailable"])).sum()),
         "Kept in the table, but excluded from delivery-time modelling and the delivery analysis. They have no arrival date yet."),
        ("Cancelled or unavailable orders", int(status.isin(["canceled", "unavailable"]).sum()),
         "Excluded from both targets. They never reach the customer, so a delivery time does not exist."),
        ("Status 'delivered' but delivery date missing", int((delivered_status & data["order_delivered_customer_date"].isna()).sum()),
         "Excluded from Target A (no label)."),
        ("Delivery date earlier than purchase date", int((delivered_ok & (raw_days < 0)).sum()),
         "Treated as a data error and excluded."),
        ("Delivered orders without a review", int((data["delivery_days"].notna() & data["review_score"].isna()).sum()),
         "NOT treated as good reviews. Excluded from Target B and discussed as selection bias."),
        ("Orders with more than one review", int((reviews_per_order > 1).sum()),
         "Kept the most recent review (final opinion), so there is one label per order."),
        ("Orders with items from more than one seller", int((data["n_sellers"] > 1).sum()),
         "The seller of the highest-priced item is the 'main seller' for distance and seller history."),
        ("Orders with no item rows", int(data["item_count"].isna().sum()),
         "Item features are missing, and these are almost all cancelled or unavailable orders."),
        ("Items with no product category", int(item_detail["product_category_name"].isna().sum()),
         "Category set to 'unknown'."),
        ("Orders where distance could not be computed", int(data["customer_seller_distance_km"].isna().sum()),
         "Zip prefix not found in geolocation. Median imputation inside the model pipeline."),
        ("Delivered orders that arrived after the promised date", int((data["is_late"] == 1).sum()),
         "Used to define 'late' in the relationship analysis."),
    ], columns=["Issue", "Orders / rows affected", "Decision"])

    table_sizes = pd.DataFrame({
        "Table": list(raw.keys()),
        "Rows": [len(v) for v in raw.values()],
        "Grain": ["1 per order", "1 per order item", "1 per payment", "1 per review", "1 per customer id",
                  "1 per seller", "1 per product", "many per zip prefix (reduced to 1)", "1 per category"],
    })
    info = {
        "join_checks": pd.DataFrame(join_checks),
        "quality": quality,
        "table_sizes": table_sizes,
        "n_orders_raw": n_orders,
    }
    return data, info


def add_seller_history(data):
    """Seller track record using only what was already known on each purchase date."""
    base = (data[["order_id", "main_seller_id", "order_purchase_timestamp"]]
            .dropna().sort_values("order_purchase_timestamp"))

    ev = (data.loc[data["delivery_days"].notna(),
                   ["main_seller_id", "order_delivered_customer_date", "delivery_days", "is_late"]]
          .dropna().sort_values("order_delivered_customer_date"))
    g = ev.groupby("main_seller_id")
    ev["h_n"] = g.cumcount() + 1
    ev["h_days"] = g["delivery_days"].cumsum()
    ev["h_late"] = g["is_late"].cumsum()
    out = pd.merge_asof(base, ev[["main_seller_id", "order_delivered_customer_date", "h_n", "h_days", "h_late"]],
                        left_on="order_purchase_timestamp", right_on="order_delivered_customer_date",
                        by="main_seller_id", allow_exact_matches=False)

    rv = (data.loc[data["poor_review"].notna(), ["main_seller_id", "review_creation_date", "poor_review"]]
          .dropna().sort_values("review_creation_date"))
    g2 = rv.groupby("main_seller_id")
    rv["p_n"] = g2.cumcount() + 1
    rv["p_sum"] = g2["poor_review"].cumsum()
    out2 = pd.merge_asof(base, rv[["main_seller_id", "review_creation_date", "p_n", "p_sum"]],
                         left_on="order_purchase_timestamp", right_on="review_creation_date",
                         by="main_seller_id", allow_exact_matches=False)

    hist = pd.DataFrame({"order_id": out["order_id"].values})
    n = out["h_n"].fillna(0).values
    hist["seller_hist_n"] = n
    ok = n >= 3
    hist["seller_hist_avg_days"] = np.where(ok, out["h_days"].values / np.maximum(n, 1), np.nan)
    hist["seller_hist_late_rate"] = np.where(ok, out["h_late"].values / np.maximum(n, 1), np.nan)
    pn = out2["p_n"].fillna(0).values
    hist["seller_hist_poor_rate"] = np.where(pn >= 3, out2["p_sum"].values / np.maximum(pn, 1), np.nan)
    data = data.merge(hist, on="order_id", how="left")
    data["seller_hist_n"] = data["seller_hist_n"].fillna(0)
    return data


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
def split3(frame):
    """Chronological 60 / 20 / 20: train, validation (tuning), test (touched once)."""
    frame = frame.sort_values("order_purchase_timestamp")
    n = len(frame)
    i1, i2 = int(n * 0.6), int(n * 0.8)
    return frame.iloc[:i1], frame.iloc[i1:i2], frame.iloc[i2:]


def make_prep():
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL_FEATURES),
    ])


def reg_metrics(y, p):
    return {"MAE (days)": mean_absolute_error(y, p),
            "RMSE (days)": float(np.sqrt(mean_squared_error(y, p))),
            "R²": r2_score(y, p),
            "Within ±3 days": float(np.mean(np.abs(np.asarray(y) - np.asarray(p)) <= 3))}


def best_f1_threshold(y, proba):
    p, r, t = precision_recall_curve(y, proba)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-9)
    return float(t[int(np.argmax(f1))])


def clf_metrics(y, proba, thr):
    pred = (proba >= thr).astype(int)
    return {"PR-AUC": average_precision_score(y, proba), "ROC-AUC": roc_auc_score(y, proba),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0),
            "Balanced acc.": balanced_accuracy_score(y, pred),
            "Accuracy": accuracy_score(y, pred)}


@st.cache_resource(show_spinner="Training and tuning models (this can take a few minutes) ...")
def train_all(_data):
    out = {}
    base = _data[_data["delivery_days"].notna() & _data["order_purchase_timestamp"].notna()]

    # ---------------- Target A: delivery days (regression) ----------------
    tr, va, te = split3(base)
    prep = make_prep().fit(tr[FEATURES])
    Xtr, Xva, Xte = (prep.transform(d[FEATURES]) for d in (tr, va, te))
    ytr, yva, yte = tr["delivery_days"].values, va["delivery_days"].values, te["delivery_days"].values

    grids = {
        "Random Forest": (lambda **k: RandomForestRegressor(n_estimators=120, max_samples=0.6, n_jobs=-1, random_state=42, **k),
                          [{"max_depth": 10, "min_samples_leaf": 20}, {"max_depth": 16, "min_samples_leaf": 10}]),
        "Gradient Boosting": (lambda **k: HistGradientBoostingRegressor(random_state=42, **k),
                              [{"learning_rate": 0.05, "max_iter": 250, "max_leaf_nodes": 15},
                               {"learning_rate": 0.1, "max_iter": 200, "max_leaf_nodes": 31}]),
    }
    tuning, fitted = [], {}
    for name, (mk, grid) in grids.items():
        best = None
        for params in grid:
            m = mk(**params).fit(Xtr, ytr)
            s = mean_absolute_error(yva, m.predict(Xva))
            tuning.append({"Model": name, "Parameters": str(params), "Validation MAE": s})
            if best is None or s < best[0]:
                best = (s, m, params)
        fitted[name] = best[1]

    med = float(np.median(ytr))
    rows = [{"Model": "Baseline: train median", **reg_metrics(yte, np.full(len(yte), med))},
            {"Model": "Baseline: promised delivery date", **reg_metrics(yte, te["promised_delivery_days"].values)}]
    preds = {}
    for name, m in fitted.items():
        preds[name] = m.predict(Xte)
        rows.append({"Model": name, **reg_metrics(yte, preds[name])})
    metrics = pd.DataFrame(rows)
    best_name = min(fitted, key=lambda k: mean_absolute_error(yva, fitted[k].predict(Xva)))
    samp = np.random.RandomState(0).choice(len(yte), size=min(2500, len(yte)), replace=False)
    imp_idx = samp[:3000]
    imp = permutation_importance(fitted[best_name], Xte[imp_idx], yte[imp_idx],
                                 scoring="neg_mean_absolute_error", n_repeats=3, random_state=0)
    out["reg"] = {
        "prep": prep, "model": fitted[best_name], "best": best_name,
        "tuning": pd.DataFrame(tuning), "metrics": metrics,
        "split": (len(tr), len(va), len(te), tr["order_purchase_timestamp"].min(), te["order_purchase_timestamp"].max()),
        "scatter": pd.DataFrame({"Actual days": yte[samp], "Predicted days": preds[best_name][samp]}),
        "importance": pd.Series(imp.importances_mean, index=FEATURES).sort_values(ascending=False),
    }

    # ---------------- Target B: poor review (classification) ----------------
    cb = base[base["poor_review"].notna()]
    tr, va, te = split3(cb)
    prep = make_prep().fit(tr[FEATURES])
    Xtr, Xva, Xte = (prep.transform(d[FEATURES]) for d in (tr, va, te))
    ytr, yva, yte = (d["poor_review"].astype(int).values for d in (tr, va, te))

    grids = {
        "Random Forest": (lambda **k: RandomForestClassifier(n_estimators=150, max_samples=0.6, n_jobs=-1, random_state=42,
                                                             class_weight="balanced_subsample", **k),
                          [{"max_depth": 10, "min_samples_leaf": 30}, {"max_depth": 16, "min_samples_leaf": 15}]),
        "Gradient Boosting": (lambda **k: HistGradientBoostingClassifier(random_state=42, **k),
                              [{"learning_rate": 0.05, "max_iter": 200, "max_leaf_nodes": 15},
                               {"learning_rate": 0.1, "max_iter": 150, "max_leaf_nodes": 31}]),
    }
    tuning, fitted, thr = [], {}, {}
    for name, (mk, grid) in grids.items():
        best = None
        for params in grid:
            m = mk(**params).fit(Xtr, ytr)
            pv = m.predict_proba(Xva)[:, 1]
            s = average_precision_score(yva, pv)
            tuning.append({"Model": name, "Parameters": str(params), "Validation PR-AUC": s})
            if best is None or s > best[0]:
                best = (s, m, pv)
        fitted[name] = best[1]
        thr[name] = best_f1_threshold(yva, best[2])

    base_rate = float(ytr.mean())
    rows = [{"Model": "Baseline: always 'not poor'", "PR-AUC": float(yte.mean()), "ROC-AUC": 0.5,
             "Precision": 0.0, "Recall": 0.0, "F1": 0.0, "Balanced acc.": 0.5,
             "Accuracy": float(1 - yte.mean())}]
    probas = {}
    for name, m in fitted.items():
        probas[name] = m.predict_proba(Xte)[:, 1]
        rows.append({"Model": name, **clf_metrics(yte, probas[name], thr[name])})
    metrics = pd.DataFrame(rows)
    best_name = max(fitted, key=lambda k: average_precision_score(yva, fitted[k].predict_proba(Xva)[:, 1]))
    pr_p, pr_r, _ = precision_recall_curve(yte, probas[best_name])
    step = max(1, len(pr_p) // 300)
    imp_idx = np.random.RandomState(1).choice(len(yte), size=min(3000, len(yte)), replace=False)
    imp = permutation_importance(fitted[best_name], Xte[imp_idx], yte[imp_idx],
                                 scoring="average_precision", n_repeats=3, random_state=0)
    out["clf"] = {
        "prep": prep, "model": fitted[best_name], "best": best_name, "threshold": thr[best_name],
        "tuning": pd.DataFrame(tuning), "metrics": metrics,
        "split": (len(tr), len(va), len(te), tr["order_purchase_timestamp"].min(), te["order_purchase_timestamp"].max()),
        "train_poor_rate": base_rate, "test_poor_rate": float(yte.mean()),
        "confusion": confusion_matrix(yte, (probas[best_name] >= thr[best_name]).astype(int), labels=[0, 1]),
        "pr_curve": pd.DataFrame({"Recall": pr_r[::step], "Precision": pr_p[::step]}).set_index("Recall"),
        "importance": pd.Series(imp.importances_mean, index=FEATURES).sort_values(ascending=False),
    }
    return out


# --------------------------------------------------------------------------------------
# Analysis helpers
# --------------------------------------------------------------------------------------
def show_df(df, **kw):
    try:
        st.dataframe(df, width="stretch", **kw)
    except Exception:
        st.dataframe(df, use_container_width=True, **kw)


def pct(x):
    return "n/a" if pd.isna(x) else f"{x * 100:.1f}%"


def lateness_stats(data):
    d = data[data["delivery_days"].notna() & data["poor_review"].notna()]
    late, ontime = d[d["is_late"] == 1], d[d["is_late"] == 0]
    out = {
        "late_poor": late["poor_review"].mean(), "ontime_poor": ontime["poor_review"].mean(),
        "late_score": late["review_score"].mean(), "ontime_score": ontime["review_score"].mean(),
        "n_late": len(late), "n_ontime": len(ontime),
        "spearman": d["days_late"].corr(d["review_score"], method="spearman"),
    }
    out["risk_ratio"] = out["late_poor"] / out["ontime_poor"] if out["ontime_poor"] else np.nan
    return out


def group_table(df, key, min_orders):
    g = df.groupby(key).agg(
        orders=("order_id", "count"),
        avg_delivery_days=("delivery_days", "mean"),
        avg_promised_days=("promised_delivery_days", "mean"),
        late_pct=("is_late", "mean"),
        poor_review_pct=("poor_review", "mean"),
        avg_distance_km=("customer_seller_distance_km", "mean"),
        avg_freight=("total_freight", "mean"),
    )
    g = g[g["orders"] >= min_orders].copy()
    g["late_pct"] *= 100
    g["poor_review_pct"] *= 100
    return g.round(1).sort_values("late_pct", ascending=False)


DATA_MODEL_DOT = """
digraph G {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#1f2a3c", fontcolor="white", color="#4c78a8", fontsize=11];
  edge [color="#9aa5b1", fontcolor="#c8d0d9", fontsize=9];
  orders [label="orders\\n(1 row / order)\\nSPINE TABLE", fillcolor="#7a3b3b"];
  customers [label="customers\\ncustomer_id"];
  items [label="order_items\\n(many / order)\\n-> aggregated"];
  payments [label="order_payments\\n(many / order)\\n-> aggregated"];
  reviews [label="order_reviews\\n(0..many / order)\\n-> latest kept"];
  products [label="products\\nproduct_id"];
  sellers [label="sellers\\nseller_id"];
  geo [label="geolocation\\n(many / zip)\\n-> 1 centre per zip"];
  trans [label="category_translation"];
  orders -> customers [label="customer_id (N:1)"];
  orders -> items [label="order_id (1:N)"];
  orders -> payments [label="order_id (1:N)"];
  orders -> reviews [label="order_id (1:N)"];
  items -> products [label="product_id (N:1)"];
  items -> sellers [label="seller_id (N:1)"];
  products -> trans [label="category name"];
  customers -> geo [label="zip prefix"];
  sellers -> geo [label="zip prefix"];
}
"""


# --------------------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------------------
def missing_files():
    return [f for f in FILES.values() if not (DATA_DIR / f).exists()]


def main():
    st.title("📦 Olist Delivery & Customer Satisfaction")
    st.caption("MITS SIP 2026 · Project 4 · Estimate delivery time and flag likely poor reviews at the moment an order is placed.")

    missing = missing_files()
    if missing:
        st.error("Some dataset files were not found.")
        st.markdown(f"Create a folder named **data** next to `app.py` (looked in `{DATA_DIR}`) and copy the nine "
                    "[Kaggle Olist CSV files](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) into it.")
        st.write("Missing:", ", ".join(missing))
        st.code("pip install streamlit pandas numpy scikit-learn\nstreamlit run app.py", language="bash")
        st.stop()

    data, info = load_and_prepare_data()

    with st.sidebar:
        st.header("Models")
        st.write("Data analysis loads instantly. Training the models takes a few minutes the first time.")
        if st.button("Train / evaluate models", type="primary"):
            st.session_state["train_models"] = True
        st.caption("Once trained, results appear in the **Models** and **Predict** tabs.")
    bundle = train_all(data) if st.session_state.get("train_models") else None

    delivered = data[data["delivery_days"].notna()]
    reviewed = data[data["poor_review"].notna()]
    k = st.columns(5)
    k[0].metric("Unique orders", f"{len(data):,}")
    k[1].metric("Delivered (valid dates)", f"{len(delivered):,}")
    k[2].metric("With a review", f"{len(reviewed):,}")
    k[3].metric("Poor reviews (1–2★)", pct(reviewed["poor_review"].mean()))
    k[4].metric("Delivered late", pct(delivered["is_late"].mean()))

    tabs = st.tabs(["1 · Data model & quality", "2 · Method", "3 · EDA", "4 · Delivery vs reviews",
                    "5 · Geography & categories", "6 · Models", "7 · Predict an order", "8 · Recommendations"])

    # ---------------------------------------------------------------- 1. data model & quality
    with tabs[0]:
        st.subheader("Data integration: how the nine tables were joined")
        st.graphviz_chart(DATA_MODEL_DOT)
        st.markdown(
            "**Rule used:** every table with more than one row per order (items, payments, reviews) and the geolocation "
            "table (many rows per zip prefix) is reduced to one row per key *before* it is joined to `orders`.")
        c1, c2 = st.columns([1, 1.4])
        with c1:
            st.markdown("**Table sizes**")
            show_df(info["table_sizes"], hide_index=True)
        with c2:
            st.markdown("**Join checks: no order duplicated, none lost**")
            show_df(info["join_checks"], hide_index=True)
        dup = int(data["order_id"].duplicated().sum())
        a, b, c = st.columns(3)
        a.metric("Orders in raw `orders` table", f"{info['n_orders_raw']:,}")
        b.metric("Orders in final table", f"{len(data):,}")
        c.metric("Duplicate order_id", dup)

        st.subheader("Data quality decisions")
        show_df(info["quality"], hide_index=True)
        st.markdown("**Missing values in key columns of the final table**")
        cols = ["delivery_days", "review_score", "total_price", "total_weight_g", "customer_seller_distance_km",
                "seller_hist_avg_days", "seller_hist_poor_rate", "product_category"]
        miss = pd.DataFrame({"Missing": data[cols].isna().sum(), "Missing %": (data[cols].isna().mean() * 100).round(2)})
        show_df(miss)

    # ---------------------------------------------------------------- 2. method
    with tabs[1]:
        st.subheader("Prediction time")
        st.markdown("The system predicts **when the customer places the order (purchase time)**, when the order can still be acted upon "
                    "(re-quote the delivery window, pick a closer seller, prepare support).")
        l, r = st.columns(2)
        with l:
            st.markdown("**Known at purchase: used as inputs**")
            show_df(FEATURE_NOTES, hide_index=True)
        with r:
            st.markdown("**Appears later: excluded to avoid leakage**")
            show_df(EXCLUDED_NOTES, hide_index=True)
        st.info("Seller-history features use a time-aware lookup (`merge_asof`): for each order they only count orders that "
                "were already delivered (or reviewed) strictly **before** its purchase time.")

        st.subheader("Targets")
        st.markdown(
            "- **Target A, delivery days → regression.** The label is a number of days: purchase → delivery, delivered orders only.\n"
            "- **Target B, poor review → binary classification.** The label is 1 for a 1–2★ review, else 0, on delivered orders that have a review.")
        st.subheader("Data split")
        st.markdown("Orders are sorted by purchase time: the **first 60% train**, the **next 20% validate** (tuning and threshold choice) "
                    "and the **last 20% test**. The test set is used once, for the final numbers. This mirrors real use, where a model trained "
                    "on the past predicts future orders.")
        st.subheader("Metrics and why")
        st.markdown(
            "- **Delivery days:** MAE (average error in days, easy to explain), RMSE (penalises big misses) and R². Baselines: the train median, and "
            "the **promised delivery date**, the number a customer already sees. A model must beat both to be useful.\n"
            "- **Poor review:** poor reviews are a minority, so accuracy is misleading (always predicting 'not poor' scores high). "
            "Use **PR-AUC**, ROC-AUC, **precision, recall, F1** and balanced accuracy. The decision threshold is chosen on the validation set to maximise F1.")
        counts = reviewed["review_score"].value_counts().sort_index()
        st.markdown(f"**Class balance:** poor reviews are **{pct(reviewed['poor_review'].mean())}** of reviewed orders.")
        st.bar_chart(counts.rename("Reviews"))

    # ---------------------------------------------------------------- 3. EDA
    with tabs[2]:
        st.subheader("Exploratory data analysis")
        a, b = st.columns(2)
        with a:
            st.markdown("**Orders by status**")
            st.bar_chart(data["order_status"].value_counts().rename("Orders"))
        with b:
            st.markdown("**Actual delivery time (days, capped at 60)**")
            cnt, edges = np.histogram(delivered["delivery_days"].clip(upper=60), bins=np.arange(0, 62, 2))
            st.bar_chart(pd.Series(cnt, index=edges[:-1].astype(int), name="Orders"))
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Median delivery", f"{delivered['delivery_days'].median():.1f} days")
        s2.metric("Mean delivery", f"{delivered['delivery_days'].mean():.1f} days")
        s3.metric("Median promised", f"{delivered['promised_delivery_days'].median():.1f} days")
        s4.metric("90th pct. delivery", f"{delivered['delivery_days'].quantile(0.9):.1f} days")

        st.markdown("**Do reviewers represent all customers?**")
        dv = delivered.assign(has_review=delivered["review_score"].notna())
        rep = dv.groupby("has_review").agg(orders=("order_id", "count"), avg_delivery_days=("delivery_days", "mean"),
                                           late_pct=("is_late", "mean"), avg_price=("total_price", "mean")).round(2)
        rep["late_pct"] = (rep["late_pct"] * 100).round(1)
        rep.index = rep.index.map({True: "Left a review", False: "No review"})
        show_df(rep)
        st.caption("Reviews cover most delivered orders, but customers who had a bad experience are usually more motivated to write, "
                   "so the poor-review rate in the data is probably higher than among all customers.")

    # ---------------------------------------------------------------- 4. relationship
    with tabs[3]:
        st.subheader("How is late delivery related to review scores?")
        ls = lateness_stats(data)
        m = st.columns(4)
        m[0].metric("Poor-review rate: late orders", pct(ls["late_poor"]))
        m[1].metric("Poor-review rate: on-time orders", pct(ls["ontime_poor"]))
        m[2].metric("Risk ratio", f"{ls['risk_ratio']:.1f}×")
        m[3].metric("Spearman (days late vs score)", f"{ls['spearman']:.2f}")
        st.caption(f"Average score: late {ls['late_score']:.2f}★ vs on time {ls['ontime_score']:.2f}★ "
                   f"({ls['n_late']:,} late and {ls['n_ontime']:,} on-time reviewed orders).")

        d = delivered[delivered["poor_review"].notna()].copy()
        bins = [-np.inf, -7, 0, 3, 7, 14, np.inf]
        labels = ["A Early 7+ d", "B On time (0–7 d early)", "C Late 0–3 d", "D Late 3–7 d", "E Late 7–14 d", "F Late 14+ d"]
        d["bucket"] = pd.cut(d["days_late"], bins=bins, labels=labels)
        bt = d.groupby("bucket", observed=True).agg(orders=("order_id", "count"), poor_review_pct=("poor_review", "mean"),
                                                    avg_score=("review_score", "mean"))
        bt["poor_review_pct"] = (bt["poor_review_pct"] * 100).round(1)
        bt["avg_score"] = bt["avg_score"].round(2)
        a, b = st.columns(2)
        with a:
            st.markdown("**Poor-review % by arrival vs promised date**")
            st.bar_chart(bt["poor_review_pct"])
        with b:
            st.markdown("**Average review score by arrival vs promised date**")
            st.bar_chart(bt["avg_score"])
        show_df(bt)

        st.markdown("**Is it just delivery, or something else?** A poor review can have many causes, so compare late vs on-time "
                    "orders *within the same segment*. If late orders are worse everywhere, delivery is not just a side effect of region or product.")
        seg_kind = st.radio("Segment by", ["Customer state", "Product category", "Delivery speed vs promise"], horizontal=True)
        if seg_kind == "Customer state":
            key = "customer_state"
        elif seg_kind == "Product category":
            key = "product_category"
        else:
            key = None
        if key:
            top = d[key].value_counts().head(10).index
            sub = d[d[key].isin(top)]
        else:
            sub = d.assign(segment=pd.qcut(d["promised_delivery_days"], 4, duplicates="drop").astype(str))
            key = "segment"
        seg = sub.pivot_table(index=key, columns="is_late", values="poor_review", aggfunc="mean") * 100
        seg = seg.rename(columns={0.0: "On time: poor %", 1.0: "Late: poor %"}).round(1)
        if {"On time: poor %", "Late: poor %"} <= set(seg.columns):
            seg["Late ÷ on-time"] = (seg["Late: poor %"] / seg["On time: poor %"]).round(1)
        show_df(seg)
        st.caption("Association, not proof of causation. Orders with no review are excluded, and other unobserved factors (product quality, "
                   "wrong item) also drive poor reviews.")

        st.markdown("**Average actual delivery time by review score**")
        st.bar_chart(d.groupby("review_score")["delivery_days"].mean().round(1).rename("Avg delivery days"))

    # ---------------------------------------------------------------- 5. geography & categories
    with tabs[4]:
        st.subheader("Where are the problems concentrated?")
        st.markdown("**By region**")
        reg_tbl = group_table(delivered.assign(region=delivered["region"]), "region", 1)
        show_df(reg_tbl)
        st.markdown("**By customer state** (min. 30 delivered orders)")
        st_tbl = group_table(delivered, "customer_state", 30)
        a, b = st.columns(2)
        a.markdown("Late delivery %")
        a.bar_chart(st_tbl["late_pct"])
        b.markdown("Average delivery days")
        b.bar_chart(st_tbl["avg_delivery_days"])
        show_df(st_tbl)
        corr = st_tbl["avg_distance_km"].corr(st_tbl["avg_delivery_days"])
        st.info(f"**Why:** across states, the average seller-to-customer distance and average delivery time have correlation **{corr:.2f}**. "
                "Brazil is very large and most sellers are in the Southeast, so northern and north-eastern customers wait far longer. "
                "The promised window also differs by state, so the two problems (long waits and missed promises) are not the same everywhere.")

        st.markdown("**Product categories** (min. 100 delivered orders)")
        c_tbl = group_table(delivered, "product_category", 100)
        c_tbl["avg_weight_kg"] = (delivered.groupby("product_category")["total_weight_g"].mean() / 1000).round(2)
        show_df(c_tbl.head(15))
        st.caption("Sorted by late %. The table also shows average delivery days and weight, since bulky categories (furniture, appliances) tend to be slower.")

        st.markdown("**Sellers** (min. 30 delivered orders)")
        sg = delivered.groupby("main_seller_id").agg(
            seller_state=("seller_state", "first"), orders=("order_id", "count"),
            avg_delivery_days=("delivery_days", "mean"), late_pct=("is_late", "mean"),
            poor_review_pct=("poor_review", "mean"), late_orders=("is_late", "sum"))
        sg["late_pct"] *= 100
        sg["poor_review_pct"] *= 100
        sg_f = sg[sg["orders"] >= 30].sort_values("late_pct", ascending=False).round(1)
        sg_f.index = sg_f.index.str[:8]
        show_df(sg_f.head(15))
        late_sorted = sg["late_orders"].sort_values(ascending=False)
        top_n = max(1, math.ceil(len(sg) * 0.05))
        share = late_sorted.head(top_n).sum() / late_sorted.sum()
        st.info(f"**Concentration:** the worst 5% of sellers by volume of late orders ({top_n:,} sellers) account for "
                f"**{share * 100:.0f}%** of all late deliveries.")

    # ---------------------------------------------------------------- 6. models
    with tabs[5]:
        st.subheader("Model results (held-out test set)")
        if bundle is None:
            st.info("Click **Train / evaluate models** in the sidebar. Training tunes two models per target on the validation split and "
                    "then scores them once on the untouched test split.")
        else:
            reg, clf = bundle["reg"], bundle["clf"]
            st.markdown("### Target A: delivery days (regression)")
            ntr, nva, nte, t0, t1 = reg["split"]
            st.caption(f"Train {ntr:,} · Validation {nva:,} · Test {nte:,} orders (test covers purchases up to {t1:%Y-%m-%d}). "
                       f"Selected model: **{reg['best']}**.")
            show_df(reg["metrics"].round(3), hide_index=True)
            with st.expander("Hyper-parameter tuning (validation set)"):
                show_df(reg["tuning"].round(3), hide_index=True)
            a, b = st.columns(2)
            with a:
                st.markdown("Predicted vs actual (test sample)")
                st.scatter_chart(reg["scatter"], x="Actual days", y="Predicted days")
            with b:
                st.markdown("What drives the prediction (permutation importance)")
                st.bar_chart(reg["importance"].head(10).rename("MAE increase (days)"))

            st.markdown("### Target B: poor review (classification)")
            ntr, nva, nte, t0, t1 = clf["split"]
            st.caption(f"Train {ntr:,} · Validation {nva:,} · Test {nte:,} orders. Poor-review share: train {pct(clf['train_poor_rate'])}, "
                       f"test {pct(clf['test_poor_rate'])}. Selected model: **{clf['best']}**, threshold {clf['threshold']:.2f} (best F1 on validation).")
            show_df(clf["metrics"].round(3), hide_index=True)
            st.caption("The 'always not poor' baseline has high accuracy but zero recall, which is why accuracy alone is not used.")
            with st.expander("Hyper-parameter tuning (validation set)"):
                show_df(clf["tuning"].round(3), hide_index=True)
            a, b = st.columns(2)
            with a:
                cm = pd.DataFrame(clf["confusion"], index=["Actual: not poor", "Actual: poor"],
                                  columns=["Predicted: not poor", "Predicted: poor"])
                st.markdown("Confusion matrix (test)")
                show_df(cm)
                st.markdown("Precision–recall curve")
                st.line_chart(clf["pr_curve"])
            with b:
                st.markdown("What drives the prediction (permutation importance)")
                st.bar_chart(clf["importance"].head(10).rename("PR-AUC decrease"))

    # ---------------------------------------------------------------- 7. predict
    with tabs[6]:
        st.subheader("Predict for a new order")
        if bundle is None:
            st.info("Train the models first (sidebar button).")
        else:
            st.caption("Enter only what is known when the customer places the order.")
            train_view = delivered
            states = sorted(s for s in data["customer_state"].unique() if s != "unknown")
            sell_states = sorted(s for s in data["seller_state"].unique() if s != "unknown")
            cats = sorted(c for c in data["product_category"].unique() if c != "unknown")
            c1, c2, c3 = st.columns(3)
            with c1:
                cust_state = st.selectbox("Customer state", states, index=states.index("SP") if "SP" in states else 0)
                sell_state = st.selectbox("Seller state", sell_states, index=sell_states.index("SP") if "SP" in sell_states else 0)
                category = st.selectbox("Product category", cats, index=cats.index("health_beauty") if "health_beauty" in cats else 0)
                payment_type = st.selectbox("Payment type", ["credit_card", "boleto", "voucher", "debit_card"])
            with c2:
                item_count = st.number_input("Number of items", 1, 50, 1)
                total_price = st.number_input("Total product price (R$)", 0.0, 20000.0, 120.0)
                total_freight = st.number_input("Total freight (R$)", 0.0, 2000.0, 20.0)
                installments = st.number_input("Payment instalments", 1, 24, 1)
                weight = st.number_input("Total weight (g)", 0.0, 100000.0, 800.0)
                volume = st.number_input("Total volume (cm³)", 0.0, 500000.0, 6000.0)
            with c3:
                pair = train_view[(train_view["customer_state"] == cust_state) & (train_view["seller_state"] == sell_state)]
                dist_default = float(pair["customer_seller_distance_km"].median()) if len(pair) else 500.0
                prom_default = float(train_view.loc[train_view["customer_state"] == cust_state, "promised_delivery_days"].median())
                distance = st.number_input("Seller-to-customer distance (km)", 0.0, 6000.0,
                                           round(0.0 if np.isnan(dist_default) else dist_default, 0),
                                           key=f"dist_{cust_state}_{sell_state}")
                promised = st.number_input("Promised delivery window (days)", 1.0, 120.0,
                                           round(20.0 if np.isnan(prom_default) else prom_default, 0),
                                           key=f"prom_{cust_state}")
                p_date = st.date_input("Purchase date", value=date(2018, 6, 15))
                p_hour = st.slider("Purchase hour", 0, 23, 14)
            with st.expander("Seller track record (optional)"):
                new_seller = st.checkbox("New seller / no history", value=False)
                h_n = st.number_input("Past delivered orders", 0, 100000, int(delivered["seller_hist_n"].median()))
                h_days = st.number_input("Past average delivery days", 0.0, 100.0, float(round(delivered["seller_hist_avg_days"].median(), 1)))
                h_late = st.number_input("Past late rate (0–1)", 0.0, 1.0, float(round(delivered["seller_hist_late_rate"].median(), 2)))
                h_poor = st.number_input("Past poor-review rate (0–1)", 0.0, 1.0, float(round(delivered["seller_hist_poor_rate"].median(), 2)))
            if st.button("Predict", type="primary"):
                row = pd.DataFrame([{
                    "item_count": item_count, "n_sellers": 1, "total_price": total_price, "total_freight": total_freight,
                    "freight_ratio": total_freight / total_price if total_price > 0 else np.nan,
                    "total_weight_g": weight, "total_volume_cm3": volume, "customer_seller_distance_km": distance,
                    "promised_delivery_days": promised, "purchase_hour": p_hour, "purchase_dayofweek": p_date.weekday(),
                    "purchase_month": p_date.month, "purchase_is_weekend": float(p_date.weekday() >= 5),
                    "payment_installments": installments,
                    "seller_hist_n": 0 if new_seller else h_n,
                    "seller_hist_avg_days": np.nan if new_seller else h_days,
                    "seller_hist_late_rate": np.nan if new_seller else h_late,
                    "seller_hist_poor_rate": np.nan if new_seller else h_poor,
                    "product_category": category, "payment_type": payment_type,
                    "seller_state": sell_state, "customer_state": cust_state,
                }])[FEATURES]
                reg, clf = bundle["reg"], bundle["clf"]
                days = max(0.0, float(reg["model"].predict(reg["prep"].transform(row))[0]))
                proba = float(clf["model"].predict_proba(clf["prep"].transform(row))[0, 1])
                r1, r2, r3 = st.columns(3)
                r1.metric("Predicted delivery time", f"{days:.1f} days")
                r2.metric("Expected arrival", f"{p_date + timedelta(days=round(days)):%d %b %Y}")
                diff = promised - days
                r3.metric("vs promised window", f"{abs(diff):.1f} days {'early' if diff >= 0 else 'LATE'}")
                st.metric("Poor-review probability", f"{proba:.1%}")
                if proba >= clf["threshold"]:
                    st.warning(f"⚠️ **Flagged as high risk** (probability above the {clf['threshold']:.0%} decision threshold). "
                               "Consider a more realistic delivery promise or proactive customer contact.")
                else:
                    st.success("Not flagged as likely to receive a poor review.")
                mae = reg["metrics"].loc[reg["metrics"]["Model"] == reg["best"], "MAE (days)"].iloc[0]
                st.caption(f"Typical error of the delivery estimate on the test set: ±{mae:.1f} days. The probability is a risk estimate, not a certainty.")

    # ---------------------------------------------------------------- 8. recommendations
    with tabs[7]:
        st.subheader("Recommendations (calculated from the data above)")
        ls = lateness_stats(data)
        st_tbl = group_table(delivered, "customer_state", 30)
        worst = st_tbl.head(3)
        cats_tbl = group_table(delivered, "product_category", 100).sort_values("avg_delivery_days", ascending=False).head(3)
        sg = delivered.groupby("main_seller_id")["is_late"].sum().sort_values(ascending=False)
        share = sg.head(max(1, math.ceil(len(sg) * 0.05))).sum() / max(sg.sum(), 1)
        worst_txt = ", ".join(f"{s} ({r.late_pct:.0f}% late, {r.avg_delivery_days:.0f} days)" for s, r in worst.iterrows())
        cat_txt = ", ".join(f"{c} ({r.avg_delivery_days:.0f} days)" for c, r in cats_tbl.iterrows())
        st.markdown(f"""
1. **Make delivery promises honest, region by region.** Late orders get a poor review **{pct(ls['late_poor'])}** of the time versus
   **{pct(ls['ontime_poor'])}** for on-time orders ({ls['risk_ratio']:.1f}× higher). The states with the most missed promises are {worst_txt}.
   Add a larger buffer to the estimated date there (or use the model's estimate instead of a flat rule).
2. **Use the poor-review flag to act before delivery.** Orders flagged at purchase can get proactive tracking updates, priority handling or a
   re-quoted date. {"On the test set the selected model reaches precision " + pct(bundle['clf']['metrics'].iloc[1:]['Precision'].max()) + " and recall " + pct(bundle['clf']['metrics'].iloc[1:]['Recall'].max()) + " (see the Models tab)." if bundle else "Train the models to see its precision and recall."}
3. **Manage a small group of sellers.** The worst 5% of sellers account for **{share * 100:.0f}%** of all late deliveries. A seller scorecard
   (late rate, delivery days, poor-review rate) with warnings and remediation for repeat offenders targets the problem without touching the many reliable sellers.
4. **Shorten the distance for slow, bulky categories.** The slowest categories are {cat_txt}. Because delivery time rises with seller-to-customer distance,
   encourage regional fulfilment or sellers closer to the North and Northeast, and show shipping times in search results for far-away sellers.
""")
        st.subheader("Limitations")
        st.markdown(
            "- Only some customers write reviews, so poor-review rates are probably biased upward and the classifier reflects *reviewers*, not all customers.\n"
            "- The analysis shows association, not proof of causation. Product quality, wrong items and price also drive poor reviews.\n"
            "- Distance uses the average position of a zip prefix, so it is approximate.\n"
            "- Orders still in transit when the dataset ended are excluded, so the latest period contains mostly faster deliveries.\n"
            "- Data covers 2016–2018. Carrier performance and customer expectations may have changed.")
        with st.expander("Integrated dataset preview and download"):
            show_df(data.head(50))
            st.download_button("Download integrated dataset (CSV)", data.to_csv(index=False).encode("utf-8"),
                               "olist_integrated_dataset.csv", "text/csv")


if __name__ == "__main__":
    main()
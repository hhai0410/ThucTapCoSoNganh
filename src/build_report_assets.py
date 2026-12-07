"""Build report figures/tables from recorded results without changing serving models.

Run from any directory:
    venv/Scripts/python.exe src/build_report_assets.py
    venv/Scripts/python.exe src/build_report_assets.py --curves

--curves reconstructs fitted comparison models using recorded chosen parameters.
It does NOT search parameters, choose new thresholds, or overwrite serving models.
Curve figures are emitted only after reproduction agrees with recorded metrics.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve,
)
from sklearn.model_selection import train_test_split
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
COLORS = ["#577590", "#d19a36", "#087f8c", "#8c6bb1"]
LABELS = {
    "num__age": "Độ tuổi", "num__bmi": "Chỉ số BMI",
    "num__avg_glucose_level": "Đường huyết trung bình",
    "pass__hypertension": "Tiền sử tăng huyết áp",
    "cat__work_type_Self-employed": "Công việc: tự kinh doanh",
    "cat__gender_Female": "Giới tính: nữ",
}


def save(fig, out, stem):
    fig.savefig(out / (stem + ".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out / (stem + ".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def table_data(report):
    rows = []
    for entry in report["results"]:
        m = entry["holdout"]
        tn, fp = m["confusion_matrix"][0]
        fn, tp = m["confusion_matrix"][1]
        rows.append({"Model": entry["model"], "Threshold": m["threshold"],
                     "Recall": m["recall"], "Precision": m["precision"],
                     "F1": m["f1"], "F2": m["f2"], "ROC_AUC": m["roc_auc"],
                     "Specificity": tn / (tn + fp), "TP": tp, "FN": fn,
                     "FP": fp, "TN": tn, "Average_Precision": m["pr_auc"]})
    return pd.DataFrame(rows)


def figures(report, model, out):
    df = table_data(report)
    df.to_csv(out / "bang_3_1_so_lieu_goc.csv", index=False, encoding="utf-8-sig")
    # Tab-separated table can be pasted into Word and converted to a table.
    formatted = df.drop(columns="Average_Precision").copy()
    for col in ["Recall", "Precision", "Specificity"]:
        formatted[col] = formatted[col].map(lambda v: f"{v * 100:.2f}%".replace(".", ","))
    for col in ["F1", "F2", "ROC_AUC"]:
        formatted[col] = formatted[col].map(lambda v: f"{v:.4f}".replace(".", ","))
    formatted["Threshold"] = formatted["Threshold"].map(lambda v: f"{v:.8f}".replace(".", ","))
    formatted.to_csv(out / "bang_3_1_copy_vao_Word.tsv", sep="\t", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    x = np.arange(len(df))
    for ax, columns, title in [
        (axes[0], ["Recall", "ROC_AUC", "Specificity"], "Độ nhạy và khả năng phân biệt"),
        (axes[1], ["Precision", "F1", "F2"], "Độ chuẩn xác và điểm F"),
    ]:
        for i, col in enumerate(columns):
            bars = ax.bar(x + (i - 1) * .24, df[col], .23, label=col.replace("_", "-"), color=COLORS[i])
            ax.bar_label(bars, labels=[f"{v:.3f}" for v in df[col]], fontsize=7, padding=3)
        ax.set_xticks(x, ["Logistic\nRegression", "Random\nForest", "XGBoost", "LightGBM"], fontsize=9)
        ax.set_ylim(0, 1.05 if ax is axes[0] else .4)
        ax.set_title(title, fontsize=12, pad=42)
        ax.set_ylabel("Giá trị độ đo (0–1)")
        ax.grid(axis="y", alpha=.18)
        ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=3)
    save(fig, out, "hinh_3_4_so_sanh_chi_so")

    fig, axes = plt.subplots(2, 2, figsize=(8.5, 7.6), layout="constrained")
    for ax, entry in zip(axes.flat, report["results"]):
        cm = np.array(entry["holdout"]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=972)
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, str(value), ha="center", va="center", fontsize=13,
                    color="white" if value > 550 else "#183b4e")
        ax.set_xticks([0, 1], ["0", "1"])
        ax.set_yticks([0, 1], ["0", "1"])
        ax.set(xlabel="Nhãn dự đoán", ylabel="Nhãn thực tế")
        ax.set_title(entry["model"] + f"\nt = {entry['holdout']['threshold']:.4f}", fontsize=10)
    save(fig, out, "hinh_3_5_ma_tran_bon_mo_hinh")

    selected = next(e for e in report["results"] if e["model"] == report["selected"])
    cm = np.array(selected["holdout"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5, 4.5), layout="constrained")
    ax.imshow(cm, cmap="Blues")
    for (i, j), value in np.ndenumerate(cm):
        label = np.array([["TN", "FP"], ["FN", "TP"]])[i, j]
        ax.text(j, i, f"{label}\n{value}", ha="center", va="center", fontsize=16,
                color="white" if value > cm.max() * .65 else "#183b4e")
    ax.set_xticks([0, 1], ["Không vượt ngưỡng", "Vượt ngưỡng"])
    ax.set_yticks([0, 1], ["stroke = 0", "stroke = 1"])
    ax.set(xlabel="Kết quả dự đoán", ylabel="Nhãn thực tế", title="Ma trận nhầm lẫn XGBoost")
    save(fig, out, "ma_tran_xgboost_chinh")

    global_shap = getattr(model, "global_shap_", None)
    if not global_shap:
        raise ValueError("Artifact has no global_shap_; do not invent feature importance.")
    items = sorted([(k, v) for k, v in global_shap.items() if v > 1e-9], key=lambda kv: kv[1])
    pd.DataFrame(items, columns=["feature", "mean_abs_shap"]).to_csv(
        out / "bang_2_6_shap_goc.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    bars = ax.barh([LABELS.get(k, k) for k, _ in items], [v for _, v in items], color="#087f8c")
    ax.bar_label(bars, labels=[f"{v:.6f}" for _, v in items], fontsize=9, padding=4)
    ax.set_xlim(0, max(v for _, v in items) * 1.18)
    ax.set(xlabel="Trung bình |SHAP| trên thang log-odds",
           title="Đóng góp SHAP tổng thể trên 200 mẫu khảo sát")
    ax.grid(axis="x", alpha=.15)
    save(fig, out, "hinh_2_7_shap_tong_the")

    fig, ax = plt.subplots(figsize=(7, 4.3), layout="constrained")
    selected_cv_cm = selected["cv"]["confusion_matrix"]
    positive_count = sum(selected_cv_cm[1]) + int(cm[1].sum())
    counts = [report["metadata"]["rows"] - positive_count, positive_count]
    ax.bar(["stroke = 0", "stroke = 1"], counts, color=["#577590", "#d97761"])
    for i, v in enumerate(counts):
        ax.text(i, v + 70, f"{v:,}\n({100*v/sum(counts):.2f}%)", ha="center")
    ax.set(ylim=(0, max(counts)*1.18), ylabel="Số bản ghi", title="Phân bố nhãn trong bộ dữ liệu gốc")
    save(fig, out, "phan_bo_nhan_du_lieu")


def reproduce_curves(report, model, out):
    """Refit comparison models on the same train split, not on the holdout."""
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    from preprocessing import build_preprocessor

    source = ROOT / "data/raw/healthcare-dataset-stroke-data.csv"
    if hashlib.sha256(source.read_bytes()).hexdigest() != report["metadata"]["data_sha256"]:
        raise ValueError("CSV does not match the recorded experiment; refusing to draw historical ROC.")
    data = pd.read_csv(source).drop(columns=["id"], errors="ignore").drop_duplicates()
    tx, vx, ty, vy = train_test_split(data.drop(columns="stroke"), data.stroke,
                                    test_size=.2, stratify=data.stroke, random_state=42)
    constructors = {
        "Logistic Regression": lambda: LogisticRegression(max_iter=2000, random_state=42),
        "Random Forest": lambda: RandomForestClassifier(n_estimators=180, random_state=42, n_jobs=1),
        "XGBoost": lambda: XGBClassifier(n_estimators=180, eval_metric="logloss", random_state=42, n_jobs=1),
        "LightGBM": lambda: LGBMClassifier(n_estimators=140, random_state=42, n_jobs=1, verbosity=-1),
    }
    predictions = {}
    for entry in report["results"]:
        name = entry["model"]
        if name == report["selected"]:
            candidate = model
        else:
            if entry["params"].get("smote") != "passthrough":
                raise ValueError("Reconstruction currently supports recorded no-SMOTE winners only.")
            clf = constructors[name]()
            params = {}
            for key, raw in entry["params"].items():
                if key.startswith("classifier__"):
                    try:
                        params[key.split("__", 1)[1]] = ast.literal_eval(raw)
                    except (ValueError, SyntaxError):
                        params[key.split("__", 1)[1]] = raw
            clf.set_params(**params)
            candidate = Pipeline([("preprocessor", build_preprocessor()), ("classifier", clf)])
            candidate.fit(tx, ty)
        probs = candidate.predict_proba(vx)[:, 1]
        recorded = entry["holdout"]
        cm = confusion_matrix(vy, probs >= recorded["threshold"])
        if not np.array_equal(cm, recorded["confusion_matrix"]):
            raise ValueError(f"Confusion matrix mismatch for {name}; no curve figure emitted.")
        for measured, expected in [(roc_auc_score(vy, probs), recorded["roc_auc"]),
                                   (average_precision_score(vy, probs), recorded["pr_auc"])]:
            if not np.isclose(measured, expected, atol=1e-7, rtol=0):
                raise ValueError(f"Metric mismatch for {name}; no curve figure emitted.")
        predictions[name] = probs
        print("Verified curve reproduction:", name, flush=True)
    pd.DataFrame({"stroke": vy.to_numpy(), **predictions}).to_csv(
        out / "diem_du_doan_tai_lap.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(7, 5.3), layout="constrained")
    for (name, probs), color in zip(predictions.items(), COLORS):
        fpr, tpr, _ = roc_curve(vy, probs)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(vy,probs):.4f})", color=color, lw=1.8)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Tham chiếu ngẫu nhiên")
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Tỷ lệ dương tính giả (FPR)",
           ylabel="Độ nhạy (TPR)", title="Đường ROC trên tập kiểm tra phát triển")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(alpha=.2)
    save(fig, out, "hinh_3_6_duong_roc")
    fig, ax = plt.subplots(figsize=(7, 5.3), layout="constrained")
    for (name, probs), color in zip(predictions.items(), COLORS):
        precision, recall, _ = precision_recall_curve(vy, probs)
        ax.plot(recall, precision, label=f"{name} (AP={average_precision_score(vy,probs):.4f})", color=color)
    ax.axhline(vy.mean(), color="#888", ls="--", label=f"Tỷ lệ lớp dương={vy.mean():.4f}")
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision",
           title="Đường Precision–Recall trên tập kiểm tra phát triển")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=.2)
    save(fig, out, "duong_precision_recall")


def diagrams(out):
    """Code-based illustrations of the current implementation, not fake UI screenshots."""
    def box(ax, x, y, w, h, text, face="#edf6f7", color="#123b4c", size=10, dashed=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015",
                                   facecolor=face, edgecolor=color, linewidth=1.1,
                                   linestyle="--" if dashed else "-"))
        ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=size, color=color)

    def arrow(ax, start, end, label="", position=None):
        ax.annotate("", xy=end, xytext=start,
                    arrowprops={"arrowstyle":"->", "color":"#355c70", "lw":1.4})
        if label:
            px, py = position or ((start[0]+end[0])/2, (start[1]+end[1])/2+.035)
            ax.text(px, py, label, ha="center", va="center", fontsize=8, color="#355c70",
                    bbox={"facecolor":"white", "edgecolor":"none", "pad":1.5})

    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    box(ax,.025,.41,.21,.29,"TRÌNH DUYỆT\nHTML / CSS / JavaScript\nNgười dùng · Bác sĩ · Admin",size=10)
    box(ax,.36,.18,.6,.69,"",face="#f8fafb",color="#9ab3c0")
    ax.text(.66,.82,"TIẾN TRÌNH BACKEND PYTHON",ha="center",fontsize=12,color="#123b4c")
    box(ax,.39,.46,.24,.25,"FastAPI / Uvicorn\nJWT · Pydantic\nĐiều phối và áp dụng ngưỡng",size=10)
    box(ax,.72,.46,.20,.25,"Pipeline XGBoost\nmodel_pipeline.pkl\nTreeExplainer / SHAP",size=10)
    box(ax,.46,.23,.39,.12,"SQLAlchemy → SQLite\nFernet: một số trường nhạy cảm",size=10)
    arrow(ax,(.24,.57),(.375,.57),"HTTP / JSON",(.30,.64))
    arrow(ax,(.64,.57),(.705,.57),"Gọi Python",(.67,.65))
    arrow(ax,(.51,.445),(.57,.365),"Lưu / đọc",(.46,.39))
    ax.text(.5,.06,"Không có dịch vụ model HTTP riêng; môi trường local dùng HTTP.",ha="center",fontsize=10,color="#607b89")
    save(fig,out,"hinh_3_1_kien_truc")

    fig, ax = plt.subplots(figsize=(11,5), layout="constrained")
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis("off")
    box(ax,.02,.64,.20,.18,"10 thuộc tính + JWT\nKiểm tra quyền/schema")
    box(ax,.30,.64,.25,.18,"DataFrame → Preprocessor\nImputer / Scaler / One-Hot")
    box(ax,.66,.64,.27,.18,"XGBoost.predict_proba\nĐiểm mô hình p")
    arrow(ax,(.235,.73),(.285,.73));arrow(ax,(.565,.73),(.645,.73))
    box(ax,.66,.27,.27,.19,"Áp dụng p ≥ t\nNgưỡng artifact / bác sĩ\nNhãn và ngưỡng thực dùng")
    box(ax,.30,.27,.25,.19,"TreeExplainer\nNhóm đóng góp SHAP\nThang log-odds")
    box(ax,.02,.27,.20,.19,"Lưu history.action\nJSON mã hóa Fernet\nTrả JSON cho giao diện")
    arrow(ax,(.795,.625),(.795,.475))
    arrow(ax,(.425,.625),(.425,.475),"Dữ liệu đã biến đổi",(.43,.54))
    arrow(ax,(.645,.365),(.565,.365));arrow(ax,(.285,.365),(.235,.365))
    ax.text(.5,.08,"Nhánh phân loại và SHAP được tổng hợp trước khi lưu/trả kết quả. Không lấy mẫu SMOTE khi suy luận.",ha="center",fontsize=10,color="#607b89")
    save(fig,out,"hinh_3_2_luong_suy_luan")

    fig, ax = plt.subplots(figsize=(11,6), layout="constrained")
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis("off")
    box(ax,.04,.49,.35,.43,"USERS\nPK id\nfull_name · email · hashed_password\nrole · is_active · region · created_at",size=10)
    box(ax,.61,.49,.35,.43,"HISTORY\nPK id · FK user_id → users.id\naction: JSON mã hóa\ntimestamp: DateTime",size=10)
    arrow(ax,(.405,.71),(.595,.71),"1                          n",(.5,.76))
    ax.text(.5,.44,"Luồng nghiệp vụ chính hiện tại",ha="center",fontsize=11,color="#087f8c")
    box(ax,.04,.08,.35,.25,"PATIENTS\nPK id · patient_code · full_name\nage · gender",face="#f5f5f5",color="#777",size=10,dashed=True)
    box(ax,.61,.08,.35,.25,"PREDICTIONS\nPK id · FK patient_id → patients.id\ninput_data · result · confidence · created_at",face="#f5f5f5",color="#777",size=9,dashed=True)
    arrow(ax,(.405,.205),(.595,.205),"1                          n",(.5,.25))
    ax.text(.5,.015,"Hai bảng dưới đã khai báo; chưa dùng làm luồng lưu trữ chính. History không có prediction_id.",ha="center",fontsize=9,color="#777")
    save(fig,out,"hinh_2_23_erd")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "Report/bo_sung_final/hinh")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads((ROOT / "outputs/final/validation_metrics.json").read_text(encoding="utf-8"))
    model = joblib.load(ROOT / "outputs/final/model_pipeline.pkl")
    if model.model_name_ != report["selected"]:
        raise ValueError("Recorded metrics and selected artifact disagree.")
    np.testing.assert_allclose(model.decision_threshold_,
        next(r["holdout"]["threshold"] for r in report["results"] if r["model"] == report["selected"]),
        atol=1e-12)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    figures(report, model, out)
    diagrams(out)
    if args.curves:
        reproduce_curves(report, model, out)
    print("Figures and tables saved to:", out)


if __name__ == "__main__":
    main()

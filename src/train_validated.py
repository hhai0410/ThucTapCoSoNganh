"""Reproducible student experiment: train-only tuning, fixed holdout, saved serving pipeline.

Kịch bản huấn luyện, tối ưu hóa siêu tham số, tinh chỉnh ngưỡng quyết định
và đóng gói pipeline mô hình Machine Learning dự đoán nguy cơ đột quỵ.
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
import joblib
from lightgbm import LGBMClassifier
import matplotlib
matplotlib.use("Agg")  # Chế độ chạy không cần giao diện đồ họa (headless)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from xgboost import XGBClassifier

# Pipeline tiền xử lý đặc trưng tùy chỉnh từ file preprocessing.py cùng thư mục
from preprocessing import build_preprocessor

# Đường dẫn thư mục gốc của dự án (cấp trên của src/)
ROOT = Path(__file__).resolve().parents[1]


def choose_threshold(y_true, y_probs, target_recall=0.975):
    """Tìm ngưỡng quyết định (threshold) tối ưu dựa trên đường cong Precision-Recall.
    
    Trong bài toán y tế (đột quỵ), mục tiêu hàng đầu là hạn chế tối đa việc bỏ sót ca bệnh (False Negative).
    Do đó, ngưỡng được chọn phải đảm bảo độ nhạy (Recall) >= target_recall (mặc định 97.5%),
    đồng thời tối đa hóa điểm F2-score trong các ngưỡng thỏa mãn.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    
    # Tính F2-score (beta=2: ưu tiên Recall gấp đôi so với Precision)
    f2_scores = (
        5 * precisions[:-1] * recalls[:-1]
        / np.maximum(4 * precisions[:-1] + recalls[:-1], 1e-12)
    )
    
    # Lọc các ngưỡng có Recall đạt yêu cầu đề ra
    eligible_indices = np.where(recalls[:-1] >= target_recall)[0]
    if len(eligible_indices) == 0:
        # Trường hợp không ngưỡng nào đạt target, lấy ngưỡng có Recall cao nhất
        best_idx = np.argmax(recalls[:-1])
    else:
        # Chọn ngưỡng có F2 cao nhất trong các ngưỡng thỏa mãn
        best_idx = eligible_indices[np.argmax(f2_scores[eligible_indices])]
        
    return float(thresholds[best_idx])


def compute_metrics(y_true, y_probs, threshold):
    """Tính toán toàn diện các chỉ số đánh giá phân loại nhị phân dựa trên ngưỡng xác định."""
    y_pred = y_probs >= threshold
    return {
        "threshold": float(threshold),
        "recall": float(recall_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2)),
        "roc_auc": float(roc_auc_score(y_true, y_probs)),
        "pr_auc": float(average_precision_score(y_true, y_probs)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def main(output_dir=None):
    # Thiết lập thư mục lưu trữ artifacts đầu ra
    out_dir = Path(output_dir) if output_dir else ROOT / "outputs/models"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Nạp và làm sạch dữ liệu ban đầu
    source_path = ROOT / "data/raw/healthcare-dataset-stroke-data.csv"
    data = pd.read_csv(source_path).drop(columns=["id"], errors="ignore").drop_duplicates()
    
    X = data.drop(columns="stroke")
    y = data["stroke"]

    # 2. Phân chia tập dữ liệu: Train (80%) và Holdout Validation (20%) có phân tầng (stratify)
    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    cv_folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 3. Cấu hình không gian tham số cho các mô hình phân loại
    model_configs = {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=42),
            {
                "classifier__C": [0.01, 0.1, 1, 10],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=180, random_state=42, n_jobs=1),
            {
                "classifier__max_depth": [3, 5, 7, None],
                "classifier__min_samples_leaf": [5, 15, 30],
                "classifier__max_features": [0.6, 1.0],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "XGBoost": (
            XGBClassifier(n_estimators=180, eval_metric="logloss", random_state=42, n_jobs=1),
            {
                "classifier__max_depth": [2, 3, 4],
                "classifier__learning_rate": [0.02, 0.05],
                "classifier__min_child_weight": [5, 15],
                "classifier__reg_lambda": [5, 20],
                "classifier__subsample": [0.8, 1.0],
                "classifier__scale_pos_weight": [1, 5, 15],
            },
        ),
        "LightGBM": (
            LGBMClassifier(n_estimators=140, random_state=42, n_jobs=1, verbosity=-1),
            {
                "classifier__max_depth": [3, 4, 5],
                "classifier__num_leaves": [7, 12],
                "classifier__learning_rate": [0.02, 0.05],
                "classifier__min_child_samples": [25, 50],
                "classifier__reg_lambda": [5, 20],
                "classifier__scale_pos_weight": [1, 5, 15],
            },
        ),
    }

    results = []
    fitted_candidates = []

    # 4. Huấn luyện, tối ưu siêu tham số và xác định ngưỡng quyết định
    for model_name, (classifier, param_grid) in model_configs.items():
        # Tạo pipeline gồm: Tiền xử lý -> SMOTE (cân bằng nhãn) -> Mô hình phân loại
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("smote", "passthrough"),
            ("classifier", classifier),
        ])
        
        # SMOTE có thể được bật hoặc tắt trong quá trình tuning
        param_grid["smote"] = ["passthrough", SMOTE(random_state=42, sampling_strategy=0.5)]
        
        # Tìm kiếm siêu tham số bằng RandomizedSearchCV
        search = RandomizedSearchCV(
            pipeline,
            param_distributions=param_grid,
            n_iter=12 if model_name != "Logistic Regression" else 8,
            cv=cv_folds,
            scoring="roc_auc",
            random_state=42,
            n_jobs=2,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        best_pipeline = search.best_estimator_

        # Dự đoán Out-Of-Fold (OOF) để tìm ngưỡng mà không bị rò rỉ dữ liệu (data leakage)
        oof_probabilities = cross_val_predict(
            best_pipeline, X_train, y_train, cv=cv_folds, method="predict_proba", n_jobs=2
        )[:, 1]

        # Tối ưu ngưỡng quyết định trên dự đoán OOF
        optimal_threshold = choose_threshold(y_train, oof_probabilities, target_recall=0.975)
        
        # Gán thuộc tính bổ sung vào pipeline để phục vụ serving
        best_pipeline.decision_threshold_ = optimal_threshold
        best_pipeline.model_name_ = model_name
        best_pipeline.training_metadata_ = {
            "seed": 42,
            "target_training_recall": 0.975,
            "features": list(X_train.columns),
            "rows": len(data),
            "cv_folds": 5,
            "data_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        }

        # Tính toán chỉ số hiệu năng CV
        cv_metrics = compute_metrics(y_train, oof_probabilities, optimal_threshold)
        
        model_result = {
            "model": model_name,
            "cv": cv_metrics,
            "params": {k: str(v) for k, v in search.best_params_.items()},
        }
        results.append(model_result)
        fitted_candidates.append((cv_metrics["precision"], cv_metrics["roc_auc"], model_name, best_pipeline))
        print(f"[{model_name}] TRAIN OOF Metrics: {cv_metrics}", flush=True)

    # 5. Lựa chọn mô hình tốt nhất:
    # Ưu tiên các mô hình cây (loại Logistic Regression), chọn mô hình có Precision cao nhất (khi Recall >= 0.975)
    eligible_tree_models = [c for c in fitted_candidates if c[2] != "Logistic Regression"]
    best_candidate = max(eligible_tree_models, key=lambda item: (item[0], item[1]))
    _, _, best_model_name, best_pipeline = best_candidate

    # 6. Đánh giá tất cả các mô hình trên tập Holdout (Validation)
    for model_res, (_, _, _, candidate_pipeline) in zip(results, fitted_candidates):
        holdout_probs = candidate_pipeline.predict_proba(X_holdout)[:, 1]
        model_res["holdout"] = compute_metrics(
            y_holdout, holdout_probs, candidate_pipeline.decision_threshold_
        )

    # 7. Tính toán giải thích mô hình bằng SHAP (Explainable AI)
    # Lấy mẫu 200 bản ghi từ tập train để tăng tốc độ tính giá trị SHAP
    sample_train = X_train.sample(n=min(200, len(X_train)), random_state=42)
    processed_sample = best_pipeline.named_steps["preprocessor"].transform(sample_train)
    
    explainer = shap.TreeExplainer(best_pipeline.named_steps["classifier"])
    shap_values = np.asarray(explainer.shap_values(processed_sample))
    
    # Chuẩn hóa ma trận SHAP nếu trả về 3 chiều (cho binary classification)
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]
        
    feature_names = best_pipeline.named_steps["preprocessor"].get_feature_names_out()
    best_pipeline.global_shap_ = {
        str(feat): float(val)
        for feat, val in zip(feature_names, np.abs(shap_values).mean(axis=0))
    }
    best_pipeline.holdout_metrics_ = next(r["holdout"] for r in results if r["model"] == best_model_name)

    # 8. Lưu báo cáo đánh giá dạng JSON
    report = {
        "selected": best_model_name,
        "selection": "training OOF precision with recall >= 0.975, tree ensembles only",
        "holdout_warning": (
            "Development holdout reused across project iterations; "
            "external clinical validation is still required."
        ),
        "results": results,
        "metadata": best_pipeline.training_metadata_,
        "python": platform.python_version(),
    }
    (out_dir / "validation_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    # 9. Lưu trữ mô hình phục vụ triển khai (Serving pipeline)
    for model_filename in ["model_pipeline.pkl", "best_model_week5.pkl"]:
        temp_file = out_dir / (model_filename + ".tmp")
        joblib.dump(best_pipeline, temp_file)
        temp_file.replace(out_dir / model_filename)

    # 10. Vẽ và lưu biểu đồ đánh giá (ROC Curves và Confusion Matrix)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    
    # Biểu đồ 1: ROC Curve trên tập Holdout cho tất cả các mô hình
    for _, _, label, candidate_pipeline in fitted_candidates:
        probs = candidate_pipeline.predict_proba(X_holdout)[:, 1]
        fpr, tpr, _ = roc_curve(y_holdout, probs)
        axes[0].plot(fpr, tpr, label=label)
        
    axes[0].plot([0, 1], [0, 1], "k--", label="Random Chance")
    axes[0].legend(fontsize=8)
    axes[0].set(
        title="Development Holdout ROC Curves",
        xlabel="False Positive Rate",
        ylabel="Recall (True Positive Rate)",
    )

    # Biểu đồ 2: Confusion Matrix của mô hình tốt nhất trên tập Holdout
    best_holdout_probs = best_pipeline.predict_proba(X_holdout)[:, 1]
    best_holdout_preds = best_holdout_probs >= best_pipeline.decision_threshold_
    conf_mat = confusion_matrix(y_holdout, best_holdout_preds)
    
    axes[1].imshow(conf_mat, cmap="Blues")
    for (row_idx, col_idx), count in np.ndenumerate(conf_mat):
        axes[1].text(col_idx, row_idx, str(count), ha="center", va="center")
        
    axes[1].set(
        title=f"{best_model_name} Confusion Matrix",
        xlabel="Predicted Label",
        ylabel="Actual Label",
        xticks=[0, 1],
        yticks=[0, 1],
    )
    
    fig.tight_layout()
    fig.savefig(out_dir / "evaluation.png", dpi=160)
    plt.close(fig)

    print(
        f"SELECTED MODEL: {best_model_name} | "
        f"{json.dumps(next(r for r in results if r['model'] == best_model_name))}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Huấn luyện và đánh giá mô hình dự đoán đột quỵ.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Đường dẫn thư mục lưu trữ kết quả đầu ra (mặc định: outputs/models)",
    )
    args = parser.parse_args()
    main(args.output_dir)

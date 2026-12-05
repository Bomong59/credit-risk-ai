import glob
import os
import joblib
import kagglehub
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split


def load_raw_dataset() -> pd.DataFrame:
    """Tải dữ liệu Credit Risk Dataset từ Kaggle hoặc đọc từ cache cục bộ."""
    try:
        path = kagglehub.dataset_download("laotse/credit-risk-dataset")
        return pd.read_csv(os.path.join(path, "credit_risk_dataset.csv"))
    except Exception:
        cache_pattern = os.path.expanduser(
            "~/.cache/kagglehub/datasets/laotse/credit-risk-dataset/**/credit_risk_dataset.csv"
        )
        matches = sorted(glob.glob(cache_pattern, recursive=True))
        if not matches:
            raise
        return pd.read_csv(matches[-1])


def main() -> None:
    # 1. Tải dữ liệu Credit Risk Dataset (đơn vị tiền tệ gốc: USD)
    df = load_raw_dataset()

    # 2. Làm sạch dữ liệu trùng lặp và giá trị ngoại lai phi lý (giữ lại 32,409 hồ sơ)
    df = df.drop_duplicates().reset_index(drop=True)
    outlier_mask = (
        (df["person_age"] > 100)
        | (df["person_emp_length"] > 60)
        | (df["person_emp_length"] > df["person_age"])
    )
    df = df[~outlier_mask].reset_index(drop=True)

    # 3. Chia tập train/test TRƯỚC khi điền giá trị thiếu để tránh rò rỉ dữ liệu (data leakage)
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["loan_status"]
    )
    train_df = train_df.copy()
    test_df = test_df.copy()

    emp_median = train_df["person_emp_length"].median()
    train_df["person_emp_length"] = train_df["person_emp_length"].fillna(emp_median)
    test_df["person_emp_length"] = test_df["person_emp_length"].fillna(emp_median)

    grade_rate_medians = train_df.groupby("loan_grade")["loan_int_rate"].median()
    global_rate_median = train_df["loan_int_rate"].median()
    train_df["loan_int_rate"] = (
        train_df["loan_int_rate"]
        .fillna(train_df["loan_grade"].map(grade_rate_medians))
        .fillna(global_rate_median)
    )
    test_df["loan_int_rate"] = (
        test_df["loan_int_rate"]
        .fillna(test_df["loan_grade"].map(grade_rate_medians))
        .fillna(global_rate_median)
    )

    # Thống kê dải lãi suất tham chiếu theo hạng tín dụng trên tập train
    grade_rate_ranges = (
        train_df.groupby("loan_grade")["loan_int_rate"]
        .agg(["min", "max"])
        .round(2)
        .apply(lambda r: (float(r["min"]), float(r["max"])), axis=1)
        .to_dict()
    )

    # 4. Mã hóa biến phân loại (One-Hot Encoding) đồng bộ cột giữa train và test
    cat_cols = ["person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file"]
    X_train = pd.get_dummies(
        train_df.drop("loan_status", axis=1), columns=cat_cols, drop_first=True, dtype=int
    )
    y_train = train_df["loan_status"]

    X_test = pd.get_dummies(
        test_df.drop("loan_status", axis=1), columns=cat_cols, drop_first=True, dtype=int
    ).reindex(columns=X_train.columns, fill_value=0)
    y_test = test_df["loan_status"]

    # 5. Huấn luyện mô hình Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=200, max_depth=16, min_samples_leaf=2, random_state=42, n_jobs=-1
    )
    rf_model.fit(X_train, y_train)

    # Kiểm tra hiệu năng trên tập kiểm thử
    y_pred = rf_model.predict(X_test)
    y_prob = rf_model.predict_proba(X_test)[:, 1]
    acc = float(accuracy_score(y_test, y_pred))
    auc = float(roc_auc_score(y_test, y_prob))
    print(f"Hoàn tất huấn luyện | Số hồ sơ: {len(df):,} | Accuracy: {acc*100:.2f}% | ROC-AUC: {auc:.4f}")

    # 6. Đóng gói mô hình, danh sách cột và metadata vào cùng thư mục script
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "credit_rf_model.pkl")
    artifact = {
        "model": rf_model,
        "columns": list(X_train.columns),
        "metrics": {
            "accuracy": acc,
            "roc_auc": auc,
            "n_samples": int(len(df)),
        },
        "grade_rate_ranges": grade_rate_ranges,
    }
    joblib.dump(artifact, model_path, compress=3)
    print(f">>> Đã lưu thành công file mô hình: {model_path}")


if __name__ == "__main__":
    main()

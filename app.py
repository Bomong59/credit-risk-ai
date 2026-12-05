import os
import joblib
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Cấu hình trang
st.set_page_config(
    page_title="Hệ thống AI Dự đoán Rủi ro Tín dụng",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "credit_rf_model.pkl")
DEFAULT_PPP_RATE = 5000  # Hệ số quy đổi ngang giá thu nhập (5.000 VNĐ ≈ 1 USD dữ liệu Mỹ)

# CSS bảng màu pastel dễ thương, bo góc mềm mại và dễ đọc
st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #7C6FF6 0%, #B48CF2 52%, #F694C1 100%);
        color: #FFFFFF;
        padding: 1.5rem 1.85rem;
        border-radius: 20px;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 26px rgba(124, 111, 246, 0.22);
    }
    .hero-title {
        font-size: 1.68rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        line-height: 1.25;
        color: #FFFFFF;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        margin: 0 0 0.95rem 0;
        color: #FFF5FA;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
    }
    .metric-pill {
        background: rgba(255, 255, 255, 0.22);
        border: 1px solid rgba(255, 255, 255, 0.38);
        color: #FFFFFF;
        padding: 0.32rem 0.85rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        backdrop-filter: blur(4px);
    }
    .decision-card {
        padding: 1.2rem 1.45rem;
        border-radius: 18px;
        border: 1.5px solid;
        border-left-width: 7px;
        margin-bottom: 1rem;
        box-shadow: 0 6px 16px rgba(46, 41, 78, 0.06);
    }
    .decision-low {
        background: linear-gradient(135deg, #E8FFF6 0%, #F2FFFB 100%);
        border-color: #34D399;
        color: #065F46;
    }
    .decision-mid {
        background: linear-gradient(135deg, #FFF5E6 0%, #FFFBEB 100%);
        border-color: #FBBF24;
        color: #92400E;
    }
    .decision-high {
        background: linear-gradient(135deg, #FFEBF0 0%, #FFF5F7 100%);
        border-color: #FB7185;
        color: #9F1239;
    }
    .decision-title {
        font-size: 1.14rem;
        font-weight: 700;
        margin-bottom: 0.28rem;
    }
    .decision-desc {
        font-size: 0.94rem;
        margin: 0;
    }
    .vnd-helper {
        display: inline-block;
        background-color: #F5F1FF;
        color: #4C3F91;
        border: 1px solid #E3DAFF;
        padding: 0.28rem 0.7rem;
        border-radius: 10px;
        font-size: 0.83rem;
        margin-top: -0.25rem;
        margin-bottom: 0.75rem;
    }
    .factor-badge-good {
        background: #E8FFF6;
        color: #065F46;
        border: 1px solid #A7F3D0;
        padding: 0.45rem 0.7rem;
        border-radius: 12px;
        margin-bottom: 0.45rem;
        font-size: 0.9rem;
    }
    .factor-badge-risk {
        background: #FFF0F3;
        color: #9F1239;
        border: 1px solid #FECDD3;
        padding: 0.45rem 0.7rem;
        border-radius: 12px;
        margin-bottom: 0.45rem;
        font-size: 0.9rem;
    }
    div.stButton > button[kind="primary"] {
        border-radius: 14px;
        padding: 0.65rem 1.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #7C6FF6 0%, #EC6EAD 100%);
        border: none;
        box-shadow: 0 6px 16px rgba(124, 111, 246, 0.25);
    }
    div.stButton > button[kind="primary"]:hover {
        filter: brightness(1.04);
        box-shadow: 0 8px 20px rgba(236, 110, 173, 0.32);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def format_vnd(amount: float) -> str:
    """Định dạng số tiền VNĐ theo chuẩn dấu chấm phân cách hàng nghìn."""
    return f"{amount:,.0f}".replace(",", ".") + " VNĐ"


def format_vnd_short(amount: float) -> str:
    """Rút gọn số tiền lớn sang triệu / tỷ VNĐ để dễ đọc nhanh."""
    if amount >= 1_000_000_000:
        return f"{amount / 1_000_000_000:.2f} tỷ VNĐ".replace(".", ",")
    if amount >= 1_000_000:
        return f"{amount / 1_000_000:,.0f} triệu VNĐ".replace(",", ".")
    return format_vnd(amount)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


artifact = load_model()
model = artifact["model"]
model_columns = artifact["columns"]
metrics = artifact.get("metrics", {"accuracy": 0.9338, "roc_auc": 0.9339, "n_samples": 32409})
grade_rate_ranges = artifact.get("grade_rate_ranges", {})

# Từ điển hiển thị tiếng Việt
HOME_MAP = {
    "Sở hữu nhà hoàn toàn (OWN)": "OWN",
    "Đang trả góp mua nhà (MORTGAGE)": "MORTGAGE",
    "Đang thuê nhà (RENT)": "RENT",
    "Khác (OTHER)": "OTHER",
}
INTENT_MAP = {
    "Học tập / Giáo dục (EDUCATION)": "EDUCATION",
    "Kinh doanh / Khởi nghiệp (VENTURE)": "VENTURE",
    "Tiêu dùng cá nhân (PERSONAL)": "PERSONAL",
    "Sửa chữa nhà cửa (HOMEIMPROVEMENT)": "HOMEIMPROVEMENT",
    "Chi phí y tế (MEDICAL)": "MEDICAL",
    "Hợp nhất nợ cũ (DEBTCONSOLIDATION)": "DEBTCONSOLIDATION",
}
FEATURE_VN_NAMES = {
    "loan_percent_income": "Tỷ lệ vay / Thu nhập",
    "person_income": "Thu nhập hằng năm",
    "loan_int_rate": "Lãi suất khoản vay",
    "person_home_ownership_RENT": "Tình trạng đang thuê nhà",
    "loan_amnt": "Số tiền đề nghị vay",
    "loan_grade_D": "Hạng tín dụng D",
    "person_emp_length": "Thâm niên làm việc",
    "person_age": "Độ tuổi khách hàng",
    "person_home_ownership_OWN": "Sở hữu nhà riêng",
    "cb_person_cred_hist_length": "Độ dài lịch sử tín dụng",
    "cb_person_default_on_file_Y": "Tiền sử từng vỡ nợ",
    "loan_grade_E": "Hạng tín dụng E",
    "loan_grade_C": "Hạng tín dụng C",
}

# Các kịch bản mẫu (đơn vị VNĐ)
PRESETS = {
    "Tự nhập thủ công": None,
    "Kịch bản 1: Khách hàng An toàn (Duyệt tự động)": {
        "desc": "Thu nhập 30 triệu/tháng (360 triệu/năm), vay 40 triệu (11,1%), hạng A, chưa từng vỡ nợ.",
        "age": 32,
        "income_vnd": 360_000_000,
        "emp": 7,
        "home": "Đang trả góp mua nhà (MORTGAGE)",
        "intent": "Học tập / Giáo dục (EDUCATION)",
        "grade": "A",
        "amnt_vnd": 40_000_000,
        "rate": 7.5,
        "default": "Không (N)",
        "hist": 8,
    },
    "Kịch bản 2: Khách hàng Ranh giới (Thẩm định thủ công)": {
        "desc": "Thu nhập ~16,7 triệu/tháng (200 triệu/năm), vay 56 triệu (28%), thuê nhà, hạng C, lãi 13,5%.",
        "age": 27,
        "income_vnd": 200_000_000,
        "emp": 3,
        "home": "Đang thuê nhà (RENT)",
        "intent": "Sửa chữa nhà cửa (HOMEIMPROVEMENT)",
        "grade": "C",
        "amnt_vnd": 56_000_000,
        "rate": 13.5,
        "default": "Không (N)",
        "hist": 4,
    },
    "Kịch bản 3: Khách hàng Rủi ro cao (Khuyến nghị từ chối)": {
        "desc": "Thu nhập ~13,3 triệu/tháng (160 triệu/năm), vay 65 triệu (40,6%), hạng D, có tiền sử vỡ nợ.",
        "age": 24,
        "income_vnd": 160_000_000,
        "emp": 1,
        "home": "Đang thuê nhà (RENT)",
        "intent": "Hợp nhất nợ cũ (DEBTCONSOLIDATION)",
        "grade": "D",
        "amnt_vnd": 65_000_000,
        "rate": 16.5,
        "default": "Có (Y)",
        "hist": 3,
    },
}


def build_feature_row(
    age: int,
    income_usd: float,
    emp_length: int,
    home_val: str,
    intent_val: str,
    loan_grade: str,
    amnt_usd: float,
    loan_int_rate: float,
    loan_percent_income: float,
    default_val: str,
    cred_hist: int,
) -> pd.DataFrame:
    """Tạo vectơ đầu vào khớp đúng danh sách cột đã huấn luyện."""
    input_df = pd.DataFrame(0.0, index=[0], columns=model_columns)
    input_df["person_age"] = age
    input_df["person_income"] = income_usd
    input_df["person_emp_length"] = emp_length
    input_df["loan_amnt"] = amnt_usd
    input_df["loan_int_rate"] = loan_int_rate
    input_df["loan_percent_income"] = loan_percent_income
    input_df["cb_person_cred_hist_length"] = cred_hist

    for col_name in [
        f"person_home_ownership_{home_val}",
        f"loan_intent_{intent_val}",
        f"loan_grade_{loan_grade}",
        f"cb_person_default_on_file_{default_val}",
    ]:
        if col_name in input_df.columns:
            input_df[col_name] = 1
    return input_df


def validate_inputs(
    age: int,
    emp_length: int,
    cred_hist: int,
    loan_grade: str,
    loan_int_rate: float,
    loan_percent_income: float,
    income_usd: float,
) -> tuple[list[str], list[str]]:
    """Kiểm tra tính hợp lý của dữ liệu đầu vào trước khi dự đoán."""
    errors = []
    warnings = []

    if emp_length > max(0, age - 15):
        errors.append(
            f"Thâm niên làm việc (**{emp_length} năm**) không hợp lý so với độ tuổi (**{age} tuổi**)."
        )
    if cred_hist > max(0, age - 16):
        errors.append(
            f"Độ dài lịch sử tín dụng (**{cred_hist} năm**) không hợp lý so với độ tuổi (**{age} tuổi**)."
        )

    if loan_grade in grade_rate_ranges:
        min_r, max_r = grade_rate_ranges[loan_grade]
        if loan_int_rate < min_r or loan_int_rate > max_r:
            warnings.append(
                f"Lãi suất **{loan_int_rate:.1f}%/năm** nằm ngoài dải thông thường của hạng **{loan_grade}** "
                f"trong dữ liệu huấn luyện ({min_r:.2f}% – {max_r:.2f}%/năm)."
            )

    if loan_percent_income > 0.85:
        warnings.append(
            f"Khoản vay chiếm **{loan_percent_income*100:.1f}%** thu nhập năm, vượt ngưỡng tối đa (83%) trong dữ liệu lịch sử."
        )

    if income_usd < 14000:
        warnings.append(
            "Mức thu nhập quy đổi tương đương khá thấp so với mặt bằng dữ liệu gốc, "
            "mô hình có thể đánh giá xác suất rủi ro thận trọng hơn."
        )

    return errors, warnings


def draw_risk_gauge(prob_pct: float) -> plt.Figure:
    """Vẽ thanh thước đo rủi ro 3 vùng màu pastel kèm kim chỉ định vị trí PD%."""
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    fig.patch.set_facecolor("#FFFBFD")
    ax.set_facecolor("#FFFBFD")
    ax.set_xlim(-2, 102)
    ax.set_ylim(-0.35, 1.38)
    ax.axis("off")

    zones = [
        (0, 30, "#C6F6D5", "#1F8A70", "Rất an toàn\n(< 30%)"),
        (30, 30, "#FEEBC8", "#D97706", "Xem xét thêm\n(30% – 60%)"),
        (60, 40, "#FED7E2", "#D53F8C", "Rủi ro cao\n(≥ 60%)"),
    ]
    bar_y, bar_h = 0.25, 0.36
    for start, width, bg_col, txt_col, label in zones:
        rect = patches.FancyBboxPatch(
            (start + 0.6, bar_y),
            width - 1.2,
            bar_h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=bg_col,
            edgecolor=txt_col,
            linewidth=1.4,
        )
        ax.add_patch(rect)
        ax.text(
            start + width / 2,
            bar_y + bar_h / 2,
            label,
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=txt_col,
        )

    clamped = max(0.0, min(100.0, prob_pct))
    pin_color = "#10B981" if prob_pct < 30 else ("#F59E0B" if prob_pct < 60 else "#F43F5E")
    ax.plot([clamped, clamped], [bar_y - 0.08, bar_y + bar_h + 0.19], color="#2E294E", linewidth=2.4, zorder=5)
    ax.scatter([clamped], [bar_y + bar_h + 0.19], color=pin_color, edgecolors="#2E294E", s=80, zorder=6)

    label_x = max(10.0, min(90.0, clamped))
    ax.text(
        label_x,
        bar_y + bar_h + 0.35,
        f"PD: {prob_pct:.2f}%",
        ha="center",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
        color="#FFFFFF",
        bbox=dict(boxstyle="round,pad=0.4", facecolor=pin_color, edgecolor="none"),
    )

    for tick in [0, 30, 60, 100]:
        ax.text(tick, bar_y - 0.19, f"{tick}%", ha="center", va="top", fontsize=8.5, color="#5E548E", fontweight="bold")

    plt.tight_layout()
    return fig


def draw_top_features_chart() -> plt.Figure:
    """Biểu đồ top 7 yếu tố ảnh hưởng lớn nhất với bảng màu pastel trực quan."""
    pairs = sorted(zip(model_columns, model.feature_importances_), key=lambda x: x[1], reverse=True)[:7]
    labels = [FEATURE_VN_NAMES.get(col, col) for col, _ in reversed(pairs)]
    values = [val * 100 for _, val in reversed(pairs)]
    pastel_colors = ["#A5F3FC", "#A7F3D0", "#FDE68A", "#FBCFE8", "#DDD6FE", "#C4B5FD", "#8B80F9"]

    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    fig.patch.set_facecolor("#FFFBFD")
    ax.set_facecolor("#FFFBFD")
    bars = ax.barh(labels, values, color=pastel_colors[: len(labels)], edgecolor="#7C6FF6", linewidth=0.5, height=0.58)
    ax.set_xlabel("Mức độ đóng góp vào quyết định của mô hình (%)", color="#2E294E")
    ax.tick_params(colors="#2E294E")
    ax.set_xlim(0, max(values) * 1.24)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D8CEF6")
    ax.spines["bottom"].set_color("#D8CEF6")
    for bar, val in zip(bars, values):
        ax.text(val + 0.45, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.5, color="#2E294E", fontweight="bold")
    plt.tight_layout()
    return fig


# --- HERO HEADER ---
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-title">🌸 Hệ thống AI Hỗ trợ Thẩm định & Dự đoán Rủi ro Tín dụng</div>
        <div class="hero-subtitle">Sản phẩm thực nghiệm đồ án Tin học Kinh tế — Đánh giá xác suất vỡ nợ (PD) trực quan theo đơn vị VNĐ</div>
        <div class="badge-row">
            <span class="metric-pill">🤖 Random Forest</span>
            <span class="metric-pill">📚 {metrics['n_samples']:,} hồ sơ</span>
            <span class="metric-pill">✨ Accuracy: {metrics['accuracy']*100:.2f}%</span>
            <span class="metric-pill">📈 ROC-AUC: {metrics['roc_auc']:.4f}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- SIDEBAR ---
with st.sidebar:
    st.header("✨ Kịch bản Demo nhanh")
    selected_preset = st.selectbox("Chọn hồ sơ mẫu:", list(PRESETS.keys()))
    p = PRESETS[selected_preset]
    if p is not None:
        st.caption(f"📝 *{p['desc']}*")

    st.divider()
    st.subheader("💱 Quy đổi ngang giá (VNĐ → USD)")
    exchange_rate = st.number_input(
        "Hệ số quy đổi thu nhập (VNĐ / 1 USD gốc)",
        min_value=3_000,
        max_value=30_000,
        step=500,
        value=DEFAULT_PPP_RATE,
        help="Dữ liệu huấn luyện gốc lấy tại Mỹ (trung vị 55.000 USD/năm). Dùng hệ số ngang giá thu nhập 5.000 VNĐ/USD để phản ánh sát mặt bằng lương thực tế tại Việt Nam (~23 triệu/tháng).",
    )

    st.divider()
    st.subheader("🎨 Quy tắc phân tầng")
    st.success("🟢 **< 30%:** Duyệt vay tự động")
    st.warning("🟡 **30% – 60%:** Thẩm định thủ công")
    st.error("🔴 **≥ 60%:** Khuyến nghị từ chối")

    with st.expander("💡 Hướng dẫn sử dụng"):
        st.markdown(
            "1. Chọn nhanh **Hồ sơ mẫu** hoặc giữ **Tự nhập thủ công**.\n"
            "2. Nhập thông tin tài chính (VNĐ) và khoản vay ở 2 thẻ bên phải.\n"
            "3. Bấm **Đánh giá rủi ro tín dụng bằng AI** để xem điểm PD và khuyến nghị."
        )

# --- FORM NHẬP LIỆU ---
col1, col2 = st.columns(2, gap="large")

with col1:
    with st.container(border=True):
        st.subheader("👤 1. Thông tin cá nhân & Tài chính")
        age = st.number_input(
            "Độ tuổi khách hàng (năm)",
            min_value=18,
            max_value=90,
            value=p["age"] if p else 28,
            key=f"age_{selected_preset}",
            help="Tuổi hiện tại của người đứng tên vay.",
        )
        income_vnd = st.number_input(
            "Thu nhập hằng năm (VNĐ)",
            min_value=48_000_000,
            max_value=10_000_000_000,
            step=10_000_000,
            format="%d",
            value=p["income_vnd"] if p else 240_000_000,
            key=f"income_{selected_preset}",
            help="Tổng thu nhập gộp trong 12 tháng tính bằng VNĐ.",
        )
        income_usd = income_vnd / exchange_rate
        st.markdown(
            f"<div class='vnd-helper'>💵 <b>{format_vnd_short(income_vnd)}/năm</b> "
            f"(~{format_vnd_short(income_vnd / 12)}/tháng • ≈ {income_usd:,.0f} USD)</div>",
            unsafe_allow_html=True,
        )

        c1_a, c1_b = st.columns(2)
        with c1_a:
            emp_length = st.number_input(
                "Thâm niên làm việc (năm)",
                min_value=0,
                max_value=50,
                value=p["emp"] if p else 4,
                key=f"emp_{selected_preset}",
            )
        with c1_b:
            cred_hist = st.number_input(
                "Lịch sử tín dụng (năm)",
                min_value=0,
                max_value=40,
                value=p["hist"] if p else 5,
                key=f"hist_{selected_preset}",
                help="Số năm kể từ khi mở tài khoản/thẻ tín dụng đầu tiên.",
            )

        home_label = st.selectbox(
            "Tình trạng sở hữu nhà ở",
            list(HOME_MAP.keys()),
            index=list(HOME_MAP.keys()).index(p["home"]) if p else 2,
            key=f"home_{selected_preset}",
        )

with col2:
    with st.container(border=True):
        st.subheader("💳 2. Thông tin khoản vay đề nghị")
        loan_amnt_vnd = st.number_input(
            "Số tiền đề nghị vay (VNĐ)",
            min_value=5_000_000,
            max_value=2_000_000_000,
            step=5_000_000,
            format="%d",
            value=p["amnt_vnd"] if p else 50_000_000,
            key=f"amnt_{selected_preset}",
            help="Tổng giá trị khoản vay khách hàng đề nghị giải ngân.",
        )
        loan_amnt_usd = loan_amnt_vnd / exchange_rate
        st.markdown(
            f"<div class='vnd-helper'>💰 <b>{format_vnd_short(loan_amnt_vnd)}</b> "
            f"({format_vnd(loan_amnt_vnd)} • ≈ {loan_amnt_usd:,.0f} USD)</div>",
            unsafe_allow_html=True,
        )

        loan_int_rate = st.slider(
            "Lãi suất khoản vay (%/năm)",
            min_value=5.0,
            max_value=25.0,
            step=0.1,
            value=float(p["rate"]) if p else 11.0,
            key=f"rate_{selected_preset}",
        )

        c2_a, c2_b = st.columns(2)
        with c2_a:
            intent_label = st.selectbox(
                "Mục đích sử dụng vốn vay",
                list(INTENT_MAP.keys()),
                index=list(INTENT_MAP.keys()).index(p["intent"]) if p else 2,
                key=f"intent_{selected_preset}",
            )
        with c2_b:
            grade_list = ["A", "B", "C", "D", "E", "F", "G"]
            loan_grade = st.selectbox(
                "Hạng tín dụng xếp loại",
                grade_list,
                index=grade_list.index(p["grade"]) if p else 1,
                key=f"grade_{selected_preset}",
                help="Hạng A là tốt nhất; từ D trở xuống có rủi ro nợ xấu cao.",
            )

        default_list = ["Không (N)", "Có (Y)"]
        default_label = st.radio(
            "Tiền sử từng vỡ nợ trước đây (Credit Bureau)",
            default_list,
            horizontal=True,
            index=default_list.index(p["default"]) if p else 0,
            key=f"default_{selected_preset}",
        )

# --- CHỈ SỐ TÀI CHÍNH NHANH TRƯỚC KHI DỰ ĐOÁN ---
loan_percent_income = round(loan_amnt_vnd / income_vnd, 4)
est_yearly_interest = loan_amnt_vnd * (loan_int_rate / 100.0)
ratio_tag = "An toàn" if loan_percent_income < 0.2 else ("Cần lưu ý" if loan_percent_income < 0.3 else "Cao")

with st.container(border=True):
    m1, m2, m3 = st.columns(3)
    m1.metric("Thu nhập bình quân tháng", format_vnd_short(income_vnd / 12))
    m2.metric(
        "Tỷ lệ khoản vay / Thu nhập năm",
        f"{loan_percent_income*100:.2f}%",
        delta=ratio_tag,
        delta_color="normal" if loan_percent_income < 0.3 else "inverse",
    )
    m3.metric("Tiền lãi ước tính năm đầu", format_vnd_short(est_yearly_interest))

home_val = HOME_MAP[home_label]
intent_val = INTENT_MAP[intent_label]
default_val = "Y" if "Có" in default_label else "N"

# Kiểm tra ràng buộc đầu vào
validation_errors, validation_warnings = validate_inputs(
    age=age,
    emp_length=emp_length,
    cred_hist=cred_hist,
    loan_grade=loan_grade,
    loan_int_rate=loan_int_rate,
    loan_percent_income=loan_percent_income,
    income_usd=income_usd,
)

for err in validation_errors:
    st.error(f"❌ Dữ liệu không hợp lý: {err}")
for warn in validation_warnings:
    st.warning(f"⚠️ Lưu ý nghiệp vụ: {warn}")

current_snapshot = {
    "age": age,
    "income_vnd": income_vnd,
    "emp_length": emp_length,
    "home_val": home_val,
    "cred_hist": cred_hist,
    "loan_amnt_vnd": loan_amnt_vnd,
    "loan_int_rate": loan_int_rate,
    "intent_val": intent_val,
    "loan_grade": loan_grade,
    "default_val": default_val,
    "exchange_rate": exchange_rate,
    "loan_percent_income": loan_percent_income,
}

# Nút dự đoán
if st.button(
    "✨ Đánh giá rủi ro tín dụng bằng AI",
    type="primary",
    use_container_width=True,
    disabled=bool(validation_errors),
):
    input_df = build_feature_row(
        age=age,
        income_usd=income_usd,
        emp_length=emp_length,
        home_val=home_val,
        intent_val=intent_val,
        loan_grade=loan_grade,
        amnt_usd=loan_amnt_usd,
        loan_int_rate=loan_int_rate,
        loan_percent_income=loan_percent_income,
        default_val=default_val,
        cred_hist=cred_hist,
    )
    prob_default = float(model.predict_proba(input_df)[0][1])
    st.session_state["last_eval"] = {
        "prob_default": prob_default,
        "snapshot": current_snapshot,
    }

# --- HIỂN THỊ KẾT QUẢ PHÂN TÍCH ---
if "last_eval" in st.session_state:
    last_eval = st.session_state["last_eval"]
    snap = last_eval["snapshot"]
    prob_pct = last_eval["prob_default"] * 100
    safe_pct = 100.0 - prob_pct

    st.divider()
    if snap != current_snapshot:
        st.info(
            "ℹ️ Thông số đầu vào vừa thay đổi so với kết quả bên dưới. "
            "Hãy bấm **Đánh giá rủi ro tín dụng bằng AI** để cập nhật."
        )

    st.subheader("📊 Kết quả phân tích & Đề xuất phê duyệt")

    if prob_pct < 30:
        card_cls = "decision-low"
        card_title = "💚 KHUYẾN NGHỊ: PHÊ DUYỆT TỰ ĐỘNG (Mức rủi ro thấp)"
        card_desc = "Hồ sơ đáp ứng tiêu chuẩn an toàn tín dụng, có thể giải ngân nhanh theo quy trình chuẩn."
    elif prob_pct < 60:
        card_cls = "decision-mid"
        card_title = "🧡 KHUYẾN NGHỊ: CHUYỂN THẨM ĐỊNH THỦ CÔNG (Mức rủi ro trung bình)"
        card_desc = "Hồ sơ nằm ở vùng ranh giới. Cần chuyên viên kiểm tra thêm sao kê thu nhập hoặc tài sản bảo đảm."
    else:
        card_cls = "decision-high"
        card_title = "❤️ KHUYẾN NGHỊ: TỪ CHỐI PHÊ DUYỆT (Mức rủi ro cao)"
        card_desc = "Xác suất mất khả năng chi trả cao, tiềm ẩn rủi ro phát sinh nợ xấu lớn."

    st.markdown(
        f"""
        <div class="decision-card {card_cls}">
            <div class="decision-title">{card_title}</div>
            <p class="decision-desc">{card_desc}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    res_col1, res_col2 = st.columns([1.08, 1.18], gap="large")

    with res_col1:
        with st.container(border=True):
            k1, k2 = st.columns(2)
            k1.metric("Xác suất vỡ nợ (PD)", f"{prob_pct:.2f}%")
            k2.metric("Điểm an toàn ước tính", f"{safe_pct:.2f}%")

            st.caption(
                f"Hồ sơ đã đánh giá: Thu nhập **{format_vnd_short(snap['income_vnd'])}/năm** • "
                f"Vay **{format_vnd_short(snap['loan_amnt_vnd'])}** ({snap['loan_percent_income']*100:.2f}%) • "
                f"Hạng **{snap['loan_grade']}** • Lãi **{snap['loan_int_rate']:.1f}%/năm**"
            )

        risk_factors = []
        positive_factors = []

        if snap["loan_percent_income"] >= 0.30:
            risk_factors.append(
                f"Khoản vay chiếm <b>{snap['loan_percent_income']*100:.1f}%</b> thu nhập năm (vượt ngưỡng cảnh báo 30%)."
            )
        elif snap["loan_percent_income"] < 0.20:
            positive_factors.append(
                f"Tỷ lệ vay/thu nhập an toàn (<b>{snap['loan_percent_income']*100:.1f}%</b> < 20%)."
            )

        if snap["loan_grade"] in ["D", "E", "F", "G"]:
            risk_factors.append(
                f"Hạng tín dụng <b>{snap['loan_grade']}</b> thuộc nhóm dưới chuẩn (tỷ lệ vỡ nợ lịch sử từ 59% trở lên)."
            )
        elif snap["loan_grade"] in ["A", "B"]:
            positive_factors.append(f"Hạng tín dụng <b>{snap['loan_grade']}</b> thuộc nhóm chất lượng tốt.")

        if snap["loan_int_rate"] >= 13.5:
            risk_factors.append(
                f"Lãi suất <b>{snap['loan_int_rate']:.1f}%/năm</b> tạo áp lực trả lãi định kỳ cao."
            )
        elif snap["loan_int_rate"] <= 9.0:
            positive_factors.append(
                f"Lãi suất ưu đãi (<b>{snap['loan_int_rate']:.1f}%/năm</b>), áp lực trả nợ thấp."
            )

        if snap["home_val"] == "RENT":
            risk_factors.append("Đang <b>thuê nhà</b>, chịu thêm chi phí sinh hoạt cố định.")
        elif snap["home_val"] in ["OWN", "MORTGAGE"]:
            positive_factors.append("Có <b>nhà ở riêng / đang trả góp</b>, mức độ ổn định cư trú cao hơn.")

        if snap["intent_val"] in ["DEBTCONSOLIDATION", "MEDICAL"]:
            risk_factors.append("Mục đích vay thuộc nhóm <b>hợp nhất nợ / y tế</b> có tỷ lệ vỡ nợ lịch sử cao.")

        if snap["default_val"] == "Y":
            risk_factors.append("Có <b>tiền sử từng vỡ nợ</b> ghi nhận trên hồ sơ tín dụng.")
        else:
            positive_factors.append("Chưa ghi nhận tiền sử vỡ nợ trước đây.")

        if snap["emp_length"] >= 5:
            positive_factors.append(f"Thâm niên làm việc ổn định (<b>{snap['emp_length']} năm</b>).")

        f_col1, f_col2 = st.columns(2)
        with f_col1:
            with st.container(border=True):
                st.markdown("**🌿 Điểm tích cực**")
                if positive_factors:
                    for item in positive_factors:
                        st.markdown(f"<div class='factor-badge-good'>• {item}</div>", unsafe_allow_html=True)
                else:
                    st.write("• Chưa ghi nhận yếu tố giảm nhẹ nổi bật.")
        with f_col2:
            with st.container(border=True):
                st.markdown("**🍓 Tín hiệu rủi ro**")
                if risk_factors:
                    for item in risk_factors:
                        st.markdown(f"<div class='factor-badge-risk'>• {item}</div>", unsafe_allow_html=True)
                else:
                    st.write("• Không phát hiện chỉ báo rủi ro trọng yếu.")

    with res_col2:
        with st.container(border=True):
            st.markdown("**📏 Vị trí hồ sơ trên thang đo rủi ro (PD)**")
            gauge_fig = draw_risk_gauge(prob_pct)
            st.pyplot(gauge_fig)
            plt.close(gauge_fig)

        with st.expander("🔎 Xem mức độ quan trọng của các tiêu chí trong mô hình AI"):
            imp_fig = draw_top_features_chart()
            st.pyplot(imp_fig)
            plt.close(imp_fig)

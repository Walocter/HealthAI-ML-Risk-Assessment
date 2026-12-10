# 🩺 HealthAI — Hệ thống Hỗ trợ Phân tích và Đánh giá Nguy cơ Sức khỏe bằng Machine Learning

> **Đồ án Chuyên ngành Công nghệ Phần mềm** — Trường Đại học Công nghệ TP.HCM (HUTECH)  
> **Sinh viên thực hiện:** Nguyễn Thành Đạt (2380600450) · Trần Mộng Bình (2380600210)  
> **Giảng viên hướng dẫn:** ThS. Trương Thị Minh Châu  

---

## ⚠️ Tuyên bố Miễn trừ Trách nhiệm Y khoa (Medical Disclaimer)
**HealthAI** là công cụ công nghệ hỗ trợ **sàng lọc tham khảo và nâng cao nhận thức sức khỏe ban đầu**, sử dụng các mô hình học máy thống kê huấn luyện trên dữ liệu lâm sàng tổng hợp.
- **Không thay thế bác sĩ:** Hệ thống **tuyệt đối không** thực hiện chẩn đoán lâm sàng, chỉ định xét nghiệm hay kê đơn điều trị.
- **Khuyến nghị chuyên khoa:** Khi kết quả dự báo nằm trong *Vùng xám lâm sàng* hoặc *Nguy cơ Cao*, người dùng được khuyến nghị đến các cơ sở y tế chuyên khoa để được thăm khám trực tiếp.

---

## 🌟 Tính năng Nổi bật
1. **Quản lý Hồ sơ Sức khỏe & Nhân trắc học (UC01):**
   - Tự động tính chỉ số **BMI** và phân loại thể trạng theo chuẩn **WPRO dành cho người Châu Á**.
   - Lưu trữ tiền sử bệnh lý gia đình, bệnh nền cá nhân, thói quen sinh hoạt và tự động đồng bộ sang bước đánh giá nguy cơ.
2. **Sàng lọc Đa bệnh lý & Kiểm tra Biên Sinh học (UC02):**
   - Nhập liệu một lần (14 chỉ số xét nghiệm chia 3 nhóm) để đánh giá đồng thời 3 nhóm bệnh chuyển hóa liên quan: **Tim mạch**, **Tiểu đường Type 2** và **Bệnh thận mạn (CKD)**.
   - **Data Validation thời gian thực:** Chặn giá trị phi lý sinh học (`ValidMin`–`ValidMax`), bắt lỗi huyết áp nghịch lý (`SYS_BP <= DIA_BP`), tự động quy đổi Creatinin (`µmol/L` → `mg/dL`) và tính độ lọc cầu thận **eGFR theo công thức CKD-EPI 2021**.
   - **Sàng lọc thích ứng khi thiếu chỉ số (Uncertainty-Aware Monte Carlo):** Mô phỏng Monte Carlo (`N = 100`) trên các phân vị `Q10–Q90` để trả về khoảng dao động nguy cơ `[P10 – P90]` và đề xuất **Top-1 chỉ số cần xét nghiệm bổ sung**.
3. **Explainable AI (TreeSHAP) & Mô phỏng What-If (UC03):**
   - Bóc tách đóng góp từng chỉ số bằng **TreeSHAP** (yếu tố tăng nguy cơ `+` màu đỏ vs yếu tố bảo vệ `-` màu xanh) kèm bộ sinh nhận định tiếng Việt tự động (NLG) và **Hiệu ứng Domino Tim – Thận – Chuyển hóa**.
   - **Actionable Counterfactual Simulator (What-If):** Khóa cứng các biến bất biến (Tuổi, Giới tính, Tiền sử gia đình), cho phép điều chỉnh cân nặng, huyết áp, đường huyết, mỡ máu hoặc tự động tìm kịch bản thay đổi nỗ lực nhỏ nhất (chuẩn L1).
4. **Dashboard Theo dõi & Xuất Báo cáo Y tế PDF (UC04):**
   - Biểu đồ xu hướng biến động nguy cơ 6 tháng qua (`Chart.js`), lưu lịch sử các lần đo và xuất phiếu báo cáo y tế tiếng Việt chuẩn hóa (`html2pdf.js`).
5. **Phân hệ Quản trị & MLOps (UC05):**
   - Giám sát độ đo thực nghiệm trên tập Test (`Accuracy`, `Precision`, `Recall`, `F1`, `F2`, `PR-AUC`, `Brier Score`) và bảng **Kiểm toán Công bằng (Fairness Audit)** theo Giới tính & Nhóm tuổi.
   - **Dual-Threshold Triage (`t_low`, `t_high`):** Tinh chỉnh ngưỡng kép trên tập Validation để cập nhật trực tiếp Ma trận nhầm lẫn (`TP, FP, TN, FN`) và phân tầng 3 vùng (*An toàn / Vùng xám lâm sàng / Nguy cơ Cao*).

---

## 🏗️ Kiến trúc & Cấu trúc Thư mục

- `app/database.py`: Khởi tạo CSDL SQLite 8 bảng chuẩn hóa, PBKDF2-SHA256 & seed dữ liệu demo.
- `app/ml_engine.py`: Pipeline suy luận ML, CKD-EPI 2021, TreeSHAP, Monte Carlo & What-If.
- `app/main.py`: FastAPI RESTful API, Signed Bearer Token (HMAC-SHA256) & bảo vệ IDOR/RBAC.
- `ml/train_models.py`: Sinh dữ liệu lâm sàng tổng hợp, huấn luyện & hiệu chỉnh 3 mô hình ML.
- `artifacts/`: Chứa 3 tệp `.joblib` và `metadata.json`.
- `static/`: Giao diện Web SPA (`index.html`, `style.css`, `app.js`).
- `tests/test_api.py`: Bộ kiểm thử tự động độc lập (`pytest`).
- `Dockerfile` & `docker-compose.yml`: Đóng gói container kèm volume lưu trữ bền vững.

---

## 📊 Hiệu năng Mô hình Học máy (Tập Kiểm thử Độc lập)

| Nhóm bệnh lý | Thuật toán | Accuracy | Precision | Recall (Ưu tiên) | F1-Score | F2-Score | PR-AUC | Brier Score | Ngưỡng kép `(t_low, t_high)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tim mạch** | XGBoost + CalibratedCV | 87.24% | 69.28% | **87.79%** | 77.44% | 83.33% | 0.8549 | 0.0836 | `(0.250, 0.710)` |
| **Tiểu đường Type 2** | LightGBM + CalibratedCV | 84.76% | 68.39% | **87.42%** | 76.74% | 82.81% | 0.8534 | 0.0965 | `(0.305, 0.520)` |
| **Bệnh thận mạn (CKD)** | Random Forest + CalibratedCV | 89.90% | 73.75% | **91.47%** | 81.66% | 87.28% | 0.8839 | 0.0711 | `(0.275, 0.545)` |

---

## 🚀 Hướng dẫn Cài đặt & Chạy Ứng dụng

1. Kích hoạt môi trường ảo: `.venv\Scripts\activate`
2. Khởi tạo CSDL & Huấn luyện mô hình: `python -m app.database` và `python -m ml.train_models`
3. Khởi động máy chủ FastAPI: `uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload`
4. Truy cập ứng dụng tại: **http://127.0.0.1:8000**

---

## 🔑 Tài khoản Demo Mặc định
- **Người dùng (User Portal):** `dat.nguyen@healthai.vn` / `123456` *(Đã nạp sẵn lịch sử 6 kỳ đo từ T7/2026 – T12/2026)*
- **Quản trị viên (Admin Portal):** `admin@healthai.vn` / `admin123`
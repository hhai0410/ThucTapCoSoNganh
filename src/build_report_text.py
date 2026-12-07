"""Generate paste-ready report prose from the recorded final experiment.

Does not edit DOCX, fit a model, or alter the application.
Run: venv/Scripts/python.exe src/build_report_text.py
"""
import hashlib
import html
import json
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Report/bo_sung_final"


def number(v, digits=4):
    return f"{v:.{digits}f}".replace(".", ",")


def percent(v, digits=2):
    return number(v * 100, digits) + "%"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tung_doan").mkdir(exist_ok=True)
    source = ROOT / "outputs/final/validation_metrics.json"
    report = json.loads(source.read_text(encoding="utf-8"))
    model = joblib.load(ROOT / "outputs/final/model_pipeline.pkl")
    best = next(x for x in report["results"] if x["model"] == report["selected"])
    m = best["holdout"]
    tn, fp = m["confusion_matrix"][0]
    fn, tp = m["confusion_matrix"][1]
    n_test = tn + fp + fn + tp
    n_positive = fn + tp
    total = report["metadata"]["rows"]
    train_cm = best["cv"]["confusion_matrix"]
    train_pos = sum(train_cm[1])
    train_neg = sum(train_cm[0])
    train_n = train_pos + train_neg
    t = number(m["threshold"], 8)
    sections = []

    def add(title, where, body):
        sections.append((title, where, body.strip()))

    add("Công nghệ sử dụng", "Thay nội dung 1.4.1–1.4.3, giữ các tiêu đề tương ứng khi chia đoạn.", """
Hệ thống sử dụng Python cho khối học máy và Backend. Pandas và NumPy hỗ trợ xử lý dữ liệu bảng; scikit-learn cung cấp các bộ biến đổi, thuật toán baseline, kiểm định chéo và độ đo đánh giá; imbalanced-learn cung cấp SMOTE và pipeline có bước lấy mẫu lại. Nhóm so sánh Logistic Regression, Random Forest, XGBoost và LightGBM. SHAP được sử dụng để giải thích đầu ra của mô hình; matplotlib hỗ trợ tạo biểu đồ thực nghiệm và joblib phục vụ lưu, nạp pipeline.

Backend được xây dựng bằng FastAPI và chạy trên Uvicorn, sử dụng Pydantic để kiểm tra dữ liệu đầu vào. Frontend sử dụng HTML, CSS và JavaScript thuần; biểu đồ lịch sử được vẽ bằng HTML Canvas, không phụ thuộc Chart.js từ CDN. Trình duyệt giao tiếp với API bằng HTTP và JSON trong môi trường local. Các chức năng chia thành ba vai trò: người dùng, bác sĩ và quản trị viên.

SQLite kết hợp SQLAlchemy được sử dụng để lưu tài khoản và lịch sử sàng lọc. JWT phục vụ xác thực, bcrypt phục vụ băm mật khẩu, còn cryptography/Fernet mã hóa một số trường nhạy cảm trước khi lưu. Dự án được tổ chức dưới dạng mã nguồn, môi trường ảo Python và danh sách thư viện trong requirements.txt để hỗ trợ cài đặt và tái lập. Phạm vi hiện tại là ứng dụng web chạy local phục vụ nghiên cứu và trình diễn đề tài sinh viên.
""")
    add("Tiền xử lý dữ liệu", "Thay nội dung 2.1.3.1–2.1.3.3; có thể chia ba đoạn dưới các tiêu đề cũ.", """
Ba biến số age, avg_glucose_level và bmi được xử lý bằng SimpleImputer(strategy='median'), sau đó chuẩn hóa bằng StandardScaler. Các tham số trung vị, trung bình và độ lệch chuẩn chỉ được học từ tập train hoặc phần train của từng fold, rồi áp dụng sang phần dữ liệu cần đánh giá. Phương pháp này giữ lại các bản ghi thiếu BMI và hạn chế việc sử dụng thông tin của tập kiểm tra trong bước biến đổi.

Năm biến phân loại gender, ever_married, work_type, Residence_type và smoking_status được điền giá trị phổ biến nhất bằng SimpleImputer(strategy='most_frequent'), sau đó mã hóa bằng OneHotEncoder(handle_unknown='ignore', sparse_output=False). Hai biến hypertension và heart_disease được giữ nguyên dưới dạng nhị phân 0/1. Trong pipeline đã triển khai, 10 thuộc tính gốc được biến đổi thành 21 đặc trưng số hóa. Hai biến ever_married và Residence_type cũng dùng One-Hot Encoding, không sử dụng Label Encoding riêng.

StandardScaler đưa các biến số về thang đo có trung bình xấp xỉ 0 và độ lệch chuẩn xấp xỉ 1 trên dữ liệu được fit, nhưng không bảo đảm dữ liệu trở thành phân phối Gaussian. Các phép biến đổi được đóng gói trong ColumnTransformer để dữ liệu suy luận được xử lý nhất quán với dữ liệu huấn luyện.
""")
    add("Xử lý mất cân bằng lớp", "Thay nội dung 2.1.3.4; thay diễn giải Hình 2.6 cũ.", f"""
Bộ dữ liệu có sự mất cân bằng lớp rõ rệt nên nhóm khảo sát hai hướng xử lý: không lấy mẫu lại kết hợp khảo sát trọng số lớp, và SMOTE được thực hiện bên trong từng fold train. Cấu hình SMOTE sử dụng random_state=42 và sampling_strategy=0.5; tham số này mô tả tỷ lệ số mẫu lớp thiểu số so với lớp đa số sau lấy mẫu lại, không phải tỷ lệ hai lớp bằng nhau.

Cấu hình XGBoost được chọn cuối cùng không sử dụng SMOTE mà áp dụng scale_pos_weight=15. Pipeline triển khai được fit trên {train_n:,} mẫu train gốc, gồm {train_neg:,} mẫu nhãn 0 và {train_pos} mẫu nhãn 1. Các tệp train_resampled.npz và biểu đồ 7.778 mẫu cân bằng thuộc quy trình giai đoạn trước, không phải đầu vào trực tiếp của mô hình cuối.
""".replace("4,088", "4.088").replace("3,889", "3.889"))
    add("Quy trình tiền xử lý tổng thể", "Thay toàn bộ 2.1.3.5.", """
Quy trình bắt đầu bằng việc đọc dữ liệu gốc, loại cột định danh id, loại bản ghi trùng nếu có và tách nhãn stroke. Dữ liệu được chia phân tầng thành train và tập kiểm tra phát triển theo tỷ lệ 80/20 với random_state=42. Trong mỗi fold train, các bước điền thiếu, chuẩn hóa, mã hóa và lấy mẫu lại nếu có chỉ được fit trên phần train của fold đó.

Ba biến số được điền trung vị và chuẩn hóa; năm biến phân loại được điền giá trị phổ biến nhất và One-Hot Encoding; hai biến nhị phân được giữ nguyên. Nhóm sử dụng imblearn.pipeline.Pipeline để có thể khảo sát cả cấu hình SMOTE và cấu hình passthrough. Sau quá trình tìm kiếm tham số và chọn ngưỡng trên train, mô hình được đánh giá trên tập kiểm tra phát triển rồi lưu cùng bộ biến đổi, ngưỡng quyết định và metadata phục vụ triển khai.
""")
    add("Quy trình huấn luyện", "Thay toàn bộ 2.2.1.", f"""
Quy trình huấn luyện cuối được thực hiện bởi src/train_validated.py, đọc trực tiếp data/raw/healthcare-dataset-stroke-data.csv. Sau khi loại id và kiểm tra bản ghi trùng, dữ liệu có {total:,} mẫu với 10 thuộc tính đầu vào và biến mục tiêu stroke. Nhóm chia dữ liệu bằng train_test_split(test_size=0.2, stratify=y, random_state=42), thu được {train_n:,} mẫu train và {n_test:,} mẫu kiểm tra phát triển. Tập train có {train_neg:,} mẫu nhãn 0, {train_pos} mẫu nhãn 1; tập kiểm tra phát triển có {tn+fp} mẫu nhãn 0 và {n_positive} mẫu nhãn 1.

Nhóm so sánh Logistic Regression làm baseline với Random Forest, XGBoost và LightGBM. Trong quá trình kiểm định chéo, tiền xử lý và SMOTE nếu được chọn đều nằm trong pipeline của fold train. Các cấu hình không dùng SMOTE cũng được khảo sát để so sánh với cơ chế trọng số lớp. Sau khi tìm tham số bằng ROC-AUC, nhóm sử dụng dự đoán ngoài fold trên train để chọn ngưỡng ưu tiên độ nhạy và lựa chọn một mô hình cây cho triển khai.

Tập kiểm tra phát triển được giữ riêng trong từng lần huấn luyện, nhưng đã được quan sát qua nhiều vòng phát triển và điều chỉnh chính sách độ nhạy. Do đó, các kết quả cuối không được coi là kiểm định hoàn toàn độc lập. OOF hiện tại cũng không phải nested cross-validation vì tham số được chọn trên train trước khi tính lại OOF. Khả năng khái quát hóa cần được kiểm tra thêm trên một tập dữ liệu ngoài chưa sử dụng.
""".replace("5,110", "5.110").replace("4,088", "4.088").replace("3,889", "3.889").replace("1,022", "1.022"))
    shap_items = sorted([(k, v) for k, v in model.global_shap_.items() if v > 1e-9], key=lambda kv: kv[1], reverse=True)
    shap_text = "; ".join(f"{k}: {number(v,6)}" for k, v in shap_items)
    add("Phân tích đóng góp thuộc tính", "Thay toàn bộ 2.2.2; số liệu Bảng 2.6 lấy ở bảng đính kèm và Hình 2.7 mới.", f"""
Nhóm sử dụng trung bình trị tuyệt đối của SHAP để mô tả mức độ đóng góp của các đặc trưng trên mẫu khảo sát. Với artifact đang triển khai, thống kê tổng thể được lưu trong thuộc tính global_shap_ trên 200 mẫu khảo sát từ bộ dữ liệu phát triển. Các đặc trưng có giá trị khác 0 gồm {shap_text}. Các giá trị này nằm trên thang đầu ra thô của mô hình, không phải tỷ lệ phần trăm.

Độ tuổi có mức đóng góp lớn nhất trong mẫu khảo sát, tiếp theo là BMI, đường huyết và tiền sử tăng huyết áp. Một số cột One-Hot có đóng góp bằng 0 trên mẫu này; kết quả đó không chứng minh các thuộc tính tương ứng không có ý nghĩa y học. Nhóm giữ đủ 10 trường đầu vào trong pipeline và không sử dụng SHAP như bằng chứng quan hệ nhân quả.

Thống kê trên gắn với artifact và mẫu khảo sát của phiên bản đang báo cáo. Nếu huấn luyện lại hoặc thay mẫu dùng để tổng hợp SHAP, bảng và biểu đồ cần được cập nhật. Script huấn luyện hiện tổng hợp SHAP trên 200 mẫu train nên kết quả tổng thể có thể khác mẫu khảo sát của artifact đã giao.
""")
    add("Tinh chỉnh siêu tham số và ngưỡng", "Thay toàn bộ 2.2.3; chèn Bảng 2.7 mới từ phần bảng phía dưới.", f"""
Nhóm sử dụng RandomizedSearchCV với StratifiedKFold(n_splits=5, shuffle=True, random_state=42) và scoring='roc_auc' để tìm các cấu hình phân biệt hai lớp tốt hơn. Logistic Regression khảo sát 8 cấu hình ngẫu nhiên; Random Forest, XGBoost và LightGBM khảo sát 12 cấu hình mỗi mô hình. Không gian tìm kiếm bao gồm độ phức tạp mô hình, điều chuẩn, trọng số lớp và lựa chọn sampler giữa passthrough với SMOTE(sampling_strategy=0.5).

Sau khi chọn tham số trong từng họ mô hình, nhóm tính điểm dự đoán ngoài fold trên train. Hàm choose_threshold() sử dụng đường Precision–Recall để chọn ngưỡng có F2 lớn nhất trong các ngưỡng đạt Recall OOF từ 97,5% trở lên. F2 được sử dụng ở bước chọn ngưỡng; ROC-AUC vẫn là scoring của bước tìm kiếm tham số. Các ngưỡng ứng viên lấy từ điểm dự đoán, không quét bước cố định 0,01. Việc thay một ngưỡng phân loại không làm thay đổi ROC-AUC của cùng tập điểm đầu ra.

XGBoost cuối sử dụng n_estimators=180, max_depth=2, learning_rate=0.02, min_child_weight=15, reg_lambda=20, subsample=1.0, scale_pos_weight=15 và random_state=42; bước SMOTE là passthrough. Ngưỡng mặc định là {t}. Mức ràng buộc Recall OOF trên train không phải bảo đảm độ nhạy tương tự trên mọi tập dữ liệu mới.
""")
    baseline = next(x["holdout"] for x in report["results"] if x["model"] == "Logistic Regression")
    light = next(x["holdout"] for x in report["results"] if x["model"] == "LightGBM")
    add("Lựa chọn mô hình triển khai", "Thay toàn bộ 2.2.4; dùng Hình 2.8–2.9/bảng kết quả mới thay ảnh console cũ.", f"""
Nhóm lựa chọn mô hình triển khai trong ba họ Random Forest, XGBoost và LightGBM dựa trên Precision OOF tại ngưỡng đáp ứng ràng buộc độ nhạy trên train; nếu Precision bằng nhau thì ưu tiên ROC-AUC OOF. Logistic Regression được giữ làm baseline tham chiếu. Theo tiêu chí này, XGBoost được chọn làm mô hình chính. Hệ thống không sử dụng Voting hoặc Stacking giữa ba pipeline.

Trên tập kiểm tra phát triển, XGBoost đạt Recall {percent(m['recall'])}, Precision {percent(m['precision'])}, F1 {number(m['f1'])}, F2 {number(m['f2'])} và ROC-AUC {number(m['roc_auc'])}. So với Logistic Regression, mô hình phát hiện thêm {tp-baseline['confusion_matrix'][1][1]} mẫu dương tính nhưng tăng {fp-baseline['confusion_matrix'][0][1]} cảnh báo giả và giảm Specificity. LightGBM cũng đạt Recall {percent(light['recall'])}, nhưng tạo {light['confusion_matrix'][0][1]} FP so với {fp} FP của XGBoost. Các kết quả thể hiện sự đánh đổi giữa phát hiện mẫu dương tính và cảnh báo nhầm, không chứng minh một mô hình vượt trội ở mọi độ đo.

Pipeline được lưu tại outputs/models/model_pipeline.pkl, gồm bộ tiền xử lý, classifier, ngưỡng quyết định và metadata. File best_model_week5.pkl chứa cùng mô hình mới dưới tên tương thích; không phải một mô hình LightGBM khác được phối hợp khi suy luận.
""")
    add("Yêu cầu chức năng và phi chức năng", "Thay đoạn mô tả yêu cầu ở 2.3.1, trước danh sách use case.", """
Hệ thống phục vụ ba vai trò. Người dùng nhập 10 thông tin sức khỏe, xem điểm mô hình, phần giải thích SHAP và lịch sử cá nhân. Bác sĩ tạo hoặc tra cứu hồ sơ, xem lịch sử bệnh nhân, sàng lọc cho hồ sơ được chọn, tùy chỉnh ngưỡng cảnh báo, nhập danh sách CSV/XLSX, lọc các ca vượt ngưỡng và xuất báo cáo. Quản trị viên quản lý vai trò, khóa hoặc xóa tài khoản, theo dõi thống kê và lịch sử toàn hệ thống, xem thông tin mô hình và thực hiện nạp lại model.

Trong chế độ demo local, giao diện cho phép chọn vai trò Người dùng/Bác sĩ khi đăng ký và cung cấp ba nút đăng nhập nhanh bằng tài khoản mẫu. Dữ liệu sức khỏe khởi tạo trong tài khoản mẫu là dữ liệu giả phục vụ trình diễn. Khi DEMO_MODE=0, đăng nhập demo bị vô hiệu hóa và quyền bác sĩ cần được Admin cấp; đăng ký công khai không cấp quyền admin.

Yêu cầu phi chức năng gồm kiểm tra schema dữ liệu, phân quyền theo vai trò, hiển thị thông báo giới hạn của hệ thống và mục tiêu phản hồi dưới 2 giây trong điều kiện local. JWT phục vụ xác thực, bcrypt băm mật khẩu và Fernet mã hóa một số trường nhạy cảm. Hệ thống chưa triển khai HTTPS local, chưa mã hóa toàn bộ SQLite và chưa có bằng chứng tuân thủ tiêu chuẩn y tế hoặc HIPAA.
""")
    add("UC01 Đăng ký và đăng nhập", "Thay nội dung UC01 tại phụ lục A. Giữ tên các ô trong bảng/mẫu của trường.", """
Actor chính: Người dùng, Bác sĩ và Quản trị viên.

Mô tả: Người dùng tạo tài khoản hoặc đăng nhập để truy cập các chức năng theo vai trò. Đăng ký mới và đăng nhập là hai luồng tách biệt; đăng ký thành công chưa tự cấp JWT.

Tiền điều kiện: Backend và cơ sở dữ liệu sẵn sàng. Hậu điều kiện: tài khoản được tạo sau đăng ký; sau đăng nhập, trình duyệt lưu JWT và chuyển tới phân hệ phù hợp.

Luồng đăng ký: Người dùng nhập họ tên, email, mật khẩu, mật khẩu xác nhận và khu vực tùy chọn. Trong demo có thể chọn Người dùng hoặc Bác sĩ. Frontend kiểm tra dữ liệu rồi gọi POST /auth/register. Backend kiểm tra email, dữ liệu và vai trò, băm mật khẩu, lưu tài khoản và trả HTTP 201. Người dùng tiếp tục đăng nhập bằng tài khoản vừa tạo.

Luồng đăng nhập: Frontend gọi POST /auth/login với email và mật khẩu. Backend kiểm tra mật khẩu và trạng thái hoạt động. Nếu hợp lệ, Backend trả access_token và role; giao diện chuyển người dùng sang trang sàng lọc, bác sĩ/admin sang trang quản lý tương ứng. Chế độ demo còn có POST /auth/demo/{role} để truy cập tài khoản mẫu mà không nhập mật khẩu.

Ngoại lệ: Sai thông tin đăng nhập trả HTTP 401; tài khoản bị khóa trả 403; email trùng hoặc dữ liệu không hợp lệ bị từ chối. Đăng ký công khai không cho phép tạo admin. Khi demo tắt, quyền bác sĩ do Admin cấp.
""")
    add("UC02 Thực hiện sàng lọc", "Thay nội dung các ô Bảng 2.8, lần lượt theo các nhãn dưới đây.", f"""
Actor chính: Người dùng; bác sĩ khi thực hiện sàng lọc cho hồ sơ bệnh nhân.

Mô tả: Tài khoản đã đăng nhập nhập 10 thông tin sức khỏe để nhận điểm đầu ra của mô hình, nhãn theo ngưỡng áp dụng và các đóng góp SHAP. Điểm này chưa được hiệu chuẩn thành xác suất mắc bệnh thực tế.

Tiền điều kiện: JWT hợp lệ, tài khoản đang hoạt động, mô hình sẵn sàng. Với bác sĩ, hồ sơ bệnh nhân cần được chọn trước khi gửi kết quả vào hồ sơ đó.

Hậu điều kiện: Giao diện hiển thị điểm, nhãn, ngưỡng và SHAP; một bản ghi được lưu trong history, gắn với user_id của hồ sơ được sàng lọc.

Luồng chính: Người dùng mở trang sàng lọc, nhập đủ 10 trường hoặc chọn Điền dữ liệu mẫu, rồi nhấn Phân tích nguy cơ. Frontend kiểm tra dữ liệu và gửi POST /predict kèm JWT. Bác sĩ có thể gửi patient_id và cutoff. Backend xác thực, chuyển dữ liệu thành DataFrame, gọi predict_proba, áp dụng ngưỡng và tính SHAP. Dữ liệu đầu vào, kết quả, ngưỡng, người thực hiện và SHAP được lưu trong JSON mã hóa tại history.action. Backend trả prediction_result, risk_probability, threshold, message, shap và shap_unit để giao diện hiển thị.

Quy tắc màu: Gọi p là điểm mô hình và t là ngưỡng áp dụng. Màu đỏ khi p>=t; màu vàng khi t/2<=p<t; màu xanh khi p<t/2. Ngưỡng mặc định t={t}; bác sĩ có thể chọn ngưỡng khác trong request. Các màu chỉ là quy ước hiển thị, không phải phân tầng nguy cơ lâm sàng.

Ngoại lệ: Frontend chặn trường thiếu/sai kiểu; API trả 422 nếu dữ liệu không đạt schema, 401 nếu token không hợp lệ, 403 nếu tài khoản khóa hoặc không đủ quyền và 503 nếu mô hình hoặc SHAP chưa sẵn sàng. Hệ thống không trả kết quả nguy cơ 0% thay cho lỗi mô hình.
""")
    add("UC03 Xem lịch sử cá nhân", "Thay nội dung Bảng 2.9; thay Chart.js bằng Canvas.", """
Actor chính: Người dùng đã đăng nhập. Mục đích: xem lại các lần sàng lọc thuộc tài khoản của mình và diễn biến điểm mô hình theo thời gian.

Luồng chính: Người dùng chọn Lịch sử của tôi. Frontend gửi GET /history kèm JWT. Backend xác thực và truy vấn history theo user_id của tài khoản, sắp xếp theo timestamp và id. Kết quả trả về gồm các thông tin đã lưu trong JSON lịch sử, nhãn, ngưỡng và thời gian chuyển sang UTC+7. Giao diện dùng JavaScript và HTML Canvas để vẽ diễn biến, đồng thời trình bày bảng ngày đo, đường huyết, BMI, điểm, ngưỡng và kết quả. Biểu đồ theo thời gian tăng dần; bảng các lần đo gần đây hiển thị lần mới trước.

Ngoại lệ: API trả 401 khi thiếu token hoặc token hết hạn; trang HTML đưa người chưa đăng nhập về trang đăng nhập. Nếu chưa có lịch sử, API trả mảng rỗng và giao diện hiển thị trạng thái chưa có dữ liệu. Bản ghi của tài khoản khác không xuất hiện trong lịch sử cá nhân.
""")
    add("UC04 Hồ sơ và sàng lọc của bác sĩ", "Thay Bảng 2.10; có thể tách các luồng mở rộng theo mẫu trường.", """
Actor chính: Bác sĩ, role=doctor. Tiền điều kiện: đã đăng nhập và tài khoản đang hoạt động. Hậu điều kiện: hồ sơ và lịch sử của bệnh nhân được hiển thị; kết quả sàng lọc mới được lưu đúng hồ sơ khi bác sĩ thực hiện phân tích.

Luồng tra cứu: Giao diện gọi GET /doctor/patients, có thể gửi q để tìm theo họ tên hoặc email. Backend lấy các tài khoản role=user làm danh sách hồ sơ. Khi bác sĩ chọn một hồ sơ, giao diện gọi GET /doctor/patient/{patient_id}/history để hiển thị bảng và biểu đồ. Bác sĩ có thể tạo hồ sơ bằng POST /doctor/patients với họ tên, khu vực; hồ sơ này không yêu cầu bệnh nhân cung cấp mật khẩu hoặc đăng nhập.

Luồng sàng lọc cá nhân: Bác sĩ chọn hồ sơ, nhập 10 thuộc tính và tùy chọn ngưỡng. POST /predict nhận patient_id và cutoff; hệ thống lưu kết quả về lịch sử bệnh nhân, đồng thời ghi người thực hiện trong nội dung JSON. Ngưỡng đã dùng được lưu để việc diễn giải lịch sử không phụ thuộc ngưỡng mặc định của các phiên bản sau.

Luồng hàng loạt: Bác sĩ tải CSV mẫu hoặc gửi CSV UTF-8/XLSX tới POST /doctor/batch. Tệp tối đa 100 dòng, 2 MB và cần đủ 10 cột sức khỏe. patient_id là tùy chọn; nếu không có, mỗi dòng hợp lệ tạo hồ sơ mới. Hệ thống phản hồi kết quả hoặc lỗi theo từng dòng, cho phép lọc những dòng vượt ngưỡng. Các dòng thành công có thể đã được lưu dù dòng khác bị lỗi; toàn bộ tệp không được xử lý như một transaction nguyên khối.

Ngoại lệ: Tài khoản không có quyền bác sĩ bị chặn; hồ sơ không tồn tại trả 404. Tệp sai định dạng, thiếu cột hoặc dữ liệu sai bị thông báo lỗi tương ứng. Chức năng nhập hàng loạt không thay thế kiểm tra chất lượng dữ liệu và đánh giá chuyên môn của bác sĩ.
""")
    add("UC05 Xuất báo cáo", "Thay UC05 phụ lục A.", """
Actor chính: Bác sĩ đã đăng nhập. Mục đích: xuất bảng tổng hợp kết quả sàng lọc để lưu trữ hoặc tham khảo ngoại tuyến.

Luồng chính: Bác sĩ chọn Excel hoặc PDF và nhấn Xuất báo cáo. Frontend gọi GET /doctor/export?format=xlsx hoặc format=pdf kèm JWT. Backend lấy các hồ sơ users có role=user và lịch sử history tương ứng, tạo file gồm mã bệnh nhân, họ tên, email, ngày đo, đường huyết, BMI, điểm và nhãn sàng lọc. Trình duyệt nhận file tải xuống.

Phạm vi: Báo cáo hiện tổng hợp lịch sử của tất cả hồ sơ role=user, không tự giới hạn theo từ khóa tìm kiếm đang hiển thị. PDF từ Backend dùng chữ không dấu để tương thích font chuẩn; tính năng In/Lưu PDF trên trình duyệt có thể giữ tiếng Việt. File xuất hiện chưa chứa biểu đồ SHAP hay đầy đủ cả 10 chỉ số trong từng hàng.
""")
    add("UC06 Quản lý tài khoản", "Thay Bảng 2.11 và phần mô tả tương ứng trong 2.3.1.", """
Actor chính: Quản trị viên đã đăng nhập với role=admin. Mục đích: quản lý vai trò và trạng thái tài khoản trong hệ thống.

Luồng chính: Giao diện gọi GET /admin/users để lấy danh sách tài khoản. Admin chọn vai trò user, doctor hoặc admin và gửi PUT /admin/users/{id}; cùng endpoint này nhận is_active để khóa hoặc mở khóa. Khi xóa tài khoản, giao diện yêu cầu xác nhận rồi gọi DELETE /admin/users/{id}; Backend xóa lịch sử liên quan trước khi xóa tài khoản. Danh sách được tải lại sau thao tác thành công.

Ngoại lệ: Backend chặn người không có quyền admin. Admin đang đăng nhập không được tự xóa, hạ quyền hoặc khóa chính mình; các thao tác này trả HTTP 400. Khóa tài khoản chặn cả việc đăng nhập mới lẫn sử dụng token cũ do Backend kiểm tra trạng thái tài khoản ở mỗi yêu cầu được xác thực.
""")
    add("UC07 Dữ liệu và thông tin mô hình", "Thay UC07 phụ lục A.", """
Actor chính: Quản trị viên đã đăng nhập. Admin xem tổng số tài khoản, bác sĩ, lượt sàng lọc, số ca vượt ngưỡng và phân bố theo nhóm tuổi, khu vực qua /admin/stats. Nhật ký sàng lọc toàn hệ thống được lấy từ /admin/history. Endpoint /admin/system cung cấp thuật toán, tên file, ngưỡng, metadata, chỉ số tập kiểm tra phát triển và trạng thái truy vấn SQLite.

Admin có thể gọi POST /admin/model/reload để nạp lại mô hình và TreeExplainer mà không khởi động lại Uvicorn; nếu nạp thất bại, hệ thống báo lỗi. DELETE /admin/history/{id} xóa một lịch sử theo mã sau xác nhận trên giao diện. Phạm vi này chưa bao gồm dashboard CPU/RAM/RPS, benchmark tải, audit log toàn bộ thao tác hoặc hệ thống quản lý phiên bản mô hình chuyên dụng.
""")
    add("Thiết kế dữ liệu", "Thay 2.3.3.1 và diễn giải 2.3.3.3; vẽ lại ERD theo bảng đính kèm.", """
Luồng nghiệp vụ chính sử dụng bảng users và history. Bảng users lưu id, full_name, email, hashed_password, role, is_active, region và created_at; không có cột username. Các hồ sơ bệnh nhân hiện được biểu diễn bằng users có role=user. Một tài khoản có thể có nhiều bản ghi history và mỗi history gắn với một hồ sơ qua history.user_id tham chiếu users.id.

Bảng history gồm id, user_id, action và timestamp. action là JSON được mã hóa khi lưu, chứa performed_by, input với 10 thuộc tính, prediction_result, threshold, model_name, shap và các giá trị tóm tắt glucose, bmi, bp, risk. performed_by nằm trong JSON, không phải khóa ngoại riêng. risk được lưu theo thang phần trăm điểm mô hình; risk_probability trả qua API có miền [0,1].

Mã nguồn còn khai báo patients và predictions với quan hệ patients.id tới predictions.patient_id, nhưng các API hồ sơ và /predict hiện không dùng hai bảng này làm luồng lưu trữ chính. Vì vậy, ERD của bản triển khai không có quan hệ history.prediction_id tới predictions; History cũng không có các cột result, confidence, message hay explanation_data riêng như mô hình thiết kế giai đoạn trước.
""")
    add("Giao diện phần mềm", "Thay đoạn giới thiệu 2.3.4 và 3.2.2; chụp ảnh mới thay các ảnh cũ.", """
Giao diện StrokeCare sử dụng cùng bảng màu, thanh điều hướng, biểu mẫu, thẻ thống kê và bảng dữ liệu cho ba vai trò, đồng thời điều chỉnh bố cục theo chiều rộng màn hình. Trang đăng nhập có hai chế độ đăng nhập/tạo tài khoản và các nút demo. Trang sàng lọc hiển thị 10 đầu vào, điểm mô hình, ngưỡng, nhãn màu và các yếu tố SHAP. Trang lịch sử trình bày thống kê tóm tắt, đường diễn biến và bảng các lần đo.

Phân hệ bác sĩ bổ sung tạo hồ sơ, tìm bệnh nhân, chọn hồ sơ khi sàng lọc, tùy chỉnh ngưỡng, nhập CSV/XLSX, lọc ca vượt ngưỡng và xuất báo cáo. Phân hệ admin hiển thị thống kê theo tuổi/khu vực, quản lý tài khoản, lịch sử toàn hệ thống và thông tin mô hình. Mọi màn hình kết quả đều nhắc đây là công cụ tham khảo, không thay thế chẩn đoán chuyên khoa.
""")
    add("Môi trường thực nghiệm", "Thay các đoạn phần mềm của 3.1.1. Phần CPU/RAM/SSD giữ theo máy thực tế của nhóm.", f"""
Lần huấn luyện được ghi nhận trong metadata sử dụng Python {report['python']}. Các thư viện được quản lý qua môi trường ảo và requirements.txt. Khối thực nghiệm sử dụng Pandas, NumPy, scikit-learn, imbalanced-learn, XGBoost, LightGBM, SHAP, matplotlib và joblib. FastAPI theo requirements.txt hiện tại là phiên bản 0.157.0; SQLAlchemy và SQLite phục vụ lưu trữ; passlib/bcrypt, python-jose và cryptography hỗ trợ xác thực, mật khẩu và mã hóa trường dữ liệu.

Ứng dụng được kiểm tra trong môi trường local Windows với Backend Uvicorn và trình duyệt web. Frontend dùng HTML/CSS/JavaScript thuần. Các phiên bản Python, hệ điều hành hoặc cấu hình máy khác chỉ được coi là đã kiểm thử khi có lần chạy và bằng chứng tương ứng; không suy từ hướng dẫn cài đặt rằng mọi môi trường đã được kiểm chứng.
""")
    add("Triển khai mô hình", "Thay toàn bộ 3.1.2.", f"""
Mô hình chính được đóng gói tại outputs/models/model_pipeline.pkl. Khi FastAPI khởi động, joblib nạp pipeline vào RAM và Backend khởi tạo TreeExplainer một lần để phục vụ các yêu cầu. Bộ tiền xử lý và classifier nằm trong artifact; ngưỡng mặc định được lưu ở thuộc tính decision_threshold_ với giá trị {t}.

API tiếp nhận 10 thuộc tính sau xác thực, chuyển thành DataFrame và gọi predict_proba. Backend áp dụng ngưỡng mặc định hoặc cutoff do bác sĩ cung cấp, tính và nhóm SHAP, rồi lưu lịch sử. Các bước tính ngưỡng/SHAP và lưu dữ liệu hiện nằm tại backend/app/main.py, không hoàn toàn bên trong đối tượng pipeline. Backend và AI Core giao tiếp bằng lời gọi Python trong cùng tiến trình, không qua một model server HTTP riêng.

Kết quả JSON gồm điểm, nhãn, ngưỡng, thông báo và đóng góp SHAP. Swagger UI tại http://127.0.0.1:8000/docs hỗ trợ xem schema và gửi yêu cầu thử. Kiến trúc này giúp nhất quán tiền xử lý, nhưng thay thuật toán vẫn cần kiểm tra schema, thuộc tính ngưỡng và tính tương thích của bộ giải thích. Đóng gói pipeline tự nó không bảo đảm loại bỏ mọi dạng rò rỉ trong thiết kế thực nghiệm.
""")
    add("Bảng so sánh và nhận xét kết quả", "Thay các đoạn 3.2.1.1 trước/sau Bảng 3.1; chèn bảng đính kèm.", f"""
Bốn mô hình cuối được đánh giá trên tập kiểm tra phát triển gồm {n_test:,} mẫu, trong đó có {n_positive} mẫu nhãn stroke=1 và {tn+fp} mẫu nhãn stroke=0. Các ngưỡng khác nhau được chọn từ dự đoán OOF train theo cùng chính sách ưu tiên độ nhạy. Bảng 3.1 trình bày Recall, Precision, F1, F2, ROC-AUC, Specificity và các thành phần ma trận nhầm lẫn của lần thực nghiệm này. Các kết quả Default, Decision Tree hoặc Balanced F1 thuộc giai đoạn trước không được trộn vào bảng như kết quả cùng một lần chạy.

XGBoost đạt Recall {percent(m['recall'])}, Precision {percent(m['precision'])}, F1 {number(m['f1'])}, F2 {number(m['f2'])}, ROC-AUC {number(m['roc_auc'])} và Specificity {percent(tn/(tn+fp))}. Mô hình phát hiện {tp}/{n_positive} mẫu dương tính nhưng tạo {fp} cảnh báo giả. So với Logistic Regression, số mẫu dương tính phát hiện tăng 2, đồng thời FP tăng 9. So với LightGBM, XGBoost có cùng Recall nhưng ít FP hơn 27 trường hợp.

Average Precision của Logistic Regression, Random Forest, XGBoost và LightGBM lần lượt là 0,2698; 0,2535; 0,2748; 0,2889. Đại lượng được tính bằng average_precision_score và được lưu dưới khóa pr_auc trong JSON, không phải tích phân hình thang đường Precision–Recall. Các kết quả cho thấy cần theo dõi đồng thời độ nhạy, cảnh báo nhầm và chất lượng xếp hạng, thay vì chỉ sử dụng Accuracy.

Tập kiểm tra đã được dùng qua các vòng phát triển và điều chỉnh chính sách độ nhạy; bảng trên không được diễn giải như kiểm định độc lập hoặc hiệu quả lâm sàng ngoài thực tế.
""".replace("1,022", "1.022"))
    add("Ma trận nhầm lẫn và ROC", "Thay toàn bộ đoạn nhận xét 3.2.1.2.", f"""
Ma trận nhầm lẫn của XGBoost theo thứ tự hàng là nhãn thực tế và cột là nhãn dự đoán có dạng [[{tn}, {fp}], [{fn}, {tp}]]. Mô hình nhận diện đúng {tp} mẫu dương tính, bỏ sót {fn} mẫu, đồng thời nhận diện đúng {tn} mẫu âm tính và phát cảnh báo nhầm cho {fp} mẫu âm tính. Recall {percent(m['recall'])} đi cùng Precision {percent(m['precision'])} cho thấy cấu hình ưu tiên phát hiện lớp dương tính phải đánh đổi với nhiều dương tính giả.

Đường ROC của XGBoost trên tập kiểm tra phát triển có AUC {number(m['roc_auc'])}; các giá trị tương ứng của Logistic Regression, Random Forest và LightGBM lần lượt là 0,8418; 0,8426; 0,8501. ROC-AUC phản ánh khả năng xếp hạng khi thay đổi ngưỡng, không thay đổi chỉ vì chọn một ngưỡng vận hành mới. Do lớp dương tính chiếm tỷ lệ thấp, biểu đồ Precision–Recall và Average Precision được dùng bổ sung cho ROC.

Các cảnh báo giả có thể tạo nhu cầu kiểm tra thêm và lo lắng không cần thiết; âm tính giả vẫn tồn tại. Vì vậy không thể kết luận cấu hình này đã chứng minh lợi ích điều trị hoặc tác động lâm sàng. Kết quả hiện phù hợp mục tiêu nghiên cứu, trình diễn và định hướng đánh giá tiếp theo.
""")
    add("Giải thích SHAP", "Thay toàn bộ 3.2.1.3.", """
Hệ thống sử dụng TreeExplainer để giải thích XGBoost trên hai cấp độ. Giải thích tổng thể lấy trung bình trị tuyệt đối SHAP trên mẫu khảo sát để mô tả mức độ đóng góp của từng đặc trưng. Giải thích cục bộ tính SHAP cho một yêu cầu sàng lọc và cộng các cột One-Hot về nhóm thuộc tính gốc nhằm dễ theo dõi trên giao diện.

Trong cấu hình hiện tại, SHAP giải thích đầu ra thô của XGBoost trên thang log-odds. Giá trị dương làm tăng điểm so với giá trị nền, giá trị âm làm giảm điểm; chúng không phải phần trăm nguy cơ hoặc bằng chứng yếu tố gây bệnh. Điểm predict_proba chưa được hiệu chuẩn thành nguy cơ mắc bệnh thực tế, vì vậy kết quả cần được trình bày cùng giới hạn của mô hình.

Model và TreeExplainer được nạp sẵn trong RAM. Các lượt kiểm thử API local gần đây ghi nhận dự đoán kèm SHAP khoảng 0,06–0,10 giây. Đây là quan sát đo đơn lẻ, chưa phải trung bình benchmark nhiều mẫu, p95 hay kiểm thử tải. Phản hồi dưới 2 giây vẫn là mục tiêu cần được xác minh thêm theo tải và môi trường triển khai.
""")
    add("Mô tả phương pháp kiểm thử", "Bổ sung ở 3.3.1–3.3.2, trước các bảng testcase.", """
Nhóm kết hợp kiểm thử API tự động với kiểm tra trực tiếp giao diện. Bộ tests/test_system.py khởi động một Backend dùng database tạm, thực hiện một phương thức tích hợp test_complete_flow chứa nhiều assertion và đóng tiến trình sau kiểm tra. Phạm vi bao gồm đăng ký/đăng nhập, từ chối vai trò admin qua đăng ký công khai, token không hợp lệ, cách ly lịch sử tài khoản, kiểm tra dữ liệu, dự đoán và SHAP, quyền bác sĩ, khóa/mở khóa tài khoản, bảo vệ admin, nhập CSV/XLSX, xuất PDF/XLSX, thống kê và kiểm tra dữ liệu đã mã hóa khi lưu.

Các lượt kiểm tra gần đây đã hoàn tất thành công. Giao diện đăng nhập, chọn vai trò, tạo hồ sơ, sàng lọc kèm SHAP, dashboard admin và lịch sử người dùng cũng được kiểm tra trực tiếp. Các kiểm tra này không chứng minh mọi trường hợp trên mọi trình duyệt, không thay thế kiểm thử tải hoặc benchmark độ trễ và không đồng nghĩa toàn bộ kịch bản trong kế hoạch đã được tự động hóa.
""")
    add("Đối sánh định tính với thang điểm truyền thống", "Thay mở đầu/nhận xét 3.3.3.1; không tự chèn các khẳng định y văn chưa có nguồn.", """
Nhóm đối sánh định tính một số đặc điểm về đầu vào, cách tính và cách trình bày kết quả giữa hệ thống nghiên cứu với thang điểm nguy cơ truyền thống. Hệ thống hiện sử dụng dữ liệu công khai dạng bảng, kết hợp các thuộc tính sức khỏe và nhân khẩu học, sau đó trình bày điểm mô hình và giải thích SHAP. Nhóm chưa chạy đối chứng Framingham trên cùng quần thể và chưa có kết quả đủ để khẳng định mô hình học máy vượt trội về hiệu quả lâm sàng.

Điểm của hệ thống không biểu diễn cùng một thời hạn nguy cơ 10 năm, nên không so trực tiếp hai con số xác suất như các đại lượng tương đương. Những nhận định chuyên môn về thang điểm truyền thống cần dựa vào nguồn y văn được kiểm chứng và trích dẫn phù hợp. Kết quả thực nghiệm của nhóm chỉ cho phép mô tả hiệu năng trên bộ dữ liệu phát triển hiện có.
""")
    add("Tính khả thi và bảo mật", "Thay các đoạn kết luận quá mức ở 3.3.3.2.", """
Phiên bản demo cho thấy có thể tích hợp một pipeline học máy dạng bảng với FastAPI, SQLite và giao diện web để tiếp nhận dữ liệu, trả kết quả kèm SHAP và lưu lịch sử. Các chức năng bác sĩ/admin hỗ trợ trình diễn luồng nghiệp vụ từ hồ sơ tới thống kê. Đây là bằng chứng về khả năng tích hợp phần mềm trong môi trường local, chưa phải xác nhận hiệu quả sàng lọc trên dân số thực tế.

Về bảo mật, JWT phục vụ xác thực/phân quyền, mật khẩu được băm bcrypt và một số trường nhạy cảm được mã hóa Fernet. Tên, khu vực và JSON sức khỏe trong history.action được mã hóa trước khi lưu; email vẫn được lưu theo cách có thể tra cứu và toàn bộ file SQLite chưa được mã hóa. Môi trường local dùng HTTP, chưa có TLS. Mã hóa không đồng nghĩa ẩn danh hóa vì lịch sử còn gắn tài khoản. Khóa dữ liệu và database cần được bảo quản cùng nhau để có thể khôi phục thông tin.

Trước khi mở rộng sử dụng, hệ thống cần dữ liệu ngoài độc lập, đánh giá chất lượng theo nhóm, hiệu chuẩn xác suất, kiểm thử tải và cấu hình triển khai an toàn. Không kết luận phiên bản hiện tại đã đạt HIPAA hoặc tiêu chuẩn bảo mật y tế chỉ dựa trên JWT, bcrypt hay Fernet.
""")
    add("Kết luận kết quả đạt được", "Thay toàn bộ phần 1 Kết quả đạt được trong Kết luận.", f"""
Đề tài đã xây dựng phiên bản demo hệ thống hỗ trợ sàng lọc nguy cơ đột quỵ bằng FastAPI, SQLite và giao diện HTML/CSS/JavaScript cho người dùng, bác sĩ và quản trị viên. Trên bộ dữ liệu {total:,} mẫu, nhóm xây dựng tiền xử lý gồm điền thiếu, chuẩn hóa và One-Hot Encoding; so sánh Logistic Regression, Random Forest, XGBoost và LightGBM bằng CV phân tầng trên train, khảo sát SMOTE và trọng số lớp, sau đó chọn ngưỡng từ dự đoán ngoài fold.

XGBoost được chọn làm mô hình chính với trọng số lớp và không SMOTE. Trên tập kiểm tra phát triển gồm {n_test:,} mẫu với {n_positive} mẫu dương tính, mô hình đạt ROC-AUC {number(m['roc_auc'])}, Recall {percent(m['recall'])}, Precision {percent(m['precision'])}, F1 {number(m['f1'])} và F2 {number(m['f2'])}. Mô hình phát hiện {tp} mẫu dương tính, bỏ sót {fn} mẫu và tạo {fp} cảnh báo giả. Pipeline và ngưỡng {t} được xuất thành model_pipeline.pkl để Backend sử dụng.

Hệ thống có giải thích SHAP, lịch sử cá nhân và phân quyền JWT. Bác sĩ có thể tạo hồ sơ, nhập CSV/XLSX, chọn ngưỡng và xuất báo cáo; admin quản lý tài khoản, xem thống kê và nạp lại mô hình. Bộ kiểm thử API và kiểm tra giao diện xác nhận các luồng chính hoạt động ở môi trường phát triển. Tập kiểm tra đã được quan sát trong quá trình phát triển, nên các chỉ số trên chưa thay thế kiểm định độc lập hoặc đánh giá lâm sàng.
""".replace("5,110", "5.110").replace("1,022", "1.022"))
    add("Hạn chế", "Thay phần 2 Hạn chế trong Kết luận.", f"""
Do cấu hình ưu tiên độ nhạy, Precision chỉ đạt {percent(m['precision'])} và có {fp} dương tính giả trên tập kiểm tra phát triển. Tập này chỉ có {n_positive} mẫu dương tính nên mỗi mẫu tương ứng 2 điểm phần trăm Recall. Ngoài ra, tập kiểm tra đã được quan sát qua nhiều vòng phát triển và điều chỉnh chính sách ngưỡng; OOF hiện không phải nested CV. Kết quả có thể lạc quan hơn đánh giá trên dữ liệu ngoài chưa sử dụng.

Dữ liệu công khai chưa đại diện đầy đủ bệnh án thực tế tại Việt Nam. Điểm đầu ra chưa hiệu chuẩn và không có thời hạn nguy cơ lâm sàng xác định; SHAP chỉ giải thích mô hình chứ không xác lập nhân quả. Hệ thống chưa được đánh giá lâm sàng, chưa có benchmark tải, chưa triển khai HTTPS local, chưa mã hóa toàn bộ database và chưa đánh giá công bằng theo nhóm dân số. Các tài khoản demo chỉ phục vụ trình diễn bằng dữ liệu giả.
""")
    add("Kiến nghị và hướng phát triển", "Thay phần 3 và 4 trong Kết luận; có thể chia hai đoạn theo tiêu đề cũ.", """
Hệ thống nên được sử dụng như sản phẩm nghiên cứu và công cụ tham khảo ban đầu, không thay thế đánh giá chuyên khoa. Khi diễn giải kết quả cần trình bày đồng thời ngưỡng, cảnh báo giả, khả năng bỏ sót và giới hạn của dữ liệu. Bác sĩ có thể thay ngưỡng theo mục tiêu sử dụng, nhưng các ngưỡng mới cần được đánh giá riêng trước khi gắn với một yêu cầu độ nhạy cụ thể.

Hướng phát triển gồm thu thập dữ liệu trong nước, đánh giá trên tập ngoài chưa sử dụng, hiệu chuẩn điểm xác suất, kiểm định theo nhóm dân số và đánh giá tác động cảnh báo giả. Nhóm có thể mở rộng đặc trưng khi có nguồn dữ liệu phù hợp, so sánh định lượng với thang điểm truyền thống trên cùng quần thể và khảo sát thêm các phương pháp imbalance như SMOTENC. Về phần mềm, ưu tiên HTTPS khi triển khai, mở rộng phạm vi mã hóa và quản lý khóa, kiểm thử tải, quản lý phiên bản mô hình và hoàn thiện các chức năng theo phản hồi thực tế. Trọng số lớp và mã hóa một số cột đã có trong phiên bản hiện tại, nên hướng phát triển là mở rộng và đánh giá, không phải bắt đầu mới các chức năng này.
""")
    add("Hướng dẫn cài đặt và demo", "Thay phần diễn giải phụ lục cài đặt; giữ bảng địa chỉ theo mẫu của trường.", """
Môi trường đã dùng là Python 3.13 trên Windows. Từ thư mục gốc, chạy python run.py hoặc mở run.bat. Launcher chuẩn bị môi trường ảo, kiểm tra thư viện, dữ liệu và artifact. Khi thiếu model_pipeline.pkl hoặc có --retrain, chương trình tạo artifact tuần 3 rồi gọi src/train_validated.py; script này tự chia lại dữ liệu CSV để thực hiện quy trình cuối. Khi file chính đã có và dữ liệu không cần làm mới, bước huấn luyện được bỏ qua.

Sau khi khởi động, mở http://localhost:5500/DANGKY%20DANGNHAP.HTML hoặc giao diện cùng Backend tại http://127.0.0.1:8000/web/. Swagger tại http://127.0.0.1:8000/docs. Dùng ba nút Người dùng, Bác sĩ và Admin để trình diễn bằng tài khoản mẫu. Để sử dụng bản giao diện mới, cần dừng phiên chạy cũ, chạy lại và dùng Ctrl+F5 nếu trình duyệt còn giữ cache.

Đặt DEMO_MODE=0 để tắt đăng nhập nhanh và việc tự đăng ký bác sĩ. Bảo quản khóa backend/.data_key hoặc DATA_ENCRYPTION_KEY cùng database; khóa JWT được cấp qua backend/.jwt_secret hoặc JWT_SECRET_KEY. Không đưa khóa vào Git, báo cáo hay ảnh chụp. Nhấn Ctrl+C để dừng chương trình. Hướng dẫn hệ điều hành hoặc phiên bản Python khác chỉ được xem là đã kiểm thử khi nhóm có bằng chứng chạy tương ứng.
""")

    # Assemble separate plain-text files, a master Markdown and a readable HTML.
    md = ["# Nội dung thay thế để copy vào báo cáo final\n",
          "Chỉ copy phần nội dung dưới mỗi mục; dòng ‘Vị trí’ là hướng dẫn, không đưa vào báo cáo. "
          "Các đoạn được sinh từ kết quả phiên bản đã giao, không tự sửa file Word. "
          "Các tiêu đề/đánh số của trường được giữ khi bạn chèn nội dung.\n",
          "Bảng số liệu và mã vẽ hình nằm ở cuối file. Các số thập phân dùng dấu phẩy trong đoạn văn; "
          "tham số Python giữ dấu chấm theo mã nguồn.\n"]
    rendered = ["<!doctype html><html lang='vi'><meta charset='utf-8'><title>Nội dung thay báo cáo</title>",
                "<style>body{font:17px/1.7 Georgia,'Times New Roman',serif;max-width:1080px;margin:35px auto;padding:20px;color:#172e3b}"
                "h1,h2{font-family:Arial,sans-serif} .guide{background:#f0f5f7;padding:12px;font:14px/1.5 Arial}"
                "section{border-top:1px solid #ddd;margin-top:35px;padding-top:15px}table{border-collapse:collapse;font:13px/1.5 Arial}"
                "td,th{border:1px solid #ccc;padding:7px}p{text-align:justify}code{font-size:14px}</style>",
                "<h1>Nội dung thay thế để copy vào báo cáo</h1><p class='guide'>Chỉ copy các đoạn nội dung. "
                "Dòng vị trí và các ghi chú màu nền là hướng dẫn, không thuộc báo cáo. "
                "File Word gốc không được sửa. Chọn Keep Text Only khi dán vào Word để giữ định dạng của trường.</p>"]
    rendered.append("<details><summary>Mục lục 30 phần nội dung</summary><ol>" +
                    "".join(f"<li><a href='#section-{i:02d}'>"+html.escape(title)+"</a></li>"
                            for i,(title,_,_) in enumerate(sections,1))+"</ol></details>")
    for i, (title, where, body) in enumerate(sections, 1):
        (OUT / "tung_doan" / f"{i:02d}.txt").write_text(body + "\n", encoding="utf-8")
        md.extend([f"\n## {i:02d}. {title}\n", f"**Vị trí:** {where}\n", body + "\n"])
        rendered.extend([f"<section id='section-{i:02d}'><h2>{i:02d}. {html.escape(title)}</h2>",
                         f"<div class='guide'>Vị trí: {html.escape(where)} · Bản chữ thuần: tung_doan/{i:02d}.txt</div>",
                         "".join("<p>" + html.escape(p) + "</p>" for p in body.split("\n\n")), "</section>"])

    headers = ["Mô hình", "Ngưỡng", "Recall", "Precision", "F1", "F2", "ROC-AUC", "Specificity", "TP", "FN", "FP", "TN"]
    rows = []
    for entry in report["results"]:
        h = entry["holdout"]
        a, b = h["confusion_matrix"][0]
        c, d = h["confusion_matrix"][1]
        rows.append([entry["model"], number(h["threshold"],8), percent(h["recall"]), percent(h["precision"]),
                     number(h["f1"]), number(h["f2"]), number(h["roc_auc"]), percent(a/(a+b)), str(d), str(c), str(b), str(a)])

    def add_table(title, caption, heads, values):
        md.extend([f"\n## {title}\n", "| " + " | ".join(heads) + " |",
                   "| " + " | ".join(["---"] * len(heads)) + " |"])
        md.extend("| " + " | ".join(row) + " |" for row in values)
        md.extend(["", caption + "\n"])
        rendered.append("<section><h2>"+html.escape(title)+"</h2><table><thead><tr>" +
                        "".join("<th>"+html.escape(h)+"</th>" for h in heads)+"</tr></thead><tbody>" +
                        "".join("<tr>"+"".join("<td>"+html.escape(v)+"</td>" for v in row)+"</tr>" for row in values)+
                        "</tbody></table><p>"+html.escape(caption)+"</p></section>")

    add_table("Bảng 3.1 thay thế", "Bảng 3.1. Kết quả bốn mô hình ở cấu hình ưu tiên độ nhạy trên tập kiểm tra phát triển gồm 1.022 mẫu, trong đó có 50 mẫu dương tính. Ngưỡng tính từ OOF train; tập kiểm tra đã được sử dụng trong quá trình phát triển.", headers, rows)
    add_table("Bảng 2.6 thay thế", "Bảng 2.6. Trung bình trị tuyệt đối của SHAP trên 200 mẫu khảo sát của artifact đang triển khai; đơn vị thang log-odds, không phải phần trăm.", ["Đặc trưng", "Mean absolute SHAP"], [[k,number(v,6)] for k,v in shap_items])
    params = []
    for entry in report["results"]:
        fixed = {"Logistic Regression":"max_iter=2000", "Random Forest":"n_estimators=180", "XGBoost":"n_estimators=180, eval_metric=logloss", "LightGBM":"n_estimators=140"}[entry["model"]]
        picked = "; ".join(k.replace("classifier__", "")+"="+v for k,v in entry["params"].items() if k!="smote")
        params.append([entry["model"], fixed+", random_state=42", picked+"; SMOTE=passthrough",number(entry["holdout"]["threshold"],8)])
    add_table("Bảng 2.7 phần tham số đã chọn", "Bảng 2.7. Cấu hình được chọn trong mỗi họ mô hình sau tìm kiếm; XGBoost là pipeline triển khai chính. Không gian khảo sát đầy đủ xem bảng hướng dẫn đối chiếu đã giao.", ["Mô hình","Cố định","Tham số được chọn","Ngưỡng"], params)

    # Reuse the already-audited API and search-space tables, rather than make
    # the student retype technical names or numerical ranges.
    review = (ROOT / "Report/DOI_CHIEU_FINAL_VOI_PHIEN_BAN_HIEN_TAI.md").read_text(encoding="utf-8")

    def reviewed_table(start_heading, first_cell):
        part = review.split(start_heading, 1)[1].split("\n### ", 1)[0]
        lines = part.splitlines()
        begin = next(i for i, line in enumerate(lines) if line.startswith("| " + first_cell))
        lines = lines[begin:]
        end = next((i for i, line in enumerate(lines) if not line.startswith("|")), len(lines))
        lines = lines[:end]
        return ([c.strip() for c in lines[0].strip("|").split("|")],
                [[c.strip() for c in line.strip("|").split("|")] for line in lines[2:]])

    heads, values = reviewed_table("### 07 —", "Mô hình")
    add_table("Bảng 2.7 phần không gian khảo sát", "Mỗi họ khảo sát thêm sampler giữa passthrough và SMOTE(sampling_strategy=0.5). seed là random_state. Có thể gộp bảng không gian khảo sát và bảng tham số đã chọn theo bố cục hiện có của trường.", heads, values)
    heads, values = reviewed_table("### 20 —", "Bảng")
    add_table("Bảng mô tả schema hiện tại", "Luồng lưu trữ chính là users–history. patients–predictions là các bảng đã khai báo nhưng chưa được luồng API hiện tại sử dụng làm nguồn lưu chính.", heads, values)
    heads, values = reviewed_table("### 30 —", "Method")
    add_table("Phụ lục B danh sách API thay thế", "Các endpoint xác thực theo cột quyền. Endpoint demo chỉ khả dụng khi chế độ demo bật; các API nghiệp vụ vẫn kiểm tra JWT và quyền riêng.", heads, values)
    heads, values = reviewed_table("### 31 —", "Tệp")
    add_table("Phụ lục tệp dữ liệu và mô hình thay thế", "Vai trò các tệp trong phiên bản đang báo cáo; artifact tuần 3 được tách khỏi nguồn kết quả thực nghiệm cuối.", heads, values)

    add_table("Bảng kiểm thử có bằng chứng API", "Tóm tắt các nhóm kiểm tra trong một phương thức tích hợp test_complete_flow; không phải các testcase độc lập và không đại diện toàn bộ kiểm thử tải/trình duyệt.",
              ["Nhóm", "Kịch bản", "Kết quả đã kiểm tra"], [
                  ["Xác thực", "Email sai, đăng ký admin, email trùng, đăng nhập hợp lệ", "Được kiểm tra bằng assertion API"],
                  ["JWT và quyền", "Không JWT, JWT sai; người dùng truy cập API bác sĩ", "401/403 như mong đợi"],
                  ["Validation", "BMI=9 hoặc tuổi=121", "422 như mong đợi"],
                  ["Suy luận", "Dữ liệu hợp lệ", "Có điểm, nhãn theo ngưỡng và SHAP"],
                  ["Lịch sử", "Lưu đầu vào và cách ly hai tài khoản", "Đúng dữ liệu và phạm vi tài khoản"],
                  ["Bác sĩ", "Tạo hồ sơ, sàng lọc với cutoff=0.25", "Lưu đúng hồ sơ, giữ đúng ngưỡng"],
                  ["Admin", "Tự xóa/hạ quyền; khóa/mở khóa tài khoản", "Chặn tự thao tác; khóa chặn token cũ"],
                  ["Nhập danh sách", "CSV một dòng hợp lệ/một dòng sai; XLSX hợp lệ", "Kết quả theo dòng, XLSX xử lý thành công"],
                  ["Xuất file", "XLSX, PDF, định dạng sai", "Kiểm tra cấu trúc ZIP/XLSX, header PDF, 422 định dạng sai"],
                  ["Vận hành", "Thống kê admin, lịch sử toàn hệ thống, reload", "API phản hồi như mong đợi"],
                  ["Mã hóa", "Đọc cột full_name/action vật lý trong database tạm", "Có tiền tố dữ liệu mã hóa enc:v1:"],
              ])

    captions = [
        ("hinh_2_7_shap_tong_the.png", "Hình 2.7. Đóng góp SHAP tổng thể trên 200 mẫu khảo sát; giá trị là trung bình |SHAP| trên thang đầu ra thô của XGBoost."),
        ("hinh_3_4_so_sanh_chi_so.png", "Hình 3.4. So sánh các chỉ số của bốn mô hình tại ngưỡng ưu tiên độ nhạy trên tập kiểm tra phát triển."),
        ("hinh_3_5_ma_tran_bon_mo_hinh.png", "Hình 3.5. Ma trận nhầm lẫn của bốn mô hình trên tập kiểm tra phát triển; hàng là nhãn thực tế, cột là nhãn dự đoán."),
        ("hinh_3_6_duong_roc.png", "Hình 3.6. Đường ROC của bốn mô hình trên tập kiểm tra phát triển gồm 1.022 mẫu."),
        ("duong_precision_recall.png", "Hình bổ sung. Đường Precision–Recall và Average Precision của bốn mô hình trên tập kiểm tra phát triển."),
        ("phan_bo_nhan_du_lieu.png", "Hình bổ sung. Phân bố nhãn stroke trong bộ dữ liệu gốc; không phải biểu đồ dữ liệu sau SMOTE."),
        ("hinh_3_1_kien_truc.png", "Hình 3.1. Kiến trúc local: trình duyệt giao tiếp HTTP/JSON với FastAPI; pipeline và SHAP được gọi trực tiếp trong tiến trình Backend."),
        ("hinh_3_2_luong_suy_luan.png", "Hình 3.2. Luồng suy luận và giải thích; SMOTE không được thực hiện khi nhận yêu cầu dự đoán."),
        ("hinh_2_23_erd.png", "Hình 2.23. Cấu trúc bảng dữ liệu hiện có; users–history là luồng nghiệp vụ chính, patients–predictions là các bảng đã khai báo nhưng chưa được API sử dụng làm nguồn chính."),
    ]
    md.append("\n## Chú thích hình để copy\n")
    rendered.append("<section><h2>Chú thích hình để copy</h2>")
    for name, caption in captions:
        md.extend([f"**Tệp:** hinh/{name}\n", caption+"\n"])
        rendered.append("<p><strong>"+html.escape(name)+"</strong></p><p>"+html.escape(caption)+"</p>")
    rendered.append("</section>")
    md.append("""
## Cách tạo lại hình và bảng

Từ thư mục gốc dự án:

```powershell
venv/Scripts/python.exe src/build_report_text.py
venv/Scripts/python.exe src/build_report_assets.py --curves
```

Lệnh đầu tạo lại đoạn văn và các bảng, không sửa Word. Lệnh thứ hai vẽ PNG 300 dpi và SVG, xuất CSV/TSV; tùy chọn --curves tái lập các mô hình đối chứng theo tham số đã ghi chỉ để lấy điểm dự đoán vẽ ROC/PR. Nó không tìm tham số/ngưỡng mới và không ghi đè model phục vụ. Đường ROC không thể suy ra chính xác từ một con số AUC hoặc từ confusion matrix; script chỉ xuất hình ROC/PR sau khi tái lập khớp các chỉ số đã ghi.

File tung_doan/01.txt… chứa chữ thuần của từng đoạn, dễ copy vào vị trí tương ứng. Với bảng, có thể copy bảng từ NOI_DUNG_COPY_VAO_WORD.html; hoặc dùng hinh/bang_3_1_copy_vao_Word.tsv, rồi Convert Text to Table với dấu Tab trong Word. Chọn Keep Text Only hoặc Use Destination Styles khi dán để giữ định dạng theo nhà trường.

## Những nội dung không được tự bịa để lấp báo cáo

Các trích dẫn GBD/INTERSTROKE/Framingham/LIME và công trình ngoài phải được nhóm kiểm chứng nguồn rồi đánh lại số tài liệu tham khảo. Không tự suy ra việc nhóm đã dùng Figma, Postman, PR review hoặc cấu hình phần cứng nếu chưa có minh chứng. Các ảnh giao diện cần chụp mới bằng dữ liệu giả; không dùng biểu đồ minh họa thay ảnh màn hình. ERD phải dùng users–history làm luồng chính; không nối History với Predictions qua prediction_id vì code hiện không có cột đó.

Các mục 01–37 trong file đối chiếu cũ vẫn dùng để rà caption, số bảng, sơ đồ và phần chưa có nguồn. Các đoạn ở đây thay cho nội dung diễn giải; chúng không tự cập nhật số trang, mục lục hoặc format báo cáo.
""")
    (OUT / "NOI_DUNG_COPY_VAO_WORD.md").write_text("\n".join(md), encoding="utf-8")
    (OUT / "NOI_DUNG_COPY_VAO_WORD.html").write_text("\n".join(rendered)+"</html>", encoding="utf-8")
    manifest = {"metrics_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
                "model_sha256":hashlib.sha256((ROOT/"outputs/final/model_pipeline.pkl").read_bytes()).hexdigest(),
                "paragraph_count":len(sections),"selected":report["selected"],"threshold":m["threshold"]}
    (OUT / "nguon_so_lieu.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("Generated",len(sections),"paste-ready sections in",OUT)


if __name__ == "__main__":
    main()

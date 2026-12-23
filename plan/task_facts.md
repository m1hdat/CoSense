# task_facts: luật thi SemEval-2027 Task 5 (ComPartMent)

Kiểm lần này: **22/12/2026**, đọc trực tiếp hai trang công khai (không đăng nhập). Chỉ ghi điều trang nói; mục không có nguồn ghi "chưa xác nhận". Việc chưa làm được: đọc Codabench, đọc Forum, gửi email BTC.

## Nguồn đã đọc

| Nguồn | Kết quả 22/12 |
|---|---|
| https://semeval.github.io/SemEval2027/tasks | Đọc được. Task 5: "ComPartMENT - Noun Compound and Particle Verb Compositionality Prediction in Context". Ban tổ chức: Filip Miletić, Chris W. Jenkins, Sabine Schulte im Walde. |
| https://sites.google.com/view/semeval-compartment | Đọc được. Có ngày, liên hệ, link Codabench. Không có luật nộp chi tiết. |
| https://semeval.github.io/SemEval2027/ | Đọc được. Lịch chung của SemEval-2027. |
| https://www.codabench.org/competitions/17971/ | **Không đọc được**: máy chủ trả HTTP 204, nội dung rỗng (lần 23/10 là timeout). Cần mở bằng trình duyệt có đăng nhập. |
| Forum | Chưa tìm thấy link nào trên các trang trên. Chưa xác nhận. |

## Bảng sự kiện

| Mục | Giá trị | Nguồn / ngày | Trạng thái |
|---|---|---|---|
| Ngày bắt đầu evaluation (phát test) | 10/01/2027 | trang Task 5 và trang SemEval-2027, 22/12 | Xác nhận. Nhóm đang dùng đúng ngày này làm "test dự kiến". |
| Ngày kết thúc evaluation | 31/01/2027 | cả hai trang, 22/12. Trang SemEval ghi thêm "BTC có thể chọn ngày sớm hơn" | Xác nhận, nhưng có thể sớm hơn. |
| Giờ chốt | "23:59 Anywhere on Earth (UTC-12)" cho mọi phase | trang Task 5, 22/12 | Xác nhận. Tức 18:59 ngày kế tiếp theo giờ Việt Nam (UTC+7). |
| Ngày phát train/trial | Trang chỉ ghi 05/09 và 08/09/2026, cách ghép nhãn–ngày không chắc khi đọc tự động | trang Task 5, 22/12 | Không còn quan trọng (data đã có); không dùng làm căn cứ. |
| Hạn nộp bài báo hệ thống | Dự kiến 02/2027; thông báo 03/2027; camera-ready 04/2027; workshop 08/2027 cùng ACL 2027 tại Kyoto | cả hai trang, ghi "tentative", 22/12 | Tạm thời. |
| Số lượt nộp (mỗi ngày / tổng) | — | — | **Chưa xác nhận** (nằm ở Codabench). |
| Format file nộp (cột, tên file, nén) | — | Trang Task 5 chỉ nói chi tiết ở Codabench | **Chưa xác nhận**. Nhóm đang theo `write_submission` / `validate_submission` trong repo; chưa đối chiếu với Codabench. |
| Official metric | — | không có trên hai trang | **Chưa xác nhận**. Repo dùng Spearman, RMSE, MAE; chưa có scorer chính thức. |
| Phạm vi task | 1.539 expression; 2 subtask (noun compound, particle verb); 2 ngôn ngữ (English, German); corpus hiện đại và lịch sử; mỗi expression khoảng 10 câu, điểm thứ tự 0–5 | trang Task 5, 22/12 | Xác nhận. |
| English-only có đủ không | Trang nói hệ thống được phép chỉ làm một số tổ hợp subtask/ngôn ngữ, "especially encourage" nộp đủ mọi tổ hợp, và báo cáo task có "a dedicated ranking across subtask/language combinations" | trang Task 5, 22/12 | Được phép nộp một phần. **Chưa xác nhận** English-only có bảng xếp hạng chính thức riêng không; phải hỏi BTC. |
| Bắt buộc system paper | — | trang không nói | **Chưa xác nhận** (quy tắc SemEval chung chưa kiểm). |
| Liên hệ BTC | semeval-compartment@ims.uni-stuttgart.de | trang Task 5, 22/12 | Xác nhận. Chưa gửi email. |

## Việc còn mở (cần người có tài khoản Codabench)

1. Mở Codabench 17971 bằng trình duyệt, ghi: các phase và ngày, số lượt nộp, file mẫu nộp, cách chấm, tab Terms (system paper, LLM).
2. Gửi email BTC với 4 câu: English-only có xếp hạng không; số lượt nộp; official metric; có bắt buộc system paper không.
3. Đối chiếu `validate_submission` với format thật; nếu khác thì sửa trước khi tổng duyệt.

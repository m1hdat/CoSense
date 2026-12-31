# task_facts: luật thi SemEval-2027 Task 5 (ComPartMent)

Kiểm lần này: **30/12/2026**, theo nội dung các tab Codabench mà Đạt chép lại (Overview, Evaluation, Dataset, Terms). Lần trước: 22/12/2026, đọc hai trang công khai. Chỉ ghi điều trang nói; mục không có nguồn ghi "chưa xác nhận". Chưa làm: đọc Forum, gửi email BTC, chạy evaluation script chính thức.

## Nguồn đã đọc

| Nguồn | Kết quả 22/12 |
|---|---|
| https://semeval.github.io/SemEval2027/tasks | Đọc được. Task 5: "ComPartMENT - Noun Compound and Particle Verb Compositionality Prediction in Context". Ban tổ chức: Filip Miletić, Chris W. Jenkins, Sabine Schulte im Walde. |
| https://sites.google.com/view/semeval-compartment | Đọc được. Có ngày, liên hệ, link Codabench. Không có luật nộp chi tiết. |
| https://semeval.github.io/SemEval2027/ | Đọc được. Lịch chung của SemEval-2027. |
| https://www.codabench.org/competitions/17971/ | Đạt chép nội dung các tab 30/12 (máy tự động không đọc được: 22/12 trả HTTP 204, 23/10 timeout). |
| Forum | Chưa tìm thấy link nào trên các trang trên. Chưa xác nhận. |

## Bảng sự kiện

| Mục | Giá trị | Nguồn / ngày | Trạng thái |
|---|---|---|---|
| Ngày bắt đầu evaluation (phát test) | 10/01/2027 | trang Task 5 và trang SemEval-2027, 22/12 | Xác nhận. Nhóm đang dùng đúng ngày này làm "test dự kiến". |
| Ngày kết thúc evaluation | 31/01/2027 | cả hai trang, 22/12. Trang SemEval ghi thêm "BTC có thể chọn ngày sớm hơn" | Xác nhận, nhưng có thể sớm hơn. |
| Giờ chốt | "23:59 Anywhere on Earth (UTC-12)" cho mọi phase | trang Task 5, 22/12 | Xác nhận. Tức 18:59 ngày kế tiếp theo giờ Việt Nam (UTC+7). |
| Ngày phát train/trial | Trang chỉ ghi 05/09 và 08/09/2026, cách ghép nhãn–ngày không chắc khi đọc tự động | trang Task 5, 22/12 | Không còn quan trọng (data đã có); không dùng làm căn cứ. |
| Hạn nộp bài báo hệ thống | Dự kiến 02/2027; thông báo 03/2027; camera-ready 04/2027; workshop 08/2027 cùng ACL 2027 tại Kyoto | cả hai trang, ghi "tentative", 22/12 | Tạm thời. |
| Số lượt nộp | Evaluation phase: tối đa **5 lượt** mỗi đội, chỉ tính bài điểm cao nhất. Leaderboard practice đã chạy từ 07/12 | Codabench, 30/12 | Xác nhận. Giới hạn theo ngày: trang không nói. |
| Format file nộp | Một file zip chứa `[ngôn ngữ]-[task]-pred.tsv` (vd `en-nn-pred.tsv`, `de-pv-pred.tsv`), **không header**, tab. NN: ContextID, Mod, Head. PV: ContextID, một điểm | Codabench, 30/12 | Xác nhận. |
| Official metric | Chính: Spearman ρ. Phụ: tương quan độ biến thiên theo ngữ cảnh (Spearman giữa SD dự đoán và SD nhãn, tính theo từng expression) và RMSE. Báo cáo theo từng tổ hợp và trung bình các tổ hợp | Codabench, 30/12 | Xác nhận. Evaluation script nằm ở Files → Starting Kit, nhóm chưa chạy thử. |
| Phạm vi task | 1.539 expression; 2 subtask (noun compound, particle verb); 2 ngôn ngữ (English, German); corpus hiện đại và lịch sử; mỗi expression khoảng 10 câu, điểm thứ tự 0–5 | trang Task 5, 22/12 | Xác nhận. |
| English-only có đủ không | Được nộp tập con bất kỳ; BTC "strongly encourage" làm đủ, và metric có báo cáo **trung bình trên các tổ hợp** cho đội làm đủ | Codabench, 30/12 | Được phép. Điểm trung bình chung được tính thế nào khi thiếu tiếng Đức: **chưa xác nhận**. |
| System paper | Kết quả chỉ được đưa vào báo cáo của BTC nếu đội nộp system description paper; tài nguyên ngoài (gồm model pretrained) phải ghi rõ trong bài; khuyến khích công bố code | Codabench (Terms), 30/12 | Xác nhận. Thể thức và hạn: BTC báo sau. |
| Kích thước test | EN NN 116 expression/908 câu; EN PV 42/414; DE NN 118/833; DE PV 42/400. Test không ghi câu thuộc thời kỳ nào | Codabench, 30/12 | Xác nhận. |
| Dữ liệu bị cấm | Không dùng điểm compositionality đã công bố cho các expression trong task, kể cả điểm cấp expression | Codabench (Terms), 30/12 | Xác nhận. |
| LLM API thương mại | "Discourage", không cấm hẳn | Codabench (Terms), 30/12 | Xác nhận. |
| Tính tự động | Toàn bộ output phải do hệ thống tự sinh; không tạo nhiều tài khoản Codabench | Codabench (Terms), 30/12 | Xác nhận. |
| Liên hệ BTC | semeval-compartment@ims.uni-stuttgart.de | trang Task 5, 22/12 | Xác nhận. Chưa gửi email. |

## Việc còn mở

1. Tải evaluation script (Files → Starting Kit) và chấm thử một file dev để đối chiếu với metric của repo.
2. Nộp thử lên practice leaderboard (hết ngày 09/01/2027, giờ AoE) để kiểm định dạng.
3. Hỏi BTC nếu cần: cách tính điểm trung bình khi thiếu tổ hợp.

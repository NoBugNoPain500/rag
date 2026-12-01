# Hướng dẫn cho Agent (v2): cải thiện bộ phân loại router RAG sau lần chạy đầu

> Tài liệu này **bổ sung** cho hướng dẫn v1 (`HUONG_DAN_AGENT_vietnamese_bi_encoder_router.md`) và dựa trên project v1 đã chạy xong. Giữ nguyên: segmenter RDRSegmenter/VnCoreNLP (+ cache), split v1 (`train.csv`, `valid.csv`), ánh xạ nhãn test→train. Những gì v2 **thay đổi** nằm ở mục 2–5.
> Nếu mâu thuẫn với v1 thì v2 thắng.

---

## 0. Bối cảnh: vì sao v1 cho kết quả thấp

Kết quả test của v1 (100 câu, 6 nhãn sau ánh xạ):

| | Accuracy | Macro-F1 |
|---|---|---|
| Baseline (encoder gốc + Logistic Regression) | 0.45 | 0.4798 |
| Fine-tune TripletLoss | 0.37 | 0.4298 |
| (đối chứng, ngoài model) TF-IDF + Logistic Regression | ~0.53 | – |

Fine-tune còn **tệ hơn** baseline. Phân rã theo nhãn test gốc của bản fine-tune (đọc đúng trục: hàng = nhãn test gốc, cột = dự đoán):

| Nhãn test gốc | Số câu | Đúng | Lỗi chính |
|---|---|---|---|
| `factual_lookup` | 25 | 3 | 22 câu bị đoán `ambiguous` |
| `procedural_howto` | 20 | 5 | 10 câu bị đoán `ambiguous` |
| `reasoning_comparison` | 20 | 4 | 7 câu `ambiguous`, 6 câu `single_hop` |
| `ambiguous` | 10 | 7 | – |
| `out_of_scope` + `chitchat` | 15 | 11 | – |
| `summarization` | 10 | 7 | – |

Chẩn đoán (đã kiểm chứng bằng bộ phân loại không dùng model nào):

1. **Độ dài là đường tắt trong train.** Với anchor+positive của train: 94% câu `ambiguous` ≤ 16 từ, 0% câu `single_hop` ≤ 16 từ (ngắn nhất 19 từ), `multi_hop` 100% và `global_summary` 98% ≥ 26 từ. Một cây quyết định chỉ nhìn **số từ** đạt ~0.62 accuracy (cross-validation) trên train, trong khi ngẫu nhiên là 0.167. Còn test thì câu rất ngắn (trung vị ~16 từ với `single_hop`, ~18 từ với `multi_hop`).
2. **Triplet khuếch đại đường tắt.** `hard_negative` của dòng `ambiguous` là chính câu đó được thêm chi tiết, nên encoder học "ngắn, ít chi tiết = `ambiguous`".
3. **Điểm valid không đại diện.** Valid cùng phân phối với train nên rất cao (TF-IDF: ~0.94) trong khi test chỉ ~0.53. Chọn checkpoint theo valid/triplet accuracy là mù với lỗi này.
4. Lớp how-to gần như không có trong train (17/1200 câu); đây là vấn đề phụ so với (1)–(3).

**Mục tiêu v2:** làm cho độ dài/văn phong **không còn dự đoán được nhãn**, học được tín hiệu thật (thiếu tham chiếu, nhiều bước, tóm tắt, tổng hợp số liệu), và chọn mô hình bằng một tập dev gần phân phối thực hơn.

---

## 1. Quy tắc bắt buộc của v2

1. **Test đã bị dùng để chẩn đoán** (v1). Vì vậy điểm test của v2 sẽ hơi lạc quan. Mọi quyết định (chọn tham số, chọn mô hình) dựa trên `dev_realistic` (mục 3), **không** dựa trên test.
2. Chạy `evaluate_test.py` **đúng một lần**, ở mục 5, sau khi đã chốt mô hình. Ghi thời điểm chạy vào log.
3. Khi tạo dữ liệu bổ sung (mục 2) **không mở/đọc/in nội dung `rag_test_dataset_100.csv`** và không viết câu bắt chước từng câu test. Chỉ dùng các quy tắc phong cách trong tài liệu này. Việc so khớp trùng lặp với test chỉ làm bằng code (không in nội dung câu test ra màn hình/log).
4. Không sửa file CSV gốc; không đổi split v1 (`train.csv`, `valid.csv`).
5. Giữ ánh xạ nhãn test→train như v1 (`procedural_howto → single_hop`). Nếu chủ dự án đổi ánh xạ, phải sinh lại dữ liệu bổ sung (mục 2.2).

---

## 2. Dữ liệu bổ sung (`rag_router_triplets_extra.csv`)

Mục đích: tạo các câu **ngắn, tự nhiên** cho mọi lớp và các **cặp tối thiểu** (cùng độ dài, cùng chủ đề, chỉ khác "cụ thể" hay "thiếu tham chiếu"), để độ dài không còn tách được nhãn.

Nếu chủ dự án đã cung cấp sẵn file này thì bỏ qua 2.4 và chạy thẳng QC ở 2.5.

### 2.1 Định dạng

`data/raw/rag_router_triplets_extra.csv`, UTF-8, các cột:

| Cột | Ý nghĩa |
|---|---|
| `id` | `EXTRA_001`, `EXTRA_002`... |
| `label` | nhãn của `anchor` và `positive` (6 nhãn như v1) |
| `domain` | một trong 10 domain như v1 (chép đúng chính tả từ `rag_router_triplets_600.csv`) |
| `anchor`, `positive`, `hard_negative` | câu tiếng Việt, **chưa tách từ** |
| `hard_negative_label` | nhãn **của `hard_negative`** (≠ `label`). Khác v1: ở file này nhãn của negative được biết, nên đây là mẫu có nhãn hợp lệ |

### 2.2 Định nghĩa nhãn (để viết nhất quán)

| Nhãn | Định nghĩa |
|---|---|
| `single_hop` | Tra cứu **một** thông tin (số, ngày, người, nơi, điều kiện) hoặc **một** quy trình từ một đoạn tài liệu; có đối tượng cụ thể. ~25% số dòng `single_hop` dùng dạng how-to ("Các bước…", "Làm thế nào để…", "Quy trình… gồm những gì?"). |
| `multi_hop` | Cần kết hợp ≥ 2 mẩu thông tin: so sánh, nguyên nhân ("Tại sao…"), điều kiện ("Nếu… thì…"), phân tích tác động. |
| `global_summary` | Yêu cầu tóm tắt/tổng hợp/liệt kê tổng quát trên cả tài liệu hoặc nhóm tài liệu. |
| `structured_agg` | Đếm / tính tổng / trung bình / lọc trên dữ liệu có cấu trúc (bản ghi, bảng, đơn hàng, giao dịch). |
| `ambiguous` | Thiếu đối tượng/phạm vi/tham chiếu ("này", "đó", "vừa rồi", "bên mình", hoặc bỏ trống chủ thể) nên chưa thể định tuyến nếu chưa hỏi lại. |
| `chitchat_oos` | Xã giao hoặc ngoài phạm vi tài liệu doanh nghiệp (chào hỏi, cảm ơn, thời tiết, thơ, thể thao, nấu ăn, dịch thuật...). |

### 2.3 Chỉ tiêu số lượng và độ dài

Tổng 310 dòng, chia đều cho 10 domain (mỗi `label × domain` chênh lệch nhiều nhất 1 dòng):

| `label` | Số dòng | Mục tiêu độ dài (theo số từ của `anchor` và `positive`) |
|---|---|---|
| `single_hop` | 60 | ~60% ≤ 16 từ, ~40% 17–22 từ |
| `multi_hop` | 60 | ~50% ≤ 16 từ, ~50% 17–25 từ |
| `global_summary` | 60 | ~50% ≤ 16 từ, ~50% 17–25 từ |
| `ambiguous` | 60 | ~40% ≤ 16 từ, ~30% 17–25 từ, **~30% ≥ 26 từ** (câu dài nhưng vẫn thiếu tham chiếu) |
| `structured_agg` | 40 | ~50% ≤ 16 từ, ~50% 17–25 từ |
| `chitchat_oos` | 30 | ~50% ≤ 12 từ, ~50% 13–25 từ |

Quy tắc cho cặp (giữ đúng nghĩa triplet: positive cùng nhãn, hard_negative khác nhãn, gần nghĩa/gần từ vựng):

- **`ambiguous`**: `anchor` mơ hồ; `positive` mơ hồ theo kiểu thiếu khác; `hard_negative` là **bản cụ thể** của anchor (cùng chủ đề, cùng cấu trúc, độ dài chênh ≤ 3 từ), `hard_negative_label = single_hop`.
- **`single_hop`**: `anchor` cụ thể; `positive` là một `single_hop` khác; `hard_negative` là **bản mơ hồ** của anchor (bỏ đối tượng, độ dài chênh ≤ 3 từ), `hard_negative_label = ambiguous`.
- **`multi_hop`**: `hard_negative` là câu `single_hop` chỉ hỏi một vế của anchor.
- **`global_summary`**: `hard_negative` là câu `single_hop` về cùng tài liệu/chủ đề.
- **`structured_agg`**: `hard_negative` là câu `single_hop` về cùng đối tượng (không đếm/tính).
- **`chitchat_oos`**: `hard_negative` là câu `single_hop` trong miền doanh nghiệp, chia sẻ một từ khóa với anchor.

Ví dụ minh hoạ định dạng (**không** dùng lại trong dữ liệu):

| label | anchor | positive | hard_negative → nhãn |
|---|---|---|---|
| `ambiguous` | Mức phạt trong trường hợp này là bao nhiêu? | Hồ sơ vừa nộp hôm qua đã được duyệt chưa? | Mức phạt nộp muộn báo cáo thuế là bao nhiêu? → `single_hop` |
| `single_hop` | Thời hạn bảo hành của máy lọc không khí model A200 là bao lâu? | Cách đăng ký xe đưa đón nhân viên trên cổng nội bộ gồm những bước nào? | Thời hạn bảo hành của thiết bị đó là bao lâu? → `ambiguous` |
| `multi_hop` | Tại sao đơn hoàn tiền qua ví điện tử lại xử lý chậm hơn thẻ ngân hàng? | Nếu nhân viên nghỉ việc giữa tháng thì tiền thưởng hiệu suất được tính thế nào? | Đơn hoàn tiền qua ví điện tử được xử lý trong bao nhiêu ngày làm việc? → `single_hop` |
| `global_summary` | Tóm tắt các quy định chính về làm việc từ xa trong nội quy công ty. | Liệt kê ngắn gọn các thay đổi lớn của chính sách bảo hành năm nay. | Nhân viên được làm việc từ xa tối đa mấy ngày mỗi tuần? → `single_hop` |
| `structured_agg` | Đếm số đơn hàng bị hủy trong tuần này theo từng kho. | Tính tổng chi phí vận chuyển của các đơn giao thành công tháng 11. | Chi phí vận chuyển của đơn nội thành được tính như thế nào? → `single_hop` |
| `chitchat_oos` | Hôm nay trời nóng quá, bạn có gợi ý món giải nhiệt nào không? | Chúc bạn buổi tối vui vẻ nhé! | Chính sách hỗ trợ tiền ăn giữa ca cho nhân viên tăng ca là gì? → `single_hop` |

### 2.4 Cách tạo

- Viết theo lô nhỏ (≤ 30 dòng/lô, mỗi lô một `label` và vài `domain`), ghi nối vào file, chạy QC (2.5) sau mỗi vài lô.
- Tiếng Việt tự nhiên, đúng văn phong hỏi–đáp nội bộ doanh nghiệp theo domain; mỗi câu một ý, không giải thích thêm. Mỗi chuỗi duy nhất; không viết các câu gần như lặp lại nhau chỉ đổi vài từ.
- Dùng đa dạng cách mở câu (không để mọi `single_hop` đều bắt đầu bằng "Số/Thời gian…").

### 2.5 QC bắt buộc (`src/qc_extra.py` → `reports/extra_qc.json`)

Dừng và sửa dữ liệu nếu một cổng không đạt:

1. **Schema**: đủ cột, nhãn hợp lệ, `hard_negative_label != label`, domain hợp lệ, không ô rỗng.
2. **Duy nhất**: không chuỗi nào trùng chữ (sau chuẩn hóa NFC + lower) với chuỗi khác trong file extra, trong file triplet v1, hoặc trong file test.
3. **Gần trùng**: cosine TF-IDF ký tự (`char_wb`, 3–5-gram) giữa mọi chuỗi extra và mọi chuỗi v1 < 0.80; giữa extra và các câu test < 0.80 (tính bằng code, **không in** câu test).
4. **Phân bố**: bảng `label × domain` đúng chỉ tiêu 2.3 (chênh ≤ 1 dòng).
5. **Độ dài** — gom tất cả mẫu có nhãn của *dữ liệu train v2* (v1 train: anchor+positive; extra train: anchor+positive+hard_negative với `hard_negative_label`):
   - **G1**: cây quyết định độ sâu 3 chỉ dùng số từ, CV 5-fold → accuracy **≤ 0.35** (v1 là ~0.62; ngẫu nhiên 0.167).
   - **G2**: với 5 nhãn nội dung (`single_hop`, `multi_hop`, `global_summary`, `ambiguous`, `structured_agg`): ≥ 15% mẫu thuộc bin "≤ 16 từ" và ≥ 10% thuộc bin "≥ 26 từ".
   Nếu G1/G2 không đạt, báo bin nào thiếu và viết thêm dòng vào đúng bin đó (không xóa dữ liệu v1).
6. Ghi 30 dòng ngẫu nhiên (seed 42) vào `reports/extra_qc_sample.md` (đủ 6 nhãn) để chủ dự án duyệt tay; không chặn pipeline nhưng nhắc trong báo cáo cuối.

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold

w = texts.str.split().str.len().to_numpy().reshape(-1, 1)          # texts = mọi mẫu có nhãn của train v2
acc = cross_val_score(DecisionTreeClassifier(max_depth=3, random_state=0), w, labels,
                      cv=StratifiedKFold(5, shuffle=True, random_state=42)).mean()
assert acc <= 0.35, f"G1 fail: length-only acc={acc:.3f}"
```

---

## 3. Split v2

Chia **chỉ file extra** (v1 không đổi), theo dòng, gom nhóm gần trùng và stratify như v1 (`StratifiedGroupKFold`, key `label|domain`), ~70/30:

- `extra_train.csv` (~70%) và `dev_realistic.csv` (~30%, ≈ 90 dòng). Dùng `n_splits=10` và lấy 3 fold làm dev, hoặc `n_splits=3` và lấy 1 fold; ghi rõ cách đã chọn.
- `train_v2` = `train.csv` (v1, 480 dòng) ∪ `extra_train.csv`.
- `valid_v1` = `valid.csv` (v1, 120 dòng): **chỉ theo dõi**, không dùng chọn mô hình.

Mẫu có nhãn (`labeled_texts`):

| Nguồn | Mẫu có nhãn |
|---|---|
| v1 | `anchor`→`label`, `positive`→`label` (không dùng `hard_negative`, nhãn không rõ) |
| extra | `anchor`→`label`, `positive`→`label`, `hard_negative`→`hard_negative_label` |

Kiểm tra: không trùng chữ giữa `dev_realistic` và `train_v2`; không cặp (dev, train) nào có cosine TF-IDF ký tự ≥ 0.80; mọi nhãn có mặt trong `dev_realistic`.

Lưu ý khi đọc kết quả: `dev_realistic` đo việc "đường tắt độ dài đã được phá chưa", nhưng cùng một tác giả với dữ liệu train extra nên vẫn lạc quan hơn test thật.

---

## 4. Thí nghiệm (cố định giao thức, tối đa 5 phương án)

Giao thức chung:
- Mọi văn bản qua `segment()` + cache như v1.
- Đầu phân loại: `LogisticRegression(max_iter=2000)`; chọn `C ∈ {0.1, 1, 10}` bằng CV 5-fold trên `labeled_texts` của `train_v2` (`StratifiedGroupKFold`, nhóm = dòng triplet + nhóm gần trùng), tiêu chí Macro-F1. **Không** chọn `C` bằng `dev_realistic`.
- Phương án có fine-tune: chạy 3 seed `{42, 43, 44}`, báo trung bình ± độ lệch chuẩn.
- Số liệu cho mỗi phương án trên `dev_realistic` **và** `valid_v1`: Macro-F1, accuracy, recall từng nhãn, và **tỉ lệ dự đoán `ambiguous` trên các mẫu không phải `ambiguous`** (chỉ số cho lỗi hiện tại).

| Mã | Phương án |
|---|---|
| E0 | Encoder gốc (không fine-tune) + Logistic Regression |
| E1 | TF-IDF (từ 1–2-gram ⊕ ký tự 2–5-gram, dữ liệu **đã tách từ**) + Logistic Regression |
| E2 | Fine-tune TripletLoss trên `train_v2`, `lr=2e-5`, 3 epoch, margin 0.3 + head |
| E3 | Như E2 nhưng `lr=5e-6`, 2 epoch (fine-tune nhẹ) |
| E4 | Trung bình xác suất của E0 và E1 (trọng số 0.5/0.5, không tinh chỉnh) |

Chi tiết fine-tune (giữ như v1 §5 Bước 5, chỉ khác dữ liệu):
- Dataset stage 1 chỉ có 3 cột đúng thứ tự `anchor, positive, negative`, lấy từ `train_v2` (v1 + extra_train).
- Chọn checkpoint/epoch trong một lần chạy bằng **Macro-F1 trên `dev_realistic`** (đánh giá bằng đầu phân loại nhanh) hoặc cố định số epoch như bảng; không dùng `valid_v1` hay triplet accuracy để chọn.
- Không thêm đặc trưng độ dài vào đầu phân loại.

Quy tắc chọn mô hình cuối:
1. Chỉ chọn E2/E3 nếu Macro-F1 trung bình trên `dev_realistic` cao hơn phương án tốt nhất trong {E0, E1, E4} **ít nhất 0.03** và độ lệch chuẩn giữa 3 seed không lớn hơn mức chênh đó.
2. Ngược lại chọn phương án tốt nhất trong {E0, E1, E4}.
3. Ghi toàn bộ bảng vào `reports/ablation_v2.csv` (cả các phương án không được chọn).

Mô hình cuối: giữ nguyên encoder (đã fine-tune trên `train_v2` nếu E2/E3 được chọn), fit lại đầu phân loại (và TF-IDF nếu có) trên `train_v2 ∪ valid_v1 ∪ dev_realistic` với `C` đã chọn. Lưu `models/final_v2/`.

---

## 5. Đánh giá cuối trên test (một lần) và sửa báo cáo

Sửa lỗi báo cáo v1: `by_original_label` bị đảo trục. Phải là `index` = nhãn test gốc, `columns` = nhãn dự đoán:

```python
by_orig = pd.crosstab(te.label, te.y_pred)                           # hàng: 7 nhãn gốc, cột: 6 nhãn dự đoán
acc_by_orig = (te.y_pred == te.y_true).groupby(te.label).mean().round(3)
mask = te.label != "procedural_howto"
acc_wo_howto = accuracy_score(te.y_true[mask], te.y_pred[mask])
amb_fp_rate = ((te.y_pred == "ambiguous") & (te.y_true != "ambiguous")).sum() / (te.y_true != "ambiguous").sum()
```

Báo cáo cuối (`reports/test_metrics_v2.json` + `reports/summary_v2.md`) phải có, **cạnh bản v1** (baseline v1 0.45/0.4798, fine-tune v1 0.37/0.4298):
- Accuracy, Macro-F1 (lớp có support), report theo lớp, confusion matrix 6×6.
- `acc_by_orig` cho 7 nhãn test gốc; accuracy khi **bỏ** `procedural_howto`; `amb_fp_rate`; số mẫu bị đoán `structured_agg`.
- 10 lỗi có confidence cao nhất (id + nhãn, **không** để chúng ảnh hưởng đến quyết định đã chốt).
- Bảng `ablation_v2` và giải thích vì sao chọn phương án cuối.
- Cảnh báo bắt buộc: (a) test đã dùng chẩn đoán ở v1 nên số liệu lạc quan; (b) n = 100 nên khoảng tin cậy 95% của accuracy cỡ ±8–10 điểm %; (c) lớp `chitchat` chỉ 5 mẫu; (d) một số nhãn test là tranh cãi (ví dụ câu có "này" nhưng gán `factual_lookup`), nên trần điểm < 100%.

Nếu test vẫn thấp: **báo cáo chẩn đoán** (lớp nào nhầm với lớp nào, có còn xu hướng đoán `ambiguous` quá mức không), đề xuất loại dữ liệu cần thêm; **không** quay lại chỉnh tham số theo test.

---

## 6. Tiêu chí nghiệm thu

- [ ] `rag_router_triplets_extra.csv` qua toàn bộ QC 2.5 (G1 ≤ 0.35, G2 đạt, không trùng/gần trùng với v1 và test).
- [ ] `dev_realistic` không trùng/gần trùng với `train_v2`; mọi nhãn có mặt.
- [ ] Có `ablation_v2.csv` với E0–E4, E2/E3 chạy 3 seed; mô hình cuối được chọn đúng quy tắc mục 4.
- [ ] Không có lần chạy test nào trước mục 5; log ghi đúng một lần chạy.
- [ ] Báo cáo cuối có bảng v1 vs v2, `acc_by_orig` đúng trục, `amb_fp_rate`, và 4 cảnh báo ở mục 5.
- [ ] `predict.py` dùng lại `segment()` và artifacts `models/final_v2/`.

---

## 7. Cạm bẫy

- **Dữ liệu mới vẫn tạo đường tắt khác**: ví dụ mọi `ambiguous` mới đều chứa "này". Đa dạng cách thiếu tham chiếu (chủ thể bỏ trống, "vừa rồi", "bên mình", "cái đó", "hồ sơ của tôi"...) và để cặp tối thiểu có `hard_negative` ngang độ dài.
- **Rò rỉ giữa `extra_train` và `dev_realistic`**: các dòng viết theo cặp tối thiểu rất giống nhau, phải gom nhóm trước khi chia.
- **Đưa `hard_negative` của v1 vào mẫu có nhãn**: nhãn không rõ; chỉ dùng `hard_negative` của file extra (có `hard_negative_label`).
- **Chọn theo `valid_v1`/triplet accuracy**: cùng phân phối với train, không phát hiện được lỗi hiện tại.
- **Chạy lại test nhiều lần** rồi giữ lần tốt nhất: làm mất ý nghĩa điểm test.
- **Quên tách từ** dữ liệu extra: dữ liệu extra cũng phải qua `segment()` và cache như v1.
- Ngưỡng độ tin cậy để "né" lỗi `ambiguous` không có tác dụng: lỗi v1 có confidence 97–99,6%.

---

## 8. Không làm

- Không dùng câu của `rag_test_dataset_100.csv` để huấn luyện, sinh dữ liệu, hoặc chọn mô hình.
- Không đổi segmenter hoặc model nền; không thêm đặc trưng độ dài.
- Không xóa/ghi đè dữ liệu v1 hoặc split v1.
- Không tăng số phương án ngoài E0–E4 để "thử cho đến khi tốt" (dev chỉ ~90 dòng, dễ overfit lên dev).

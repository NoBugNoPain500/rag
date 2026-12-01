# Hướng dẫn cho Agent: huấn luyện `vietnamese-bi-encoder` làm bộ phân loại router RAG

> Đọc hết mục 0–2 trước khi viết code. Các số liệu trong mục 2 đã được kiểm tra trực tiếp trên 2 file CSV; nếu file thực tế khác (số dòng, tên nhãn) thì **dừng và báo lại**, đừng tự sửa.

---

## 0. Tóm tắt

| Hạng mục | Quyết định |
|---|---|
| Model nền | `bkai-foundation-models/vietnamese-bi-encoder` (backbone PhoBERT-base-v2, mean pooling, 768 chiều, `max_seq_length=256`) |
| Tách từ | **RDRSegmenter qua VnCoreNLP** (`py_vncorenlp`, annotator `wseg`). Model card yêu cầu input *phải được tách từ sẵn* (`vui_tính`, `ngân_hàng`...) |
| Dữ liệu train | `rag_router_triplets_600.csv`, chia **8:2 → train/valid** (stratify theo `label × domain`, có gom nhóm câu gần trùng) |
| Dữ liệu test | `rag_test_dataset_100.csv`, **chỉ dùng để đánh giá cuối**, không dùng để chọn tham số/early stopping |
| Cách huấn luyện | 2 giai đoạn: (1) fine-tune encoder bằng **TripletLoss** trên triplet; (2) huấn luyện **đầu phân loại Logistic Regression** trên embedding |
| Chỉ số chính | Accuracy + Macro-F1 trên test (sau khi ánh xạ nhãn, xem 2.1) |

Vì sao 2 giai đoạn: file triplet là dữ liệu *metric learning* (anchor/positive/hard_negative), không phải dữ liệu `(text, label)` thuần. Giai đoạn 1 làm các câu cùng loại router nằm gần nhau, các câu "trông giống nhưng khác loại" bị đẩy xa; giai đoạn 2 biến không gian embedding đó thành nhãn dự đoán.

---

## 1. Đầu ra cần có

```
project/
├── config.yaml
├── data/
│   ├── raw/                       # 2 file CSV gốc (chỉ đọc, không sửa)
│   ├── splits/train.csv           # 8
│   ├── splits/valid.csv           # 2
│   └── seg_cache.json             # {câu gốc: câu đã tách từ}
├── src/
│   ├── segmenter.py
│   ├── make_split.py
│   ├── train_encoder.py           # giai đoạn 1
│   ├── train_head.py              # giai đoạn 2
│   ├── evaluate_test.py
│   └── predict.py
├── models/
│   ├── encoder_triplet/           # SentenceTransformer đã fine-tune
│   └── head.joblib                # LogisticRegression + danh sách nhãn + config
└── reports/
    ├── baseline_metrics.json      # chưa fine-tune encoder
    ├── valid_metrics.json
    ├── test_metrics.json
    ├── test_predictions.csv
    └── test_confusion_matrix.csv
```

---

## 2. Dữ liệu: những gì đã kiểm tra

### 2.1 Hai file dùng **bộ nhãn khác nhau** (quan trọng nhất)

**Triplet (6 nhãn, mỗi nhãn đúng 100 dòng, mỗi `label × domain` đúng 10 dòng, 10 domain):**
`single_hop`, `multi_hop`, `global_summary`, `structured_agg`, `ambiguous`, `chitchat_oos`

**Test (7 nhãn, 100 dòng):**
`factual_lookup` (25), `procedural_howto` (20), `reasoning_comparison` (20), `summarization` (10), `ambiguous` (10), `out_of_scope` (10), `chitchat` (5)

Model chỉ được huấn luyện trên 6 nhãn triplet, nên khi đánh giá phải ánh xạ nhãn test sang nhãn triplet. Ánh xạ đề xuất (đặt trong `config.yaml`, **không hard-code**):

```yaml
label_map_test_to_train:
  factual_lookup:       single_hop
  procedural_howto:     single_hop        # GIẢ ĐỊNH, xem ghi chú
  reasoning_comparison: multi_hop
  summarization:        global_summary
  ambiguous:            ambiguous
  out_of_scope:         chitchat_oos
  chitchat:             chitchat_oos
```

Ghi chú bắt buộc ghi vào báo cáo:
- `procedural_howto → single_hop` là **giả định** (bộ triplet không có lớp "hướng dẫn thao tác"; lớp gần nhất là truy vấn một bước). Đây là điểm chủ dự án cần xác nhận. Vì có 20/100 mẫu test thuộc lớp này nên nó ảnh hưởng đáng kể đến điểm số.
- `structured_agg` **không có mẫu nào trong test** (support = 0). Không đưa nó vào macro-F1, nhưng vẫn báo cáo số mẫu test bị dự đoán nhầm thành `structured_agg`.
- Mọi nhãn test không có trong `label_map_test_to_train` → `raise ValueError`, không bỏ qua im lặng.

### 2.2 Ý nghĩa của một dòng triplet

- `anchor`, `positive` cùng `label` (cùng loại router, thường *khác chủ đề/domain-con*).
- `hard_negative` khác loại router nhưng **gần nghĩa/gần từ vựng** với anchor (ví dụ anchor `ambiguous` "Gian hàng bị dính lỗi này thì trừ bao nhiêu điểm phạt?" ↔ negative là phiên bản đã nói rõ ngữ cảnh, thuộc `single_hop`).
- **Nhãn của `hard_negative` không được cho** → không dùng `hard_negative` làm mẫu có nhãn khi train đầu phân loại. Chỉ `anchor` + `positive` (cùng `label`) mới là mẫu có nhãn.
- Tất cả 1800 chuỗi trong file triplet đều duy nhất (không trùng chữ giữa các cột/dòng), và không câu test nào xuất hiện trong file triplet.

### 2.3 Rủi ro cần theo dõi

1. **Gần trùng giữa các dòng khác nhau**: có 16 cặp chuỗi ở các dòng khác nhau với độ tương đồng ký tự (TF-IDF char 3–5-gram, cosine) > 0.80, chủ yếu là `hard_negative` của dòng `ambiguous` ≈ `anchor` của dòng `single_hop`. Nếu split ngẫu nhiên, hai dòng này có thể rơi vào 2 phía → rò rỉ nhẹ, điểm valid cao giả. Cách xử lý: bước 2 bên dưới (gom nhóm trước khi chia).
2. **Lệch phân phối train ↔ test**: anchor train trung bình ~26,5 từ, câu test trung bình ~15,6 từ (chitchat: ~18,6 từ train vs ~9,4 từ test; ambiguous: ~13,6 vs ~10,1). Test ngắn và "tự nhiên" hơn. **Điểm valid sẽ cao hơn điểm test**, vì valid cùng phân phối với train. Không dùng điểm valid để suy ra điểm test.
3. **Test chỉ 100 mẫu**: khoảng tin cậy 95% của accuracy rộng cỡ ±8–10 điểm %; các lớp nhỏ (`chitchat` 5 mẫu) rất nhiễu. Đừng kết luận mạnh từ chênh lệch vài mẫu.

---

## 3. Môi trường

```bash
# Java 8+ là bắt buộc cho VnCoreNLP
java -version

pip install -U sentence-transformers datasets scikit-learn pandas numpy joblib pyyaml tqdm
pip install py_vncorenlp          # wrapper Python của VnCoreNLP
python -c "import sentence_transformers, torch; print(sentence_transformers.__version__, torch.__version__)"
```

- Tải model tách từ một lần (cần mạng); `save_dir` **phải là đường dẫn tuyệt đối** và thư mục phải tồn tại trước khi gọi `download_model`:
  ```python
  import os, py_vncorenlp
  d = os.path.abspath("resources/vncorenlp"); os.makedirs(d, exist_ok=True)
  py_vncorenlp.download_model(save_dir=d)   # tạo VnCoreNLP-1.2.jar + models/
  ```
- API của `sentence-transformers` thay đổi giữa các phiên bản (v3 trở lên dùng `SentenceTransformerTrainer`). Nếu một import/tham số bên dưới không tồn tại, dùng `help(...)` để xem chữ ký của đúng phiên bản đã cài thay vì đoán.

---

## 4. `config.yaml`

```yaml
seed: 42
model_name: bkai-foundation-models/vietnamese-bi-encoder
vncorenlp_dir: resources/vncorenlp
paths:
  triplets: data/raw/rag_router_triplets_600.csv
  test: data/raw/rag_test_dataset_100.csv
  train: data/splits/train.csv
  valid: data/splits/valid.csv
  seg_cache: data/seg_cache.json
split:
  valid_ratio: 0.2            # => n_splits = 5, lấy 1 fold làm valid
  near_dup_cosine: 0.80
encoder:
  epochs: 5
  batch_size: 16
  lr: 2.0e-5
  warmup_ratio: 0.1
  triplet_margin: 0.3         # cosine distance; thử {0.2, 0.3, 0.5} nếu cần
  max_seq_length: null        # null = giữ 256; đặt 128 nếu đo token cho thấy đủ
head:
  C_grid: [0.1, 1, 10, 100]
label_map_test_to_train:      # xem mục 2.1
  factual_lookup: single_hop
  procedural_howto: single_hop
  reasoning_comparison: multi_hop
  summarization: global_summary
  ambiguous: ambiguous
  out_of_scope: chitchat_oos
  chitchat: chitchat_oos
```

Đặt seed cho `random`, `numpy`, `torch` ở đầu mọi script.

---

## 5. Pipeline từng bước

### Bước 1 – Module tách từ (`src/segmenter.py`)

```python
import os, re, unicodedata
import py_vncorenlp

_SEG = None   # JVM chỉ khởi động được MỘT lần trong một process → dùng singleton

def get_segmenter(save_dir):
    global _SEG
    if _SEG is None:
        save_dir = os.path.abspath(save_dir)
        if not (os.path.exists(f"{save_dir}/VnCoreNLP-1.2.jar") and os.path.isdir(f"{save_dir}/models")):
            os.makedirs(save_dir, exist_ok=True)
            py_vncorenlp.download_model(save_dir=save_dir)
        cwd = os.getcwd()
        _SEG = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=save_dir)  # wrapper có chdir vào save_dir
        os.chdir(cwd)                                                          # khôi phục cwd cho chắc
    return _SEG

def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))
    return re.sub(r"\s+", " ", text).strip()

def segment(text: str, save_dir: str) -> str:
    # word_segment trả về LIST câu (đã tách từ) → nối lại bằng dấu cách
    return " ".join(get_segmenter(save_dir).word_segment(normalize(text)))
```

Quy tắc:
- Dùng **đúng một hàm `segment()` này** cho train, valid, test và lúc inference. Không tách từ hai lần, không dùng pyvi/underthesea ở chỗ khác.
- Tách từ mỗi chuỗi duy nhất đúng một lần rồi cache vào `data/seg_cache.json` (`{câu_gốc: câu_đã_tách}`); chạy lại thì đọc cache.
- Kiểm tra nhanh: in 5 câu trước/sau tách; số dấu `_` trung bình mỗi câu phải > 0 (ví dụ `Tài chính - Ngân hàng` → có `ngân_hàng`). Nếu không có `_` nào, bước tách từ đã hỏng.

### Bước 2 – Chia train/valid 8:2 (`src/make_split.py`)

Chỉ chia **file triplet**, ở mức **dòng** (một dòng triplet không bao giờ bị tách đôi). Stratify theo `label × domain` (mỗi ô 10 dòng → 8 train / 2 valid), gom các dòng gần trùng vào cùng một nhóm.

```python
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold

df = pd.read_csv(cfg["paths"]["triplets"])
assert len(df) == 600 and df.label.nunique() == 6

texts, owner = [], []
for i, r in df.iterrows():
    for col in ("anchor", "positive", "hard_negative"):
        texts.append(r[col]); owner.append(i)
owner = np.array(owner)

X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit_transform(texts)
S = cosine_similarity(X)
S[owner[:, None] == owner[None, :]] = 0                    # bỏ cặp cùng dòng

parent = list(range(len(df)))
def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]; a = parent[a]
    return a
for a, b in zip(*np.where(np.triu(S) > cfg["split"]["near_dup_cosine"])):
    ra, rb = find(owner[a]), find(owner[b])
    if ra != rb: parent[ra] = rb
groups = np.array([find(i) for i in range(len(df))])

strat = (df.label + "|" + df.domain).values
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=cfg["seed"])
train_idx, valid_idx = next(sgkf.split(df, strat, groups))

df.iloc[train_idx].to_csv(cfg["paths"]["train"], index=False)
df.iloc[valid_idx].to_csv(cfg["paths"]["valid"], index=False)
```

Kiểm tra bắt buộc (assert + in ra):
- Tỉ lệ valid trong khoảng 0.18–0.22 (xấp xỉ 480/120; do gom nhóm nên không nhất thiết đúng từng dòng).
- Mỗi nhãn đều có mặt ở cả train và valid; in bảng `label × {train, valid}`.
- Không chuỗi nào (anchor/positive/hard_negative) của valid trùng chữ với chuỗi nào của train.
- Không câu test nào trùng chữ với bất kỳ chuỗi nào trong file triplet.
- Lưu `id` của các dòng valid để tái lập.

Sau bước này **không đổi split nữa**. Mọi lần chạy lại phải dùng đúng `train.csv`/`valid.csv` đã lưu.

### Bước 3 – Tách từ toàn bộ dữ liệu

Tạo các cột `anchor_seg`, `positive_seg`, `hard_negative_seg` cho train/valid và `query_seg` cho test, qua cache ở Bước 1. Giữ nguyên các cột gốc (`id`, `label`, `domain`).

Đo độ dài token sau tách từ bằng tokenizer của model (`model.tokenizer`). Nếu p99 < 128 token (dự kiến đúng vì câu dài nhất ~61 từ), có thể đặt `model.max_seq_length = 128` để chạy nhanh hơn; nếu không, giữ 256.

### Bước 4 – Baseline (chưa fine-tune encoder)

Mục đích: biết fine-tune có thực sự giúp không.

1. Nạp `SentenceTransformer(model_name)`.
2. Mẫu có nhãn: `(anchor_seg, label)` ∪ `(positive_seg, label)` của train → X_train, y_train; tương tự cho valid.
3. `emb = model.encode(texts, batch_size=64, normalize_embeddings=True)`.
4. `LogisticRegression(C=..., max_iter=2000)`; chọn `C` theo Macro-F1 trên valid.
5. Ghi `reports/baseline_metrics.json` (valid; **test chưa chạy ở bước này**).

### Bước 5 – Giai đoạn 1: fine-tune encoder bằng triplet (`src/train_encoder.py`)

Dùng **`TripletLoss`** (khoảng cách cosine), **không dùng `MultipleNegativesRankingLoss`**: MNRL coi mọi mẫu khác trong batch là negative, nhưng ở đây chỉ có 6 lớp, một batch 16 sẽ chứa nhiều mẫu *cùng lớp* với anchor → bị đẩy ra xa nhầm (false negative), làm hỏng chính thứ ta muốn học.

```python
import torch
from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments, losses)
from sentence_transformers.evaluation import TripletEvaluator, SimilarityFunction

model = SentenceTransformer(cfg["model_name"])
if cfg["encoder"]["max_seq_length"]:
    model.max_seq_length = cfg["encoder"]["max_seq_length"]

def to_ds(df):
    # CHỈ 3 cột, đúng thứ tự: anchor, positive, negative.
    # Mọi cột khác (id/label/domain) sẽ bị Trainer coi là input hoặc nhãn → phải bỏ.
    return Dataset.from_dict({"anchor": df.anchor_seg.tolist(),
                              "positive": df.positive_seg.tolist(),
                              "negative": df.hard_negative_seg.tolist()})

train_ds, valid_ds = to_ds(train_df), to_ds(valid_df)

loss = losses.TripletLoss(model,
                          distance_metric=losses.TripletDistanceMetric.COSINE,
                          triplet_margin=cfg["encoder"]["triplet_margin"])

evaluator = TripletEvaluator(anchors=valid_ds["anchor"], positives=valid_ds["positive"],
                             negatives=valid_ds["negative"],
                             main_distance_function=SimilarityFunction.COSINE,
                             name="valid")
print("primary metric:", evaluator.primary_metric)   # dùng để xác định đúng tên metric bên dưới

args = SentenceTransformerTrainingArguments(
    output_dir="models/_runs/encoder",
    num_train_epochs=cfg["encoder"]["epochs"],
    per_device_train_batch_size=cfg["encoder"]["batch_size"],
    per_device_eval_batch_size=64,
    learning_rate=cfg["encoder"]["lr"],
    warmup_ratio=cfg["encoder"]["warmup_ratio"],
    fp16=torch.cuda.is_available(),
    eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_valid_cosine_accuracy",  # kiểm tra tên thật trong log eval đầu tiên
    greater_is_better=True,
    seed=cfg["seed"], report_to="none",
)
trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=train_ds,
                                     eval_dataset=valid_ds, loss=loss, evaluator=evaluator)
trainer.train()
model.save("models/encoder_triplet")
```

Ghi chú:
- Dữ liệu nhỏ (~480 triplet ≈ 30 bước/epoch) nên chạy được cả trên CPU, chỉ chậm hơn.
- Nếu `metric_for_best_model` báo lỗi key, in `trainer.evaluate()` để lấy đúng tên key rồi sửa.
- Chỉ thử thêm margin `{0.2, 0.3, 0.5}` và lr `{1e-5, 2e-5, 3e-5}`; chọn theo valid. **Không dùng test để chọn.**
- Ghi vào log: triplet accuracy trên valid trước fine-tune (evaluator chạy trên model gốc) và sau fine-tune.

### Bước 6 – Giai đoạn 2: đầu phân loại (`src/train_head.py`)

1. Nạp `models/encoder_triplet`.
2. Mẫu có nhãn: `anchor_seg` + `positive_seg` của train với `label` (≈ 960 mẫu); tương tự valid (≈ 240). **Không** dùng `hard_negative`.
3. `encode(..., normalize_embeddings=True)` → `LogisticRegression(max_iter=2000)`; quét `C` theo `config.head.C_grid`, chọn `C` có Macro-F1 valid cao nhất.
4. Báo cáo valid: accuracy, Macro-F1, classification report, confusion matrix (6 lớp) → `reports/valid_metrics.json`.
5. (Tuỳ chọn) fit lại đầu phân loại trên train + valid với `C` đã chọn, **không** fine-tune lại encoder và **không** chọn lại tham số. Ghi rõ trong báo cáo là có làm bước này hay không.
6. Lưu `models/head.joblib` gồm: classifier, danh sách nhãn theo thứ tự, `C`, đường dẫn encoder, `seed`, `label_map_test_to_train`.

Đối chứng (tuỳ chọn, rẻ): phân loại theo centroid (cosine tới trung bình embedding mỗi lớp) và so với Logistic Regression.

### Bước 7 – Đánh giá trên test (`src/evaluate_test.py`) – chạy **một lần** sau khi mọi lựa chọn đã chốt

```python
import json, numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

te = pd.read_csv(cfg["paths"]["test"])
te["query_seg"] = te["query"].map(lambda t: seg(t))
mp = cfg["label_map_test_to_train"]
unknown = set(te.label) - set(mp)
if unknown: raise ValueError(f"Nhãn test chưa có trong label_map: {unknown}")
te["y_true"] = te.label.map(mp)

emb = encoder.encode(te.query_seg.tolist(), batch_size=64, normalize_embeddings=True)
proba = clf.predict_proba(emb)
te["y_pred"] = clf.classes_[proba.argmax(1)]
te["confidence"] = proba.max(1)

ALL = list(clf.classes_)                                  # 6 nhãn
present = sorted(set(te.y_true))                          # structured_agg không có support
acc = accuracy_score(te.y_true, te.y_pred)
macro_f1 = f1_score(te.y_true, te.y_pred, labels=present, average="macro", zero_division=0)
report = classification_report(te.y_true, te.y_pred, labels=present, zero_division=0, output_dict=True)
cm = pd.DataFrame(confusion_matrix(te.y_true, te.y_pred, labels=ALL), index=ALL, columns=ALL)
by_orig = pd.crosstab(te.label, te.y_pred)                # nhãn test gốc (7 lớp) × dự đoán (6 lớp)
n_pred_agg = int((te.y_pred == "structured_agg").sum())
```

Báo cáo bắt buộc: accuracy, Macro-F1 (trên các lớp có support), report theo lớp, confusion matrix 6×6, bảng `by_orig` (để thấy `procedural_howto` bị dự đoán thành gì), số mẫu bị dự đoán `structured_agg`, 10 mẫu sai có confidence cao nhất. So sánh baseline vs fine-tune (cùng test, cùng ánh xạ). Lưu `test_metrics.json`, `test_predictions.csv`, `test_confusion_matrix.csv`.

Nếu điểm test thấp: **báo cáo chẩn đoán** (lớp nào nhầm với lớp nào, có phải do lệch độ dài câu hoặc do giả định ánh xạ không). Không quay lại chỉnh tham số theo điểm test.

### Bước 8 – Suy luận (`src/predict.py`)

```python
def predict(text: str):
    s = segment(text, VNCORENLP_DIR)                  # cùng hàm với lúc train
    e = encoder.encode([s], normalize_embeddings=True)
    p = clf.predict_proba(e)[0]
    return {"label": clf.classes_[p.argmax()], "score": float(p.max()),
            "probs": dict(zip(clf.classes_, map(float, p)))}
```

---

## 6. Tiêu chí nghiệm thu

- [ ] Có 480±~12 dòng train / ~120 dòng valid, mỗi nhãn có ở cả hai tập, không trùng chữ giữa train–valid và triplet–test.
- [ ] Văn bản đưa vào encoder luôn là bản đã tách từ (có `_`), ở cả train/valid/test/inference.
- [ ] Triplet accuracy trên valid sau fine-tune ≥ trước fine-tune (nếu không, báo lại, đừng che).
- [ ] Có số liệu baseline và fine-tune cạnh nhau, cùng ánh xạ nhãn.
- [ ] Test chỉ được chạy sau khi chốt `C`, margin, epoch; log ghi rõ thời điểm chạy test.
- [ ] `config.yaml` chứa ánh xạ nhãn; báo cáo nêu rõ giả định `procedural_howto → single_hop` và việc `structured_agg` không có trong test.
- [ ] Chạy lại với cùng seed cho kết quả valid giống nhau (sai khác nhỏ do GPU là chấp nhận được, ghi chú lại).

---

## 7. Cạm bẫy thường gặp

- **Quên tách từ** (hoặc tách khác nhau giữa train và inference): PhoBERT sẽ tokenize khác, embedding lệch, điểm tụt mà không báo lỗi.
- **JVM khởi động lại trong cùng process**: `py_vncorenlp.VnCoreNLP(...)` chỉ tạo một lần (singleton ở Bước 1). Chạy `multiprocessing` thì mỗi process một JVM, hoặc tách từ trước một lần rồi dùng cache.
- **`save_dir` tương đối** hoặc thư mục chưa tồn tại khi `download_model` → lỗi/đường dẫn sai. Luôn `os.path.abspath` + `makedirs`.
- **Dataset truyền vào Trainer còn cột `label`/`id`/`domain`**: sentence-transformers coi cột tên `label` là nhãn và các cột còn lại là input, làm loss nhận sai đối số. Chỉ giữ 3 cột `anchor, positive, negative`.
- **Dùng `hard_negative` làm mẫu có nhãn** cho đầu phân loại: nhãn của nó không được cho, sẽ gây nhiễu.
- **Chọn mô hình theo điểm test** (kể cả vô tình, ví dụ chạy lại nhiều lần và giữ lần tốt nhất): làm điểm test mất giá trị.
- **Chia valid ngẫu nhiên không gom nhóm**: rò rỉ giữa các dòng gần trùng, valid cao giả.

---

## 8. Phạm vi: không làm

- Không sửa/ghi đè 2 file CSV gốc trong `data/raw/`.
- Không đưa test vào train/valid, kể cả để "tăng dữ liệu".
- Không tự thêm hoặc sinh dữ liệu mới; nếu cần cải thiện, đề xuất loại dữ liệu cần thêm (ví dụ câu ngắn, tự nhiên hơn cho `chitchat_oos`/`ambiguous`, và mẫu `procedural_howto`/`structured_agg` nếu muốn có lớp riêng) để chủ dự án quyết định.
- Không thay segmenter (chỉ dùng RDRSegmenter/VnCoreNLP) và không đổi model nền.

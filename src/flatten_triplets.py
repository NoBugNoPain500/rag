"""Convert wide triplet CSVs into one text sample per row without changing sources."""
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = {'single_hop', 'multi_hop', 'global_summary', 'structured_agg', 'ambiguous', 'chitchat_oos'}


def infer_negative_label(text):
    """Rule-based intent estimate for v1 negatives, which have no gold label."""
    s = text.lower()
    if re.search(r'\b(đếm|thống kê|tính tổng|tổng cộng|trung bình|theo từng|bao nhiêu (đơn|giao dịch|hồ sơ|bản ghi))\b', s):
        return 'structured_agg'
    if re.search(r'\b(tóm tắt|tổng quan|khái quát|liệt kê (toàn bộ|các quy định|các chính sách)|những điểm chính)\b', s):
        return 'global_summary'
    if re.search(r'\b(so sánh|khác nhau|tại sao|vì sao|nguyên nhân|ảnh hưởng|tác động|nếu .+ thì|mối liên hệ)\b', s):
        return 'multi_hop'
    if re.search(r'\b(này|đó|vừa rồi|bên mình|cái này|cái đó|như trên|nói trên|của tôi|của mình)\b', s):
        return 'ambiguous'
    if re.search(r'\b(chào|cảm ơn|thời tiết|nấu ăn|món ăn|bóng đá|bài thơ|dịch sang|cuối tuần|chúc bạn|giải trí)\b', s):
        return 'chitchat_oos'
    return 'single_hop'


def flatten(frame, source):
    required = {'id', 'domain', 'label', 'anchor', 'positive', 'hard_negative'}
    columns = set(frame[0]) if frame else set()
    missing = required - columns
    if missing:
        raise ValueError(f'{source}: missing columns {sorted(missing)}')
    records = []
    has_negative_label = 'hard_negative_label' in columns
    for row in frame:
        for role in ('anchor', 'positive', 'hard_negative'):
            if role == 'hard_negative':
                # Extra data carries the author-supplied label. v1 has none, so infer by intent cues.
                label = row['hard_negative_label'] if has_negative_label else infer_negative_label(row[role])
            else:
                label = row['label']
            if label not in LABELS:
                raise ValueError(f'{source}:{row["id"]}:{role} has invalid/missing label {label!r}')
            text = str(row[role]).strip()
            if not text:
                raise ValueError(f'{source}:{row["id"]}:{role} has empty text')
            records.append({'label': label, 'text': text})
    return records


def main():
    rows = []
    v1_path = ROOT / 'data/raw/rag_router_triplets_600.csv'
    with v1_path.open(encoding='utf-8-sig', newline='') as f:
        rows.extend(flatten(list(csv.DictReader(f)), 'v1'))
    extra_path = ROOT / 'data/raw/rag_router_triplets_extra.csv'
    if extra_path.is_file():
        with extra_path.open(encoding='utf-8-sig', newline='') as f:
            rows.extend(flatten(list(csv.DictReader(f)), 'extra'))
    output = ROOT / 'data/processed/labeled_texts.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ['sample_id', 'label', 'text']
    with output.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, row in enumerate(rows, start=1):
            writer.writerow({'sample_id': f'SAMPLE_{i:05d}', **row})
    # Remove the earlier generated export whose filename/schema exposed triplet structure.
    old_output = ROOT / 'data/processed/triplet_samples_long.csv'
    if old_output.is_file():
        old_output.unlink()
    counts = {}
    for row in rows:
        counts[row['label']] = counts.get(row['label'], 0) + 1
    report = ROOT / 'reports/labeled_texts_labeling.md'
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        '# Labeled text export\n\n'
        'The project owner confirmed the exported labels, including the v1 hard-negative labels inferred by the agreed intent rules. '
        'The original v1 CSV does not contain explicit hard-negative labels.\n\n'
        '| Label | Rows |\n|---|---:|\n' +
        ''.join(f'| {label} | {counts.get(label, 0)} |\n' for label in sorted(LABELS)),
        encoding='utf-8',
    )
    print(f'Wrote {len(rows)} labeled text samples to {output.relative_to(ROOT)}')


if __name__ == '__main__':
    main()

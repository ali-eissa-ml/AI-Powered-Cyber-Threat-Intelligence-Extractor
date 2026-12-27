# AI-Powered Cyber Threat Intelligence Extractor

Modular pipeline: weak supervision from `processed_reports.json`, automatic BIO tagging, CyberBERT fine-tuning, and hybrid inference (NER + regex).

## Data layout

- `processed_reports.json`: structured labels (`vulnerabilities`, `cves`, `impact`, `severity`, …).
- Raw report text: either a `report_text` (or `text` / `raw_report` / `content` / `body`) field **or** a matching file `data/raw/{stem}.txt` where `{stem}` is the stem of the `file` field (for example `pentest-report-amneziavpn.pdf` → `pentest-report-amneziavpn.txt`).

## Train

```bash
cd project
pip install -r requirements.txt
python train.py --processed_json ../processed_reports.json --raw_text_dir data/raw --save_dataset
```

Outputs: `models/cyberbert-ner/` (weights, tokenizer, `test_metrics.json`, `label_map.json`).

## Inference

```bash
python inference.py --model_dir models/cyberbert-ner --report_text_file path/to/report.txt --output_json outputs/prediction.json
```

## Layout

See repository tree: `data/`, `models/`, `labels.py`, `preprocessing.py`, `regex_extractor.py`, `train.py`, `inference.py`, `utils.py`.

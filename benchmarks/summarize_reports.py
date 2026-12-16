"""Aggregate Phase 2-4 JSON evaluation outputs into docs/benchmark_report.md."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_benchmark_markdown(outputs_dir: Path) -> str:
    lines = [
        "# 热线机器人 NLP 模型选型与推理加速基准报告（Benchmark Report）",
        "",
        "## 1. Phase 2：意图分类三维模型对比",
        "",
        "| 组别 | 候选模型 | Macro-F1 | Weighted-F1 | Accuracy | ASR 噪声衰减 | 单条 P99 (ms) | Batch=16 QPS | 峰值显存 (MB) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    encoder_runs = [
        ("对照组 1", "hfl/chinese-roberta-wwm-ext", outputs_dir / "intent_roberta" / "eval_report.json"),
        ("对照组 2", "hfl/chinese-macbert-base", outputs_dir / "intent_macbert" / "eval_report.json"),
        ("对照组 3", "iic/nlp_deberta_rex-uninlu_chinese-base", outputs_dir / "intent_deberta" / "eval_report.json"),
    ]

    best_model_dir: str | None = None
    best_f1 = -1.0

    for group, name, report_path in encoder_runs:
        data = _load_json(report_path)
        if not data:
            lines.append(f"| {group} | `{name}` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |")
            continue
        tm = data.get("test_metrics", {})
        perf = data.get("performance", {})
        drop = data.get("asr_macro_f1_drop", "N/A")
        f1 = float(tm.get("macro_f1", 0.0))
        if f1 > best_f1:
            best_f1 = f1
            best_model_dir = name
        lines.append(
            f"| {group} | `{name}` | {tm.get('macro_f1', 'N/A')} | {tm.get('weighted_f1', 'N/A')} | "
            f"{tm.get('accuracy', 'N/A')} | {drop} | {perf.get('single_p99_ms', 'N/A')} | "
            f"{perf.get('batch16_qps', 'N/A')} | {perf.get('peak_gpu_mem_mb', 'N/A')} |"
        )

    qwen_zs = _load_json(outputs_dir / "qwen_zeroshot.json")
    if qwen_zs:
        lines.append(
            f"| 跨范式 4a | `Qwen2.5-7B-Instruct (Zero-shot)` | {qwen_zs.get('macro_f1')} | "
            f"{qwen_zs.get('weighted_f1')} | {qwen_zs.get('accuracy')} | N/A | "
            f"{qwen_zs.get('latency_p99_ms')} | N/A | N/A |"
        )
    else:
        lines.append("| 跨范式 4a | `Qwen2.5-7B-Instruct (Zero-shot)` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |")

    if best_model_dir:
        lines.extend(["", f"> **自动选出的 Phase 2 冠军 Encoder**：`{best_model_dir}`（Macro-F1 = `{best_f1:.4f}`）"])

    # Phase 3 NER section
    lines.extend([
        "",
        "## 2. Phase 3：槽位抽取（NER）Span-F1 对比",
        "",
        "| 模型 | 单号 F1 | 手机号码 F1 | 收件人 F1 | 发件人 F1 | 整体 Micro-F1 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    ner_runs = [
        ("hfl/chinese-roberta-wwm-ext", outputs_dir / "slot_roberta" / "ner_eval_report.json"),
        ("iic/nlp_deberta_rex-uninlu_chinese-base", outputs_dir / "slot_deberta" / "ner_eval_report.json"),
    ]
    for name, report_path in ner_runs:
        data = _load_json(report_path)
        if not data:
            lines.append(f"| `{name}` | TBD | TBD | TBD | TBD | TBD |")
            continue
        def _ent_f1(k: str) -> str:
            val = data.get(k, {}).get("f1-score")
            return f"{val:.4f}" if isinstance(val, (int, float)) else "N/A"
        micro = data.get("micro avg", {}).get("f1-score")
        micro_str = f"{micro:.4f}" if isinstance(micro, (int, float)) else "N/A"
        lines.append(
            f"| `{name}` | {_ent_f1('单号')} | {_ent_f1('手机号码')} | {_ent_f1('收件人')} | {_ent_f1('发件人')} | {micro_str} |"
        )

    # Phase 4 ONNX section
    lines.extend([
        "",
        "## 3. Phase 4：冠军模型推理加速对比（PyTorch vs FP16 vs ONNX Runtime）",
        "",
    ])
    onnx_data = _load_json(outputs_dir / "onnx_bench.json")
    if onnx_data:
        align = onnx_data.get("alignment", {})
        lines.append(
            f"- **精度对齐校验**：`max_logits_abs_diff = {align.get('max_logits_abs_diff')}`，"
            f"`label_agreement = {align.get('label_agreement')}`，passed = `{align.get('passed')}`"
        )
        lines.extend([
            "",
            "| Batch Size | PyTorch FP32 (QPS / P99ms) | PyTorch FP16 (QPS / P99ms) | ONNX Runtime (QPS / P99ms) |",
            "| :--- | ---: | ---: | ---: |",
        ])
        for bs in ("1", "8", "16", "32"):
            b = onnx_data.get("batches", {}).get(bs, {})
            fp32 = b.get("pytorch_fp32") or {}
            fp16 = b.get("pytorch_fp16") or {}
            ort = b.get("onnxruntime") or {}
            fp32_s = f"{fp32.get('qps', 'N/A')} / {fp32.get('p99_ms', 'N/A')}"
            fp16_s = f"{fp16.get('qps', 'N/A')} / {fp16.get('p99_ms', 'N/A')}" if fp16 else "N/A (CPU)"
            ort_s = f"{ort.get('qps', 'N/A')} / {ort.get('p99_ms', 'N/A')}"
            lines.append(f"| {bs} | {fp32_s} | {fp16_s} | {ort_s} |")
    else:
        lines.append("尚无 ONNX 压测数据，请运行 `benchmarks/export_onnx_bench.py`。")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Phase 2-4 JSON reports into docs/benchmark_report.md")
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--report-path", type=Path, default=Path("docs/benchmark_report.md"))
    args = parser.parse_args()

    md = build_benchmark_markdown(args.outputs_dir)
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(md, encoding="utf-8")
    print(f"Benchmark report written to {args.report_path}")


if __name__ == "__main__":
    main()

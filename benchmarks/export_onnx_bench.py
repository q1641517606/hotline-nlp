"""Phase 4: Dynamic-axis ONNX export, precision alignment check, and PyTorch vs ONNX benchmark."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np


def export_to_onnx(
    model_dir: Path,
    onnx_output: Path,
    max_seq_length: int = 128,
    opset: int = 17,
) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()

    dummy = tokenizer(
        ["帮我查一下快递单号771234567890123到哪了"],
        padding="max_length",
        truncation=True,
        max_length=max_seq_length,
        return_tensors="pt",
    )

    input_names = list(dummy.keys())
    dynamic_axes = {name: {0: "batch_size", 1: "seq_len"} for name in input_names}
    dynamic_axes["logits"] = {0: "batch_size"}

    onnx_output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        tuple(dummy[k] for k in input_names),
        str(onnx_output),
        input_names=input_names,
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
    )
    print(f"Exported ONNX model to {onnx_output}")


def verify_alignment(
    pt_logits: np.ndarray,
    ort_logits: np.ndarray,
    max_abs_diff_tol: float = 1e-3,
    min_agreement: float = 0.998,
) -> dict[str, Any]:
    max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    pt_preds = np.argmax(pt_logits, axis=-1)
    ort_preds = np.argmax(ort_logits, axis=-1)
    agreement = float(np.mean(pt_preds == ort_preds))
    passed = (max_diff < max_abs_diff_tol) and (agreement >= min_agreement)
    return {
        "max_logits_abs_diff": round(max_diff, 6),
        "label_agreement": round(agreement, 6),
        "passed": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ONNX, verify precision, and benchmark PyTorch vs ONNX.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--onnx-path", type=Path, required=True)
    parser.add_argument("--max-seq-length", type=int, default=128)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--output-report", type=Path, default=Path("outputs/onnx_bench.json"))
    args = parser.parse_args()

    import onnxruntime as ort
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    export_to_onnx(args.model_dir, args.onnx_path, max_seq_length=args.max_seq_length)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir))
    pt_model = AutoModelForSequenceClassification.from_pretrained(str(args.model_dir)).to(device).eval()

    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if device.type == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers()
        else ["CPUExecutionProvider"]
    )
    ort_session = ort.InferenceSession(str(args.onnx_path), providers=providers)
    ort_input_names = {inp.name for inp in ort_session.get_inputs()}

    sample_texts = [
        "帮我查一下我的快递到哪里了",
        "快递都三天没动静了能不能催一下派送",
        "我要转人工客服投诉快递丢件",
        "麻烦帮我修改一下收件地址",
    ] * 8

    # Alignment check
    enc_pt = tokenizer(sample_texts, padding=True, truncation=True, max_length=args.max_seq_length, return_tensors="pt")
    with torch.inference_mode():
        pt_logits = pt_model(**{k: v.to(device) for k, v in enc_pt.items()}).logits.cpu().numpy()

    enc_np = tokenizer(sample_texts, padding=True, truncation=True, max_length=args.max_seq_length, return_tensors="np")
    ort_logits = ort_session.run(
        None, {k: v.astype(np.int64) for k, v in enc_np.items() if k in ort_input_names}
    )[0]
    alignment = verify_alignment(pt_logits, ort_logits)

    # Benchmark across batch sizes
    results: dict[str, Any] = {"device": str(device), "providers": providers, "alignment": alignment, "batches": {}}

    for bs in (1, 8, 16, 32):
        texts = sample_texts[:bs]
        enc_t = tokenizer(texts, padding=True, truncation=True, max_length=args.max_seq_length, return_tensors="pt")
        enc_t = {k: v.to(device) for k, v in enc_t.items()}
        enc_n = tokenizer(texts, padding=True, truncation=True, max_length=args.max_seq_length, return_tensors="np")
        ort_in = {k: v.astype(np.int64) for k, v in enc_n.items() if k in ort_input_names}

        def _bench_pt(use_fp16: bool) -> dict[str, float]:
            latencies = []
            with torch.inference_mode():
                for _ in range(args.iters):
                    t0 = time.perf_counter()
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16 and device.type == "cuda"):
                        _ = pt_model(**enc_t)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    latencies.append((time.perf_counter() - t0) * 1000.0)
            avg_s = float(np.mean(latencies)) / 1000.0
            return {
                "p99_ms": round(float(np.percentile(latencies, 99)), 2),
                "qps": round(bs / max(avg_s, 1e-6), 2),
            }

        def _bench_ort() -> dict[str, float]:
            latencies = []
            for _ in range(args.iters):
                t0 = time.perf_counter()
                _ = ort_session.run(None, ort_in)
                latencies.append((time.perf_counter() - t0) * 1000.0)
            avg_s = float(np.mean(latencies)) / 1000.0
            return {
                "p99_ms": round(float(np.percentile(latencies, 99)), 2),
                "qps": round(bs / max(avg_s, 1e-6), 2),
            }

        results["batches"][str(bs)] = {
            "pytorch_fp32": _bench_pt(use_fp16=False),
            "pytorch_fp16": _bench_pt(use_fp16=True) if device.type == "cuda" else None,
            "onnxruntime": _bench_ort(),
        }

    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Compare Max with archived Flash labels on 30 identical prompts."""
import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

sys.dont_write_bytecode = True
from semantic.label_offline_v222 import label_batch, load_completed, read_jsonl
from semantic.teacher_api_v22 import TeacherAPI
from semantic.teacher_prompt_v22 import prompt_hash

ROOT = Path(__file__).resolve().parent
POOL = ROOT / "datasets" / "peak_teacher_pool_v254"
OUT = ROOT / "outputs" / "round2_teacher_agreement"
MODEL = "qwen3.8-max"
FLASH = "qwen3.8-flash"
N = 30
DECODING = dict(temperature=None, max_output_tokens=1024,
                max_tokens_field="max_completion_tokens", json_mode=True,
                enable_thinking=False)


def agreement(pairs):
    result = {}
    for field in ("congestion_score", "communication_pressure", "computation_pressure"):
        errors = [a[field] - b[field] for a, b in pairs]
        result[field] = {
            "mae": sum(map(abs, errors)) / len(errors),
            "rmse": math.sqrt(sum(e * e for e in errors) / len(errors)),
        }
    for field in ("load_trend", "bottleneck_type"):
        observed = sum(a[field] == b[field] for a, b in pairs) / len(pairs)
        categories = sorted({row[field] for pair in pairs for row in pair})
        matrix = {x: {y: sum(a[field] == x and b[field] == y for a, b in pairs)
                      for y in categories} for x in categories}
        expected = sum(sum(matrix[x].values()) * sum(matrix[y][x] for y in categories)
                       for x in categories) / len(pairs)**2
        result[field] = {
            "exact_agreement": observed,
            "cohen_kappa": (observed - expected) / (1 - expected) if expected < 1 else None,
            "flash_by_max_counts": matrix,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--max-calls", type=int, default=0)
    parser.add_argument("--api-url", default=os.getenv("DASHSCOPE_CHAT_URL"))
    args = parser.parse_args()
    prompts = load_completed(POOL / "qwen_teacher_prompts_v254.jsonl")
    flash = {
        r["sample_id"]: r for r in read_jsonl(POOL / "qwen_labels_qwen38flash.jsonl")
        if r["source"] == "api_response" and r["teacher_model_requested"] == FLASH
        and r["decoding"] == DECODING and r["sample_id"] in prompts
        and prompt_hash(prompts[r["sample_id"]], FLASH) == r["prompt_sha256"]
    }
    ids = random.Random(4614444).sample(sorted(flash), N)
    selected = [prompts[i] for i in ids]
    if args.execute and (not 1 <= args.max_calls <= N or not args.api_url
                         or not os.getenv("DASHSCOPE_API_KEY")):
        parser.error("Paid calls require --max-calls 1..30, --api-url (or DASHSCOPE_CHAT_URL), and DASHSCOPE_API_KEY.")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sample_ids.json").write_text(json.dumps(ids, indent=2), encoding="utf-8")
    max_path = OUT / "max_responses.jsonl"
    if args.execute:
        api = TeacherAPI(MODEL, os.environ["DASHSCOPE_API_KEY"], api_url=args.api_url,
                         max_tokens=1024, max_tokens_field="max_completion_tokens",
                         json_mode=True, enable_thinking=False, retry=0)
        label_batch(selected, MODEL, max_path, api, args.max_calls, DECODING)
    max_labels = load_completed(max_path)
    pairs = [(flash[i]["label"], max_labels[i]["label"]) for i in ids
             if i in max_labels and max_labels[i]["source"] == "api_response"
             and max_labels[i]["teacher_model_requested"] == MODEL
             and max_labels[i]["decoding"] == DECODING
             and max_labels[i]["prompt_sha256"] == prompt_hash(prompts[i], MODEL)]
    print(f"Eligible Flash records: {len(flash)}. Matched Max replies: {len(pairs)}/{N}.")
    if len(pairs) == N:
        summary = {"n": N, "sampling_seed": 4614444,
                   "reported_models": sorted({r["teacher_model_reported"] or MODEL
                                              for r in max_labels.values()}),
                   "metrics": agreement(pairs)}
        (OUT / "agreement.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(OUT / "agreement.json")


if __name__ == "__main__":
    main()

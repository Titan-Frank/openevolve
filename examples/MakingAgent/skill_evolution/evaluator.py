#!/usr/bin/env python3
"""Evaluator for evolving MakingAgent skill bundles."""

from __future__ import annotations

import json
import statistics
import tempfile
import traceback
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"
import sys

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from skill_utils import load_skill_bundle, materialize_skill_bundle, validate_skill_bundle  # noqa: E402
from task_to_profile import generate_profile  # noqa: E402

BENCHMARKS_PATH = SCRIPT_DIR / "benchmarks.yaml"
DEFAULT_BENCHMARKS: Dict[str, List[Dict[str, Any]]] = {
    "stage1": [
        {
            "id": "narrative_only",
            "task": "我想做一个小学生记叙文批改智能体，重点看六要素、人物描写和细节描写。",
            "expected_skills": ["小学记叙文批改"],
            "expected_name_keywords": ["记叙文", "批改"],
            "expected_details_keywords": ["六要素", "修改建议", "鼓励"],
        }
    ],
    "stage2": [
        {
            "id": "general_composition",
            "task": "我想生成一个面向小学生的作文批改 Agent，要覆盖记叙文和说明文。",
            "expected_skills": ["小学记叙文批改", "小学说明文批改"],
            "expected_name_keywords": ["作文", "批改"],
            "expected_details_keywords": ["输出格式", "修改建议", "角色定位"],
        }
    ],
}


def _load_benchmarks() -> Dict[str, List[Dict[str, Any]]]:
    if not BENCHMARKS_PATH.exists():
        return DEFAULT_BENCHMARKS
    with open(BENCHMARKS_PATH, "r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        return DEFAULT_BENCHMARKS
    merged = {
        "stage1": loaded.get("stage1") or DEFAULT_BENCHMARKS["stage1"],
        "stage2": loaded.get("stage2") or DEFAULT_BENCHMARKS["stage2"],
    }
    return merged


def _keyword_score(text: str, keywords: Sequence[str]) -> float:
    if not keywords:
        return 1.0
    text = text or ""
    matched = sum(1 for keyword in keywords if keyword in text)
    return matched / len(keywords)


def _f1_score(expected: Sequence[str], predicted: Sequence[str]) -> Tuple[float, float, float]:
    expected_set = set(expected)
    predicted_set = set(predicted)
    if not expected_set and not predicted_set:
        return 1.0, 1.0, 1.0
    if not expected_set or not predicted_set:
        return 0.0, 0.0, 0.0
    overlap = len(expected_set & predicted_set)
    precision = overlap / len(predicted_set) if predicted_set else 0.0
    recall = overlap / len(expected_set) if expected_set else 0.0
    if precision + recall == 0:
        return 0.0, precision, recall
    return 2 * precision * recall / (precision + recall), precision, recall


def _profile_structure_score(profile: Dict[str, Any], expected_skill_count: int) -> float:
    score = 0.0
    required_keys = ["name", "description", "details", "agent_template", "tools", "skills", "subagents"]
    for key in required_keys:
        if key in profile:
            score += 0.1
    if profile.get("agent_template") == "default":
        score += 0.1
    if isinstance(profile.get("tools"), list):
        score += 0.05
    if isinstance(profile.get("subagents"), list):
        score += 0.05
    skills = profile.get("skills") or []
    if isinstance(skills, list) and skills:
        score += 0.1
        if expected_skill_count > 1 and len(skills) > 1:
            score += 0.05
    return min(score, 1.0)


def _evaluate_single_benchmark(candidate_library_dir: Path, benchmark: Dict[str, Any]) -> Dict[str, Any]:
    result = generate_profile(
        task_text=str(benchmark.get("task", "")).strip(),
        library_skill_dir=candidate_library_dir,
        force_heuristic=False,
    )
    profile = result.profile
    expected_skills = benchmark.get("expected_skills", [])
    skill_f1, precision, recall = _f1_score(expected_skills, profile.get("skills", []))
    name_score = _keyword_score(profile.get("name", ""), benchmark.get("expected_name_keywords", []))
    description_score = _keyword_score(
        profile.get("description", ""),
        benchmark.get("expected_name_keywords", []),
    )
    details_score = _keyword_score(
        profile.get("details", ""),
        benchmark.get("expected_details_keywords", []),
    )
    structure_score = _profile_structure_score(profile, len(expected_skills))
    benchmark_score = (
        0.5 * skill_f1
        + 0.15 * name_score
        + 0.1 * description_score
        + 0.15 * details_score
        + 0.1 * structure_score
    )
    return {
        "id": benchmark.get("id", "unknown"),
        "score": round(benchmark_score, 4),
        "skill_f1": round(skill_f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "name_score": round(name_score, 4),
        "description_score": round(description_score, 4),
        "details_score": round(details_score, 4),
        "structure_score": round(structure_score, 4),
        "mode": result.mode,
        "warnings": result.warnings,
        "selected_skills": profile.get("skills", []),
        "profile_name": profile.get("name", ""),
    }


def _mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def _score_bundle(candidate_path: Path, benchmark_set: str) -> Dict[str, Any]:
    benchmarks = _load_benchmarks()
    if benchmark_set == "stage2":
        target_benchmarks = list(benchmarks.get("stage1", [])) + list(benchmarks.get("stage2", []))
    else:
        target_benchmarks = benchmarks.get(benchmark_set, [])
    bundle = load_skill_bundle(candidate_path)
    validation = validate_skill_bundle(bundle)
    if not validation["skill_count"]:
        return {
            "combined_score": 0.0,
            "avg_skill_length": 0.0,
            "format_completeness": 0.0,
            "routing_score": 0.0,
            "bundle_validity": 0.0,
        }

    with tempfile.TemporaryDirectory(prefix="makingagent_skill_eval_") as temp_dir:
        candidate_library_dir = materialize_skill_bundle(bundle, Path(temp_dir) / "library_skill")
        benchmark_results = [
            _evaluate_single_benchmark(candidate_library_dir, benchmark)
            for benchmark in target_benchmarks
        ]

    routing_score = _mean([item["score"] for item in benchmark_results])
    format_completeness = (validation["format_score"] + validation["section_score"]) / 2
    bundle_validity = 1.0 if validation["is_valid"] else max(0.0, 1.0 - 0.1 * len(validation["issues"]))
    combined_score = 0.75 * routing_score + 0.2 * format_completeness + 0.05 * bundle_validity

    metrics: Dict[str, Any] = {
        "combined_score": round(combined_score, 4),
        "routing_score": round(routing_score, 4),
        "format_completeness": round(format_completeness, 4),
        "bundle_validity": round(bundle_validity, 4),
        "avg_skill_length": round(float(validation["avg_length"]), 2),
        "skill_count": validation["skill_count"],
        "benchmark_count": len(benchmark_results),
    }

    for item in benchmark_results:
        metrics[f"{item['id']}_score"] = item["score"]
        metrics[f"{item['id']}_skill_f1"] = item["skill_f1"]

    return metrics


def evaluate_stage1(candidate_path: str) -> Dict[str, Any]:
    return _score_bundle(Path(candidate_path), benchmark_set="stage1")


def evaluate_stage2(candidate_path: str) -> Dict[str, Any]:
    return _score_bundle(Path(candidate_path), benchmark_set="stage2")


def evaluate(candidate_path: str) -> Dict[str, Any]:
    return evaluate_stage2(candidate_path)


if __name__ == "__main__":
    candidate = Path(sys.argv[1])
    try:
        print(json.dumps(evaluate(candidate), ensure_ascii=False, indent=2))
    except Exception as exc:
        traceback.print_exc()
        print(
            json.dumps(
                {
                    "combined_score": 0.0,
                    "routing_score": 0.0,
                    "format_completeness": 0.0,
                    "bundle_validity": 0.0,
                    "error": str(exc),
                },
                ensure_ascii=False,
                indent=2,
            )
        )

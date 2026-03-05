import importlib.util
import json
import os
from pathlib import Path


def _load_module():
    repo_root = Path(__file__).resolve().parent.parent
    module_path = repo_root / "examples" / "plan_generate_workflow" / "evaluator.py"
    spec = importlib.util.spec_from_file_location("plan_generate_evaluator", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_pedagogy_scores_zero_without_llm():
    os.environ["OPENEVOLVE_DISABLE_LLM_EVAL"] = "1"
    module = _load_module()
    rubric = module._load_rubric()

    scores = module._compute_pedagogy_scores("任意文本", rubric)
    assert len(scores) == 10
    assert sum(scores.values()) == 0.0


def test_aggregate_score_formula():
    module = _load_module()
    rubric = module._load_rubric()

    dims = {
        "memory_score": 1.0,
        "understanding_intuition_score": 1.0,
        "understanding_distinction_score": 1.0,
        "application_alignment_score": 1.0,
        "analysis_decomposition_score": 1.0,
        "analysis_multi_method_score": 1.0,
        "evaluation_assessment_design_score": 1.0,
        "personalization_zpd_score": 1.0,
        "values_dual_value_score": 1.0,
        "creativity_transfer_score": 1.0,
    }

    metrics = module.aggregate_scores(0.8, 0.6, 1.0, dims, rubric)

    structure_bundle = 0.375 * 0.8 + 0.375 * 0.6 + 0.25 * 1.0
    expected = 0.4 * structure_bundle + 0.6 * 1.0
    assert abs(metrics["combined_score"] - expected) < 1e-9


def test_stage1_invalid_json_fallback(tmp_path: Path):
    os.environ["OPENEVOLVE_DISABLE_LLM_EVAL"] = "1"
    module = _load_module()

    invalid_file = tmp_path / "broken.json"
    invalid_file.write_text("not a json", encoding="utf-8")

    metrics = module.evaluate_stage1(str(invalid_file))

    assert metrics["combined_score"] == 0.0
    assert metrics["robustness_score"] == 0.0
    assert "error" in metrics


def test_stage1_valid_pack_offline(tmp_path: Path):
    os.environ["OPENEVOLVE_DISABLE_LLM_EVAL"] = "1"
    module = _load_module()

    valid_pack = {
        "outline_system_prompt": "你是一名高中数学教师。",
        "outline_user_prompt": "请为主题\"{topic}\"设计教案。参考教材：{textbook}。仅输出JSON。",
        "expand_system_prompt": "你是一名高中数学教师。",
        "expand_user_prompt": (
            "课程主题：{topic}\n适用年级：{grade}\n学习目标：{learning_goals}\n"
            "教学重点：{key_points}\n当前环节：{phase_name}\n环节大纲：{phase_steps}\n"
            "对话历史：{conversation_history}\n请输出JSON。"
        ),
    }

    prompt_file = tmp_path / "prompt_pack.json"
    prompt_file.write_text(json.dumps(valid_pack, ensure_ascii=False), encoding="utf-8")

    metrics = module.evaluate_stage1(str(prompt_file))

    assert "memory_score" in metrics
    assert "combined_score" in metrics
    assert metrics["combined_score"] > 0.0

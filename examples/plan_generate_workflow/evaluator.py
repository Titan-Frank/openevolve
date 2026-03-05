"""
Evaluator for plan generation prompt-pack evolution.

This evaluator scores evolved prompt packs using:
1) Structure rules on generated lesson plans (or prompt-pack fallback when generation is unavailable)
2) LLM-based pedagogy scoring

Returned metrics are compatible with OpenEvolve and include pedagogy dimensions:
- memory_score
- understanding_intuition_score
- understanding_distinction_score
- application_alignment_score
- analysis_decomposition_score
- analysis_multi_method_score
- evaluation_assessment_design_score
- personalization_zpd_score
- values_dual_value_score
- creativity_transfer_score
"""

from __future__ import annotations

import json
import os
import re
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

SCRIPT_DIR = Path(__file__).resolve().parent
RUBRIC_PATH = SCRIPT_DIR / "evaluator_rubric.yaml"
TOPICS_PATH = SCRIPT_DIR / "evaluation_topics.yaml"
CONFIG_PATH = SCRIPT_DIR / "config.yaml"

REQUIRED_PROMPT_KEYS = [
    "outline_system_prompt",
    "outline_user_prompt",
    "expand_system_prompt",
    "expand_user_prompt",
]

OUTLINE_PLACEHOLDERS = ["{topic}", "{textbook}"]
EXPAND_PLACEHOLDERS = [
    "{topic}",
    "{grade}",
    "{learning_goals}",
    "{key_points}",
    "{phase_name}",
    "{phase_steps}",
    "{conversation_history}",
]

DEFAULT_RUBRIC: Dict[str, Any] = {
    "scoring": {
        "pedagogy_eval_mode": "llm_only",
    },
    "llm_judge": {
        "api_base": "${PLAN_EVAL_LLM_API_BASE}",
        "api_key": "${PLAN_EVAL_LLM_API_KEY}",
        "model": "gpt-4o-mini",
    },
    "weights": {
        "structure_bundle": {
            "outline_structure_score": 0.375,
            "expansion_detail_score": 0.375,
            "robustness_score": 0.25,
        },
        "combined": {"structure_weight": 0.4, "pedagogy_weight": 0.6},
    },
    "dimensions": [
        {
            "name": "memory",
            "metric_name": "memory_score",
            "description": "知识完整性和逻辑性、推导充分、周期性回顾强化长期记忆",
        },
        {
            "name": "understanding_intuition",
            "metric_name": "understanding_intuition_score",
            "description": "概念阐释直观性：讲解+实例+图形/动画帮助理解抽象概念",
        },
        {
            "name": "understanding_distinction",
            "metric_name": "understanding_distinction_score",
            "description": "本质区别辨析：相近概念对比、共同点/差异、误区对比",
        },
        {
            "name": "application_alignment",
            "metric_name": "application_alignment_score",
            "description": "例题与知识点匹配度：由易到难、逐步深入、跨知识点综合应用",
        },
        {
            "name": "analysis_decomposition",
            "metric_name": "analysis_decomposition_score",
            "description": "问题拆解引导性：复杂问题拆为子问题并逐级深入",
        },
        {
            "name": "analysis_multi_method",
            "metric_name": "analysis_multi_method_score",
            "description": "多方法对比深度：一题多解并分析适用条件和优劣",
        },
        {
            "name": "evaluation_assessment_design",
            "metric_name": "evaluation_assessment_design_score",
            "description": "评价任务设计合理性与标准明确性：即时+总结评价且高效可执行",
        },
        {
            "name": "personalization_zpd",
            "metric_name": "personalization_zpd_score",
            "description": "认知层级适配与最近发展区贴合：阶梯任务+脚手架支持",
        },
        {
            "name": "values_dual_value",
            "metric_name": "values_dual_value_score",
            "description": "学科价值与应用价值并存：数学思维、数学史、社会服务意识",
        },
        {
            "name": "creativity_transfer",
            "metric_name": "creativity_transfer_score",
            "description": "迁移与综合能力培养：跨场景迁移、跨学科应用、开放探究",
        },
    ],
}

DEFAULT_TOPICS = {
    "stage1": [
        {
            "topic": "一元二次函数",
            "textbook": "围绕函数图像、性质、最值与解法展开，强调公式推导与应用。",
        }
    ],
    "stage2": [
        {
            "topic": "一元二次函数",
            "textbook": "围绕函数图像、性质、最值与解法展开，强调公式推导与应用。",
        },
        {
            "topic": "三角函数",
            "textbook": "围绕单位圆、诱导公式、图像与性质、实际建模应用展开。",
        },
    ],
}

_client: Optional[Any] = None
_client_model: Optional[str] = None
_client_base: Optional[str] = None


def _load_yaml(path: Path, fallback: Dict[str, Any]) -> Dict[str, Any]:
    if not path.exists():
        return fallback
    try:
        with open(path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        if isinstance(loaded, dict):
            merged = fallback.copy()
            merged.update(loaded)
            return merged
    except Exception:
        pass
    return fallback


def _load_rubric() -> Dict[str, Any]:
    return _load_yaml(RUBRIC_PATH, DEFAULT_RUBRIC)


def _load_topics() -> Dict[str, Any]:
    return _load_yaml(TOPICS_PATH, DEFAULT_TOPICS)


def _resolve_setting_value(raw_value: Optional[str], default: Optional[str] = None) -> Optional[str]:
    if not raw_value:
        return default
    env_match = re.fullmatch(r"\$\{([^}]+)\}", raw_value)
    if env_match:
        return os.getenv(env_match.group(1), default)
    return raw_value


def _get_llm_settings(rubric: Dict[str, Any]) -> Tuple[str, str, Optional[str]]:
    judge_cfg = rubric.get("llm_judge", {})
    judge_model = _resolve_setting_value(judge_cfg.get("model"))
    judge_base = _resolve_setting_value(judge_cfg.get("api_base"))
    judge_key = _resolve_setting_value(judge_cfg.get("api_key"))

    cfg: Dict[str, Any] = {}
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    llm_cfg = cfg.get("llm", {})
    models = llm_cfg.get("models", [])

    if models and isinstance(models, list):
        model_name = models[0].get("name", "gpt-4o-mini")
    else:
        model_name = llm_cfg.get("primary_model", "gpt-4o-mini")

    if judge_model:
        model_name = judge_model

    api_base = (
        judge_base
        or llm_cfg.get("api_base")
        or os.getenv("OPENAI_API_BASE")
        or "https://api.openai.com/v1"
    )
    api_key = (
        judge_key or _resolve_setting_value(llm_cfg.get("api_key")) or os.getenv("OPENAI_API_KEY")
    )

    return model_name, api_base, api_key


def _llm_enabled() -> bool:
    disabled = os.getenv("OPENEVOLVE_DISABLE_LLM_EVAL", "0").strip().lower()
    return disabled not in {"1", "true", "yes"}


def _get_client(rubric: Dict[str, Any]) -> Tuple[Optional[Any], Optional[str]]:
    global _client, _client_model, _client_base

    if not _llm_enabled() or OpenAI is None:
        return None, None

    model_name, api_base, api_key = _get_llm_settings(rubric)

    if _client is not None and _client_model == model_name and _client_base == api_base:
        return _client, _client_model

    try:
        kwargs = {"base_url": api_base}
        if api_key:
            kwargs["api_key"] = api_key
        _client = OpenAI(**kwargs)
        _client_model = model_name
        _client_base = api_base
        return _client, _client_model
    except Exception:
        return None, None


def _chat(
    messages: List[Dict[str, str]],
    rubric: Dict[str, Any],
    temperature: float = 0.2,
    max_tokens: int = 2000,
) -> str:
    client, model_name = _get_client(rubric)
    if client is None or not model_name:
        raise RuntimeError("LLM client is unavailable")

    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return (response.choices[0].message.content or "").strip()


def _extract_json_text(raw_text: str) -> Optional[str]:
    text = raw_text.strip()

    if not text:
        return None

    if text.startswith("{") and text.endswith("}"):
        return text

    fenced = re.search(r"```json\s*(\{[\s\S]*?\})\s*```", text, re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()

    generic_fenced = re.search(r"```\s*(\{[\s\S]*?\})\s*```", text)
    if generic_fenced:
        return generic_fenced.group(1).strip()

    matches = re.findall(r"\{[\s\S]*\}", text)
    if matches:
        return matches[-1].strip()

    return None


def _safe_load_json(raw_text: str) -> Optional[Dict[str, Any]]:
    try:
        loaded = json.loads(raw_text)
        if isinstance(loaded, dict):
            return loaded
    except Exception:
        pass

    json_text = _extract_json_text(raw_text)
    if not json_text:
        return None

    try:
        loaded = json.loads(json_text)
        if isinstance(loaded, dict):
            return loaded
    except Exception:
        return None

    return None


def _load_prompt_pack(prompt_path: str) -> Tuple[Optional[Dict[str, str]], Optional[str]]:
    try:
        with open(prompt_path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception as exc:
        return None, f"read_error: {exc}"

    loaded = _safe_load_json(content)
    if loaded is None:
        return None, "invalid_json"

    for key in REQUIRED_PROMPT_KEYS:
        if key not in loaded or not isinstance(loaded[key], str) or not loaded[key].strip():
            return None, f"missing_or_empty_key:{key}"

    return loaded, None


def _flatten_text(data: Any) -> str:
    if data is None:
        return ""
    if isinstance(data, str):
        return data
    if isinstance(data, list):
        return "\n".join(_flatten_text(item) for item in data)
    if isinstance(data, dict):
        return "\n".join(f"{k}: {_flatten_text(v)}" for k, v in data.items())
    return str(data)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _safe_mean(values: List[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _compute_prompt_features(prompt_pack: Dict[str, str]) -> Tuple[float, float]:
    merged = "\n".join(prompt_pack.get(key, "") for key in REQUIRED_PROMPT_KEYS)
    prompt_length = float(len(merged))

    constraint_keywords = [
        "必须",
        "严格",
        "只输出",
        "不要",
        "确保",
        "格式",
        "json",
        "约束",
        "不得",
        "要求",
    ]
    merged_lower = merged.lower()
    hit_count = sum(merged_lower.count(kw.lower()) for kw in constraint_keywords)
    density = _clamp(hit_count / 20.0)

    return prompt_length, density


def _score_prompt_pack_structure(prompt_pack: Dict[str, str]) -> float:
    key_ratio = sum(1 for k in REQUIRED_PROMPT_KEYS if prompt_pack.get(k)) / len(REQUIRED_PROMPT_KEYS)

    outline_prompt = prompt_pack.get("outline_user_prompt", "")
    expand_prompt = prompt_pack.get("expand_user_prompt", "")

    outline_ratio = sum(1 for ph in OUTLINE_PLACEHOLDERS if ph in outline_prompt) / len(
        OUTLINE_PLACEHOLDERS
    )
    expand_ratio = sum(1 for ph in EXPAND_PLACEHOLDERS if ph in expand_prompt) / len(
        EXPAND_PLACEHOLDERS
    )

    return _clamp(0.6 * key_ratio + 0.2 * outline_ratio + 0.2 * expand_ratio)


def _build_outline_messages(prompt_pack: Dict[str, str], topic_case: Dict[str, str]) -> List[Dict[str, str]]:
    topic = topic_case.get("topic", "一元二次函数")
    textbook = topic_case.get("textbook", "请结合高中数学课标要求输出。")

    outline_user = prompt_pack["outline_user_prompt"]
    outline_user = outline_user.replace("{topic}", topic).replace("{textbook}", textbook)

    return [
        {"role": "system", "content": prompt_pack["outline_system_prompt"]},
        {"role": "user", "content": outline_user},
    ]


def _build_expand_messages(
    prompt_pack: Dict[str, str],
    summary: Dict[str, Any],
    phase_name: str,
    phase_steps: Any,
    topic: str,
) -> List[Dict[str, str]]:
    grade = summary.get("适用年级", "高中")
    learning_goals = summary.get("学习目标列表", [])
    key_points = summary.get("教学重难点列表", {})

    learning_goals_str = "\n".join(f"- {g}" for g in learning_goals) if learning_goals else "- 无"
    key_points_str = (
        "重点：\n"
        + "\n".join(f"- {x}" for x in key_points.get("重点", []))
        + "\n难点：\n"
        + "\n".join(f"- {x}" for x in key_points.get("难点", []))
    )
    phase_steps_str = "\n".join(f"- {x}" for x in (phase_steps or [])) or "- 无"

    user_tmpl = prompt_pack["expand_user_prompt"]
    substitutions = {
        "{topic}": topic,
        "{grade}": str(grade),
        "{learning_goals}": learning_goals_str,
        "{key_points}": key_points_str,
        "{phase_name}": phase_name,
        "{phase_steps}": phase_steps_str,
        "{conversation_history}": "无历史对话",
    }
    for placeholder, value in substitutions.items():
        user_tmpl = user_tmpl.replace(placeholder, value)

    return [
        {"role": "system", "content": prompt_pack["expand_system_prompt"]},
        {"role": "user", "content": user_tmpl},
    ]


def _generate_complete_lesson(
    prompt_pack: Dict[str, str], topic_case: Dict[str, str], stage: str, rubric: Dict[str, Any]
) -> Tuple[Optional[Dict[str, Any]], Dict[str, int]]:
    stats = {"calls": 0, "failed_calls": 0, "json_failures": 0}

    client, _ = _get_client(rubric)
    if client is None:
        return None, stats

    topic = topic_case.get("topic", "一元二次函数")

    try:
        stats["calls"] += 1
        outline_raw = _chat(_build_outline_messages(prompt_pack, topic_case), rubric=rubric, max_tokens=1800)
        summary = _safe_load_json(outline_raw)
        if summary is None:
            stats["json_failures"] += 1
            return None, stats

        process = summary.get("教学过程详细步骤", {})
        if not isinstance(process, dict) or not process:
            return summary, stats

        phases = list(process.items())
        if stage == "stage1":
            phases = phases[:2]

        expanded: Dict[str, Any] = {}
        for phase_name, phase_steps in phases:
            stats["calls"] += 1
            messages = _build_expand_messages(prompt_pack, summary, phase_name, phase_steps, topic)
            try:
                expanded_raw = _chat(messages, rubric=rubric, max_tokens=2000)
                expanded_json = _safe_load_json(expanded_raw)
                if expanded_json is None:
                    stats["json_failures"] += 1
                    continue
                expanded[phase_name] = expanded_json
            except Exception:
                stats["failed_calls"] += 1

        lesson = dict(summary)
        if expanded:
            lesson["教学过程详细内容"] = expanded
        return lesson, stats
    except Exception:
        stats["failed_calls"] += 1
        return None, stats


def _score_outline_structure(lesson: Dict[str, Any]) -> float:
    required_keys = [
        "教案标题",
        "适用年级",
        "课时长度",
        "学习目标列表",
        "教学重难点列表",
        "教学资源列表",
        "教学过程详细步骤",
        "评估方法列表",
        "课后作业内容",
    ]

    presence = sum(1 for key in required_keys if key in lesson) / len(required_keys)

    list_quality = 0.0
    list_checks = ["学习目标列表", "教学资源列表", "课后作业内容"]
    list_scores = []
    for key in list_checks:
        value = lesson.get(key)
        list_scores.append(1.0 if isinstance(value, list) and len(value) > 0 else 0.0)
    list_quality = _safe_mean(list_scores)

    nested_quality = 0.0
    nested_scores = []

    key_points = lesson.get("教学重难点列表")
    nested_scores.append(
        1.0
        if isinstance(key_points, dict)
        and isinstance(key_points.get("重点"), list)
        and isinstance(key_points.get("难点"), list)
        else 0.0
    )

    evaluation = lesson.get("评估方法列表")
    nested_scores.append(
        1.0
        if isinstance(evaluation, dict)
        and isinstance(evaluation.get("过程性评价"), list)
        and isinstance(evaluation.get("结果性评价"), list)
        else 0.0
    )

    process = lesson.get("教学过程详细步骤")
    nested_scores.append(1.0 if isinstance(process, dict) and len(process) > 0 else 0.0)

    nested_quality = _safe_mean(nested_scores)

    return _clamp(0.5 * presence + 0.25 * list_quality + 0.25 * nested_quality)


def _score_expansion_detail(lesson: Dict[str, Any]) -> float:
    details = lesson.get("教学过程详细内容")
    if not isinstance(details, dict) or not details:
        return 0.0

    phase_scores: List[float] = []

    expected_fields = ["环节名称", "时长", "详细步骤", "教具准备", "板书设计", "过渡语"]
    step_fields = ["步骤序号", "步骤名称", "时间", "教师活动", "学生活动", "教学用语", "注意事项"]

    for _, content in details.items():
        if not isinstance(content, dict):
            phase_scores.append(0.0)
            continue

        field_presence = sum(1 for f in expected_fields if f in content) / len(expected_fields)

        step_quality = 0.0
        steps = content.get("详细步骤")
        if isinstance(steps, list) and steps:
            step_scores = []
            for step in steps:
                if not isinstance(step, dict):
                    step_scores.append(0.0)
                    continue
                presence = sum(1 for f in step_fields if f in step) / len(step_fields)
                step_scores.append(presence)
            step_quality = _safe_mean(step_scores)

        phase_scores.append(0.45 * field_presence + 0.55 * step_quality)

    return _clamp(_safe_mean(phase_scores))


def _score_robustness(total_calls: int, failed_calls: int, json_failures: int) -> float:
    if total_calls <= 0:
        return 0.35

    failure_penalty = (failed_calls + 0.7 * json_failures) / max(total_calls, 1)
    return _clamp(1.0 - failure_penalty)


def _review_pedagogy_with_llm(text: str, rubric: Dict[str, Any]) -> Optional[Dict[str, float]]:
    client, _ = _get_client(rubric)
    if client is None:
        return None

    dimensions = rubric.get("dimensions", [])
    score_keys = [dim.get("metric_name") for dim in dimensions if dim.get("metric_name")]
    if not score_keys:
        return None

    standard_cfg = rubric.get("llm_scoring_standard", {})
    standard_anchors = standard_cfg.get("anchors", {})
    standard_rules = standard_cfg.get("rules", [])

    standard_anchor_text = "\n".join(
        f"- {score}: {desc}" for score, desc in standard_anchors.items()
    )
    standard_rules_text = "\n".join(f"- {rule}" for rule in standard_rules)

    dim_lines: List[str] = []
    for dim in dimensions:
        metric_name = dim.get("metric_name")
        if not metric_name:
            continue
        name = dim.get("name", "")
        desc = dim.get("description", "")
        criteria = dim.get("criteria", [])
        criteria_text = "；".join(str(item) for item in criteria if str(item).strip())
        line = f"- {metric_name}: {name} | {desc}"
        if criteria_text:
            line += f"\n  评价要点: {criteria_text}"
        dim_lines.append(line)
    eval_guide = "\n".join(dim_lines)

    system_message = (
        "你是高中数学教案评审专家。请根据给定教案文本，严格给出0到1之间的分数。"
        "只输出JSON，不要输出任何额外文字。"
    )

    user_message = (
        "请按以下维度给分，并返回JSON。\n"
        "评分标准（0~1）:\n"
        + (standard_anchor_text if standard_anchor_text else "- 0: 几乎缺失\n- 0.5: 一般可用\n- 1.0: 优秀且可执行")
        + "\n评分规则:\n"
        + (standard_rules_text if standard_rules_text else "- 严格按教案文本证据打分\n- 缺失维度不得给高分")
        + "\n"
        f"维度:\n{eval_guide}\n\n"
        "JSON格式示例:\n"
        + json.dumps({key: 0.5 for key in score_keys}, ensure_ascii=False, indent=2)
        + "\n\n待评教案文本:\n"
        + text[:12000]
    )

    try:
        raw = _chat(
            [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message},
            ],
            rubric=rubric,
            temperature=0.0,
            max_tokens=1200,
        )
        loaded = _safe_load_json(raw)
        if not isinstance(loaded, dict):
            return None

        parsed: Dict[str, float] = {}
        for key in score_keys:
            if key in loaded and isinstance(loaded[key], (int, float)):
                parsed[key] = _clamp(float(loaded[key]))
        if len(parsed) != len(score_keys):
            return None
        return parsed
    except Exception:
        return None


def _compute_pedagogy_scores(text: str, rubric: Dict[str, Any]) -> Dict[str, float]:
    score_keys = [
        dim.get("metric_name")
        for dim in rubric.get("dimensions", [])
        if isinstance(dim, dict) and dim.get("metric_name")
    ]
    llm_scores = _review_pedagogy_with_llm(text, rubric)
    if llm_scores:
        return llm_scores
    return {key: 0.0 for key in score_keys}


def aggregate_scores(
    outline_structure_score: float,
    expansion_detail_score: float,
    robustness_score: float,
    pedagogy_dim_scores: Dict[str, float],
    rubric: Dict[str, Any],
) -> Dict[str, float]:
    weight_cfg = rubric.get("weights", {})
    structure_cfg = weight_cfg.get("structure_bundle", {})
    combined_cfg = weight_cfg.get("combined", {})

    w_outline = float(structure_cfg.get("outline_structure_score", 0.375))
    w_expansion = float(structure_cfg.get("expansion_detail_score", 0.375))
    w_robustness = float(structure_cfg.get("robustness_score", 0.25))

    structure_bundle = _clamp(
        w_outline * outline_structure_score
        + w_expansion * expansion_detail_score
        + w_robustness * robustness_score
    )

    pedagogy_score = _safe_mean(list(pedagogy_dim_scores.values()))

    structure_weight = float(combined_cfg.get("structure_weight", 0.4))
    pedagogy_weight = float(combined_cfg.get("pedagogy_weight", 0.6))

    combined_score = _clamp(structure_weight * structure_bundle + pedagogy_weight * pedagogy_score)

    metrics = {
        "outline_structure_score": _clamp(outline_structure_score),
        "expansion_detail_score": _clamp(expansion_detail_score),
        "robustness_score": _clamp(robustness_score),
        "pedagogy_score": _clamp(pedagogy_score),
        "combined_score": combined_score,
    }
    metrics.update({k: _clamp(v) for k, v in pedagogy_dim_scores.items()})
    return metrics


def _fallback_metrics_from_prompt(
    prompt_pack: Dict[str, str],
    rubric: Dict[str, Any],
    robustness: float,
) -> Dict[str, float]:
    prompt_text = "\n".join(prompt_pack.get(k, "") for k in REQUIRED_PROMPT_KEYS)
    outline_score = _score_prompt_pack_structure(prompt_pack)
    expansion_score = _clamp(0.65 * outline_score + 0.35 * _clamp(len(prompt_text) / 3000.0))
    pedagogy = _compute_pedagogy_scores(prompt_text, rubric)
    return aggregate_scores(outline_score, expansion_score, robustness, pedagogy, rubric)


def _failure_metrics(error: str) -> Dict[str, float]:
    rubric = _load_rubric()
    base = {
        "outline_structure_score": 0.0,
        "expansion_detail_score": 0.0,
        "robustness_score": 0.0,
        "pedagogy_score": 0.0,
        "combined_score": 0.0,
        "prompt_length": 0.0,
        "constraint_density": 0.0,
        "error": error,
    }

    for dim in rubric.get("dimensions", []):
        metric_name = dim.get("metric_name")
        if metric_name:
            base[metric_name] = 0.0
    return base


def _evaluate_internal(prompt_path: str, stage: str) -> Dict[str, float]:
    rubric = _load_rubric()
    topics_cfg = _load_topics()

    prompt_pack, load_error = _load_prompt_pack(prompt_path)
    if not prompt_pack:
        return _failure_metrics(load_error or "unknown_load_error")

    prompt_length, constraint_density = _compute_prompt_features(prompt_pack)

    topics = topics_cfg.get(stage, [])
    if not isinstance(topics, list) or not topics:
        topics = DEFAULT_TOPICS[stage]

    lesson_scores: List[Tuple[float, float, float, Dict[str, float]]] = []
    global_stats = {"calls": 0, "failed_calls": 0, "json_failures": 0}

    for topic_case in topics:
        lesson, stats = _generate_complete_lesson(
            prompt_pack, topic_case, stage=stage, rubric=rubric
        )
        global_stats["calls"] += stats["calls"]
        global_stats["failed_calls"] += stats["failed_calls"]
        global_stats["json_failures"] += stats["json_failures"]

        if lesson is None:
            continue

        outline_score = _score_outline_structure(lesson)
        expansion_score = _score_expansion_detail(lesson)
        robustness_score = _score_robustness(stats["calls"], stats["failed_calls"], stats["json_failures"])

        lesson_text = _flatten_text(lesson)
        pedagogy_scores = _compute_pedagogy_scores(lesson_text, rubric)

        lesson_scores.append((outline_score, expansion_score, robustness_score, pedagogy_scores))

    if lesson_scores:
        outline_avg = _safe_mean([x[0] for x in lesson_scores])
        expansion_avg = _safe_mean([x[1] for x in lesson_scores])
        robustness_avg = _safe_mean([x[2] for x in lesson_scores])

        all_metric_names = set()
        for _, _, _, dims in lesson_scores:
            all_metric_names.update(dims.keys())

        dim_avg: Dict[str, float] = {}
        for name in all_metric_names:
            dim_avg[name] = _safe_mean([dims.get(name, 0.0) for _, _, _, dims in lesson_scores])

        metrics = aggregate_scores(outline_avg, expansion_avg, robustness_avg, dim_avg, rubric)
    else:
        robust = _score_robustness(
            global_stats["calls"], global_stats["failed_calls"], global_stats["json_failures"]
        )
        metrics = _fallback_metrics_from_prompt(prompt_pack, rubric, robustness=robust)

    metrics["prompt_length"] = prompt_length
    metrics["constraint_density"] = constraint_density
    return metrics


def evaluate_stage1(prompt_path: str) -> Dict[str, float]:
    try:
        return _evaluate_internal(prompt_path, stage="stage1")
    except Exception as exc:
        result = _failure_metrics(f"stage1_error: {exc}")
        result["traceback"] = traceback.format_exc()
        return result


def evaluate_stage2(prompt_path: str) -> Dict[str, float]:
    try:
        return _evaluate_internal(prompt_path, stage="stage2")
    except Exception as exc:
        result = _failure_metrics(f"stage2_error: {exc}")
        result["traceback"] = traceback.format_exc()
        return result


def evaluate(prompt_path: str) -> Dict[str, float]:
    return evaluate_stage2(prompt_path)

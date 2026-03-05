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
import hashlib
from datetime import datetime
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

DEFAULT_RUBRIC: Dict[str, Any] = {
    "scoring": {
        "mode": "llm_only",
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
    force_json: bool = False,
) -> str:
    client, model_name = _get_client(rubric)
    if client is None or not model_name:
        raise RuntimeError("LLM client is unavailable")

    request = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if force_json:
        request["response_format"] = {"type": "json_object"}

    try:
        response = client.chat.completions.create(**request)
    except Exception:
        # Some OpenAI-compatible endpoints do not support response_format.
        if force_json:
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        else:
            raise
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


def _normalize_json_with_llm(raw_text: str, rubric: Dict[str, Any], schema_hint: str) -> Optional[Dict[str, Any]]:
    """
    Normalize malformed JSON via judge LLM.
    Borrowed from plan_generate workflow strategy: recover valid JSON from noisy outputs.
    """
    if not raw_text or not raw_text.strip():
        return None

    try:
        fixed = _chat(
            [
                {
                    "role": "system",
                    "content": (
                        "你是JSON格式修复专家。将用户给出的内容转换为严格、可解析的JSON。"
                        "只输出JSON，不要解释。"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "请把下面内容修复为有效JSON。\n"
                        f"目标结构提示:\n{schema_hint}\n\n"
                        "待修复内容:\n"
                        f"{raw_text}"
                    ),
                },
            ],
            rubric=rubric,
            temperature=0.0,
            max_tokens=3000,
            force_json=True,
        )
    except Exception:
        return None

    return _safe_load_json(fixed)


def _load_json_with_repair(raw_text: str, rubric: Dict[str, Any], schema_hint: str) -> Optional[Dict[str, Any]]:
    parsed = _safe_load_json(raw_text)
    if parsed is not None:
        return parsed
    return _normalize_json_with_llm(raw_text, rubric, schema_hint)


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


def _safe_filename(value: str, max_len: int = 80) -> str:
    sanitized = re.sub(r"[\\/*?:\"<>|\\s]+", "_", value).strip("_")
    if not sanitized:
        sanitized = "untitled"
    return sanitized[:max_len]


def _coerce_str(value: Any, default: str = "") -> str:
    if isinstance(value, str):
        return value.strip()
    if value is None:
        return default
    return str(value).strip() or default


def _coerce_str_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        cleaned = value.replace("；", ";").replace("。", "\n")
        parts = re.split(r"[\n;]+", cleaned)
        return [part.strip(" -•\t\r") for part in parts if part.strip(" -•\t\r")]
    if isinstance(value, list):
        result: List[str] = []
        for item in value:
            text = _coerce_str(item)
            if text:
                result.append(text)
        return result
    if isinstance(value, dict):
        result = []
        for k, v in value.items():
            text = f"{_coerce_str(k)}：{_coerce_str(v)}".strip("：")
            if text:
                result.append(text)
        return result
    text = _coerce_str(value)
    return [text] if text else []


def _extract_duration_minutes(phase_name: str, fallback: int = 10) -> int:
    match = re.search(r"(\d+)\s*分钟", phase_name)
    if match:
        try:
            return max(1, int(match.group(1)))
        except Exception:
            return fallback
    return fallback


def _normalize_step_item(
    step: Any,
    idx: int,
    phase_name: str,
    per_step_minutes: int,
) -> Dict[str, Any]:
    if isinstance(step, str):
        content = step.strip()
        step_name = content[:18] if content else f"{phase_name}步骤{idx}"
        return {
            "步骤序号": idx,
            "步骤名称": step_name,
            "时间": f"{per_step_minutes}分钟",
            "教师活动": content or f"围绕{phase_name}组织讲解与示范。",
            "学生活动": "跟随教师思路完成观察、思考与回答。",
            "教学用语": ["先独立思考30秒，再和同桌交流。", "请说明你的依据和结论。"],
            "注意事项": "关注学生理解差异，及时追问与纠偏。",
        }

    if not isinstance(step, dict):
        return {
            "步骤序号": idx,
            "步骤名称": f"{phase_name}步骤{idx}",
            "时间": f"{per_step_minutes}分钟",
            "教师活动": f"围绕{phase_name}组织关键活动。",
            "学生活动": "参与讨论并完成任务。",
            "教学用语": ["请给出你的解题想法。", "对比两种方法有什么差异？"],
            "注意事项": "注意节奏控制与板书结构。",
        }

    step_name = _coerce_str(
        step.get("步骤名称")
        or step.get("名称")
        or step.get("step_name")
        or step.get("title"),
        default=f"{phase_name}步骤{idx}",
    )
    teacher_activity = _coerce_str(
        step.get("教师活动")
        or step.get("教师行为")
        or step.get("教师讲解")
        or step.get("teacher_activity"),
        default=f"围绕{step_name}进行讲解、示范与提问。",
    )
    student_activity = _coerce_str(
        step.get("学生活动")
        or step.get("学生行为")
        or step.get("student_activity"),
        default="根据任务进行思考、表达与练习。",
    )
    teaching_lines = _coerce_str_list(
        step.get("教学用语") or step.get("引导语") or step.get("teacher_lines")
    )
    if not teaching_lines:
        teaching_lines = ["请先说出你的思路。", "把你的推理过程写到板书区域。"]
    notice = _coerce_str(
        step.get("注意事项") or step.get("提示") or step.get("notes"),
        default="关注学生易错点并进行即时反馈。",
    )
    step_time = _coerce_str(step.get("时间") or step.get("时长"), default=f"{per_step_minutes}分钟")

    return {
        "步骤序号": idx,
        "步骤名称": step_name,
        "时间": step_time,
        "教师活动": teacher_activity,
        "学生活动": student_activity,
        "教学用语": teaching_lines,
        "注意事项": notice,
    }


def _build_fallback_phase_detail(phase_name: str, phase_steps: Any) -> Dict[str, Any]:
    outline_steps = _coerce_str_list(phase_steps)
    if not outline_steps:
        outline_steps = ["目标引入", "核心知识讲解", "练习与反馈"]

    min_steps = max(3, min(5, len(outline_steps)))
    while len(outline_steps) < min_steps:
        outline_steps.append(f"{phase_name}补充任务{len(outline_steps) + 1}")

    total_minutes = _extract_duration_minutes(phase_name, fallback=10)
    per_step = max(1, total_minutes // max(len(outline_steps), 1))

    detailed_steps = [
        _normalize_step_item(step, idx + 1, phase_name, per_step) for idx, step in enumerate(outline_steps)
    ]
    return {
        "环节名称": phase_name,
        "时长": f"{total_minutes}分钟",
        "详细步骤": detailed_steps,
        "教具准备": ["板书工具", "投影课件", "分层练习单"],
        "板书设计": f"{phase_name}：核心概念-例题方法-易错点对比。",
        "过渡语": "请同学们整理本环节结论，进入下一学习任务。",
    }


def _normalize_expand_payload(
    parsed: Optional[Dict[str, Any]],
    phase_name: str,
    phase_steps: Any,
) -> Dict[str, Any]:
    if not isinstance(parsed, dict):
        return _build_fallback_phase_detail(phase_name, phase_steps)

    fallback = _build_fallback_phase_detail(phase_name, phase_steps)

    phase_title = _coerce_str(
        parsed.get("环节名称")
        or parsed.get("环节")
        or parsed.get("phase_name")
        or parsed.get("name"),
        default=phase_name,
    )
    duration = _coerce_str(parsed.get("时长") or parsed.get("时间"), default=fallback["时长"])

    raw_steps = (
        parsed.get("详细步骤")
        or parsed.get("教学步骤")
        or parsed.get("步骤")
        or parsed.get("steps")
        or parsed.get("activities")
    )
    if raw_steps is None and parsed.get("流程"):
        raw_steps = parsed.get("流程")

    if isinstance(raw_steps, str):
        raw_steps = _coerce_str_list(raw_steps)
    elif not isinstance(raw_steps, list):
        raw_steps = []

    total_minutes = _extract_duration_minutes(phase_name, fallback=10)
    per_step = max(1, total_minutes // max(len(raw_steps), 3))
    normalized_steps = [
        _normalize_step_item(step, idx + 1, phase_name, per_step) for idx, step in enumerate(raw_steps)
    ]

    if len(normalized_steps) < 3:
        fallback_steps = fallback["详细步骤"]
        missing = 3 - len(normalized_steps)
        normalized_steps.extend(fallback_steps[:missing])
        for i, step in enumerate(normalized_steps, 1):
            step["步骤序号"] = i

    tools = _coerce_str_list(parsed.get("教具准备") or parsed.get("教具") or parsed.get("resources"))
    if not tools:
        tools = fallback["教具准备"]

    blackboard = _coerce_str(parsed.get("板书设计") or parsed.get("板书"), default=fallback["板书设计"])
    transition = _coerce_str(parsed.get("过渡语") or parsed.get("过渡"), default=fallback["过渡语"])

    return {
        "环节名称": phase_title,
        "时长": duration,
        "详细步骤": normalized_steps,
        "教具准备": tools,
        "板书设计": blackboard,
        "过渡语": transition,
    }


def _build_eval_run_dir(prompt_pack: Dict[str, str], stage: str) -> Path:
    prompt_blob = "\n".join(prompt_pack.get(k, "") for k in REQUIRED_PROMPT_KEYS)
    prompt_hash = hashlib.sha1(prompt_blob.encode("utf-8")).hexdigest()[:12]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{ts}_{stage}_{prompt_hash}"
    run_dir = SCRIPT_DIR / "openevolve_output" / "evaluated_lessons" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _save_generated_lesson(
    run_dir: Path,
    stage: str,
    topic_case: Dict[str, Any],
    lesson: Optional[Dict[str, Any]],
    stats: Dict[str, Any],
) -> None:
    topic = str(topic_case.get("topic", "unknown_topic"))
    file_name = f"{stage}_{_safe_filename(topic)}.json"
    payload = {
        "stage": stage,
        "topic_case": topic_case,
        "generation_stats": stats,
        "lesson": lesson,
        "saved_at": datetime.now().isoformat(),
    }
    with open(run_dir / file_name, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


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


def _build_outline_messages(prompt_pack: Dict[str, str], topic_case: Dict[str, str]) -> List[Dict[str, str]]:
    topic = topic_case.get("topic", "一元二次函数")
    textbook = topic_case.get("textbook", "请结合高中数学课标要求输出。")

    evolved_outline_user = prompt_pack["outline_user_prompt"]
    evolved_outline_user = evolved_outline_user.replace("{topic}", topic).replace("{textbook}", textbook)

    # Canonical workflow prompt from examples/plan_generate/plan_gen_without_inter.py
    json_example = json.dumps(
        {
            "教案标题": "示例标题",
            "适用年级": "示例年级",
            "课时长度": "1课时（45分钟）",
            "学习目标列表": ["目标1", "目标2"],
            "教学重难点列表": {"重点": ["重点1", "重点2"], "难点": ["难点1", "难点2"]},
            "教学资源列表": ["资源1", "资源2"],
            "教学过程详细步骤": {
                "情境导入（5分钟）": ["步骤1", "步骤2"],
                "新知教学（20分钟）": ["步骤1", "步骤2"],
                "巩固应用（15分钟）": ["步骤1", "步骤2"],
                "总结提升（5分钟）": ["步骤1", "步骤2"],
            },
            "评估方法列表": {"过程性评价": ["方法1", "方法2"], "结果性评价": ["方法1", "方法2"]},
            "课后作业内容": ["作业1", "作业2"],
        },
        ensure_ascii=False,
        indent=2,
    )

    canonical_system = (
        "你是一名经验丰富的教育专家，擅长设计结构完整、内容丰富的教案。\n\n"
        "你必须严格按照下面的JSON格式输出，不要输出任何额外的文本，只输出JSON：\n\n"
        f"{json_example}\n\n"
        "注意：\n"
        "1. 必须严格遵循上述JSON结构\n"
        "2. 每个环节的步骤要简洁明了，2-3个要点即可（后续会详细展开）\n"
        "3. 只输出JSON，不要有任何解释文字"
    )
    canonical_user = (
        f"请为主题\"{topic}\"设计一份教案大纲。\n\n"
        f"参考教材内容:\n{textbook}\n\n"
        "补充优化要求（来自演化prompt）:\n"
        f"{evolved_outline_user}\n\n"
        "记住：只输出JSON格式的教案，不要有任何额外文字。"
    )

    return [
        {"role": "system", "content": canonical_system + "\n\n" + prompt_pack["outline_system_prompt"]},
        {"role": "user", "content": canonical_user},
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

    evolved_expand_user = prompt_pack["expand_user_prompt"]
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
        evolved_expand_user = evolved_expand_user.replace(placeholder, value)

    canonical_system = (
        "你是一名经验丰富的教育专家，擅长将教案大纲扩展为详细的教学方案。\n\n"
        "你需要为指定的教学环节生成详细的教学内容，包括：\n"
        "1. 具体的教学活动和操作步骤\n"
        "2. 教师的引导语和提问\n"
        "3. 学生的预期反应和互动\n"
        "4. 时间分配建议\n"
        "5. 教学注意事项\n\n"
        "输出格式要求：\n"
        "- 必须使用JSON格式\n"
        "- 内容详实、可操作性强\n"
        "- 符合学生年龄特点\n"
        "- 每个环节至少给出3个详细步骤\n"
        "- 每个步骤必须包含教师活动、学生活动、教学用语、注意事项\n"
        "- 教学用语至少2条，且能直接在课堂使用"
    )
    canonical_user = (
        f"课程主题：{topic}\n"
        f"适用年级：{grade}\n\n"
        f"学习目标：\n{learning_goals_str}\n\n"
        f"教学重点：\n{key_points_str}\n\n"
        f"当前环节：{phase_name}\n"
        f"环节大纲：\n{phase_steps_str}\n\n"
        "对话历史：无历史对话\n\n"
        "请将这个环节扩展为详细的教学方案，输出JSON格式：\n"
        "{\n"
        f"  \"环节名称\": \"{phase_name}\",\n"
        "  \"时长\": \"X分钟\",\n"
        "  \"详细步骤\": [\n"
        "    {\n"
        "      \"步骤序号\": 1,\n"
        "      \"步骤名称\": \"xxx\",\n"
        "      \"时间\": \"X分钟\",\n"
        "      \"教师活动\": \"详细描述教师做什么\",\n"
        "      \"学生活动\": \"详细描述学生做什么\",\n"
        "      \"教学用语\": [\"具体的话术1\", \"具体的话术2\"],\n"
        "      \"注意事项\": \"需要注意的问题\"\n"
        "    }\n"
        "  ],\n"
        "  \"教具准备\": [\"需要的教具1\", \"需要的教具2\"],\n"
        "  \"板书设计\": \"板书内容和布局\",\n"
        "  \"过渡语\": \"连接下一环节的过渡语\"\n"
        "}\n\n"
        "补充优化要求（来自演化prompt）:\n"
        f"{evolved_expand_user}\n\n"
        "仅输出JSON。"
    )

    return [
        {"role": "system", "content": canonical_system + "\n\n" + prompt_pack["expand_system_prompt"]},
        {"role": "user", "content": canonical_user},
    ]


OUTLINE_SCHEMA_HINT = """
{
  "教案标题": "...",
  "适用年级": "...",
  "课时长度": "...",
  "学习目标列表": ["..."],
  "教学重难点列表": {"重点": ["..."], "难点": ["..."]},
  "教学资源列表": ["..."],
  "教学过程详细步骤": {"情境导入（5分钟）": ["..."], "新知教学（20分钟）": ["..."]},
  "评估方法列表": {"过程性评价": ["..."], "结果性评价": ["..."]},
  "课后作业内容": ["..."]
}
""".strip()

EXPAND_SCHEMA_HINT = """
{
  "环节名称": "...",
  "时长": "...",
  "详细步骤": [
    {
      "步骤序号": 1,
      "步骤名称": "...",
      "时间": "...",
      "教师活动": "...",
      "学生活动": "...",
      "教学用语": ["..."],
      "注意事项": "..."
    }
  ],
  "教具准备": ["..."],
  "板书设计": "...",
  "过渡语": "..."
}
""".strip()


def _validate_outline_structure(data: Dict[str, Any]) -> bool:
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
    if not isinstance(data, dict):
        return False
    if not all(key in data for key in required_keys):
        return False
    if not isinstance(data.get("教学重难点列表"), dict):
        return False
    if not isinstance(data.get("教学过程详细步骤"), dict):
        return False
    if not isinstance(data.get("评估方法列表"), dict):
        return False
    return True


def _validate_expand_structure(data: Dict[str, Any]) -> bool:
    if not isinstance(data, dict):
        return False
    required = ["环节名称", "时长", "详细步骤", "教具准备", "板书设计", "过渡语"]
    if not all(k in data for k in required):
        return False
    steps = data.get("详细步骤")
    if not isinstance(steps, list) or len(steps) < 3:
        return False
    step_required = ["步骤序号", "步骤名称", "时间", "教师活动", "学生活动", "教学用语", "注意事项"]
    for step in steps:
        if not isinstance(step, dict):
            return False
        if not all(k in step for k in step_required):
            return False
        if not _coerce_str(step.get("教师活动")):
            return False
        if not _coerce_str(step.get("学生活动")):
            return False
        if not isinstance(step.get("教学用语"), list) or len(step.get("教学用语")) < 1:
            return False
    return True


def _generate_complete_lesson(
    prompt_pack: Dict[str, str], topic_case: Dict[str, str], stage: str, rubric: Dict[str, Any]
) -> Tuple[Optional[Dict[str, Any]], Dict[str, int]]:
    stats = {
        "calls": 0,
        "failed_calls": 0,
        "json_failures": 0,
        "coerced_expansions": 0,
        "fallback_expansions": 0,
        "expanded_phases": 0,
        "total_phases": 0,
    }

    client, _ = _get_client(rubric)
    if client is None:
        return None, stats

    topic = topic_case.get("topic", "一元二次函数")

    try:
        stats["calls"] += 1
        outline_raw = _chat(
            _build_outline_messages(prompt_pack, topic_case),
            rubric=rubric,
            max_tokens=2800,
            force_json=True,
        )
        summary = _load_json_with_repair(outline_raw, rubric, OUTLINE_SCHEMA_HINT)
        if summary is not None and not _validate_outline_structure(summary):
            repaired = _normalize_json_with_llm(outline_raw, rubric, OUTLINE_SCHEMA_HINT)
            if repaired is not None and _validate_outline_structure(repaired):
                summary = repaired

        if summary is None or not _validate_outline_structure(summary):
            stats["json_failures"] += 1
            return None, stats

        process = summary.get("教学过程详细步骤", {})
        if not isinstance(process, dict) or not process:
            return summary, stats

        # Use full workflow expansion for all phases (instead of truncating stage1 to two phases).
        phases = list(process.items())
        stats["total_phases"] = len(phases)

        expanded: Dict[str, Any] = {}
        for phase_name, phase_steps in phases:
            stats["calls"] += 1
            messages = _build_expand_messages(prompt_pack, summary, phase_name, phase_steps, topic)
            try:
                expanded_raw = _chat(messages, rubric=rubric, max_tokens=4200, force_json=True)
                expanded_json = _load_json_with_repair(expanded_raw, rubric, EXPAND_SCHEMA_HINT)

                if expanded_json is None:
                    stats["json_failures"] += 1
                normalized_expanded = _normalize_expand_payload(expanded_json, phase_name, phase_steps)

                if expanded_json is not None and not _validate_expand_structure(expanded_json):
                    stats["coerced_expansions"] += 1
                if expanded_json is None:
                    stats["fallback_expansions"] += 1
                elif not _validate_expand_structure(normalized_expanded):
                    stats["fallback_expansions"] += 1
                    normalized_expanded = _build_fallback_phase_detail(phase_name, phase_steps)

                expanded[phase_name] = normalized_expanded
                stats["expanded_phases"] += 1
            except Exception:
                stats["failed_calls"] += 1
                stats["fallback_expansions"] += 1
                expanded[phase_name] = _build_fallback_phase_detail(phase_name, phase_steps)
                stats["expanded_phases"] += 1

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

    process_outline = lesson.get("教学过程详细步骤")
    expected_phases = len(process_outline) if isinstance(process_outline, dict) and process_outline else len(details)
    if expected_phases <= 0:
        expected_phases = len(details)
    coverage = len(details) / max(expected_phases, 1)

    phase_scores: List[float] = []

    expected_fields = ["环节名称", "时长", "详细步骤", "教具准备", "板书设计", "过渡语"]
    step_fields = ["步骤序号", "步骤名称", "时间", "教师活动", "学生活动", "教学用语", "注意事项"]

    for _, content in details.items():
        if not isinstance(content, dict):
            phase_scores.append(0.0)
            continue

        field_presence = sum(1 for f in expected_fields if f in content) / len(expected_fields)

        step_quality = 0.0
        step_count_quality = 0.0
        richness_quality = 0.0
        steps = content.get("详细步骤")
        if isinstance(steps, list) and steps:
            step_scores = []
            rich_scores = []
            for step in steps:
                if not isinstance(step, dict):
                    step_scores.append(0.0)
                    rich_scores.append(0.0)
                    continue
                presence = sum(1 for f in step_fields if f in step) / len(step_fields)
                step_scores.append(presence)
                rich_text = _coerce_str(step.get("教师活动")) + _coerce_str(step.get("学生活动"))
                rich_scores.append(_clamp(len(rich_text) / 120.0))
            step_quality = _safe_mean(step_scores)
            richness_quality = _safe_mean(rich_scores)
            step_count_quality = _clamp(len(steps) / 4.0)

        phase_scores.append(
            0.35 * field_presence
            + 0.35 * step_quality
            + 0.20 * step_count_quality
            + 0.10 * richness_quality
        )

    return _clamp(_safe_mean(phase_scores) * _clamp(coverage))


def _score_robustness(total_calls: int, failed_calls: int, json_failures: int) -> float:
    if total_calls <= 0:
        return 0.0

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
            force_json=True,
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


def _fallback_metrics_from_prompt(rubric: Dict[str, Any], robustness: float) -> Dict[str, float]:
    score_keys = [
        dim.get("metric_name")
        for dim in rubric.get("dimensions", [])
        if isinstance(dim, dict) and dim.get("metric_name")
    ]
    zero_dims = {key: 0.0 for key in score_keys}
    metrics = aggregate_scores(0.0, 0.0, robustness, zero_dims, rubric)
    metrics["error"] = "no_lessons_generated"
    return metrics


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
    eval_run_dir = _build_eval_run_dir(prompt_pack, stage)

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
        _save_generated_lesson(eval_run_dir, stage, topic_case, lesson, stats)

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
        metrics = _fallback_metrics_from_prompt(rubric, robustness=robust)
        metrics["generation_error"] = (
            f"no valid lesson generated; calls={global_stats['calls']}, "
            f"failed_calls={global_stats['failed_calls']}, json_failures={global_stats['json_failures']}"
        )

    metrics["prompt_length"] = prompt_length
    metrics["constraint_density"] = constraint_density
    metrics["generated_lessons_dir"] = str(eval_run_dir)
    summary = {
        "stage": stage,
        "prompt_path": prompt_path,
        "prompt_length": prompt_length,
        "constraint_density": constraint_density,
        "global_stats": global_stats,
        "metrics": metrics,
        "saved_at": datetime.now().isoformat(),
    }
    with open(eval_run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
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

#!/usr/bin/env python3
"""Generate an agent profile JSON from a task description and available skills."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from skill_utils import get_project_root, load_skill_library  # noqa: E402

DEFAULT_REQUIRED_PROFILE_KEYS = [
    "name",
    "description",
    "details",
    "agent_template",
    "tools",
    "skills",
    "subagents",
]
STOPWORDS = {
    "一个",
    "可以",
    "需要",
    "希望",
    "智能体",
    "助手",
    "任务",
    "用于",
    "支持",
    "用户",
    "我们",
    "进行",
    "作文",
    "小学",
    "批改",
    "小学生",
}


@dataclass
class ProfileGenerationResult:
    profile: Dict[str, Any]
    mode: str
    raw_response: str = ""
    warnings: List[str] = field(default_factory=list)


class ProfileGenerationError(RuntimeError):
    pass


def _read_task_input(task: str) -> str:
    task_path = Path(task)
    if task_path.exists() and task_path.is_file():
        return task_path.read_text(encoding="utf-8").strip()
    return task.strip()


def _extract_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()
    if not text:
        raise ValueError("empty response")

    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    if start < 0:
        raise ValueError("response does not contain a JSON object")

    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(text[start:], start=start):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start : index + 1]
                data = json.loads(candidate)
                if isinstance(data, dict):
                    return data
                break

    raise ValueError("failed to extract JSON object from response")


def _resolve_llm_settings(
    model: Optional[str],
    api_base: Optional[str],
    api_key: Optional[str],
) -> Dict[str, Optional[str]]:
    return {
        "model": model or os.getenv("OPENAI_MODEL") or os.getenv("OPENEVOLVE_PROFILE_MODEL") or "gpt-4o-mini",
        "api_base": api_base or os.getenv("OPENAI_API_BASE") or "https://api.openai.com/v1",
        "api_key": api_key or os.getenv("OPENAI_API_KEY"),
    }


def _build_skill_block(skill: Dict[str, Any], include_full_skill: bool) -> str:
    description = skill.get("description", "")
    markdown = skill.get("markdown", "")
    parts = [f"技能名: {skill['name']}", f"简介: {description or '无'}"]
    if include_full_skill:
        parts.append("完整技能定义:")
        parts.append(markdown.strip())
    return "\n".join(parts)


def build_messages(task_text: str, skill_catalog: Sequence[Dict[str, Any]], include_full_skill: bool = True) -> List[Dict[str, str]]:
    skill_blocks = [
        _build_skill_block(skill, include_full_skill=include_full_skill) for skill in skill_catalog
    ]
    skills_text = "\n\n".join(f"[{index}]\n{block}" for index, block in enumerate(skill_blocks, start=1))

    system_prompt = """
你是一名 Agent 架构师。你的任务是读取垂域任务描述与技能库，生成一个可直接用于构建 OpenCode Agent 的 profile JSON。

输出要求：
1. 只能输出 JSON 对象，不能输出额外解释。
2. JSON 必须包含以下键：name, description, details, agent_template, tools, skills, subagents。
3. skills 中只能使用候选技能库里已经存在的技能名，不能杜撰新技能。
4. 选择最小但足够完成任务的技能集合；如果任务明确覆盖多个文体或场景，可以选择多个技能。
5. details 使用 Markdown，至少包含：角色定位、核心流程/能力、输出格式。
6. agent_template 默认填 "default"；tools 和 subagents 默认给空数组，除非任务真的需要。
7. name、description、details 要贴合任务场景，避免空泛表述。
""".strip()

    schema_hint = {
        "name": "Agent 名称",
        "description": "一句话简介",
        "details": "Markdown 说明",
        "agent_template": "default",
        "tools": [],
        "skills": ["候选技能名"],
        "subagents": [],
    }

    user_prompt = f"""
请根据下面的任务描述和技能库生成 profile JSON。

# 任务描述
{task_text}

# 候选技能库
{skills_text}

# 输出 schema 示例
{json.dumps(schema_hint, ensure_ascii=False, indent=2)}
""".strip()

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _normalize_profile(profile: Dict[str, Any], available_skill_names: Sequence[str]) -> Dict[str, Any]:
    normalized = {key: profile.get(key) for key in DEFAULT_REQUIRED_PROFILE_KEYS}
    normalized["name"] = str(normalized.get("name") or "未命名Agent").strip()
    normalized["description"] = str(normalized.get("description") or "").strip()
    normalized["details"] = str(normalized.get("details") or "").strip()
    normalized["agent_template"] = str(normalized.get("agent_template") or "default").strip() or "default"

    tools = normalized.get("tools")
    skills = normalized.get("skills")
    subagents = normalized.get("subagents")
    normalized["tools"] = tools if isinstance(tools, list) else []
    normalized["subagents"] = subagents if isinstance(subagents, list) else []

    allowed = set(available_skill_names)
    filtered_skills: List[str] = []
    if isinstance(skills, list):
        for skill in skills:
            if isinstance(skill, str) and skill in allowed and skill not in filtered_skills:
                filtered_skills.append(skill)
    normalized["skills"] = filtered_skills
    return normalized


def _extract_phrases(text: str) -> List[str]:
    phrases = re.findall(r"[\u4e00-\u9fff]{2,8}", text)
    seen = []
    for phrase in phrases:
        if phrase in STOPWORDS:
            continue
        if phrase not in seen:
            seen.append(phrase)
    return seen


def _score_skill_match(task_text: str, skill: Dict[str, Any]) -> float:
    haystack = "\n".join(
        [
            skill.get("name", ""),
            skill.get("description", ""),
            skill.get("body", ""),
        ]
    )
    score = 0.0
    for phrase in _extract_phrases(task_text):
        if phrase in skill.get("name", ""):
            score += 2.0
        elif phrase in haystack:
            score += 1.0
    if "看图写话" in task_text and "看图写话" in haystack:
        score += 2.5
    if "说明文" in task_text and "说明文" in haystack:
        score += 2.5
    if "记叙文" in task_text and "记叙文" in haystack:
        score += 2.5
    if "写人" in task_text and "写人" in haystack:
        score += 1.5
    if "写事" in task_text and "写事" in haystack:
        score += 1.5
    if "状物" in task_text and "状物" in haystack:
        score += 1.5
    return score


def heuristic_select_skills(task_text: str, skill_catalog: Sequence[Dict[str, Any]]) -> List[str]:
    ranked = sorted(
        ((skill["name"], _score_skill_match(task_text, skill)) for skill in skill_catalog),
        key=lambda item: item[1],
        reverse=True,
    )
    if not ranked:
        return []

    max_score = ranked[0][1]
    if max_score <= 0:
        if "作文" in task_text or "写作" in task_text:
            return [name for name, _ in ranked[: min(2, len(ranked))]]
        return [ranked[0][0]]

    selected = [name for name, score in ranked if score >= max_score * 0.6 and score > 0]
    if not selected:
        selected = [ranked[0][0]]
    return selected[: min(3, len(selected))]


def heuristic_generate_profile(task_text: str, skill_catalog: Sequence[Dict[str, Any]]) -> ProfileGenerationResult:
    selected_skills = heuristic_select_skills(task_text, skill_catalog)
    if len(selected_skills) > 1:
        name = "作文批改助手"
        description = "面向小学作文场景的智能批改助手，支持多类常见文体。"
    elif selected_skills:
        name = selected_skills[0]
        description = f"围绕{selected_skills[0]}场景提供针对性的作文批改与修改建议。"
    else:
        name = "作文批改助手"
        description = "根据任务描述提供作文批改建议。"

    details = "\n".join(
        [
            "## 角色定位",
            "根据任务描述生成贴合场景的作文批改 Agent，语气鼓励、建议具体。",
            "",
            "## 核心流程/能力",
            f"- 结合任务目标选择技能：{', '.join(selected_skills) if selected_skills else '无'}",
            "- 先肯定亮点，再指出问题并给出可操作改写示例",
            "- 输出内容适配小学生可理解的表达方式",
            "",
            "## 输出格式",
            "1. 总评",
            "2. 亮点肯定",
            "3. 修改建议",
            "4. 鼓励语",
        ]
    )

    profile = {
        "name": name,
        "description": description,
        "details": details,
        "agent_template": "default",
        "tools": [],
        "skills": selected_skills,
        "subagents": [],
    }
    return ProfileGenerationResult(profile=profile, mode="heuristic")


def generate_profile(
    task_text: str,
    library_skill_dir: Path,
    model: Optional[str] = None,
    api_base: Optional[str] = None,
    api_key: Optional[str] = None,
    include_full_skill: bool = True,
    force_heuristic: bool = False,
) -> ProfileGenerationResult:
    skill_catalog = load_skill_library(library_skill_dir)
    available_skill_names = [skill["name"] for skill in skill_catalog]

    if force_heuristic or OpenAI is None:
        return heuristic_generate_profile(task_text, skill_catalog)

    llm_settings = _resolve_llm_settings(model=model, api_base=api_base, api_key=api_key)
    if not llm_settings["api_key"]:
        return heuristic_generate_profile(task_text, skill_catalog)

    messages = build_messages(
        task_text=task_text,
        skill_catalog=skill_catalog,
        include_full_skill=include_full_skill,
    )
    client = OpenAI(base_url=llm_settings["api_base"], api_key=llm_settings["api_key"])

    warnings: List[str] = []
    request = {
        "model": llm_settings["model"],
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 2200,
        "response_format": {"type": "json_object"},
    }

    try:
        response = client.chat.completions.create(**request)
    except Exception as first_error:
        warnings.append(f"json_mode_failed: {first_error}")
        request.pop("response_format", None)
        try:
            response = client.chat.completions.create(**request)
        except Exception as second_error:
            warnings.append(f"llm_failed: {second_error}")
            fallback = heuristic_generate_profile(task_text, skill_catalog)
            fallback.warnings.extend(warnings)
            return fallback

    output_text = response.choices[0].message.content or ""
    try:
        profile = _extract_json_object(output_text)
    except Exception as parse_error:
        warnings.append(f"parse_failed: {parse_error}")
        fallback = heuristic_generate_profile(task_text, skill_catalog)
        fallback.raw_response = output_text
        fallback.warnings.extend(warnings)
        return fallback

    normalized = _normalize_profile(profile, available_skill_names)
    missing_skills = not normalized["skills"]
    if missing_skills and available_skill_names:
        warnings.append("llm_selected_no_valid_skills")
        normalized["skills"] = heuristic_select_skills(task_text, skill_catalog)

    return ProfileGenerationResult(
        profile=normalized,
        mode="llm",
        raw_response=output_text,
        warnings=warnings,
    )


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a profile JSON from task text and skills")
    parser.add_argument("task", help="Task text or a path to a task file")
    parser.add_argument(
        "--library-skill-dir",
        default=None,
        help="Path to the library_skill directory (default: data/library_skill)",
    )
    parser.add_argument("--output", default=None, help="Optional output JSON path")
    parser.add_argument("--model", default=None, help="Override OPENAI_MODEL")
    parser.add_argument("--api-base", default=None, help="Override OPENAI_API_BASE")
    parser.add_argument("--api-key", default=None, help="Override OPENAI_API_KEY")
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Only send skill summaries instead of full SKILL.md bodies",
    )
    parser.add_argument(
        "--force-heuristic",
        action="store_true",
        help="Skip LLM calls and use the heuristic fallback generator",
    )
    return parser


def main() -> int:
    parser = _build_cli()
    args = parser.parse_args()

    project_root = get_project_root()
    library_skill_dir = Path(args.library_skill_dir) if args.library_skill_dir else project_root / "data" / "library_skill"
    task_text = _read_task_input(args.task)

    if not library_skill_dir.exists():
        raise ProfileGenerationError(f"Skill library not found: {library_skill_dir}")

    result = generate_profile(
        task_text=task_text,
        library_skill_dir=library_skill_dir,
        model=args.model,
        api_base=args.api_base,
        api_key=args.api_key,
        include_full_skill=not args.summary_only,
        force_heuristic=args.force_heuristic,
    )

    rendered = json.dumps(result.profile, ensure_ascii=False, indent=2)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")
        print(f"Wrote profile JSON to {output_path}")
    else:
        print(rendered)

    if result.warnings:
        print("Warnings:", file=sys.stderr)
        for warning in result.warnings:
            print(f"- {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Utilities for reading, validating, and materializing MakingAgent skills."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml


class _LiteralDumper(yaml.SafeDumper):
    pass


def _str_presenter(dumper: yaml.SafeDumper, data: str):
    if "\n" in data:
        return dumper.represent_scalar("tag:yaml.org,2002:str", data, style="|")
    return dumper.represent_scalar("tag:yaml.org,2002:str", data)


_LiteralDumper.add_representer(str, _str_presenter)

FRONT_MATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.DOTALL)
REQUIRED_SKILL_SECTION_GROUPS = [["适用场景"], ["输出格式", "输出结构", "推荐文档结构"]]
RECOMMENDED_SKILL_SECTION_GROUPS = [
    ["批改维度", "核心任务", "细化重点", "适合处理的内容"],
    ["批改原则", "设计原则", "整理原则", "输入前提"],
    ["示例"],
]


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def parse_front_matter(markdown_text: str) -> Tuple[Dict[str, Any], str]:
    match = FRONT_MATTER_RE.match(markdown_text.lstrip("\ufeff"))
    if not match:
        return {}, markdown_text.strip()

    raw_front_matter, body = match.groups()
    try:
        metadata = yaml.safe_load(raw_front_matter) or {}
        if not isinstance(metadata, dict):
            metadata = {}
    except yaml.YAMLError:
        metadata = {}
    return metadata, body.strip()


def load_skill_markdown(skill_dir: Path) -> Dict[str, Any]:
    skill_path = skill_dir / "SKILL.md"
    markdown = skill_path.read_text(encoding="utf-8")
    metadata, body = parse_front_matter(markdown)
    name = metadata.get("name") or skill_dir.name
    description = metadata.get("description", "")
    return {
        "name": name,
        "description": description,
        "path": str(skill_path),
        "markdown": markdown,
        "body": body,
        "metadata": metadata,
    }


def load_skill_library(library_skill_dir: Path) -> List[Dict[str, Any]]:
    skill_dirs = [path for path in sorted(library_skill_dir.iterdir()) if path.is_dir()]
    return [load_skill_markdown(skill_dir) for skill_dir in skill_dirs if (skill_dir / "SKILL.md").exists()]


def build_skill_bundle(library_skill_dir: Path) -> Dict[str, Any]:
    skills = load_skill_library(library_skill_dir)
    return {
        "bundle_version": 1,
        "source_dir": str(library_skill_dir),
        "skills": [
            {
                "name": skill["name"],
                "description": skill["description"],
                "markdown": skill["markdown"],
            }
            for skill in skills
        ],
    }


def load_skill_bundle(bundle_path: Path) -> Dict[str, Any]:
    text = bundle_path.read_text(encoding="utf-8")
    if bundle_path.suffix.lower() == ".json":
        bundle = json.loads(text)
    else:
        bundle = yaml.safe_load(text)

    if not isinstance(bundle, dict):
        raise ValueError("Skill bundle must be a mapping")
    bundle.setdefault("bundle_version", 1)
    bundle.setdefault("skills", [])
    if not isinstance(bundle["skills"], list):
        raise ValueError("'skills' must be a list")
    return bundle


def dump_skill_bundle(bundle: Dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".json":
        output_path.write_text(
            json.dumps(bundle, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return

    output_path.write_text(
        yaml.dump(bundle, Dumper=_LiteralDumper, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def _section_presence(markdown: str, section_names: List[str]) -> float:
    if not section_names:
        return 1.0
    present = 0
    for name in section_names:
        if f"## {name}" in markdown or f"### {name}" in markdown:
            present += 1
    return present / len(section_names)


def _section_group_presence(markdown: str, section_groups: List[List[str]]) -> float:
    if not section_groups:
        return 1.0
    present = 0
    for group in section_groups:
        if any(f"## {name}" in markdown or f"### {name}" in markdown for name in group):
            present += 1
    return present / len(section_groups)


def validate_skill_bundle(bundle: Dict[str, Any]) -> Dict[str, Any]:
    skills = bundle.get("skills", [])
    issues: List[str] = []
    if not skills:
        issues.append("bundle.skills is empty")
        return {
            "is_valid": False,
            "issues": issues,
            "format_score": 0.0,
            "section_score": 0.0,
            "avg_length": 0.0,
            "skill_count": 0,
        }

    seen_names = set()
    format_scores: List[float] = []
    section_scores: List[float] = []
    lengths: List[int] = []

    for index, skill in enumerate(skills, start=1):
        if not isinstance(skill, dict):
            issues.append(f"skills[{index}] is not an object")
            continue

        name = str(skill.get("name", "")).strip()
        markdown = str(skill.get("markdown", "")).strip()
        description = str(skill.get("description", "")).strip()
        if not name:
            issues.append(f"skills[{index}] is missing name")
        elif name in seen_names:
            issues.append(f"duplicate skill name: {name}")
        seen_names.add(name)

        if not markdown:
            issues.append(f"skill '{name or index}' is missing markdown")
            continue

        metadata, body = parse_front_matter(markdown)
        format_score = 0.0
        if metadata.get("name"):
            format_score += 0.35
        if metadata.get("description"):
            format_score += 0.25
        if body:
            format_score += 0.4
        if description and metadata.get("description") == description:
            format_score = min(1.0, format_score + 0.05)

        section_score = (
            0.65 * _section_group_presence(markdown, REQUIRED_SKILL_SECTION_GROUPS)
            + 0.35 * _section_group_presence(markdown, RECOMMENDED_SKILL_SECTION_GROUPS)
        )

        format_scores.append(min(format_score, 1.0))
        section_scores.append(section_score)
        lengths.append(len(markdown))

    format_score = sum(format_scores) / len(format_scores) if format_scores else 0.0
    section_score = sum(section_scores) / len(section_scores) if section_scores else 0.0
    avg_length = sum(lengths) / len(lengths) if lengths else 0.0

    return {
        "is_valid": not issues,
        "issues": issues,
        "format_score": round(format_score, 4),
        "section_score": round(section_score, 4),
        "avg_length": round(avg_length, 2),
        "skill_count": len(skills),
    }


def materialize_skill_bundle(bundle: Dict[str, Any], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    for skill in bundle.get("skills", []):
        name = str(skill.get("name", "")).strip()
        markdown = str(skill.get("markdown", ""))
        if not name or not markdown:
            continue
        skill_dir = output_dir / name
        skill_dir.mkdir(parents=True, exist_ok=True)
        (skill_dir / "SKILL.md").write_text(markdown.strip() + "\n", encoding="utf-8")
    return output_dir


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export or materialize MakingAgent skill bundles")
    subparsers = parser.add_subparsers(dest="command", required=True)

    export_parser = subparsers.add_parser("export", help="Export a skill library into a bundle file")
    export_parser.add_argument("--library-dir", required=True, help="Path to data/library_skill")
    export_parser.add_argument("--output", required=True, help="Output YAML or JSON path")

    materialize_parser = subparsers.add_parser(
        "materialize",
        help="Materialize a bundle file into a skill library directory",
    )
    materialize_parser.add_argument("bundle", help="Skill bundle YAML or JSON")
    materialize_parser.add_argument("--output-dir", required=True, help="Directory to write skills into")

    validate_parser = subparsers.add_parser("validate", help="Validate a bundle file")
    validate_parser.add_argument("bundle", help="Skill bundle YAML or JSON")
    return parser


def main() -> int:
    parser = _build_cli()
    args = parser.parse_args()

    if args.command == "export":
        bundle = build_skill_bundle(Path(args.library_dir))
        dump_skill_bundle(bundle, Path(args.output))
        print(f"Exported {len(bundle['skills'])} skills to {args.output}")
        return 0

    if args.command == "materialize":
        bundle = load_skill_bundle(Path(args.bundle))
        materialize_skill_bundle(bundle, Path(args.output_dir))
        print(f"Materialized {len(bundle['skills'])} skills into {args.output_dir}")
        return 0

    bundle = load_skill_bundle(Path(args.bundle))
    print(json.dumps(validate_skill_bundle(bundle), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

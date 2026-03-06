#!/usr/bin/env python3
"""根据 profile JSON 生成 Agent 文件夹。"""

import argparse
import json
import shutil
import sys
from pathlib import Path


def get_project_root() -> Path:
    """获取项目根目录。"""
    return Path(__file__).resolve().parent.parent


def load_profile(profile_path: Path) -> dict:
    """加载 profile JSON 文件。"""
    with open(profile_path, encoding="utf-8") as f:
        return json.load(f)


def copy_template(template_path: Path, output_dir: Path, force: bool) -> None:
    """拷贝模板到输出目录。"""
    if output_dir.exists():
        if force:
            shutil.rmtree(output_dir)
        else:
            raise FileExistsError(
                f"输出目录已存在: {output_dir}，使用 --force 可覆盖"
            )

    ignore = shutil.ignore_patterns("node_modules", ".DS_Store", ".git")
    shutil.copytree(template_path, output_dir, ignore=ignore)


def write_agents_md(output_dir: Path, profile: dict) -> None:
    """生成 AGENTS.md 文件。"""
    name = profile["name"]
    description = profile.get("description", "")
    details = profile.get("details", "")

    content = f"""---
name: {name}
description: {description}
---

# {name}

{details}
"""
    agents_md = output_dir / "AGENTS.md"
    agents_md.write_text(content, encoding="utf-8")


def copy_skills(
    output_dir: Path,
    profile: dict,
    library_skill_dir: Path,
) -> None:
    """将 profile 中的 skills 从 library_skill 拷贝到 .opencode/skills/。"""
    skills_dir = output_dir / ".opencode" / "skills"
    skills_dir.mkdir(parents=True, exist_ok=True)

    for skill_name in profile.get("skills", []):
        src = library_skill_dir / skill_name
        dst = skills_dir / skill_name
        if src.exists() and src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        else:
            print(f"Warning: skill '{skill_name}' not found at {src}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description="根据 profile 文件生成 Agent 文件夹")
    parser.add_argument(
        "profile",
        nargs="?",
        help="Profile JSON 文件路径",
    )
    parser.add_argument(
        "--profile",
        dest="profile_opt",
        help="Profile JSON 文件路径（与位置参数二选一）",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="输出根目录（默认: output/agents）",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="覆盖已存在的 Agent 目录",
    )
    args = parser.parse_args()

    profile_path_str = args.profile or args.profile_opt
    if not profile_path_str:
        parser.error("请提供 profile 文件路径")
        return 1

    project_root = get_project_root()
    profile_path = Path(profile_path_str)
    if not profile_path.is_absolute():
        profile_path = project_root / profile_path

    if not profile_path.exists():
        print(f"Error: profile 文件不存在: {profile_path}", file=sys.stderr)
        return 1

    try:
        profile = load_profile(profile_path)
    except json.JSONDecodeError as e:
        print(f"Error: profile JSON 解析失败: {e}", file=sys.stderr)
        return 1

    agent_name = profile.get("name")
    if not agent_name:
        print("Error: profile 缺少 'name' 字段", file=sys.stderr)
        return 1

    template_name = profile.get("agent_template", "default")
    template_path = project_root / "data" / "agent_template" / template_name

    if not template_path.exists():
        print(f"Error: 模板不存在: {template_path}", file=sys.stderr)
        return 1

    output_root = args.output_dir or str(project_root / "output" / "agents")
    output_dir = Path(output_root) / agent_name

    try:
        copy_template(template_path, output_dir, args.force)
    except FileExistsError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    write_agents_md(output_dir, profile)

    library_skill_dir = project_root / "data" / "library_skill"
    copy_skills(output_dir, profile, library_skill_dir)

    print(f"Agent 已生成: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

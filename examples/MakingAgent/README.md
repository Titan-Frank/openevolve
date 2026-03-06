# 基于垂域任务描述的智能体自动化构建

步骤：

- [ ] 1. Task -> agent profile  `src/profile_generation.py` (需提供task模板)

- [x] 2. agent profile -> agent `src/agent_generation.py`

- [x] 3. run agent with case 

- [ ] 4. agent evaluation (需Reward Model)

## 新增：Skill 自动优化流程

为了让 `profile.json` 在读取 task + available skills 后更稳定地选中正确技能，现在补了一条基于 OpenEvolve 的 skill 优化链路：

- `src/task_to_profile.py`：根据任务描述和 `data/library_skill` 生成 profile JSON
- `src/skill_utils.py`：在 `library_skill` 和单文件 skill bundle 之间互转
- `skill_evolution/`：使用 OpenEvolve 自动改写 skill 文本，并通过 benchmark task 回传分数

快速入口见：`examples/MakingAgent/skill_evolution/README.md`


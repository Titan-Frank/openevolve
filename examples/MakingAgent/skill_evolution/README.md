# Skill Evolution for MakingAgent

这个目录把 `examples/llm_prompt_optimization` 的 evolve 思路迁移到了 `MakingAgent` 的 skill 优化问题上。

核心思路：

1. 把 `data/library_skill` 导出为一个单文件 `initial_skill_bundle.yaml`
2. 用候选 skill bundle 驱动 `task -> profile` 生成
3. 用一组 benchmark task 检查 profile 是否选对 skill、结构是否完整
4. 把这个分数作为 OpenEvolve 的 `combined_score`，持续改写 skill 文本

## 文件说明

- `initial_skill_bundle.yaml`: 初始 skill 集合，直接由 `data/library_skill` 导出
- `benchmarks.yaml`: profile 生成的评测任务集
- `evaluator.py`: OpenEvolve evaluator，负责把候选 bundle 还原成 skill 库并打分
- `config.yaml`: 进化配置
- `templates/full_rewrite_user.txt`: skill bundle 的重写提示词
- `run_evolution.sh`: 一键启动脚本

## 先决条件

从仓库根目录运行：

```bash
export OPENAI_API_KEY="your_api_key"
export OPENAI_API_BASE="https://api.openai.com/v1"
```

如果你使用自定义 OpenAI-compatible 服务，也可以改 `config.yaml` 中的模型名。

## 生成 / 同步初始 skill bundle

```bash
python examples/MakingAgent/src/skill_utils.py export \
  --library-dir examples/MakingAgent/data/library_skill \
  --output examples/MakingAgent/skill_evolution/initial_skill_bundle.yaml
```

当 `data/library_skill` 发生变化时，建议重新导出一次。

## 单独测试 task -> profile

```bash
python examples/MakingAgent/src/task_to_profile.py \
  "我想做一个用于批改小学记叙文的作文助手" \
  --library-skill-dir examples/MakingAgent/data/library_skill
```

无 API key 时，脚本会自动退回启发式模式，方便本地调试 evaluator。

## 单独评测一个 skill bundle

```bash
python examples/MakingAgent/skill_evolution/evaluator.py \
  examples/MakingAgent/skill_evolution/initial_skill_bundle.yaml
```

## 启动进化

```bash
cd examples/MakingAgent/skill_evolution
./run_evolution.sh --iterations 20
```

也可以指定你自己改过的 bundle：

```bash
./run_evolution.sh my_bundle.yaml --iterations 20
```

## 当前 evaluator 在优化什么

每个 benchmark task 会生成一个 profile，然后计算：

- `skill_f1`: 预期 skill 与实际选中 skill 的匹配程度
- `name_score`: profile `name` 是否包含关键任务词
- `description_score`: profile `description` 是否贴合任务
- `details_score`: `details` 是否覆盖关键能力 / 输出要求
- `structure_score`: schema 是否完整、字段是否规范

最终分数：

- `routing_score`: 所有 benchmark 的平均分
- `format_completeness`: skill front matter + 核心章节完整度
- `bundle_validity`: bundle 是否可解析、是否有重复 skill 名
- `combined_score = 0.75 * routing_score + 0.2 * format_completeness + 0.05 * bundle_validity`

## 建议后续扩展

- 把真实 `task -> gold profile` 数据集补到 `benchmarks.yaml`
- 增加二阶段评估：profile 生成完以后，再调用 `profile_to_agent.py` 和真实 case 评测
- 对 skill 做分组进化，比如只进化“作文批改”类 skills，降低搜索空间

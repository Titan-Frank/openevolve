# Plan Generate Workflow

This example evolves a prompt pack for high-school math lesson-plan generation.

## Quick Start

From repo root:

```bash
cd /Users/titan-frank/Documents/hsd/research/openevolve
export OPENAI_API_KEY="your_api_key"
./examples/plan_generate_workflow/run_evolution.sh --iterations 10
```

Use a custom prompt-pack file:

```bash
./examples/plan_generate_workflow/run_evolution.sh my_prompt_pack.json --iterations 10
```

Default initial file:

- `examples/plan_generate_workflow/initial_prompt_pack.json`

## Evaluator Metrics

The evaluator returns these metrics (0-1 unless noted):

- `outline_structure_score`
- `expansion_detail_score`
- `robustness_score`
- `pedagogy_score`
- `combined_score`
- `memory_score`
- `understanding_intuition_score`
- `understanding_distinction_score`
- `application_alignment_score`
- `analysis_decomposition_score`
- `analysis_multi_method_score`
- `evaluation_assessment_design_score`
- `personalization_zpd_score`
- `values_dual_value_score`
- `creativity_transfer_score`
- `prompt_length` (raw length)
- `constraint_density` (0-1)

### Pedagogy Dimension Mapping

- `memory_score`: 记忆（知识完整性与逻辑性、推导充分、周期性回顾）
- `understanding_intuition_score`: 理解-概念阐释直观性（讲解/实例/图形/动画）
- `understanding_distinction_score`: 理解-本质区别辨析（相近概念对比、误区对比）
- `application_alignment_score`: 应用（例题与知识点匹配、由易到难、跨知识点综合）
- `analysis_decomposition_score`: 分析-问题拆解引导性（复杂问题拆解与逐级深入）
- `analysis_multi_method_score`: 分析-多方法对比深度（一题多解、适用条件与优劣）
- `evaluation_assessment_design_score`: 评价（即时+总结评价、标准明确、高效可执行）
- `personalization_zpd_score`: 个性化（认知层级适配、最近发展区、脚手架支持）
- `values_dual_value_score`: 价值观（学科价值与社会应用价值并存）
- `creativity_transfer_score`: 创造力（迁移、跨学科综合、开放式探究）

## Scoring Formula

- Structure bundle:
  - `outline_structure_score` weight: 0.375
  - `expansion_detail_score` weight: 0.375
  - `robustness_score` weight: 0.25
- `structure_bundle = 0.375*outline + 0.375*expansion + 0.25*robustness`
- `pedagogy_score` = mean of the 10 pedagogy dimensions
- Final score:
  - `combined_score = 0.4 * structure_bundle + 0.6 * pedagogy_score`

## Stage Strategy

- `evaluate_stage1`: quick screening (prefers structure rules, small generation workload).
- `evaluate_stage2`: full scoring with LLM pedagogy review.
- `evaluate`: alias of `evaluate_stage2`.
- Evaluator now scores based on generated lesson plans; if no valid lesson is generated, pedagogy/quality scores fall back to `0.0`.

## Generated Lesson Artifacts

- Each evaluation run saves generated lessons to:
  - `examples/plan_generate_workflow/openevolve_output/evaluated_lessons/<timestamp_stage_hash>/`
- Saved files include:
  - per-topic lesson JSON (`stage_topic.json`)
  - `summary.json` with aggregate stats and metrics

## Rubric Config

Rubric and weights live in:

- `examples/plan_generate_workflow/evaluator_rubric.yaml`

You can tune dimension descriptions, weights, and evaluator LLM config there.
You can also define detailed LLM scoring standards in:

- `llm_scoring_standard.anchors`
- `llm_scoring_standard.rules`
- `dimensions[*].criteria`

## Evaluator LLM Config

Pedagogy scoring is LLM-only. Configure custom endpoint/key via env vars:

```bash
export PLAN_EVAL_LLM_API_BASE="https://your-llm-endpoint/v1"
export PLAN_EVAL_LLM_API_KEY="your-evaluator-key"
```

Optional model override in `evaluator_rubric.yaml`:

- `llm_judge.model`

Notes:
- Disable LLM calls: set `OPENEVOLVE_DISABLE_LLM_EVAL=1`
- If LLM is unavailable, pedagogy sub-scores default to 0.0.

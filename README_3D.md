# RelateAnything 三维最小适配初版

2026-10-29。已在 gpu-79 上完成真实数据训练、保存重载及测试。当前结论是**流程可运行、可训练**；单场景过拟合实验尚不能证明三维分支有泛化收益。

**后续更新：A/B/C 同条件对照已完成，可视化网页已转发到 http://127.0.0.1:18787 。** 详见 [三版本对照结果与使用说明](docs/adapt3d/comparison-results.md)。下文的 smoke 记录为首版历史实验，新对照单独保存在 `comparison-20261029-01`。

权威代码、数据索引和结果均位于 `/mnt/nfs_a/lingzhen/SSG/RelateAnything_3D`，分支 `adapt3d-minimal`，改动保存在该分支工作区，尚未 commit。原版固定于 `197ac47d645f106e8beb79e49a3f62b91fcbe91f`。Windows 目录只保存新增/修改文件与报告副本，不是完整运行环境。

## 只做了哪些改动

| 位置 | 作用 |
| --- | --- |
| `adapt3d/prepare.py`、`data.py` | 读取 RGB2SSG 已有 20/8 数据、最终匹配、选帧和 ROI，转成原 RA 输入与监督 |
| `relsgg/model/geometry3d.py` | 17 维 AABB 几何，经 MLP 得到可选三维残差 |
| `relsgg/model/relsgg.py` | 唯一修改的原模型文件：增加显式安装方法和可选输入，在原几何特征处相加；相对原文件 19 行新增、1 行替换 |
| `adapt3d/fusion.py` | 同一全局有向实例对的多视图 logits / pair logits 取均值，保留证据帧 |
| `adapt3d/run.py`、`evaluate.py` | 有限步训练、指标、图输出及严格保存重载检查 |

模型内部只有 `g = g2d + eta × MLP(g3d)` 这一处特征融合，eta 初值 0.01。17 维由中心差、相对尺寸、距离、轴向间隙和重叠比例组成，使用场景包围盒对角线做尺度归一化。坐标轴完全沿用 IGGT；不做重力、方向或 GT 对齐。

原 DINOv3、二维候选筛选、ROI 池化、Transformer、双 Query、文本头及七项逐图损失保留。候选预算仍为 400/128。首版冻结 DINO 并缓存图像特征；训练原关系部分及新增分支。没有引入场景级新损失、GNN、点云编码器或学习式多视图融合。

## 复用的数据和协议

读取 `/mnt/nfs_a/lingzhen/SSG/RGB2SSG/outputs/comparison20/data` 的最终缓存，不采用旧的单场景 `l20_support`，不转成 160/26。现有划分含 278 个 train 和 35 个 validation 场景；本次各使用一个，没有读取 test 做调参。

八种非空谓词顺序保持：`attached to`、`build in`、`connected to`、`hanging on`、`part of`、`standing on`、`supported by`、`same part`。`none` 使用原 RA 背景/相关性机制，不作为第九个正关系文本。继承单标签事实，但 RA 的 sigmoid 解码与原 MonoSSG 九类 CE 概率不同。

- 直接读取最终 HDF5 的预测实例 ID、GT 对应 ID、20 类标签、原生 AABB、关系和逐帧 ROI，不重新投影匹配或选帧。
- 图像引用现有 `source_prediction/images.npy`；帧号来自其 `scene_manifest.json`，随后用原 RA 图像预处理。
- 不共视的对象对保留为未覆盖；不会用补零视图伪造负证据。
- 原逐图 sigmoid 损失要求正关系。训练入口跳过并记录无正关系的帧；推理保留这些帧。本次训练场景没有此类跳过。
- 对称性统计仅从传入训练标签估计；谓词同义映射为单位阵，不增加人为关系规则。

当前节点集合继承 GT 辅助选帧及可监督实例筛选。输出节点的类别明确标为 **GT 监督元数据**，没有新训练物体分类器。因此当前结果是已有预测实例子图上的关系适配，不是完整、独立 RGB 输入的端到端 SGDet 成绩。

## 已执行的验证

| 检查 | 结果 |
| --- | --- |
| 原仓库与适配器完整测试 | 139 passed，4 skipped；`outputs/adapt3d/tests-full-final.log` |
| 真实发布权重集成测试 | 单独启用后 1 passed；包含原版退化、训练接口和梯度检查；`tests-training-integration.log` |
| 关闭三维分支或 eta=0 | 同权重、同输入，与未修改原版 logits 等输出逐项完全一致（零容差） |
| 非零三维分支 | 几何 MLP、eta 和文本 gate 均收到非零梯度 |
| 真实 RGB 有限训练 | 160/160 步，所有损失及梯度有限；总损失首/末步 3.9611 / 1.2613（不同采样帧） |
| 保存重载 | `adapted.pt` 严格加载成功，全局实例对及融合 logits 重载一致，浮点容差 rtol=1e-5、atol=1e-6 |
| 独立代码审阅 | 两项训练接口问题已修复并复验，无遗留 Critical / Important 项 |

本次成功实验：`outputs/adapt3d/smoke-20261029-03/`。前两次启动分别暴露文本模板和实例数接口问题，失败日志保留，成功结果不覆盖它们。测试中的 4 项跳过包含默认关闭的真实权重集成测试（已单独执行），其余为原仓库条件测试。

训练 scene 为 `0cac7580-8d6f-2d13-8c9d-d45247b5244b`：8 个预测实例、33 条正边、8 帧，实际帧号 173、177、180、181、228、229、232、237。其中 15 条 standing on、18 条 same part，关系分布非常窄。

验证 scene 为 `0ad2d386-79e2-2212-9b40-43d081db442a`：7 个预测实例、10 条正边、8 帧。

| 指标 | 训练：原版 → 160 步后 | 验证：原版 → 160 步后 |
| --- | --- | --- |
| 源正关系候选覆盖率 | 100% → 100% | 100% → 100% |
| 预测实例正边 top-1 recall，含 same part | 15.15% → 100% | 50% → 30% |
| 去掉 same part 的语义正边 recall | 33.33% → 100% | 62.5% → 25% |
| 完整 GT 语义事实任一碎片命中 recall | 2.5% → 5% | 23.08% → 7.69% |

这些 top-1 指标以全部源正边为分母，未覆盖边计漏检；并非官方 3DSSG 的完整 SGDet R@K。完整 GT 指标先把预测碎片映射回 GT 并去重，但同一 GT 对可由多个碎片提供不同谓词，因此明确命名为 `unique_GT_semantic_any_fragment_recall`，不是 GT 对单次 top-1 分类。

训练子图 100% 不等于完整场景 100%：训练场景完整 GT 有 40 条语义事实，最终只命中 2 条。先前实例覆盖和碎片化仍是主要限制。默认 0.5 阈值只供调试，未经校准；未阈值化的正边 recall 也不约束背景误报。详细结果含阈值 precision / recall、逐类统计和证据帧。

实验在 gpu-79 的空闲 L20 上执行，脚本内部总耗时约 66 秒，训练循环含中间评估约 22 秒，PyTorch 峰值已分配显存约 824 MiB。这不包含 Python 冷启动等待，也不是大场景显存估计。

## 重复运行

在 gpu-79 的 bash 中，先通过 `nvidia-smi` 选择当时空闲的 GPU，并设置 `CUDA_VISIBLE_DEVICES` 为其编号或 UUID。不要照抄本次设备号占用其他任务。

```bash
cd /mnt/nfs_a/lingzhen/SSG/RelateAnything_3D
export PYTHONPATH="$PWD"
export HF_HOME=/mnt/nfs_a/lingzhen/SSG/RelateAnything/.hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/home/lingzhen/.venvs/relateanything-cu126/bin/python

"$PY" -m adapt3d.run \
  --train data/adapt3d/smoke/0cac7580-8d6f-2d13-8c9d-d45247b5244b.json \
  --validation data/adapt3d/smoke/0ad2d386-79e2-2212-9b40-43d081db442a.json \
  --output outputs/adapt3d/my-first-3d-run \
  --mode 3d --steps 160 --eval-every 40 --max-seconds 600
```

输出目录必须不存在。`--max-seconds` 约束训练循环（含中间评估），初始化、最终评估与保存重载不计入。关系头学习率 1e-5，几何分支 1e-4，AdamW 默认 weight_decay=0.01，clip_grad_norm=1，batch 为单帧，seed=2021。沿用 checkpoint 的损失权重与原损失实现；没有复刻原版全量训练的调度、EMA 或分布式流程。

把 `--mode 3d` 改成 `--mode 2d` 并另设输出目录，可运行相同入口的二维微调对照。本次未执行该对照，不能把“原版 → 三维微调”的变化归因于三维几何。

测试命令（沿用上面的环境变量）：

```bash
CUDA_VISIBLE_DEVICES='' "$PY" -m pytest -q
CUDA_VISIBLE_DEVICES='' RUN_RA_MODEL_TESTS=1 RA_TEST_DEVICE=cpu \
  "$PY" -m pytest -q tests/adapt3d/test_model.py
```

更多场景先用现有 RGB2SSG 容器导出 manifest。该环境已有 h5py，无需修改 RA 环境。下例导出既有 train/validation 全集，仅生成 JSON 索引，不复制图像或重跑重建：

```bash
docker run --rm \
  -v /mnt/nfs_a/lingzhen:/mnt/nfs_a/lingzhen:ro \
  -v "$PWD:$PWD" -w "$PWD" \
  --entrypoint python lingzhen/rgb2ssg:torch251-cu124 \
  -m adapt3d.prepare --output data/adapt3d/comparison20
```

可以追加多个 `--scene <UUID>` 只导出所需场景。已有不同内容的场景 manifest 会报错，不静默覆盖。文件中的 `split` 用于训练/验证入口检查；同一场景不能同时出现在两侧。

## 结果文件与加载方式

成功目录保存 `result.json`、`provenance.json`、`supervision.json`、`first_gradients.json`、`loss.jsonl`、各阶段指标和 `*-graph.json`，以及 `adapted.pt`。模型权重、数据索引和运行产物不提交 Git。

适配 checkpoint 包含新增模块，不能直接交给完全未修改的 RA API。恢复时按 `adapt3d/run.py` 已验证的顺序：先严格加载原发布权重并设置八谓词；若 checkpoint 的 `geometry3d` 为真，调用 `model.enable_geometry3d()`；再用 `relsgg.checkpoint.load_state(model, saved['model'], strict=True)` 加载。随后设 `model.vocab_head.is_reparameterized=False`、`model.set_score_contract(ScoreContract())`，用 `cache_features` 和 `infer_scene` 推理。显式设置未封装的 gate 是必要的，否则 API 的推理重参数化状态会沿用原值。

## 下一轮建议

先固定现有实现和评估协议，扩大到覆盖八种关系的训练子集，使用相同场景、帧、步数及多个随机种子比较 `--mode 2d` 和 `--mode 3d`。同时报告预测实例子图与完整 GT 事实覆盖，避免 same part 和碎片重复掩盖语义关系问题。只有这组对照明确后，再决定是否引入场景级训练损失或三维候选筛选；现阶段不继续添加模块。

# 发布验证（2026-11-12）

## 本次实测

在 gpu-79 的独立发布副本 `/tmp/relateanything-github-20261112/RelateAnything_3D` 执行，使用已有 Python 3.12.15 / PyTorch 2.13.0+cu126 环境，通过 `CUDA_VISIBLE_DEVICES=''` 禁用 GPU；`PYTHONPATH` 指向发布副本。

命令：`python -m pytest tests/ -q`（三维项目另加 `-rs`）。原始日志见 [pytest.txt](pytest.txt)。

159 passed, 6 skipped；12.35 秒。跳过项：默认关闭的真实权重测试 1 项、GPU 集成 2 项、可选 ONNX Runtime / TensorRT 3 项。

随后显式启用真实权重 CPU 集成：`RUN_RA_MODEL_TESTS=1 RA_TEST_DEVICE=cpu python -m pytest tests/adapt3d/test_model.py -q`，1 passed，12.75 秒；日志见 `integration.txt`。

前端：`node --test viewer/core.test.mjs viewer/objects-core.test.mjs`，5 passed，0 failed。

## 发布包核对

- 原作者 LICENSE 与基线字节完全相同；原 Git 历史保留。
- 按 source-files.json 逐项核对 SHA256：二维 419 条，三维 1383 条；除明确整理的首页、忽略规则、环境脚本外，无意外差异。
- 所有 Python 文件通过 AST 语法检查：二维 249 个，三维 260 个。
- 工作树中未发现大于 50 MiB 的单文件；大型模型/数据放在 Release。
- 对待发布文件检查常见 GitHub / AWS 密钥及私钥头模式，未匹配到；这不是完整安全审计。
- 下载到发布机器的每个 Release 压缩包均重新计算 SHA256，与服务器生成值一致。

首轮副本测试发现漏复制未提交的 `geometry3d.py`，补齐发布清单后完整复验通过；没有为通过测试而修改模型实现。

## 未重新执行

未重新安装全部依赖、未重复 GPU 训练、未重新跑完整网页端到端交互。历史实验数字来自原保存结果；本次的通过数只代表上述实际命令。上传完成后的仓库提交及附件信息通过 GitHub API 另行核对。

训练权重归档进一步使用 zstd 长窗口压缩并拆为 6 卷；已解压校验 7 个文件与原服务器逐字节 SHA256 相同，下载到发布机器后再校验归档与各分卷。

# RelateAnything_3D：三维关系适配与实例三元组实验

本仓库整理自 `/mnt/nfs_a/lingzhen/SSG/RelateAnything_3D`，发布快照日期 **2026-11-12**。它在 [RelateAnything](https://github.com/zhenl9340-prog/RelateAnything) 的二维关系模型上增加三维几何残差、多视图聚合及实验工具。上游基线为 `197ac47d645f106e8beb79e49a3f62b91fcbe91f`；原作者 README 保留为 [README_UPSTREAM.md](README_UPSTREAM.md)。

## 当前实现

- RGB 和既有 IGGT 实例 ROI 进入原 RelateAnything；17 维 AABB 几何通过 MLP 以 `g = g2d + eta * MLP(g3d)` 融合，eta 初值 0.01。
- 同一有向全局实例对的跨视图 logits 取均值，保留证据帧。
- A：发布权重；B：原二维模型微调；C：二维模型加最小三维分支微调。固定多场景实验 B/C 均为 1600 步。
- 后续复用已训练的主体/客体文本投影解码 20 类物体，评估完整语义三元组；没有增加物体分类网络或重训。

**这是既有预测实例子图上的适配实验，保留历史 GT 辅助筛选偏差；不是完整 RGB 到场景图的独立 SGDet 基准。**

## 最新已归档结果

32 个训练场景、10 个固定独立验证场景、4 个 MetaCam 外部诊断场景。以下是 2026-10-30 已完成实验的固定验证集结果；本次发布没有重新训练。

| 指标 | A 发布权重 | B 二维微调 | C 三维适配 |
| --- | ---: | ---: | ---: |
| 物体类别 Top-1 | 46/81 (56.8%) | 61/81 (75.3%) | 61/81 (75.3%) |
| 语义关系 Top-1（不含 same part） | 60/133 (45.1%) | 108/133 (81.2%) | 110/133 (82.7%) |
| 完整语义三元组 | 26/133 (19.5%) | 89/133 (66.9%) | 90/133 (67.7%) |
| 完整 GT 三元组事实去重 | 13/250 (5.2%) | 22/250 (8.8%) | 22/250 (8.8%) |

C 相对 B 的语义关系 micro 增加 1.50 个百分点；只有一个种子和小规模固定验证集，不能解释为稳定泛化优势。MetaCam 中用户确认标注与辅助草稿分开报告。

详细说明：[多场景结果](docs/adapt3d/multiscene-results.md)、[物体与三元组结果](docs/adapt3d/objects-results.md)。首版 [README_3D.md](README_3D.md) 与其他设计/实验记录保留为历史材料，首页上述内容反映较新的结果。

## 目录导航

| 路径 | 内容 |
| --- | --- |
| `adapt3d/prepare.py`, `data.py` | RGB2SSG 缓存导出与视图加载 |
| `relsgg/model/geometry3d.py` | 17 维几何与残差 MLP |
| `adapt3d/run.py`, `fusion.py`, `evaluate.py` | 有限步训练、跨视图融合、评测与保存重载 |
| `adapt3d/multiscene.py` | 固定 32/10 场景划分及配对 A/B/C 对照 |
| `adapt3d/objects*.py` | 物体类别解码与三元组评估 |
| `adapt3d/orientation*.py`, `upright*.py` | 图像方向诊断和同条件对照 |
| `viewer/`, `adapt3d/*export.py`, `publish_*` | 静态可视化源码与导出器 |
| `data/adapt3d/smoke/` | 首版训练/验证两个场景的原始索引 |
| `outputs/adapt3d/` | 固定划分、数据索引、逐场景预测、损失和数值结果 |
| `tests/adapt3d/`, `tests/test_orientation.py` | 适配、统计与方向处理测试 |
| `docs/adapt3d/` | 设计、实验协议与结果报告 |
| `docs/publication/` | 来源清单、哈希、Release 附件清单和发布验证 |

## 环境与基础权重

先按相邻 [RelateAnything 仓库](https://github.com/zhenl9340-prog/RelateAnything) 的说明创建环境、恢复关系模型权重。两库分别检出后共享依赖环境即可；运行三维代码时必须将当前三维仓库放到 `PYTHONPATH` 首位：

```bash
cd /path/to/RelateAnything_3D
source /path/to/RelateAnything/.venv/bin/activate
export PYTHONPATH="$PWD"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
```

`adapt3d` 保留为仓库内实验模块，因此从仓库根目录执行 `python -m adapt3d...`。`prepare.py` 额外依赖 h5py，可复用原 RGB2SSG 环境或在专用环境安装。

## 恢复数据、训练权重与网页

Release `snapshot-2026-11-12` 包含：7 份训练权重、固定实验实际读取的 RGB / mask 缓存，以及完整静态网页快照。精确清单和恢复目录见 [DATA_AND_RECOVERY.md](docs/DATA_AND_RECOVERY.md)。

```bash
gh release download snapshot-2026-11-12 --repo zhenl9340-prog/RelateAnything_3D --dir downloads
(cd downloads && sha256sum -c SHA256SUMS)
# 在本三维仓库根目录恢复相对路径：
cat downloads/adapt3d-trained-weights.tar.zst.part-* | zstd -dc --long=29 | tar -xf -
tar -xzf downloads/adapt3d-viewer-snapshot.tar.gz
# 输入包从 SSG 父目录布局开始，按恢复文档解压。
```

仅查看既有结果不需要 GPU：

```bash
python -m http.server 18787 --bind 127.0.0.1 \
  --directory outputs/adapt3d/comparison-20261029-01/web
```

打开 `http://127.0.0.1:18787/objects/` 查看物体/三元组，`/multiscene/` 查看多场景关系对照，`/upright/` 查看旧的单场景对照。网页只读取快照，不启动训练。

## 最小训练入口

在原 NFS 布局或按恢复文档还原数据后：

```bash
nvidia-smi
# 将 0 改为当前空闲设备；输出目录必须是新的。
CUDA_VISIBLE_DEVICES=0 python -m adapt3d.run \
  --upstream /path/to/RelateAnything \
  --train data/adapt3d/smoke/0cac7580-8d6f-2d13-8c9d-d45247b5244b.json \
  --validation data/adapt3d/smoke/0ad2d386-79e2-2212-9b40-43d081db442a.json \
  --output outputs/adapt3d/new-smoke --mode 3d \
  --steps 160 --eval-every 40 --max-seconds 600
```

改为 `--mode 2d` 可运行同入口的二维对照。数据 manifest 中的 `source_prediction` 是原机器绝对路径；迁移时使用恢复文档中的新 manifest 副本，不修改历史冻结清单。批量 `run_*.sh` 和 `publish_*` 含原实验路径/GPU，作为记录保留，重跑前必须按当前环境调整；不应直接覆盖已归档结果。

## 验证与限制

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD" python -m pytest tests/ -q
node --test viewer/core.test.mjs viewer/objects-core.test.mjs
```

本次测试记录见 [VALIDATION.md](docs/publication/VALIDATION.md)。结果报告记载的真实训练/重载验收属于对应历史实验。本次不重复 GPU 训练，也不声称重新测得表中指标。

Release 输入是固定实验用到的缓存子集，未包含完整 RGB2SSG 重建过程、全量 3RScan 原始数据、完整 HDF5 数据集或所有历史候选场景的 RGB。重新选取全量划分需另备这些上游数据。

保留原 [许可证](LICENSE)、[第三方声明](THIRD_PARTY_NOTICES.md) 和 [引用](CITATION.cff)。文件来源和整理边界见 [发布快照说明](docs/publication/README.md)。

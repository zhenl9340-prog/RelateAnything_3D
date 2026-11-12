# 数据、模型和实验恢复

## Git 与 Release 的分工

| 内容 | 保存位置 |
| --- | --- |
| 模型/适配源码、原许可证、测试、查看器源码 | Git |
| smoke / 32+10+4 场景 manifest、冻结划分、预测图、汇总指标、损失 JSONL | Git 的 `data/` 与 `outputs/adapt3d/` |
| 313 个公开候选场景索引 | `outputs/adapt3d/public-all-20261030/`；RGB 仅打包实际固定实验子集 |
| 首版 smoke、单场景 B/C、upright B/C、多场景 B/C：共 7 个 `adapted.pt` | Release `adapt3d-trained-weights.tar.zst.part-*` |
| 固定实验使用的 `images.npy`，必要 `instance_masks.npy` 与来源说明 | Release `adapt3d-reproduction-inputs.tar.gz` |
| 可直接浏览的完整网页、图像、采样点云、预测数据 | Release `adapt3d-viewer-snapshot.tar.gz` |
| 原发布模型及文本资源 | 相邻 RelateAnything 仓库的 Release |

每个压缩包的 SHA256、内部成员路径和体积见 `docs/publication/release-manifest.json`。不通过 Git LFS 保存这些附件；下载需要访问私有仓库的 GitHub 身份。

## 原目录布局恢复

固定实验的清单使用原绝对路径，并保存文件哈希。完整按原实验路径复核时，使用相同布局最可靠：

```text
/mnt/nfs_a/lingzhen/SSG/
  RelateAnything/       # 二维仓库 + checkpoints/
  RelateAnything_3D/    # 三维仓库 + 已恢复的 outputs/
  RGB2SSG/outputs/...   # 本次实际使用的输入缓存子集
```

1. 检出两份代码，分别恢复二维基础权重和三维训练权重。
2. 输入包成员以 `RGB2SSG/` 或 `RelateAnything_3D/` 开头，从 SSG 父目录解压：

```bash
tar -xzf /path/to/adapt3d-reproduction-inputs.tar.gz \
  -C /mnt/nfs_a/lingzhen/SSG
```

3. 网页包和三维权重包从三维仓库根目录解压。核对 SHA256 后使用已有 manifest，不重新生成或改变哈希。

在已有原数据盘上无需解压输入包覆盖现有文件；这是用于新位置恢复的备份。

## 任意目录上的 smoke 复现

若数据解压到 `/data/ssg`，则目录仍为 `/data/ssg/RGB2SSG/...` 和 `/data/ssg/RelateAnything_3D/...`。为 smoke 创建新的 manifest 副本，替换输入路径，保留原历史文件：

```bash
python - <<'PY'
import json
from pathlib import Path
old = '/mnt/nfs_a/lingzhen/SSG'
new = '/data/ssg'  # 改为实际解压目录
out = Path('data/adapt3d/local-smoke')
out.mkdir(parents=True, exist_ok=False)
for path in Path('data/adapt3d/smoke').glob('*.json'):
    scene = json.loads(path.read_text())
    if 'source_prediction' not in scene:
        continue
    scene['source_prediction'] = new + scene['source_prediction'][len(old):]
    assert (Path(scene['source_prediction']) / 'images.npy').is_file()
    (out / path.name).write_text(json.dumps(scene, indent=2))
PY
```

将首页 `--train` / `--validation` 改为 `local-smoke` 内文件，并通过 `--upstream` 指向当前二维仓库。该步骤产生新实验配置，不能声称与原文件哈希相同。

## 多场景重新运行

`outputs/adapt3d/multiscene-20261030-01/plan.json` 固定 32/10/4 场景、房间映射、seed 2021 和 1600 步预算。原历史结果目录必须保留；为新实验准备新的输出目录与划分副本。

`adapt3d.run` 支持多个 `--train` / `--validation` 文件，可以直接使用已冻结的清单运行新的 B/C 配对实验。`multiscene.py`、`objects_run.py` 和历史 shell 脚本的 ROOT/输出目录仍是原服务器布局；修改到新路径时需要同步生成新的 provenance 与哈希，而不能只替换字符串后沿用旧哈希验收。

重新执行 `multiscene prepare` 还需要 RGB2SSG comparison20 的 HDF5、train/validation/test splits 与 `3DSSG-training/upstream/files/3RScan.json`；这些全量准备输入未打包。已冻结的选中 manifest 和原结果足够查看本次比较及通过通用训练器复现选中场景。

MetaCam 标签包含用户确认关系与辅助草稿，来源状态在 manifest/annotation 与结果中保留，不能当作全部人工核验的正式基准。训练权重使用 `torch.load(..., weights_only=False)` 的既有恢复路径，只应加载本 Release 校验后的可信文件。

## 分卷权重包

7 份权重以 zstd 长窗口无损压缩，拆为 6 个按 `part-001` 至 `part-006` 排序的分卷。先用 SHA256SUMS 校验所有分卷，再从三维仓库根目录恢复（需要系统安装 zstd，解压约需 512 MiB 窗口内存）：

```bash
cat downloads/adapt3d-trained-weights.tar.zst.part-* | zstd -dc --long=29 | tar -xf -
```

合并压缩包整体 SHA256 和 7 个恢复文件各自的 SHA256 也保存在 release-manifest.json。发布前已实际解压并逐个核对所有原始检查点，字节完全一致。分卷只是传输方式，不改变模型格式、参数或加载流程。

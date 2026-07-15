# SHNF 远程训练包说明

## 内容
- `hnf/`：HNF 核心 + SHNF（Morphogen / SpatialHNF / 指标 / Dataset）
- `train_shnf.py`：训练入口（自动写 `outputs/.../train.log` + `history.json` + `last.pt`）
- `requirements.txt`：依赖
- `data/ShapeNet55-34/`：完整点云与划分（约 10G）
- `scripts/`：可选下载脚本

## 解压
```bash
tar -xzf SHNF_train_bundle.tar.gz
cd SHNF
```

## 环境
```bash
pip install -r requirements.txt
# 至少需要: torch numpy tqdm
```

## 全量训练（GPU）
```bash
python train_shnf.py \
  --device cuda \
  --data-root data/ShapeNet55-34 \
  --output-dir outputs/shnf_phaseA \
  --epochs 20 \
  --batch-size 8 \
  --n-complete 512 \
  --dim 64 \
  --max-train 0 \
  --max-val 0 \
  --num-workers 4
```

`--max-train 0` / `--max-val 0` = 使用全部 train/test。

## 日志位置
- `outputs/shnf_phaseA/train.log` —— 文本日志（参数、每 epoch 指标、checkpoint）
- `outputs/shnf_phaseA/history.json` —— JSON 指标历史
- `outputs/shnf_phaseA/last.pt` —— 最新权重

也可额外：
```bash
python train_shnf.py ... 2>&1 | tee -a outputs/shnf_phaseA/console.log
```

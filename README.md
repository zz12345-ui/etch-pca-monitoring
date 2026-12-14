# Etch PCA 异常监控

本仓库提供《工艺数据的 PCA 异常监控分析报告》附录 A 中的 Python 源代码。脚本使用正常样本拟合标准化器和 PCA 模型，在正常标定集上计算 T² 与 Q 的 99% 阈值，并评估正常测试样本和异常样本的报警结果。

## 运行环境

- Python 3.10 或更高版本
- NumPy
- pandas
- scikit-learn

安装依赖：

```bash
python -m pip install -r requirements.txt
```

## 使用方法

将包含工艺数据的 `Etch.csv` 放在仓库根目录，然后运行：

```bash
python etch_pca_monitoring.py
```

脚本以 `Y > 400` 定义异常样本，执行 60%、20%、20% 的正常样本切分，并将以下指标以 JSON 格式输出到终端：

- 保留的主成分数
- 累计解释方差
- T² 的 99% 阈值
- Q 的 99% 阈值
- 误报率 FAR
- 故障检出率 FDR

## 数据说明

原始 `Etch.csv` 未包含在本仓库中。输入数据需包含 `Y` 与 `EQP_ID` 字段，并提供脚本中选择的工艺参数字段。`Etch.csv` 应仅由有权使用该数据的人员准备。

# GEFCom2014 电价预测与策略回测

基于 [GEFCom2014](https://www.sciencedirect.com/journal/international-journal-of-forecasting/special-issue/9P7JB0ZSF0X)
价格赛道数据，构建的完整 walk-forward 回测框架。项目完成从小时电价预测 → 交易/采购信号 → 策略回测 → 指标评价的全流程闭环。

## 项目动机

- 构建端到端的 **预测 → 信号 → 回测 → 评价** 闭环。
- 练习严格的 **时间序列 walk-forward 验证**，杜绝数据泄漏。
- 使用分位数回归输出概率预测（q10 / q50 / q90）。
- 同时评估点预测精度和策略交易表现。

## 数据说明

- **来源**：GEFCom2014 价格赛道 Task 15（小时级节点边际电价）。
- **目标变量**：`Zonal Price` — 区域每小时电价。
- **外生输入**：`Forecasted Total Load`（系统总负荷预测）、`Forecasted Zonal Load`（区域负荷预测），目标日当天可用。
- **时间范围**：2011-01-01 至 2013-12-17（小时级）。
- **文件**：`gefcom_dataset.csv`（置于仓库根目录）。

## 项目结构

```
.
├── gefcom_dataset.csv              # 小时级电价与负荷数据
├── run_gefcom_project.py           # 命令行入口
└── gefcom_price_project/           # Python 包
    ├── config.py                   # 集中配置管理
    ├── data_loader.py              # 读取、校验、清洗原始 CSV
    ├── features.py                 # 日前特征工程（防泄漏）
    ├── models.py                   # 分位数梯度提升模型（scikit-learn）
    ├── forecast.py                 # 单日预测编排
    ├── strategy.py                 # 预测 → 交易信号规则
    ├── backtest.py                 # Walk-forward 扩展窗口回测
    ├── metrics.py                  # 预测指标与策略指标
    └── run_experiment.py           # 命令行参数解析与实验运行
```

## 核心设计决策

### 日前、零泄漏特征工程

任务是预测目标日全部 24 个小时的电价。只允许使用目标日**之前**的信息。所有基于价格的特征从 `lag_24` 起步，滚动统计量基于 `price.shift(24)` 计算，确保目标日的真实价格不会泄漏到特征中。

### 分位数预测

相比单一的点预测，模型输出三个分位数：

| 分位数 | 含义 |
|--------|------|
| **q10** | 偏低价格估计（激进策略 / 低价采购参考） |
| **q50** | 中位数 — 作为默认点预测 |
| **q90** | 偏高价格估计（保守策略 / 风险管理） |

使用 Pinball Loss 评价概率预测校准度；后处理强制单调性（q10 ≤ q50 ≤ q90）。

### 交易策略

简单的阈值规则将预测转为逐小时信号：

```
参考价 = 昨天同一小时的真实价格
如果 预测价 > 参考价 × (1 + 阈值):
    signal = 1   （买入 / 采购）
否则:
    signal = 0   （观望）
```

交易成本以固定基点（bps）计费。收益采用加法累加而非复利——每小时电力交易是独立头寸，而非连续滚仓的投资组合。

### Walk-Forward 回测

回测采用**扩展窗口**：对每个目标日 *d*，模型使用 *d* 之前全部数据训练，预测 *d* 的 24 个小时价格，记录预测值和策略损益，然后将 *d* 的真实价格纳入训练集，进入下一天。这模拟了真实部署场景。

## 快速开始

```bash
# 安装依赖
pip install pandas numpy scikit-learn

# 单日预测（Task 15 目标日期）
python run_gefcom_project.py --mode forecast --target-date 2013-12-17

# Walk-forward 回测（最近 30 天）
python run_gefcom_project.py --mode backtest --backtest-days 30
```

### 主要命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--mode` | `backtest` | `forecast`（单日预测）或 `backtest`（滚动回测） |
| `--target-date` | `2013-12-17` | 单日预测的目标日期 |
| `--backtest-days` | `30` | 回测窗口天数 |
| `--strategy-quantile` | `q50` | 用于交易信号的分位数（`q10`/`q50`/`q90`） |
| `--threshold` | `0.01` | 触发交易的最小预测涨幅 |
| `--cost-bps` | `5.0` | 交易成本（基点） |

## 评价指标

**预测质量**：MAE、RMSE、MAPE、方向准确率、Pinball Loss（按分位数）。

**策略表现**：累计收益、年化 Sharpe 比率、最大回撤、胜率、交易次数、平均交易收益、平均信号暴露率。

## 参考文献

- Hong, T., Pinson, P., & Fan, S. (2014). Global Energy Forecasting
  Competition 2014. *International Journal of Forecasting*, 30(2).
- GEFCom2014 数据: [doi:10.1016/j.ijforecast.2013.07.005](https://doi.org/10.1016/j.ijforecast.2013.07.005)

## 许可

本项目仅用于学习和研究目的。

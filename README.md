# Sanitized Hybrid Forecasting Demo

## 项目概览

这是一个可公开展示的合成数据 forecasting demo。项目用一个小型、可运行的
pipeline 展示连续时间状态转移模型、回归 inflow 预测、混合 forecast、评估、
notebook、Docker、PySpark 和 PostgreSQL ingestion 的基本工程结构。

这个仓库受一个私有 COMP9900 forecasting 项目的高层思路启发，但不是原项目、
不是原提交、也不复现原始业务数据或交付物。

## 这个 demo 展示什么

- 确定性 synthetic CTMC path generation；
- CTMC transition-rate estimation；
- generator matrix `Q` 构造；
- finite-horizon transition probabilities；
- NumPy ridge regression inflow model；
- CTMC existing population + regression inflow 的 hybrid forecast；
- synthetic holdout evaluation；
- 可选 PySpark ingestion：把 synthetic CSV 写入 PostgreSQL。

## 故意排除的内容

- 真实 UNSW 数据；
- client / UPP 数据；
- student records 或 enrolment records；
- 私有 CSV / Excel 文件；
- 原始报告、notebook、截图、图表和输出；
- assignment brief、team notes、client communications；
- 私有 schema、字段名和 preprocessing 规则；
- API keys、`.env`、credentials；
- 任何可被当作原 COMP9900 submission 的内容。

## 合成数据

提交到仓库里的数据由 `src/theta_fcst/generate_synthetic_data.py` 生成。

`data/synthetic_events.csv`:

| Column | 说明 |
| --- | --- |
| `entity_id` | 合成实体 ID。 |
| `segment` | 虚构分组：`alpha`、`beta`、`gamma`。 |
| `entity_start_period` | 该实体进入系统的 period。 |
| `period_index` | 整数 period index。 |
| `period_label` | 展示标签，例如 `p00`。 |
| `period_duration` | 当前 period 的年化时长。 |
| `spell_index` | entity 在当前 period 内的 dwell spell 顺序。 |
| `from_state`, `to_state` | spell 的起点状态和终点状态。 |
| `dwell_time` | 当前状态中的精确 exposure duration。 |
| `transition_observed` | spell 结束时是否发生真实状态跳转。 |
| `period_end` | 是否为该 entity-period 唯一的期末右删失记录。 |

`data/synthetic_features.csv`:

| Column | 说明 |
| --- | --- |
| `period_index` | 整数 period index。 |
| `period_label` | 展示标签，例如 `p00`。 |
| `period_duration` | 前半段为 `1/3` 年，后半段为 `1/2` 年。 |
| `segment` | 虚构分组。 |
| `segment_code` | regression 使用的分组编码。 |
| `season_sin`, `season_cos` | 合成 seasonality 特征。 |
| `external_signal` | 合成外部 demand signal。 |
| `planned_inflow` | 合成 planning feature。 |
| `actual_inflow` | 合成 regression target。 |

## 建模方法

### CTMC component

`src/theta_fcst/generate_synthetic_data.py` 按指数等待时间生成完整 CTMC path；
一个 period 内可以发生多次状态跳转，最后一个 spell 是期末右删失 exposure。
`src/theta_fcst/estimate_ctmc.py` 用精确跳转次数和 exposure 的 MLE
`q_ij = N_ij / T_i` 估计 generator matrix `Q`。对角元素设置为该行非对角
rate 的负和，使每一行总和为 0。

`Q` 通过 SciPy matrix exponential 转换成指定 duration 的 transition
probability matrix，并在计算前后验证 CTMC 和 stochastic matrix 约束。

选择 CTMC 的原因是：现实中的 reporting period 不一定长度一致。如果一个教学
日历从三学期制切换到两学期制，普通 discrete-time Markov chain 会默认每一步
长度相同，容易把 `Term -> Term` 和 `Semester -> Semester` 当成同一种时间跨度。
CTMC 把 transition rate 和 period duration 分开建模，因此可以用同一个
generator matrix `Q` 针对不同 horizon 计算 transition probability。这个 demo
用合成 period 表达这个思路，不使用真实 UNSW 数据或真实教学日历。

### Regression component

`src/theta_fcst/regression_model.py` 实现了一个小型 ridge regression。它只使用
合成 period、segment、seasonality、external signal 和 planning features 来预测
synthetic inflow。

### Hybrid forecast

`src/theta_fcst/hybrid_forecast.py` 使用目标 period 的 duration，把 existing
synthetic entities 和 period 开始时进入 `new` 状态的 regression-predicted
inflow 都推进到 period end，再汇总 segment-level active-count forecast。
实际 active count 也直接来自每个 entity 的 `period_end` 状态。

### PySpark / PostgreSQL ingestion

`src/theta_fcst/spark_database.py` 是一个可选 ingestion path。它用 PySpark JDBC
把 committed synthetic CSV 写入 PostgreSQL 的两个 demo tables：

- `synthetic_events`
- `synthetic_features`

它不是模型训练的必要步骤，也不包含 DB schema/migrations。

## 项目结构

```text
theta-fcst01/
├── README.md
├── pyproject.toml
├── uv.lock
├── Dockerfile
├── compose.yaml
├── .gitignore
├── data/
│   ├── synthetic_events.csv
│   └── synthetic_features.csv
├── notebooks/
│   └── demo.ipynb
├── src/
│   └── theta_fcst/
│       ├── generate_synthetic_data.py
│       ├── estimate_ctmc.py
│       ├── regression_model.py
│       ├── hybrid_forecast.py
│       ├── spark_database.py
│       ├── evaluate.py
│       └── utils.py
├── outputs/
│   └── .gitkeep
└── tests/
    ├── test_ctmc.py
    ├── test_forecast.py
    └── test_spark_database.py
```

## 环境安装

```bash
uv sync --group dev
```

## 生成合成数据

```bash
uv run python -m theta_fcst.generate_synthetic_data
```

## 估计 CTMC transition dynamics

```bash
uv run python -m theta_fcst.estimate_ctmc --output outputs/ctmc_generator.csv
```

## 训练 regression inflow model

```bash
uv run python -m theta_fcst.regression_model --forecast-period 10 --output outputs/regression_inflow.csv
```

Hybrid forecast step 内部也会重新训练同一个 regression model，只使用 forecast
period 之前的 synthetic rows。

## 运行 hybrid forecast

```bash
uv run python -m theta_fcst.hybrid_forecast --forecast-period 10 --output outputs/hybrid_forecast.csv
```

## 运行 evaluation、tests 和 type check

```bash
uv run python -m theta_fcst.evaluate --forecast-period 10 --output outputs/metrics.csv
uv run pytest
uv run pyright
```

## PySpark + PostgreSQL

Docker Compose 会启动一个 PostgreSQL service 和一个 app service。app service
运行 PySpark loader，把 synthetic CSV 写入 PostgreSQL。

```bash
docker compose up --build app
```

本地等价命令：

```bash
DB_HOST=localhost DB_PORT=5432 DB_NAME=theta_fcst DB_USER=theta DB_PASSWORD=theta \
POSTGRES_JDBC_JAR=/path/to/postgresql.jar \
uv run python -m theta_fcst.spark_database
```

## Notebook

```bash
uv run python -m ipykernel install --user --name theta-fcst01 --display-name "theta-fcst01"
```

打开 `notebooks/demo.ipynb`，选择 `theta-fcst01` kernel。Notebook 不提交执行输出，
避免 public repo 出现不必要的 generated result noise。

## Data and privacy note

- This repository uses synthetic data only.
- It does not contain UNSW data, client data, student records, enrolment records,
  private project files, API keys, credentials, original reports, or outputs
  derived from private data.
- It demonstrates a public workflow; it does not reproduce the private COMP9900
  project.

## Academic integrity note

- This is not the original COMP9900 submission.
- It excludes assignment-specific materials and private team/client content.

## Limitations

- 所有 states、segments 和 counts 都是虚构的；
- regression model 故意保持小型、可读；
- CTMC estimator 是 demo implementation，不是 production calibration system；
- synthetic metrics 不能用于声明真实业务 performance；
- PySpark/PostgreSQL 只是 ingestion path，不代表完整 production data platform。

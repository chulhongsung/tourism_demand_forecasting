# tourism_demand_forecasting

TFC III(관광 예측 대회) 홍콩 방문객 일별 입경 수 예측 프로젝트입니다.

## 데이터

`data/pre-training_data.xlsx`에는 2023-01-01부터 2026-11-29까지의 일별 홍콩 방문객 입경 수가 들어 있습니다.

- 관리소 10곳 × 여행객 구분 2개(Mainland / Other) = 시계열 20개
- 관리소: Airport, Express Rail Link West Kowloon, Lo Wu, Lok Ma Chau Spur Line, Shenzhen Bay, Hong Kong-Zhuhai-Macao Bridge, Heung Yuen Wai, Man Kam To, Macao Ferry Terminal, China Ferry Terminal
- 합계 열은 없습니다.
- 관리소마다 시작일이 다릅니다. 가장 늦은 Lo Wu와 Heung Yuen Wai는 2023-02-06부터 값이 있습니다.
- Man Kam To에는 0인 날이 66~68일 있습니다. 대부분 폐쇄일입니다.

## 구성

| 경로 | 내용 |
|---|---|
| `tfc/data.py` | 엑셀을 읽어 시계열 20개짜리 일별 표로 변환 |
| `tfc/calendar.py` | 본토 공휴일·연휴(조정 근무일 포함), 홍콩 공휴일, 춘절 기준 달력 피처 |
| `tfc/features.py` | (시계열, 예측 시점, 예측일차) 단위의 학습 패널. 시차 피처와 예측 대상일의 달력 피처 |
| `scripts/eda.py` | 탐색 그림과 요약표 → `reports/figures/`, `reports/eda_*` |
| `scripts/validate_xgb.py` | XGBoost 롤링 검증 → `reports/validation_*` |
| `scripts/validate_hypertree.py` | Hyper-Tree-AR 롤링 검증 → `reports/validation_predictions_hypertree.csv` |
| `scripts/compare_hypertree.py` | XGBoost와 Hyper-Tree-AR 비교 → `reports/compare_hypertree_*` |
| `reports/research_summary.md` | 이전 대회·문헌 조사 요약과 모델링 우선순위 |

## 실행

```bash
pip install -r requirements.txt
```

```bash
python -m scripts.eda
```

```bash
python -m scripts.validate_xgb
```

`validate_xgb`의 주요 옵션은 다음과 같습니다.

- `--folds`: 예측 시점 수 (기본 52)
- `--last-origin`: 마지막 예측 시점 (기본 2026-11-14)
- `--retrain-every`: 몇 시점마다 다시 학습할지 (기본 4)
- `--train-start`: 이 날짜 이전 학습 데이터 제외
- `--tag`: 출력 파일 이름 뒤에 붙일 접미사

4코어 CPU 기준 약 6분이 걸립니다.

Hyper-Tree-AR 비교는 `validate_xgb`를 먼저 실행한 뒤 아래 순서로 실행합니다. `validate_hypertree`는 약 7분이 걸립니다.

```bash
python -m scripts.validate_hypertree
```

```bash
python -m scripts.compare_hypertree
```

## 모델

시계열 20개를 하나로 학습하는 global XGBoost입니다.

- **타깃**: `log1p(y)`에서 "같은 요일 최근 4주 중앙값"을 뺀 값입니다. 트리는 수준 자체보다 기준선에서 벗어난 정도(연휴, 추세 변화)를 학습합니다.
- **피처**: 최근 14일 시차, 28일 수준·변동성, 예측 대상일의 달력 정보(본토 연휴 위치·길이, 홍콩 공휴일, 춘절까지 남은 날짜 등), 예측일차, 시계열 ID
- **손실**: 절대오차(`reg:absoluteerror`). MASE는 중앙값 예측이 유리하기 때문입니다.
- **폐쇄일 처리**: 평소 통행이 있는 시계열에서 0이 나온 날(태풍 등 폐쇄)은 학습에서 뺍니다. 평가에는 그대로 포함됩니다.

## 검증 방식

대회 라운드를 흉내 낸 롤링 검증입니다.

- 예측 시점 T: 2025-11-22부터 2026-11-14까지 매주, 모두 52개
- T까지의 데이터로 학습하고 T+1 ~ T+15일을 예측합니다. 채점은 대회처럼 첫날을 빼고 **2~15일차**로 합니다.
- 4시점(4주)마다 다시 학습합니다.
- MASE는 (시점, 시계열)마다 14일 평균 절대오차를 T까지의 in-sample naive MAE로 나눈 뒤 평균합니다.
  - 대회 규칙에 계절 시차가 정해져 있지 않아서 1일 naive와 7일 naive 기준을 모두 계산합니다.

## 결과 (52개 시점 × 20개 시계열, 2~15일차)

| 모델 | MASE (7일 naive) | MASE (1일 naive) | MAE | WAPE |
|---|---|---|---|---|
| **XGBoost** | **0.697** | **0.902** | **818** | **11.3%** |
| 같은 요일 4주 중앙값 | 1.145 | 1.523 | 1,515 | 21.0% |
| Seasonal naive (7일) | 1.263 | 1.659 | 1,690 | 23.4% |

- **기준 모델 대비**: XGBoost는 seasonal naive보다 MASE가 45% 낮습니다. 52개 시점 모두에서 seasonal naive보다 좋았고, 4주 중앙값보다는 51개 시점에서 좋았습니다.
- **시계열별**: 20개 모두 seasonal naive보다 29~61% 낮습니다.
  - 가장 잘 맞는 시계열: China Ferry Terminal · Mainland(0.36), HZMB · Mainland(0.48), Lo Wu · Mainland(0.49)
  - 가장 어려운 시계열: XRL West Kowloon · Other(1.16), Heung Yuen Wai · Other(1.15)
- **연휴·공휴일**: 예측 대상일이 연휴·공휴일이면 오차가 커집니다. 평상일은 0.647, 연휴·공휴일은 1.094입니다. 여기서 연휴는 본토 3일 이상 연휴와 홍콩 공휴일이며, 채점 대상일의 11%입니다.
- **예측일차**: 예측일이 멀어질수록 오차가 커집니다. 2~5일차는 0.56~0.61, 13~15일차는 0.78~0.89입니다. 예측 시점이 모두 토요일이라 6~8일차와 13~15일차가 금~일요일에 해당하며, 이 주말 날짜들의 오차가 큽니다.
- **시점별**: MASE 범위는 0.40~1.21이고 중앙값은 0.66입니다. 오차가 가장 큰 시점은 2025-12-20(성탄·연말), 2026-09-26 ~ 10-17(중추절·국경절 전후)입니다.
- **학습 시작 시점**: 학습 시작을 2023-05나 2024-01로 늦춰도 결과는 거의 같습니다(0.693, 0.693).

시계열별·시점별·예측일차별 상세 결과는 `reports/validation_output.txt`에 있습니다.

## 비교: Hyper-Tree-AR

[Hyper-Trees](https://github.com/StatMixedML/Hyper-Trees)(`hypertrees-forecasting` 0.2.0)는 LightGBM이 AR 모형의 계수를 피처의 함수로 학습하고, 그 AR 모형이 재귀적으로 예측값을 만드는 방식입니다.

**설정**
- 모형: `log1p(y)`에 AR(56)
- 계수를 정하는 피처: 시계열 ID와 예측 대상일의 달력(본토 연휴, 홍콩 공휴일, 요일 등). 20개 시계열을 하나의 모델로 학습합니다.
- 중심화: 각 시계열을 학습 직전 56일의 평균 log 수준으로 중심화했고, `linear_tree`는 껐습니다.
  - 저장소 기본 설정(`linear_tree` 켬, log 수준 그대로)으로는 15일 재귀 예측에서 계수 오차가 쌓여 예측이 발산했습니다.
- 폐쇄일: 입력 이력에서는 1주 전 값으로 바꿨습니다. 평가에는 그대로 포함됩니다.
- 검증: XGBoost와 같습니다(52개 시점, 4주마다 재학습, 2~15일차 채점).

| 모델 | MASE (7일 naive) | MASE (1일 naive) | WAPE | 평상일 | 연휴·공휴일 | XGBoost보다 나은 시점 |
|---|---|---|---|---|---|---|
| **XGBoost** | **0.697** | **0.902** | **11.3%** | **0.647** | **1.094** | – |
| 평균: XGBoost + Hyper-Tree | 0.746 | 0.965 | 12.3% | 0.681 | 1.250 | 16/52 |
| Hyper-Tree-AR(56) | 0.893 | 1.157 | 15.3% | 0.801 | 1.616 | 5/52 |

- **결론**: XGBoost가 더 좋습니다. Hyper-Tree-AR은 20개 시계열 모두에서 XGBoost보다 나쁘고, 둘을 평균해도 XGBoost 단독보다 나빠집니다.
- **평상일과 연휴**: Hyper-Tree는 평상일에 24%, 연휴·공휴일에 48% 나쁩니다. 채점 대상일의 89%가 평상일이라 전체 격차의 대부분은 평상일에서 나옵니다.
- **연휴에서 격차가 더 큰 이유**: Hyper-Tree-AR은 달력으로 AR 계수만 바꿀 수 있고, 연휴 효과를 직접 더하는 항(절편)이 없기 때문으로 보입니다.
- **AR 차수 p**: 52개 시점 중 9개로 골랐습니다. p=7은 1.32, 28은 1.02, 56은 0.87, 84는 0.86이었고, 112는 발산했습니다. 그래서 Hyper-Tree 결과는 약간 낙관적입니다.
- **라이선스**: Apache 2.0에 Commons Clause가 붙어 있어 판매 목적으로는 쓸 수 없습니다.

상세 결과는 `reports/compare_hypertree_output.txt`에 있습니다.

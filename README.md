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

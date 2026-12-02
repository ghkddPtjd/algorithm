# 트리 기반 앙상블 모델의 최적 분할점 탐색 알고리즘 비교

연속형·범주형 혼합 데이터를 대상으로 의사결정 나무의 최적 분할점(Split Point)을 탐색하는 세 가지 알고리즘(**XGBoost Exact Greedy**, **LightGBM Histogram**, **CatBoost Oblivious Tree**)의 실행 시간, 메모리 사용량, 예측 품질을 동일 조건에서 비교·분석한 고급알고리즘 개인프로젝트 저장소입니다.

---

## 📌 저장소 구성 및 읽는 법 (채점자 안내)

이 저장소는 수업 실습 템플릿(`lec-algorithm/algorithm-env`)을 기반으로 생성되었으며, **개인프로젝트 파일은 모두 `project/` 폴더 안에 독립적으로 정리**되어 있습니다.

| 경로 | 용도 | 개인프로젝트 평가 대상 |
| :--- | :--- | :---: |
| **`project/`** | **최종 개인프로젝트 코드, 패키지 목록, 실험 결과(CSV·그래프)** | **O (핵심 확인 대상)** |
| `homework1/` | 과제 1(정렬 알고리즘 비교) 제출용 코드 보관 | X |
| `.devcontainer/`, `Dockerfile`, `compose.yml` | GitHub Codespaces / Docker 실습 환경 설정 | 참고용 |

### 추천 확인 순서
1. `project/src/dataset.py` : 시드 고정 테스트 데이터(연속형 배가 실험, 범주형 편향 실험) 생성 로직 확인
2. `project/src/benchmark.py` : 세 모델 통제 하이퍼파라미터, 반복 시간 측정, 격리 서브프로세스 기반 RSS 메모리 측정 로직 확인
3. `project/src/plot_results.py` : 실측 CSV 기반 보고서용 그래프 생성 코드 확인
4. `project/results/` : 본 실험 실행 결과 원본 CSV 및 시각화 그래프(PNG 4종) 확인
5. 아래 **실행 및 재현 방법**에 따라 `project/` 디렉터리에서 직접 재현

---

## 1. 비교 알고리즘 및 통제 조건

| 알고리즘 | 라이브러리 / 핵심 옵션 | 분할점 탐색 방식 |
| :--- | :--- | :--- |
| **XGBoost** | `xgboost` (`tree_method="exact"`) | 모든 특성과 후보 분할점을 전수 탐색하는 Exact Greedy 방식 |
| **LightGBM** | `lightgbm` (`max_bin=255`, `num_leaves=64`) | 연속형 변수를 구간(Bin)으로 이산화한 뒤 히스토그램 단위로 탐색 |
| **CatBoost** | `catboost` (`depth=6`, `cat_features`) | 같은 깊이의 모든 노드에 동일 기준을 적용하는 대칭 트리(Oblivious Tree) 및 범주형 인코딩 |

* **공통 통제 조건:** `n_estimators=50`, `max_depth=6`, `learning_rate=0.1`, 단일 스레드(`n_jobs=1` / `thread_count=1`), 난수 시드 고정(`seed=42`)
* **입력 시나리오:**
  * `numeric_scaling`: 연속형 20개 변수, 훈련 행 수 배가 실험 ($N = 2,500 \rightarrow 5,000 \rightarrow 10,000 \rightarrow 20,000 \rightarrow 40,000 \rightarrow 80,000$)
  * `categorical_skewed`: 범주형 15개(카디널리티 20) + 연속형 5개 편향 데이터 ($N = 5,000 \rightarrow 10,000 \rightarrow 20,000 \rightarrow 40,000$)

---

## 2. 본인 작성 코드와 외부 라이브러리 구분

* **외부 라이브러리 사용 영역**
  * 트리 분할 탐색 및 학습 알고리즘 본체: `xgboost`, `lightgbm`, `catboost`
  * 합성 데이터 생성 보조, 원-핫 인코딩 및 평가지표(ROC-AUC, Accuracy): `scikit-learn`, `numpy`, `pandas`
  * 프로세스 RSS 메모리 모니터링: `psutil`
  * 그래프 시각화: `matplotlib`
* **본인 작성 코드 영역 (`project/src/`)**
  * `project/src/dataset.py`: 연속형 배가 실험 및 범주형 편향 실험용 시드 고정 데이터 생성 모듈
  * `project/src/benchmark.py`: 3개 모델 하이퍼파라미터 통제, 조건별 5회 반복 평균·표준편차 및 배가 비율($T(2N)/T(N)$) 산출, C++ 네이티브 메모리까지 포착하기 위한 격리 서브프로세스(`--mem-worker`) 기반 최대 RSS 증가량 측정 파이프라인
  * `project/src/plot_results.py`: `project/results/benchmark_summary.csv`를 읽어 보고서용 4종 그래프를 자동 생성하는 스크립트

---

## 3. 실행 및 재현 방법

GitHub Codespaces(`algorithm-env` 컨테이너) 또는 Python 3.10+ 환경에서 먼저 `project/` 디렉터리로 이동한 뒤 아래 순서대로 실행합니다.

### 1단계: `project/` 이동 및 패키지 설치
```bash
cd project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

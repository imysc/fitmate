# FitMate (핏메이트) — 자율형 퍼스널 헬스케어 AI 에이전트

> **프로젝트명**: AI 에이전트 핏메이트 만들기  
> **작성자**: 윤석천 (학번: `2022145053`)  
> **실기기 구현 환경**: Galaxy S24+ (`SM-S926N`, Exynos 2400) · Galaxy Watch 7 (`SM-L310`, Wear OS 5)

**FitMate(핏메이트)**는 서로 다른 앱에 파편화되어 있는 **운동(Fleek) · 식단(Pillyze) · 체성분(InBody) · 수면(Samsung Health)** 데이터를 하나의 서비스로 자동 통합하고, 직접 수집·학습한 초경량 워치 딥러닝 모델(`INT8 Multi-Task 1D-CNN`)과 모바일 비전/OCR/LLM을 결합해 **관찰(Sense) → 판단(Decide) → 외부 앱 실행(Act) → 검증(Verify) → 회고(Reflect)**까지 수행하는 개인 헬스케어 AI 에이전트입니다.

---

## 📎 최종 제출 산출물

| 산출물 | 파일 경로 | 설명 |
| :--- | :--- | :--- |
| **발표자료 (PDF, 17p)** | [`FitMate_Presentation.pdf`](./FitMate_Presentation.pdf) | 개발 동기 · 3-Tier 아키텍처 · 1D-CNN 학습/수집 UI · 4대 앱 동기화 · 실기기 화면 |
| **통합 시연 영상 (1분 52초)** | [`FitMate_Full_Demo.mp4`](./FitMate_Full_Demo.mp4) | 실제 헬스장 운동 코칭 · Fleek 자동 기입/복귀 · 33관절 복기 · 12종목 자율 수집 · Gemini 3.5 리포트 |
| **상세 개발 경과 보고서** | [`PROGRESS_REPORT.md`](./PROGRESS_REPORT.md) | 2026.12.13 ~ 12.16 일자별 고도화 및 실전 트러블슈팅 상세 기록 |
| **실측 도메인 적응 리포트** | [`backend/artifacts/real_gym_domain_adaptation_report.json`](./backend/artifacts/real_gym_domain_adaptation_report.json) | Galaxy Watch 7 52개 실측 CSV 기반 최신 정량 평가 결과 JSON |
| **OCR 자가 복구 벤치마크** | [`backend/artifacts/ocr_self_healing_benchmark.json`](./backend/artifacts/ocr_self_healing_benchmark.json) | 상용 앱 UI 구조 변이 20건 대상 자가 복구 정량 검증 (`0% → 100%`) |

---

## 1. 개발 동기 및 5단계 Closed-Loop 에이전트 구조

평소 몸을 관리할 때 **운동(Fleek) · 식단(Pillyze) · 체성분(InBody) · 수면(Samsung Health)**이 각각 별도 앱에 고립되어 있어, 수면 부족이나 식단 편중을 반영한 통합 판단이 어렵고 운동 중 세트마다 수기 입력해야 하는 마찰이 존재합니다. FitMate는 이를 해결하기 위해 다음 5단계 자율 루프를 실기기에서 완결합니다.

```text
[01 SENSE]  Watch 7 50Hz 6축 IMU·심박 + S24+ 33관절 Pose + 4대 앱 무개입 데이터 수집
     ↓
[02 DECIDE] Watch INT8 1D-CNN (0.09ms) + Fast Path 부상 방어 (65ms) + Gemini 3.5 심층 처방
     ↓
[03 ACT]    세트 종료 시 Fleek 자동 포그라운드 전환 → 현재 세트 KG·횟수 수정·완료 체크 → 자동 복귀
     ↓
[04 VERIFY] 픽셀 색상 체크박스 판별 + 무삭제 Canary 포커스 검증 + UI 변이 시 ML Kit OCR 자가 복구
     ↓
[05 REFLECT] 직전 세트 0.5x 관절 리플레이 + 매일 08:00 아침 자율 푸시 브리핑 + 근거 기반 AI 코치
```

---

## 2. 3-Tier 하이브리드 아키텍처 & 탑재 AI 모델 인벤토리

실시간 안전 방어(`<= 90ms`)는 네트워크 지연이 없는 온디바이스에서 처리하고, Exynos 2400 RAM 제약(LMK)을 피하면서 장문 종합 분석 품질을 높이기 위해 클라우드 하이브리드로 역할을 분리했습니다.

| 구분 | 탑재 위치 | 모델 / 엔진 | 실제 아티팩트 / 코드 | 역할 |
| :--- | :---: | :--- | :--- | :--- |
| **직접 학습 (Custom Trained)** | Galaxy Watch 7 | **`FitMate Multi-Task 1D-CNN` (INT8)** | [`fitmate_1d_cnn_int8.json`](./mobile_wear/wear_os_app/src/main/assets/fitmate_1d_cnn_int8.json) (`70.1 KB`)<br/>[`cnn_1d.py`](./backend/dl_models/cnn_1d.py) | 50Hz 6축 IMU 기반 5종목·3위험 동시 추론 (`0.089ms`, 순수 Kotlin 실행, PyTorch↔Kotlin 정합 `100%`) |
| **온디바이스 (Pretrained ①)** | Galaxy S24+ | **`MediaPipe Pose Landmarker Lite`** | [`pose_landmarker_lite.task`](./mobile_wear/android_app/src/main/assets/pose_landmarker_lite.task) (`5.5 MB`) | 30fps 실시간 전신 33관절 3D 추론 (무릎 Valgus·어깨 기울기·관절 리플레이) |
| **온디바이스 (Pretrained ②)** | Galaxy S24+ | **`ML Kit Text Recognition v2` (Korean OCR)** | [`FleekAccessibilityService.kt`](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/FleekAccessibilityService.kt) | 상용 앱 UI 구조 변이 시 OCR 자가 복구(`20/20`), Pillyze·InBody WebView 백그라운드 파싱 |
| **온디바이스 (Pretrained ③)** | Galaxy S24+ | **`On-Device Gemma-2B` (INT4 GPU)** | [`OnDeviceGemmaAgent.kt`](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/OnDeviceGemmaAgent.kt) | 세트 직후 Neuro-Symbolic 리플래닝 & 오프라인 리포트 폴백 (RAM 절약용 토글 지원) |
| **클라우드 하이브리드** | REST API | **`Gemini 3.5 Flash-Lite`** | [`GeminiReportClient.kt`](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/GeminiReportClient.kt)<br/>[`FitMateChatEngine.kt`](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/FitMateChatEngine.kt) | 4대 앱 JSON 통합 심층 코칭 리포트 & 근거 기반 AI 코치 (오프라인 시 Gemma-2B/규칙 자동 폴백) |

---

## 3. 직접 학습한 Multi-Task 1D-CNN 및 Sim-to-Real 도메인 적응 결과

### 3.1 아키텍처 & 경량화
- **입력**: `6 × 128` (`50Hz` 3축 가속도 + 3축 자이로, `2.56초` 슬라이딩 윈도우)
- **백본**: 3-Stage 1D-CNN (`6→24(k=7) → 48(k=5) → 64(k=3)`) + BatchNorm + ReLU + MaxPool + Global Average Pooling (**총 `16,912` 파라미터**)
- **Multi-Task 결합 손실**: `L = L_exercise (5-Class) + 0.8 · L_risk (3-Class: 정상/피로/위험)`
- **누수 방지 & 양자화**: Session-Disjoint 선분할(70/15/15) → Train-Only Z-score Scaler → BatchNorm Folding 대칭 INT8 양자화 → C++ 런타임 없는 순수 Kotlin 추론기 포팅

### 3.2 실제 헬스장 데이터 누적 수집 & 정량 성능 추이
Galaxy Watch 7 내부에 **5종목(`일상·스쿼트·벤치·데드·컬`) × 3위험(`정상·피로·위험`) 직접 라벨링 50Hz 수집 UI**를 탑재해 실제 헬스장에서 총 **52개 CSV (`1,655` 실측 윈도우)**를 수집했습니다.

| 단계 | 실측 데이터 (50Hz) | 전체 통합 윈도우 | 실측 단독 Test 5종목 | 실측 단독 Test 3위험 | 통합 Test 5종목 (Macro-F1) | 통합 Test 3위험 | Wear INT8 크기 / 지연 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (합성 단독)** | `0 CSV` | `750` | `8.27%` | `31.91%` | — | — | — |
| **1차 수집 (가슴·어깨)** | `26 CSV` (`774`) | `1,524` | `83.2%` | `64.1%` | `89.4%` | `76.8%` | `70.4 KB` / `0.12ms` |
| **2차 수집 (+등·데드)** | `41 CSV` (`1,316`) | `2,066` | `87.77%` | `68.62%` | `92.53%` (`93.67%`) | `80.52%` | `70.4 KB` / `0.086ms` |
| **3차 최신 (+컬·벤치·일상)** | **`52 CSV` (`1,655`)** | **`2,405`** | **`82.79%` (`N=244`)** | **`68.85%` (`F1 68.13%`)** | **`88.30%` (`90.14%`)** | **`78.55%`** | **`70.1 KB` / `0.089ms`** |

- **PyTorch ↔ Wear OS Kotlin INT8 정합률**: **`100.0%`** (`max_logit_diff = 1e-6`, 25샘플 전수 대조)
- **단독 모드 Rep 카운팅 정확도**: **`93.04%`** (`MAE 0.1309`, 3차 버터워스 저역통과 필터 적용)
- **핵심 Sim-to-Real 원인 규명**: Galaxy Watch 7 자이로 실제 샘플링 주기(`~100Hz`)와 모델 가정(`50Hz`)의 불일치로 초기 합성 모델이 `8.27%`로 붕괴함을 규명하고, 50Hz 선형 보간 정규화로 해결

---

## 4. 상용 4대 앱 무개입 동기화 메커니즘

*(공식 MCP 서버 프로토콜이 아닌 Android 네이티브 접근성·표준 API·파일 감시·온디바이스 OCR 도구로 실기기에서 직접 구현)*

| 앱 | 데이터 영역 | 동기화 메커니즘 | 핵심 구현 파일 |
| :--- | :--- | :--- | :--- |
| **① Fleek** | 세트 기록 · 전체 운동 | `AccessibilityService` + `takeScreenshot()` 픽셀 색상 체크박스 판별 + `initialText.length` 삭제 상한 & 무삭제 Canary 포커스 검증 + 체크 0.4초 후 FitMate 자동 복귀 + 단방향 12종목 자율 스크롤·스와이프 | [`FleekAccessibilityService.kt`](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/FleekAccessibilityService.kt) |
| **② Pillyze** | 식단 · 탄단지 · 나트륨 | 앱 열람 패시브 접근성 감지 + 이미지·차트 구간 `ML Kit` 한국어 OCR 백그라운드 보완 (`2,743kcal`, 탄/단/지/당류/나트륨 자동 추출) | [`FleekAccessibilityService.kt`](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/FleekAccessibilityService.kt)<br/>[`DietProfileRepository.kt`](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/DietProfileRepository.kt) |
| **③ InBody** | 장기 체성분 11회 추세 | **1순위** `/Download/InBody-*.csv` 시그니처 자동 감시(1초 일괄 임포트) · **2순위** 앱 열람 패시브+OCR · **3순위** `Health Connect` 표준 API | [`InBodyProfileRepository.kt`](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/InBodyProfileRepository.kt)<br/>[`InBodyTrendChartView.kt`](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/InBodyTrendChartView.kt) |
| **④ Samsung Health** | 수면 · 회복 (Readiness) | **1순위** `Health Connect` (`SleepSessionRecord`, `RestingHeartRate`) · **2순위** 삼성헬스 열람 패시브로 수면 점수 보완 → `0~100점` Readiness 산출 & 매일 `08:00` `AlarmManager` 아침 자율 브리핑 | [`RecoveryProfileRepository.kt`](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/RecoveryProfileRepository.kt)<br/>[`MorningBriefingScheduler.kt`](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/MorningBriefingScheduler.kt) |

---

## 5. 실전 헬스장 테스트 기반 주요 트러블슈팅

1. **덤벨 컬 세트당 6회 부상 경고 오탐 해결**: 단일 손목 IMU의 정상 전완 스윙(`100~140°`)을 손목 꺾임으로 오판하던 로직을 제거하고, 워치 `3연속 고신뢰(>=78%) × 폰 근떨림(>=1.8x)` 교차 검증 및 `12초` 쿨다운·세트당 최대 2회 제한으로 안정화
2. **워치 → 폰 `SET_START` 단방향 신호 누락 해결**: 대기 중 `50Hz` BLE RPC 전송으로 인한 GMS 큐 포화(`~15Hz` 한계)를 규명하고, 대기 `2Hz` / 세트 중 `5샘플 배치(10Hz RPC, 50Hz FFT 유지)`로 BLE 부하를 80% 절감 + 상시 [`FitMateWearableListenerService.kt`](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/FitMateWearableListenerService.kt) 등록
3. **Fleek 빈 칸 역점프 & 연쇄 오입력 해결**: 빈 칸에서 `←` 입력 시 직전 세트로 포커스가 역점프하는 Flutter 키패드 버그를 로그로 규명하고, `initialText.length` 삭제 상한 + 무삭제 첫 숫자 Canary 검증 + 상단 여백 unfocus 탭으로 완전 해결
4. **UI 구조 변이 자가 복구 (`0% → 100%`)**: 접근성 노드 ID/구조 변경 시 고정 좌표/ID 기반 자동화가 `0%`로 붕괴하는 문제를 `ML Kit` 온디바이스 OCR 공간 탐색으로 `20/20` 복구 검증

---

## 6. 레포지토리 디렉토리 구조

```text
fitmate/
├── README.md                                  # 프로젝트 종합 소개 (현재 문서)
├── FitMate_Presentation.pdf                   # 최종 발표자료 (17페이지)
├── FitMate_Full_Demo.mp4                      # 통합 시연 영상 (1분 52초, 모자이크 완료)
├── PROGRESS_REPORT.md                         # 상세 개발 경과 및 개선 히스토리
├── data/
│   ├── watch_real_raw/                        # 실제 헬스장 Galaxy Watch 7 50Hz 원시 CSV 52개
│   ├── watch_real_converted/                  # 50Hz 선형 보간 변환 윈도우 (1,655개)
│   ├── mm_fit/ & mm_fit_raw/                  # 합성·벤치마크 6축 IMU 데이터셋 (750개)
├── backend/
│   ├── dl_models/
│   │   ├── cnn_1d.py                          # FitMate1DCNN / QuantizedFitMate1DCNN / RepCounter
│   │   ├── train_eval.py                      # Session-Disjoint 학습·INT8 양자화·정량 평가
│   │   └── export_wear_weights.py             # Wear OS 순수 Kotlin INT8 JSON 익스포트 & 정합 검증
│   ├── data_pipeline/
│   │   ├── watch_data_importer.py             # ADB 실측 CSV 회수 → 50Hz 리샘플링 → 재학습 파이프라인
│   │   ├── dataset_loader.py & preprocessing.py
│   ├── signal_processing/                     # 128-pt FFT 근떨림 분석 · 제스처 FSM
│   ├── vision/                                # 33관절 자세 각도·Valgus 분석기
│   ├── agent/                                 # Fast Path(실시간 방어) & Slow Path(SOAP 리플래닝)
│   └── artifacts/                             # 학습된 INT8 .pt 모델 및 정량 벤치마크 JSON 리포트
└── mobile_wear/
    ├── android_app/                           # Galaxy S24+ 앱 (CameraX·MediaPipe·Accessibility·OCR·Gemini·Gemma-2B)
    │   └── src/main/java/com/fitmate/mobile/
    │       ├── MainActivity.kt                # 실시간 33관절 HUD · 카메라 ON/OFF · 워치 양방향 연동
    │       ├── FleekAccessibilityService.kt   # Fleek·Pillyze·InBody·삼성헬스 무개입 자동화 & OCR 복구
    │       ├── FastSlowPathOrchestrator.kt    # 실시간 Fast Path + Gemma-2B/규칙 Slow Path
    │       ├── DailyReportActivity.kt         # 4대 앱 통합 대시보드 · Gemini 3.5 심층 리포트 · AI 코치
    │       ├── GeminiReportClient.kt          # Gemini 3.5 Flash-Lite 심층 리포트 클라이언트
    │       ├── FitMateChatEngine.kt           # 4대 데이터 JSON 문맥 주입 근거 기반 AI 코치 엔진
    │       ├── InBodyProfileRepository.kt     # Download 폴더 InBody CSV 자동 감시·파싱 및 11회 추세 관리
    │       ├── DietProfileRepository.kt       # 필라이즈(Pillyze) 식단·탄단지·나트륨 저장소
    │       ├── RecoveryProfileRepository.kt   # Health Connect + 삼성헬스 수면·회복(Readiness) 엔진
    │       ├── MorningBriefingScheduler.kt    # 매일 08:00 AlarmManager 자율 브리핑 스케줄러
    │       ├── SetReplayActivity.kt           # 직전 세트 0.5x 관절 오버레이 영상 복기
    │       └── FitMateWearableListenerService.kt # Wear OS 백그라운드 BLE 양방향 수신
    └── wear_os_app/                           # Galaxy Watch 7 앱 (50Hz IMU · 순수 Kotlin INT8 1D-CNN · 데이터 수집기)
        └── src/main/java/com/fitmate/wear/
            ├── WearMainActivity.kt            # 워치 UI (실시간 분류 · 단독 세트 · 5종목×3위험 실데이터 수집)
            ├── ImuSensorStreamer.kt           # 50Hz IMU 수집 · BLE 배치 전송 · 3연속 위험 판정
            └── OnDevice1DCnnClassifier.kt     # 순수 Kotlin 대칭 INT8 Multi-Task 1D-CNN 추론기
```

---

## 7. 재현 및 실행 가이드

### 7.1 Python 딥러닝 학습 · INT8 양자화 · 정량 검증 재현
```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch numpy scipy pillow

# 1) 실측 52개 CSV 기반 Multi-Task 1D-CNN 재학습 및 Wear OS INT8 JSON 익스포트
python backend/data_pipeline/watch_data_importer.py --retrain

# 2) 전체 파이프라인 정량 검증 (모델 · Fast/Slow Path · OCR 자가 복구)
python run_full_pipeline_verification.py
```

### 7.2 Android / Wear OS 빌드 설정 (보안 키 분리)
`mobile_wear/local.properties.example`을 `mobile_wear/local.properties`로 복사한 뒤 본인 환경의 Android SDK 경로와 Gemini API 키를 입력합니다. (`local.properties`는 `.gitignore`에 의해 GitHub에 업로드되지 않습니다.)

```properties
sdk.dir=C:\\Path\\To\\Android\\Sdk
GEMINI_API_KEY=YOUR_GEMINI_API_KEY_HERE
```

```bash
cd mobile_wear
./gradlew :android_app:assembleDebug :wear_os_app:assembleDebug
```

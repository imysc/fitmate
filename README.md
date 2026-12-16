# FitMate (핏메이트) — 자율형 퍼스널 헬스케어 AI 에이전트

> **과제명**: AI 에이전트 핏메이트 만들기  
> **개발자**: 윤석천 (학번: `2022145053`)  
> **실기기 검증 환경**: Galaxy S24+ (`SM-S926N`, Exynos 2400) · Galaxy Watch 7 (`SM-L310`, Wear OS 5)  
> **핵심 키워드**: `On-Device Multi-Task 1D-CNN (INT8)` · `Sim-to-Real Domain Adaptation` · `33-Joint 3D Pose` · `Android Accessibility & OCR Self-Healing` · `3-Tier Hybrid AI Agent`

---

## 📎 제출 산출물 바로가기

- 📄 **[최종 발표자료 PDF (17페이지)](./FitMate_Presentation.pdf)** — 개발 동기 · 3-Tier 아키텍처 · 1D-CNN 학습 & 워치 수집 UI · 4대 앱 동기화 원리 · 실기기 화면
- 🎬 **[통합 시연 영상 MP4 (1분 52초)](./FitMate_Full_Demo.mp4)** — 실제 헬스장 33관절·심박·근떨림 코칭 → Fleek 자동 기입·복귀 → 관절 리플레이 → 12종목 수집·Gemini 3.5 리포트
- 📘 **[일자별 상세 개발 보고서 (PROGRESS_REPORT.md)](./PROGRESS_REPORT.md)** — 2026.12.13 ~ 12.16 구현 고도화·실측 데이터 수집·트러블슈팅 상세 타임라인
- 📊 **[도메인 적응 정량 평가 JSON](./backend/artifacts/real_gym_domain_adaptation_report.json)** — 실제 헬스장 52개 CSV (`1,655` 윈도우) 기반 Sim-to-Real 정량 평가 결과
- 🧪 **[OCR 자가 복구 벤치마크 JSON](./backend/artifacts/ocr_self_healing_benchmark.json)** — UI 구조 변이 20건 대상 자가 복구 검증 (`0% → 100%`, 팝업 10건 자동 해제)
- ✅ **[전체 파이프라인 검증 리포트 JSON](./backend/artifacts/full_pipeline_evaluation_report.json)** — Fast Path (`65.05ms`) · Slow Path (`Gemma-2B INT4`) 종단간 검증 리포트

---

## 1. 프로젝트 개요 및 개발 동기 (Why FitMate?)

### 1.1 실제 현장에서 출발한 문제의식
운동을 꾸준히 하며 몸을 체계적으로 관리하려면 **① 운동 기록(Fleek)**, **② 식단·영양(Pillyze)**, **③ 체성분 추세(InBody)**, **④ 수면·회복(Samsung Health)**의 4가지 축을 함께 봐야 합니다. 예를 들어 전날 34,000kg 이상의 고볼륨 상체 훈련을 소화했는데 그날 밤 수면이 4시간 30분에 불과했다면, 다음 날은 고중량 증량이 아니라 즉각적인 디로딩(Deloading)과 회복이 필요합니다.

하지만 실제 스마트폰 환경에는 다음과 같은 3가지 구조적 마찰이 존재합니다.

1. **4대 헬스케어 앱의 극심한 데이터 파편화**: 운동·식단·인바디·수면 데이터가 각기 다른 상용 앱에 고립되어 있고, 대부분 공식 외부 API를 제공하지 않아 **하나의 서비스에서 내 몸 전체를 통합 해석하고 처방받는 경험**이 불가능합니다.
2. **운동 중 수기 기록의 번거로움과 흐름 단절**: 고중량 세트를 마칠 때마다 스마트폰을 켜고 중량·횟수·완료 체크를 직접 입력해야 하므로 운동 집중력이 끊기고 기록 누락이 반복됩니다.
3. **실시간 부상·근피로 사각지대**: 기존 운동 앱은 사후 통계만 기록할 뿐, 고중량 수행 도중 발생하는 **무릎 내전(Valgus)**이나 **고주파 근떨림(8~15Hz Tremor)** 같은 위험 신호를 실시간으로 감지해 경고하지 못합니다.

### 1.2 "챗봇"이 아닌 "자율형 헬스케어 AI 에이전트"로의 설계 목표
본 프로젝트는 사용자가 수치를 일일이 복사·입력해 물어봐야만 답하는 수동형 챗봇이 아니라, **4개 앱의 데이터를 무개입으로 모으고, 직접 관찰하고, 외부 앱을 대신 조작하며, 다음 날 아침 먼저 보고하는 완전한 5단계 Closed-Loop AI 에이전트**를 실제 스마트폰(Galaxy S24+)과 스마트워치(Galaxy Watch 7) 위에서 완결하는 것을 목표로 개발했습니다.

```mermaid
flowchart LR
    S["01 SENSE<br/>실시간 멀티모달 감지<br/>(Watch 50Hz IMU·심박 + S24+ 33관절 + 4대 앱)"]
    D["02 DECIDE<br/>계층형 추론·판단<br/>(Watch INT8 CNN 0.09ms · Fast Path 65ms · Gemini 3.5)"]
    A["03 ACT<br/>상용 앱 자율 실행<br/>(Fleek 단일 세트 기입·체크 · 12종목 수집 · 자동 복귀)"]
    V["04 VERIFY<br/>자가 검증·복구<br/>(픽셀 체크박스 판별 · Canary 검증 · ML Kit OCR 복구)"]
    R["05 REFLECT<br/>복기 · 능동 브리핑<br/>(0.5x 관절 리플레이 · 08:00 아침 푸시 · 근거 AI 코치)"]

    S --> D --> A --> V --> R --> S
```

### 1.3 AI 에이전트 6대 핵심 역량 충족 구조
FitMate가 단순 피트니스 기록 앱이나 질의응답 챗봇이 아니라 **완결된 AI 에이전트**인 이유는 다음 6가지 에이전트 핵심 요소를 실기기 코드로 모두 구현했기 때문입니다.

- **① Perception (멀티모달 환경 인지)**: Watch 7 50Hz 6축 IMU·심박 + S24+ 30fps 33관절 3D Pose + 상용 4대 앱(접근성·OCR·CSV·Health Connect) 상태 실시간 인지
- **② Reasoning & Planning (계층형 추론·계획)**: 초저지연 안전 방어(`Fast Path 65ms` + 워치 `INT8 1D-CNN 0.09ms`)와 심층 계획(`Neuro-Symbolic Gemma-2B` + `Gemini 3.5 Flash-Lite` 4대 데이터 교차 분석)의 이원화
- **③ Tool Use & Action (외부 도구·상용 앱 실행)**: 공식 API가 없는 상용 앱(Fleek)을 `AccessibilityService`로 직접 조작해 단일 세트 입력·체크·자동 복귀 및 12종목 자율 수집 실행
- **④ Persistent Memory (장기 기억·문맥 주입)**: 날짜별 일일 리포트, 11회 InBody 시계열 추세, 최근 7일 볼륨 추세를 로컬 DB에 영구 축적하고 AI 코치 시스템 프롬프트에 JSON으로 자동 주입(할루시네이션 억제)
- **⑤ Proactive Autonomy (능동적 자율 실행)**: 사용자의 명령을 기다리지 않고 세트 종료 시 자동 기록·복귀, 매일 `08:00` `AlarmManager` 자동 기상으로 전날 4대 기록 종합 아침 브리핑 푸시 발송
- **⑥ Verification & Self-Healing (자가 검증·복구)**: 실행 결과를 픽셀 색상 체크박스 판별 + 무삭제 Canary 포커스 검증으로 자가 확인하고, 상용 앱 UI 구조 변이 시 `ML Kit` OCR 공간 탐색으로 `100% (20/20)` 자가 복구

### 1.4 실측 하루(24시간) End-to-End 자율 시나리오 (`2026.12.15` 실제 기록)
1. **운동 중 (`Sense → Decide`)**: Watch 7 **손목 2회 털기 제스처(Hands-Free) 또는 버튼**으로 폰·워치 동시 세트 시작 → `덤벨 인클라인 컬 14kg × 12회` 수행 중 33관절 스켈레톤·심박(`113~118 BPM`)·근떨림(`3.01x` ~ 최대 `9.02x`) 실시간 추적
2. **세트 종료 (`Act → Verify`)**: `[세트 종료]` 즉시 Fleek 앱 자동 전환 → 미완료 2세트만 `14kg × 12회`로 수정·완료 체크 → `0.42초` 후 FitMate 메인 화면으로 자동 복귀 및 직전 세트 33관절 복기(`다음 세트 12.5kg 8회 감량` 처방)
3. **운동 후 통합 (`Sense · Memory`)**: `[플릭 기록 가져오기]` 1탭으로 12종목·44세트(`34,288kg`) 자동 수집 + 필라이즈 식단(`2,743kcal`, 단백질 `159g`, 나트륨 `5,499mg`) 패시브 감지 + InBody CSV 11회 이력(`81.6kg`, 골격근 `38.7kg`) 자동 반영
4. **다음날 아침 `08:00` (`Reflect · Proactive`)**: 삼성헬스 수면(`4시간 36분`, 점수 `30점`) 자동 동기화 → Readiness **`40점`** 산출 → 사용자 조작 없이 **"극심한 수면 부족 속 고볼륨 상체 훈련 — 오늘 하루는 디로딩·회복 권고"** 아침 푸시 발송 및 근거 기반 AI 코치 질의응답 연계

---

## 2. 3-Tier 하이브리드 시스템 아키텍처

실시간 부상 방어는 **90ms 이내의 초저지연**이 필수이므로 네트워크에 의존하지 않는 100% 온디바이스로 처리해야 합니다. 반면 Galaxy S24+(Exynos 2400) 환경에서 30fps 카메라 + 33관절 Pose 모델과 함께 `2.6GB` 온디바이스 LLM을 상시 메모리에 올리면 Android LMK(Low Memory Killer) 압박이 발생하고 장문 코칭 품질에 한계가 생깁니다.

이를 해결하기 위해 **지연 민감도(Latency Sensitivity)와 추론 깊이(Reasoning Depth)에 따라 역할을 명확히 분리한 3-Tier 하이브리드 구조**를 설계했습니다.

```mermaid
flowchart TB
    subgraph T1["TIER 1 · Edge Wearable (Galaxy Watch 7 · Wear OS 5)"]
        W1["50Hz 6축 IMU + 1Hz 심박 스트리밍<br/>(ImuSensorStreamer.kt)"]
        W2["직접 학습 순수 Kotlin INT8 1D-CNN<br/>70.1KB · 0.089ms (OnDevice1DCnnClassifier.kt)"]
        W3["내장 50Hz 실데이터 수집 UI<br/>5종목 × 3위험 직접 라벨링 (WearMainActivity.kt)"]
        W4["손목 2회 털기 제스처 FSM (핸즈프리 시작/종료)<br/>& 3차 버터워스 SVM 단독 Rep 카운팅"]
    end

    subgraph T2["TIER 2 · Mobile Hub (Galaxy S24+ · Android)"]
        M1["CameraX 30fps + MediaPipe 33관절 3D Pose<br/>(OnDeviceSignalAndPoseEngine.kt)"]
        M2["Fast Path 부상 방어 (평균 65.05ms)<br/>128-pt FFT(8~15Hz) 근떨림 + 다중 센서 교차 검증"]
        M3["상용 4대 앱 무개입 동기화·제어 엔진<br/>Fleek · Pillyze · InBody CSV · Health Connect"]
        M4["직전 세트 0.5x 관절 리플레이<br/>(SetReplayRecorder / SetReplayActivity)"]
    end

    subgraph T3["TIER 3 · Hybrid AI & Persistent Memory"]
        C1["Gemini 3.5 Flash-Lite<br/>4대 앱 JSON 통합 심층 리포트 & 근거 AI 코치"]
        C2["오프라인 3중 폴백<br/>On-Device Gemma-2B (INT4 GPU) → 규칙 기반 SOAP"]
        C3["영구 로컬 DB & AlarmManager<br/>날짜별 리포트·체성분 11회 이력 · 매일 08:00 브리핑"]
    end

    T1 <-->|"BLE Batch RPC<br/>(대기 2Hz / 세트 10Hz · 양방향 제어)"| T2
    T2 <-->|"익명화 4대 기록 JSON<br/>(네트워크 단절 시 온디바이스 폴백)"| T3
```

---

## 3. 프로젝트에 적용된 핵심 AI·엔지니어링 기술 상세

### 3.1 [직접 학습] 초경량 Multi-Task 1D-CNN (`70.1 KB` · `0.089 ms`) & Sim-to-Real 도메인 적응
외부 API만 호출하는 프로젝트에 그치지 않고, **직접 헬스장에서 워치 원시 데이터를 수집해 딥러닝 모델을 학습·양자화·포팅하는 전 과정을 End-to-End로 구현**했습니다.

#### ① 모델 아키텍처 (`backend/dl_models/cnn_1d.py`)
- **입력 텐서**: `6 × 128` (`50Hz` 3축 가속도 + 3축 자이로, `2.56초` 슬라이딩 윈도우)
- **3-Stage 1D-CNN 공유 백본** (총 **`16,912` 파라미터**):
  - `Conv1D #1`: `6 → 24` (`kernel=7, padding=3`) → BatchNorm1d → ReLU → MaxPool1d(2)
  - `Conv1D #2`: `24 → 48` (`kernel=5, padding=2`) → BatchNorm1d → ReLU → MaxPool1d(2)
  - `Conv1D #3`: `48 → 64` (`kernel=3, padding=1`) → BatchNorm1d → ReLU → **Global Average Pooling**
- **Multi-Task Dual Head**:
  - **Head 1 (종목 분류 · 5-Class)**: `일상(0)` · `스쿼트(1)` · `벤치프레스(2)` · `데드리프트/등(3)` · `덤벨 컬(4)`
  - **Head 2 (피로/위험 상태 · 3-Class)**: `정상(0)` · `피로(1)` · `위험(2)` *(단 `195`개 파라미터 추가만으로 동시 추론)*
- **결합 손실 함수**: `L = L_exercise + 0.8 · L_risk` (AdamW + CosineAnnealingLR, Validation 결합 점수 `0.6·Acc_ex + 0.4·Acc_risk` 기준 최적 체크포인트 선택)

#### ② 엄격한 데이터 누수 차단 & 순수 Kotlin INT8 포팅
1. **Session-Disjoint 선분할 (`70 / 15 / 15`)**: 같은 운동 세션의 슬라이딩 윈도우가 Train과 Test에 동시에 들어가 정확도가 부풀려지는 누수(Data Leakage)를 원천 차단했습니다.
2. **Train-Only Z-score Scaler 동봉**: 오직 Train 세트에서만 산출한 채널별 평균·표준편차를 모델 JSON 내부에 동봉해 테스트 및 워치 추론 시 동일하게 적용했습니다.
3. **BatchNorm Folding + 대칭 INT8 양자화 (`export_wear_weights.py`)**: Conv 가중치와 BatchNorm 통계량을 수학적으로 융합한 뒤 채널별 Scale Factor로 `int8` 양자화하여 PyTorch `.pt` **`22.5 KB`**, Wear OS JSON **`70.1 KB`**(예산 250KB 대비 72% 절감)로 경량화했습니다.
4. **C++ 런타임 없는 순수 Kotlin 추론기 (`OnDevice1DCnnClassifier.kt`)**: Wear OS에 무거운 TensorFlow Lite / ONNX 네이티브 라이브러리 없이 순수 Kotlin 배열 연산만으로 추론기를 직접 구현했고, 25개 샘플 전수 대조에서 **PyTorch ↔ Kotlin 예측 정합률 `100.0%` (`max_logit_diff = 1e-6`)**, 평균 추론 지연 **`0.0894 ms`**를 달성했습니다.

#### ③ Galaxy Watch 7 내장 50Hz 실데이터 수집 UI & 누적 학습 성과
워치 앱(`WearMainActivity.kt`)에 직접 **수집 종목(`0~4`) · 수집 상태(`0~2`) 버튼과 `[실데이터 녹화 시작]` / `[폰 동기화]`** 기능을 구현하여, 실제 헬스장에서 가슴·어깨·등·팔·일상 세션을 3차에 걸쳐 총 **52개 CSV (`1,655` 실측 50Hz 윈도우)** 수집했습니다.

| 학습 단계 | 실측 데이터 (50Hz) | 통합 윈도우 | 실측 단독 Test 5종목 | 실측 단독 Test 3위험 | 통합 Test 5종목 (Macro-F1) | 통합 Test 3위험 | Wear JSON / 지연 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (합성 단독)** | `0 CSV` | `750` | `8.27%` | `31.91%` | — | — | — |
| **1차 수집 (가슴·어깨)** | `26 CSV` (`774`) | `1,524` | `83.2%` | `64.1%` | `89.4%` | `76.8%` | `70.4 KB` / `0.12ms` |
| **2차 수집 (+등·데드)** | `41 CSV` (`1,316`) | `2,066` | `87.77%` | `68.62%` | `92.53%` (`93.67%`) | `80.52%` | `70.4 KB` / `0.086ms` |
| **3차 최신 (+컬·벤치·일상)** | **`52 CSV` (`1,655`)** | **`2,405`** | **`82.79%` (`N=244`)** | **`68.85%` (`F1 68.13%`)** | **`88.30%` (`90.14%`)** | **`78.55%`** | **`70.1 KB` / `0.089ms`** |

- **3차 실측 종목 분포 (`N=1,655`)**: 일상 `326` · 스쿼트 `1` · 벤치 `684` · 등/데드 `515` · 컬 `129` (위험 분포: 정상 `608` · 피로 `674` · 위험 `373`)
- **단독 모드 Rep 카운팅 (`StandaloneRepCounter`)**: 3축 가속도의 **SVM(Signal Vector Magnitude)**에 **3차 버터워스 저역통과 필터(`0.3~2.5Hz`)**를 적용해 센서 착용 각도에 무관하게 반복 횟수를 계수(**정확도 `93.04%`**, `MAE 0.1309`, 비운동 노이즈 차단율 `86.11%`).
- **워치 오프라인 단독 큐 & 실시간 햅틱 경고 (`ImuSensorStreamer.kt`)**:
  - 스마트폰을 락커에 두거나 BLE 연결이 끊겨도 워치 단독으로 세트를 종료해 로컬 오프라인 큐에 저장(`finishSetAndQueueOffline`)하고, 폰 재연결 즉시 누락 없이 자동 동기화(`flushOfflineQueueIfConnected`)
  - 워치 1D-CNN 또는 폰 비전 엔진이 부상 위험을 감지하면 화면을 보지 않고도 즉각 자세를 교정할 수 있도록 **워치 손목 실시간 햅틱(진동) 경고** 전송

---

### 3.2 [모바일 온디바이스 AI 3종 + 클라우드 하이브리드] 역할 분담

- **온디바이스 ① · MediaPipe Pose Landmarker Lite (`5.5 MB`) & VBT 피로 추적** — [`pose_landmarker_lite.task`](./mobile_wear/android_app/src/main/assets/pose_landmarker_lite.task) · [`OnDeviceSignalAndPoseEngine.kt`](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/OnDeviceSignalAndPoseEngine.kt) · [`pose_analyzer.py`](./backend/vision/pose_analyzer.py)
  - CameraX 30fps 실시간 33개 전신 관절 추출 → 무릎 각도·팔꿈치·어깨 기울기·무릎 내전(Valgus) 계산 및 `PoseOverlayView` 렌더링
  - **VBT (Velocity-Based Training) 속도 저하 추적**: 세트 중 반복 수축 속도 저하율(Velocity Loss %)을 정량화해 근피로를 판단하고, 공용 헬스장 배려용 **카메라 ON/OFF** 전환 및 **직전 세트 0.5x 관절 리플레이** 제공
- **온디바이스 ② · Google ML Kit Text Recognition v2 (Korean OCR)** — [`FleekAccessibilityService.kt`](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/FleekAccessibilityService.kt)
  - 상용 앱 UI 구조 변이 시 고정 ID 파싱 붕괴(`0%`)를 화면 텍스트 공간 좌표 기반으로 **`100% (20/20)` 자가 복구** ([벤치마크 JSON](./backend/artifacts/ocr_self_healing_benchmark.json))
  - Pillyze·InBody의 이미지/WebView 구간 백그라운드 텍스트 추출 보완
- **온디바이스 ③ · On-Device Gemma-2B (`INT4 GPU`) & 실전 원판 단위 리플래닝** — [`OnDeviceGemmaAgent.kt`](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/OnDeviceGemmaAgent.kt) · [`FastSlowPathOrchestrator.kt`](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/FastSlowPathOrchestrator.kt) · [`slow_path.py`](./backend/agent/slow_path.py)
  - 세트 직후 **Neuro-Symbolic 리플래닝**(LLM 추론 + 안전 가드레일 결합, 평균 `452~569ms`)으로 다음 세트 중량·횟수·휴식을 결정하며, 처방 중량은 실제 헬스장 바벨 원판 단위(**`2.5kg` 배수**)로 자동 반올림 적용
  - Exynos 2400 RAM 절약을 위해 설정 메뉴에서 **GPU 로드 ON/OFF 토글** 및 오프라인 규칙 폴백 지원
- **신호 처리 (DSP) · 손목 2회 털기 제스처 FSM (Hands-Free 세트 트리거)** — [`ImuSensorStreamer.kt`](./mobile_wear/wear_os_app/src/main/java/com/fitmate/wear/ImuSensorStreamer.kt) · [`gesture_fsm.py`](./backend/signal_processing/gesture_fsm.py)
  - 50Hz 자이로 각속도 `380°/s` 이상 펄스가 `560ms` 이내 연속 2회 발생할 때만 트리거되는 유한상태머신(FSM)으로, 화면을 터치하지 않고 **손목을 두 번 털어 폰·워치 세트를 동시 시작·종료**(`/fitmate/gesture_double_shake`, 최소 세트 유지 `8초` 가드 적용, 벤치마크 정확도 `100%`)
  - 워치 UI에서 운동 종목·상황에 따라 **털기 제스처 ON/OFF 토글**과 버튼 제어를 자유롭게 선택 가능
- **신호 처리 (DSP) · 128-pt Radix-2 FFT 근떨림 분석기** — [`OnDeviceSignalAndPoseEngine.kt`](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/OnDeviceSignalAndPoseEngine.kt) · [`fft_tremor.py`](./backend/signal_processing/fft_tremor.py)
  - 50Hz 가속도 스트림에서 **8~15Hz 생리적 고주파 근떨림(Physiological Tremor)** 대역 파워 비율을 실시간 추출해 세트 직후 감량 처방 근거(`예: 최대 근떨림 9.02x → 다음 세트 12.5kg 8회 감량`)로 활용
- **클라우드 하이브리드 · Gemini 3.5 Flash-Lite & 근거 기반 AI 코치** — [`GeminiReportClient.kt`](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/GeminiReportClient.kt) · [`FitMateChatEngine.kt`](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/FitMateChatEngine.kt) · [`CoachChatActivity.kt`](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/CoachChatActivity.kt)
  - 하루 4대 앱 기록(운동·인바디 11회·식단·수면)을 구조화된 JSON으로 직렬화해 **4섹션 심층 리포트**(종합 평가 · 인바디×운동 시너지 · 식단×운동 밸런스 · 최근 7일 추세) 생성
  - **대화형 AI 코치**: 상단 실시간 연동 문맥 배지(`인바디 12회 · 운동 12종목 · 식단 2743kcal · 회복 40점`), **원탭 개인화 추천 질문 4종**, 대화 이력 로컬 영구 저장, 네트워크 단절 시 **오프라인 규칙 기반 코치 폴백(`buildOfflineFallbackReply`)** 지원

---

### 3.3 상용 4대 앱 무개입 동기화 메커니즘
*(공식 MCP 프로토콜 서버를 사용하지 않고, 공식 API가 부재한 상용 앱 환경의 제약을 Android 네이티브 접근성·픽셀 시각 판별·파일 감시·표준 Health Connect API·온디바이스 OCR 조합으로 실기기에서 직접 해결했습니다.)*

1. **① Fleek (운동 기록 — 양방향 읽기/쓰기 자율 제어 & 휴식 타이머, `FleekAccessibilityService.kt` · `MainActivity.kt`)**
   - **세트 종료 즉시 단일 세트 기입·체크·복귀**: 세트가 끝나면 Fleek을 자동으로 포그라운드 전환 → 화면 스크린샷 픽셀 색상 샘플링으로 첫 미완료 세트 탐지 → `initialText.length` 삭제 상한 & 무삭제 첫 숫자 Canary 검증으로 정확한 KG·횟수 입력 → 해당 세트만 체크 완료 → `0.42초` 후 FitMate 메인 화면으로 자동 복귀.
   - **휴식 시간 종료 백그라운드 알림**: AI가 처방한 권장 휴식 시간(60초/90초 등)을 백그라운드로 카운트하고, 종료 시 **"휴식 시간 종료 · 다음 세트(종목·중량·횟수)" 푸시 알림**을 자동 팝업해 연속 루틴 흐름 유지.
   - **전체 12종목 원클릭 자율 수집**: `[플릭 기록 가져오기]` 1탭으로 각 종목의 숨겨진 세트까지 세로 스크롤 + 단방향 가로 스와이프 수행, 끝단 지문(fingerprint) 중복 감지 시 자동 종료 후 총 볼륨(`예: 12종목 · 44세트 · 34,288kg`) 반영.
2. **② Pillyze (식단 · 영양 — 3중 자동 수집, `DietProfileRepository.kt` · `DailyReportActivity.kt`)**
   - **1순위 (원클릭 능동 수집)**: 리포트 화면의 **`[⚡ 필라이즈 자동 수집]`** 1탭으로 필라이즈를 자동 탐색·스크래핑(`scrapeTodayDietFromPillyze`)해 당일 섭취 열량·탄수화물·단백질·지방·당류·나트륨을 즉시 수집.
   - **2순위 (앱 열람 패시브 + OCR)**: 사용자가 평소처럼 필라이즈를 열기만 해도 접근성 패시브로 자동 파싱하고, 이미지·차트 구간은 `ML Kit` 한국어 OCR로 이중 보완.
   - **3순위 (표준 API)**: `Health Connect` 영양 기록 자동 동기화(`syncNutritionFromHealthConnectAsync`).
3. **③ InBody (체성분 11회 장기 추세 & 목표 모드 자동 판별, `InBodyProfileRepository.kt` · `DailyReportRepository.kt`)**
   - **1순위 (CSV 자동 감시)**: InBody 앱에서 `[데이터 내보내기]`를 누르면 `/Download/InBody-*.csv` 파일 시그니처를 자동 감지해 **InBody 270 11회 장기 이력**을 1초 만에 일괄 임포트하고 골격근량(kg) vs 체지방률(%) 이중 추세 그래프(`InBodyTrendChartView.kt`)로 시각화.
   - **2순위·3순위**: InBody 앱 열람 시 패시브 변화 감지(`+0.0` 중복 제거) + WebView OCR 폴백 · `Health Connect` 표준 API(`Weight`, `BodyFat`, `LeanBodyMass`) 조회.
   - **목표 모드 자동 판별 & 상대 근력 산출**: 체성분 수치를 분석해 목표 모드(`체지방 감량 · 리컴포지션` / `근비대 · 증량`)를 자동 분류(`evaluateInBodyGoalMode`)해 AI 처방 방향에 반영하고, **`최고중량 랙 풀 140kg · 체중의 1.72배`** 같은 체중 대비 상대 근력 지표를 자동 산출.
4. **④ Samsung Health (수면 · 회복 Readiness — 이중 연동 + 능동 브리핑, `RecoveryProfileRepository.kt` · `MorningBriefingScheduler.kt`)**
   - **1순위**: `Health Connect`에서 최근 7일 `SleepSessionRecord`(총 수면·깊은 수면)와 `RestingHeartRate` 조회.
   - **2순위**: Health Connect에 미노출되는 **삼성 수면 점수(예: 30점)**는 삼성헬스 앱 열람 시 접근성 파서로 즉시 보완.
   - **Readiness 엔진 & 매일 `08:00` 자율 브리핑**: 수면 + 전날 운동 볼륨 + 단백질 충족도를 `0~100점` 회복 점수로 환산하고, `AlarmManager`(`MorningBriefingReceiver.kt`)가 앱이 꺼져 있어도 매일 `08:00` 자동 기상해 전날 4대 기록을 종합한 아침 푸시 브리핑을 발송합니다.

---

## 4. 어떻게 문제를 풀어나갔는가? (실전 헬스장 트러블슈팅 6선)

단순 데모 수준이 아니라 실제 헬스장에서 수일간 착용·테스트하며 마주친 치명적 장애들을 로그·데이터로 근본 원인을 규명하고 공학적으로 해결했습니다.

#### ① 합성 모델이 실제 헬스장에서 정확도 `8.27%`로 붕괴
- **근본 원인**: Galaxy Watch 7 자이로 실제 샘플링 주기가 `~100Hz`인 반면 모델은 `50Hz`를 가정해 시간축이 2배 왜곡됨 + 착용 각도 도메인 갭
- **해결 및 검증**: 타임스탬프 기반 **50Hz 선형 보간 정규화** 파이프라인([`watch_data_importer.py`](./backend/data_pipeline/watch_data_importer.py)) 구축 + 실제 헬스장 **52개 CSV (`1,655` 윈도우)** 도메인 적응 → 실측 정확도 **`8.27% → 82.79%`** (2차 41 CSV 기준 `87.77%`, 통합 `88.30~92.53%`) 도약

#### ② 덤벨 컬 수행 중 세트당 6회 부상 경고 오탐 폭주
- **근본 원인**: 단일 손목 IMU의 정상 전완 스윙(`100~140°`)을 손목 꺾임(`≥45°`)으로 오판 + 단일 윈도우 argmax + 2.5초 짧은 쿨다운
- **해결 및 검증**: 전완 각도 규칙을 극단 급충격(`≥420°/s` + `14 m/s²`)으로 제한 · 워치 **3연속 고신뢰(`≥78%`) × 폰 근떨림(`≥1.8x`) 교차 검증** · **12초 쿨다운 & 세트당 최대 2회** 제한 적용으로 운동 방해 완전 해소

#### ③ 워치에서 [세트 시작]을 눌러도 폰이 반응하지 않는 단방향 누락
- **근본 원인**: 대기 중에도 워치가 50Hz로 `MessageClient`를 전송해 GMS BLE RPC 큐(`~15Hz` 한계)가 포화 + 폰 백그라운드 리스너 부재
- **해결 및 검증**: 대기 중 **2Hz**, 세트 중 **5샘플 배치(10Hz RPC, 내부 50Hz FFT 유지)**로 BLE 부하 **80% 절감** + 상시 [`FitMateWearableListenerService.kt`](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/FitMateWearableListenerService.kt) 등록으로 양방향 즉시 동기화 검증

#### ④ Fleek 2세트 수정 시 1세트 횟수를 지우고 연쇄 오입력·전체 오체크
- **근본 원인**: Flutter 기반 Fleek 앱이 체크박스 완료 상태를 접근성 트리에 미노출 + 빈 칸에서 `←` 입력 시 **직전 세트로 포커스 역점프** + 빨간 `✓` 키가 다음 셀로 이동하는 특수 동작 확인
- **해결 및 검증**: **`takeScreenshot()` 픽셀 색상 체크 감지**(`activeRatio < 0.03f`) + 삭제 횟수를 `initialText.length`로 엄격 제한 + **무삭제 첫 숫자 Canary 포커스 검증** + 상단 여백 unfocus 탭 + **0.42초 후 FitMate 자동 복귀**로 단일 세트 정확 기입 완성

#### ⑤ Fleek 전체 기록 수집 시 스크롤 누락 및 끝단 무한 왕복
- **근본 원인**: 화면 하단에 숨겨진 세트를 읽지 못하고 통과 + 마지막 종목 도달 후 반대 방향 스와이프 루프 진입
- **해결 및 검증**: 종목별 세로 스크롤로 숨겨진 세트 노출 → 단방향 가로 스와이프 → 연속 동일 화면 지문(fingerprint) 감지 시 즉시 수집 종료로 **12종목 · 44세트 · 34,288kg** 누락 없이 수집 성공

#### ⑥ 상용 앱 UI 변이 붕괴 & Exynos 2400 RAM(LMK) 압박
- **근본 원인**: 고정 ID 기반 자동화는 UI 구조가 조금만 바뀌어도 `0%` 실패 + 30fps 비전과 `2.6GB` Gemma-2B 상시 병행 시 메모리 압박
- **해결 및 검증**: UI 변이 20건 대상 **`ML Kit` OCR 공간 자가 복구 `0% → 100%` (`20/20`)** 구현 + 3-Tier 하이브리드 라우팅(Gemma-2B GPU ON/OFF 토글 + Gemini 3.5 + 규칙 3중 폴백)으로 안정성 확보

---

## 5. 한계점 및 향후 고도화 계획

본 프로젝트는 실기기에서 End-to-End 자율 루프를 완결했으나, 다음 3가지 한계를 명확히 인지하고 고도화 방향을 수립했습니다.

1. **단일 피험자(`N=1`) 및 종목별 실측 데이터 편중 → 대규모 실데이터 확충으로 정확도 향상**:
   - 현재 가슴·등·팔·일상 위주 52개 CSV(`1,655` 윈도우)를 확보했으나 하체(스쿼트) 및 다양한 체형·숙련도 데이터가 부족합니다. 이미 워치에 내장한 CSV 수집 파이프라인을 통해 **다수 피험자(`N≥10`) · 전신 종목 · 다양한 중량 구간 데이터를 대폭 추가 수집**하고 **LOSO(Leave-One-Subject-Out) 교차 검증**으로 모델 일반화 정확도를 극대화할 계획입니다.
2. **단일 손목 IMU 기반 위험도 분류(`68.85%`) 한계 → 비전-IMU Late Fusion 신경망 고도화**:
   - 현재는 규칙 기반 교차 검증(3연속 고신뢰 × 근떨림)으로 실전 안정성을 보완하고 있으며, 향후 33관절 시퀀스와 50Hz IMU 특징을 결합한 경량 멀티모달 융합 모델로 위험 탐지 정밀도를 끌어올릴 예정입니다.
3. **외부 상용 앱 UI 의존성 → 표준 API 비중 확대**:
   - 시각 체크박스·Canary·OCR 3중 방어선을 유지하면서 `Health Connect` 표준 연동 비중을 확대해 장기 운영 안정성을 강화할 계획입니다.

---

## 6. 레포지토리 구조 및 핵심 파일 맵

```text
fitmate/
├── README.md                                     # 프로젝트 종합 소개 (현재 문서)
├── FitMate_Presentation.pdf                      # 최종 발표자료 (17페이지)
├── FitMate_Full_Demo.mp4                         # 통합 시연 영상 (1분 52초, 16:9, 모자이크 완료)
├── PROGRESS_REPORT.md                            # 일자별 상세 개발 경과 보고서
├── data/
│   ├── watch_real_raw/                           # 실제 헬스장 Galaxy Watch 7 원시 CSV 52개 (순수 IMU)
│   ├── watch_real_converted/                     # 50Hz 선형 보간 변환 윈도우 (1,655개)
│   └── mm_fit/ & mm_fit_raw/                     # 합성·벤치마크 6축 IMU 데이터셋 (750개)
├── backend/
│   ├── dl_models/
│   │   ├── cnn_1d.py                             # FitMate1DCNN / QuantizedFitMate1DCNN / RepCounter
│   │   ├── train_eval.py                         # Session-Disjoint 학습 · INT8 양자화 · 정량 평가
│   │   └── export_wear_weights.py                # Wear OS 순수 Kotlin INT8 JSON 익스포트 & 정합 검증
│   ├── data_pipeline/
│   │   ├── watch_data_importer.py                # ADB 실측 CSV 회수 → 50Hz 리샘플링 → 재학습 파이프라인
│   │   ├── dataset_loader.py & preprocessing.py  # 데이터 로더 · 누수 차단 분할 · Train-Only Scaler
│   ├── signal_processing/                        # 128-pt FFT 근떨림 분석 · 제스처 FSM
│   ├── vision/                                   # 33관절 자세 각도 · 무릎 Valgus 분석기
│   ├── agent/                                    # Fast Path(실시간 방어) & Slow Path(SOAP 리플래닝)
│   └── artifacts/                                # 학습된 INT8 .pt 모델 및 정량 벤치마크 JSON 리포트
└── mobile_wear/
    ├── local.properties.example                  # 안전한 SDK/API 키 설정 템플릿 (실제 키 미포함)
    ├── android_app/                              # Galaxy S24+ 앱 (CameraX·MediaPipe·Accessibility·OCR·Gemini·Gemma-2B)
    │   └── src/main/
    │       ├── assets/pose_landmarker_lite.task  # MediaPipe 33관절 온디바이스 모델 (5.5MB)
    │       └── java/com/fitmate/mobile/
    │           ├── MainActivity.kt               # 실시간 33관절 HUD · 카메라 ON/OFF · 워치 양방향 연동
    │           ├── FleekAccessibilityService.kt  # Fleek·Pillyze·InBody·삼성헬스 무개입 자동화 & OCR 복구
    │           ├── FastSlowPathOrchestrator.kt   # Fast Path 부상 방어 + Gemma-2B/규칙 Slow Path
    │           ├── OnDeviceSignalAndPoseEngine.kt# 33관절 각도 계산 · 128-pt FFT 근떨림 엔진
    │           ├── OnDeviceGemmaAgent.kt         # 온디바이스 Gemma-2B (INT4 GPU) 추론 에이전트
    │           ├── DailyReportActivity.kt        # 4대 앱 통합 대시보드 · 날짜별 영구 리포트
    │           ├── GeminiReportClient.kt         # Gemini 3.5 Flash-Lite 심층 리포트 클라이언트
    │           ├── FitMateChatEngine.kt          # 4대 데이터 JSON 문맥 주입 근거 기반 AI 코치 엔진
    │           ├── CoachChatActivity.kt          # 대화형 AI 코치 UI
    │           ├── InBodyProfileRepository.kt    # Download 폴더 InBody CSV 자동 감시·11회 추세 관리
    │           ├── InBodyTrendChartView.kt       # 골격근(kg) vs 체지방률(%) 이중 추세 커스텀 차트
    │           ├── DietProfileRepository.kt      # 필라이즈(Pillyze) 식단·탄단지·나트륨 저장소
    │           ├── RecoveryProfileRepository.kt  # Health Connect + 삼성헬스 수면·회복(Readiness) 엔진
    │           ├── MorningBriefingScheduler.kt   # 매일 08:00 AlarmManager 자율 브리핑 스케줄러
    │           ├── SetReplayActivity.kt          # 직전 세트 0.5x 관절 오버레이 영상 복기
    │           └── FitMateWearableListenerService.kt # Wear OS 백그라운드 BLE 양방향 수신 서비스
    └── wear_os_app/                              # Galaxy Watch 7 앱 (Wear OS 5)
        └── src/main/
            ├── assets/fitmate_1d_cnn_int8.json   # 직접 학습 INT8 Multi-Task 1D-CNN 가중치 (70.1KB)
            └── java/com/fitmate/wear/
                ├── WearMainActivity.kt           # 워치 UI (실시간 분류 · 단독 세트 · 5종목×3위험 데이터 수집)
                ├── ImuSensorStreamer.kt          # 50Hz IMU 수집 · BLE 배치(2Hz/10Hz) · 3연속 위험 판정
                └── OnDevice1DCnnClassifier.kt    # 순수 Kotlin 대칭 INT8 Multi-Task 1D-CNN 추론기
```

---

## 7. 재현 및 빌드 가이드

### 7.1 Python 모델 학습 · INT8 양자화 · 정량 검증 재현
```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch numpy scipy pillow

# 1) 실측 52개 CSV 기반 Multi-Task 1D-CNN 재학습 + Wear OS INT8 JSON 익스포트 & 정합 검증
python backend/data_pipeline/watch_data_importer.py --retrain

# 2) 전체 파이프라인 정량 검증 (모델 · Fast/Slow Path · OCR 자가 복구 벤치마크)
python run_full_pipeline_verification.py
```

### 7.2 Android & Wear OS 빌드 (API 키 보안 분리)
[`mobile_wear/local.properties.example`](./mobile_wear/local.properties.example)을 `mobile_wear/local.properties`로 복사한 뒤 본인 환경의 Android SDK 경로와 Gemini API 키를 입력합니다. (`local.properties`는 `.gitignore`로 GitHub 업로드에서 자동 제외됩니다.)

```properties
sdk.dir=C:\\Path\\To\\Android\\Sdk
GEMINI_API_KEY=YOUR_GEMINI_API_KEY_HERE
```

```bash
cd mobile_wear
./gradlew :android_app:assembleDebug :wear_os_app:assembleDebug
```

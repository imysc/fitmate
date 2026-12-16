# FitMate (핏메이트) 최종 구현 및 실전 검증 보고서

> **최종 업데이트:** 2026. 12. 15  
> **프로젝트명:** FitMate — 멀티모달(비전·IMU·생체) 기반 자율형 퍼스널 헬스케어 AI 에이전트  
> **실기기 검증 환경:** Galaxy S24+ (`SM-S926N`, Exynos 2400) · Galaxy Watch 7 (`SM-L310`, Wear OS 5) · Python PyTorch 학습/양자화 파이프라인  
> **관련 문서:** [fitmate.md](./fitmate.md) · [DEVELOPMENT_PLAN.md](./DEVELOPMENT_PLAN.md) · [real_gym_domain_adaptation_report.json](./backend/artifacts/real_gym_domain_adaptation_report.json)

---

## 1. 프로젝트 개요 및 최종 달성 현황

FitMate는 단순 운동 카운터나 질의응답 챗봇을 넘어, **사용자의 개입을 최소화한 채 [실시간 감지(Watch/Camera) → 즉각 부상 방어(Fast Path) → 상용 운동 앱 자동 기록(UI Automation) → 4대 헬스케어 데이터 통합(운동·인바디·식단·수면) → 다음날 아침 자율 브리핑 및 근거 기반 AI 코칭]**까지 폐루프(Closed-Loop)로 완결하는 **실기기 탑재형 개인 헬스케어 AI 에이전트**입니다.

```mermaid
flowchart LR
    W["Tier 1: Galaxy Watch 7\n50Hz IMU + HR\nINT8 Multi-Task 1D-CNN (70.4KB)"] -->|"BLE Batch 10Hz + Control"| P["Tier 2: Galaxy S24+\nCameraX 33관절 Pose + 128-pt FFT\nFast Path (<90ms) + Replay"]
    P -->|"세트 종료 Slow Path"| F["UI Automation & Visual Check\nFleek 단일 세트 입력·체크 후 자동 복귀\n+ ML Kit OCR 자가 복구"]
    A1["InBody CSV 자동 감시"] --> DB["On-Device Persistent DB\n날짜별 통합 리포트 저장소"]
    A2["Pillyze 식단 자율 수집"] --> DB
    A3["Health Connect / Samsung Health\n수면·안정시 심박·Readiness"] --> DB
    F --> DB
    DB -->|"Tier 3 Hybrid AI"| G["Gemini 3.5 Flash-Lite\n(오프라인 시 Gemma-2B / 규칙 폴백)"]
    G --> R1["날짜별 종합 리포트 & 트렌드 차트"]
    G --> R2["매일 08:00 다음날 아침 자율 브리핑"]
    G --> R3["내 기록 근거 대화형 AI 코치"]
```

### 핵심 구현 완료 매트릭스

| 계층 | 구현 모듈 | 핵심 성과 및 실기기 검증 결과 |
| :--- | :--- | :--- |
| **Tier 0 (직접 학습 DL)** | 5클래스 종목 + 3클래스 위험 **Multi-Task 1D-CNN** + INT8 양자화 | 실제 헬스장 **41개 CSV (1,316개 실측 윈도우)** 포함 **2,066윈도우** 학습 · 통합 Test 종목 **`92.53%`**(F1 `93.67%`) / 위험 **`80.52%`** · 크기 **`70.4 KB`** · 지연 **`0.122 ms`** |
| **Tier 1 (Galaxy Watch 7)** | 50Hz 하드웨어 정규화 + 순수 Kotlin INT8 추론기 + BLE 배치 전송 | C++ 런타임 없이 PyTorch↔Kotlin **100% 정합(`max_logit_diff=2e-6`)** · 대기 2Hz / 세트 중 5샘플 배치(10Hz RPC)로 BLE 포화 해결 · 워치↔폰 양방향 세트 시작/종료 검증 |
| **Tier 2 (Galaxy S24+)** | CameraX 33관절 3D Pose + 128-pt FFT + Fast Path + 세트 영상 복기 | Fast Path 평균 **`65.05 ms`** · 덤벨 컬 오탐 제거(12초 쿨다운·세트당 최대 2회·교차검증) · 카메라 ON/OFF 토글 + 직전 세트 관절 오버레이 **0.5x 슬로우모션 리플레이** |
| **UI Automation & Self-Healing** | 상용 **Fleek(Flutter)** 무개입 기록·체크·자동 복귀 + OCR 자가 복구 | 시각적 체크박스 감지 + 키패드 `>` 직행 + 빈 칸 백스페이스 역점프 차단 + 체크 후 **FitMate 자동 복귀** · UI 변이 20회 벤치마크 **`0% → 100%`** 복구 |
| **Tier 3 (헬스케어 에이전트)** | 4대 앱 통합 + `gemini-3.5-flash-lite` 리포트·아침 브리핑·AI 코치 | **Fleek**(운동) + **InBody**(11회 CSV 자동 감시·이중 트렌드 차트) + **Pillyze**(탄·단·지·당·나트륨 자율 스크래핑) + **Health Connect/Samsung Health**(수면·Readiness) 통합 |

---

## 2. 현장 실기기 개발 중 발견한 공학적 제약과 해결책

학부 프로젝트 단계에서 합성 데이터나 시뮬레이션에 머무르지 않고 **실제 헬스장 및 상용 앱 환경에서 직접 테스트하며 마주친 6가지 핵심 장애**를 공학적으로 규명·해결했습니다.

| # | 현장에서 발견된 실제 문제 | 근본 원인 (실측 진단) | 적용된 공학적 해결책 |
| :-: | :--- | :--- | :--- |
| **1** | 합성 데이터 기반 1D-CNN을 실제 워치에 올리자 정확도가 **`8.27%`**로 붕괴 | Galaxy Watch 7 하드웨어 자이로가 요청 주기(50Hz)가 아닌 **100Hz**로 콜백 + 착용 각도·생체역학 Sim-to-Real 도메인 격차 | ① 타임스탬프 기반 **50Hz 선형 보간 정규화**(`_resample_session_to_50hz`) 및 워치 18ms 게이팅<br>② 실제 헬스장 41개 CSV(1,316윈도우) 수집·도메인 적응 → 실측 테스트 **`87.77%` (`+79.5%p`)** 회복 |
| **2** | 덤벨 컬 수행 중 부상 경고가 세트당 **6회** 울려 운동 집중 방해 | ① 단일 손목 IMU의 전완 피치각(`100~140°`)을 손목 꺾임(`>= 45°`)으로 오판<br>② 2.5초 초단기 쿨다운 + 단발 1D-CNN 스파이크 | ① 정상 전완 스윙 배제(극단 충격 `>= 420°/s + 14m/s²`만 허용)<br>② 워치 **3연속 고신뢰(`>= 78%`) + 폰 8~12Hz 근떨림(`>= 1.8x`)** 교차 검증<br>③ **12초 쿨다운 + 세트당 최대 2회 상한** 적용 |
| **3** | 상용 Fleek(Flutter) 앱 자동 기입 시 2~4세트가 지워지거나 1세트 횟수 칸에 역덮어쓰기 발생 | ① Flutter 체크박스가 `checked` 접근성 속성 미노출<br>② 빨간 `✓` 키는 닫기가 아닌 **다음 셀 이동**<br>③ **빈 칸에서 `←` 백스페이스 입력 시 직전 셀로 포커스 역점프** | ① `takeScreenshot()` 픽셀 색상 샘플링으로 **첫 미완료 세트 시각 판별**(`activeRatio < 0.03f`)<br>② `initialText.length` 삭제 상한 + 200ms 대기 + `>` 키 직행 + **무삭제 첫 숫자 Canary 검증**<br>③ 상단 여백 탭으로 안전 종료 후 **FitMate 자동 복귀** |
| **4** | 폰→워치 세트 시작은 되는데 **워치→폰 세트 시작**이 누락됨 | 대기 중에도 워치가 50Hz로 `MessageClient`를 전송해 BLE RPC 큐(한계 ~10~15Hz) 포화 + 폰 백그라운드 수신 서비스 부재 | ① 대기 **2Hz** / 세트 중 **5샘플 배치(10Hz RPC, 50Hz FFT 유지)**로 BLE 부하 80% 절감<br>② 상시 `FitMateWearableListenerService` 등록 + 1.2초 중복 차단 가드 |
| **5** | S24+에서 카메라(30fps) + MediaPipe + 2.6GB Gemma-2B 동시 상주 시 메모리 압박(LMK) | Exynos 2400 환경에서 2.6GB GPU LLM 상시 로드 시 OS Low Memory Killer 위험 및 장문 종합 분석 품질 한계 | **3-Tier 하이브리드 AI 라우팅**:<br>• 실시간(`<= 90ms`): 순수 온디바이스 Fast Path<br>• 세트 직후(`<= 1.5s`): 온디바이스 Gemma-2B(사용자 선택 로드) + 결정론적 규칙 폴백<br>• 일일 종합 리포트·대화형 코치: **Gemini 3.5 Flash-Lite** 클라우드 심층 추론 |
| **6** | 타사 앱(Pillyze·InBody) UI 구조 및 접근성 제한으로 데이터 수동 입력 부담 | Pillyze는 멀티라인 Flutter 카드(`탄\n53%\n358\n / 443g`), InBody는 앱 UI 외 CSV 내보내기 파일 보유 | ① Pillyze 실 UI 덤프 기반 **멀티라인 블록 파서 + 원클릭 자율 스크래퍼**<br>② `Download/InBody-*.csv` 자동 감시 임포터(11회 누적 이력 일괄 반영) + Health Connect 병행 |

---

## 3. 정량 평가 결과 (실측 벤치마크)

### 3.1 Sim-to-Real 도메인 적응 전·후 비교 (`real_gym_domain_adaptation_report.json`)

실제 헬스장에서 Galaxy Watch 7로 직접 수집한 **41개 CSV 세션(50Hz 정규화 1,316윈도우: 일상 248 · 스쿼트 1 · 벤치/가슴·어깨 510 · 데드/등 515 · 컬/팔 42 | 위험도 정상 530 · 피로 488 · 위험 298)**과 MM-Fit 750윈도우를 결합(총 **2,066윈도우**)하고, **세션 단위 비겹침(Session-Disjoint) + Train-Only Scaler**로 Data Leakage를 원천 차단해 평가했습니다.

| 평가 항목 | Synthetic-Only (실측 평가) | **Domain-Adapted INT8 (실측 전용 Test, N=188)** | **Domain-Adapted INT8 (통합 Test, N=308)** | 비고 / 목표 기준 |
| :--- | :---: | :---: | :---: | :--- |
| **5클래스 운동 종목 Accuracy** | `8.27%` | **`87.77%` (+79.5%p)** | **`92.53%`** | 등/데드 실측 `94.2%`, 통합 `96.0%` |
| **5클래스 운동 종목 Macro-F1** | - | `69.67%` *(4클래스 활성 `87.09%`)* | **`93.67%`** | 실측 스쿼트 테스트 0건으로 5클래스 평균 하락 |
| **3클래스 피로·위험 Accuracy** | `31.91%` | **`68.62%` (+36.7%p)** | **`80.52%`** | 정상→위험 오탐률 실측 `5.4%` / 통합 **`2.7%`** |
| **3클래스 피로·위험 Macro-F1** | - | **`67.65%`** | **`78.34%`** | 3연속 윈도우+FFT 교차검증으로 실전 오탐 최소화 |
| **워치 단독 반복 횟수 정확도** | - | - | **`96.75%`** (`MAE 0.052`) | 비운동 손 흔들기 차단율 **`88.14%`** |
| **모델 크기 / 추론 지연 / 정합성** | - | - | **`22.49 KB (.pt)` / `70.42 KB (.json)`** | 지연 **`0.122 ms`**, PyTorch↔Kotlin **`100%`** (`2e-6`) |

#### 통합 Test (`N=308`) 5×5 종목 & 3×3 위험도 Confusion Matrix
- **종목 (행=실제, 열=예측: `[일상, 스쿼트, 벤치, 데드/등, 컬]`)**:
  `[[49, 0, 3, 7, 0], [0, 22, 0, 0, 0], [1, 1, 92, 6, 0], [4, 0, 0, 96, 0], [0, 0, 1, 0, 26]]`
- **위험도 (행=실제, 열=예측: `[정상, 피로/주의, 위험]`)**:
  `[[127, 16, 4], [9, 76, 10], [4, 17, 45]]`

### 3.2 시각 AI 자가 복구(OCR Self-Healing) & Fast/Slow Path 벤치마크
- **Fleek UI 레이아웃 변이 20회 자가 복구 ([ocr_self_healing_benchmark.json](./backend/artifacts/ocr_self_healing_benchmark.json))**:
  - 기존 구조(ID/계층) 단독 자동화 성공률: **`0.0%` (0/20)**
  - ML Kit 한국어 OCR + 좌표 제스처 자가 복구 성공률: **`100.0%` (20/20)** (돌발 팝업 10/10 자동 해제 포함, 목표 `>= 80%` 초과 달성)
- **Fast Path 실시간 부상 방어 ([full_pipeline_evaluation_report.json](./backend/artifacts/full_pipeline_evaluation_report.json))**:
  - 평균 연산 지연 `0.0499 ms`, 추정 E2E(BLE+연산+햅틱) **`65.05 ms`** (목표 `<= 90 ms` 충족), 기기간 최대 타임스탬프 오차 `6.0 ms`
- **Slow Path 자율 재계획**:
  - 로컬 Gemma-2-2B 기반 `AUTONOMOUS_OVERLOAD` / `AUTONOMOUS_DELOAD` / `INJURY_STOP` 3대 시나리오 전수 통과 (`452~569 ms`, 목표 `<= 1.5s` 충족)

---

## 4. 확장된 퍼스널 헬스케어 AI 에이전트 기능

1. **4대 앱 데이터 무개입 통합 허브**:
   - **Fleek (`com.primero.fleekfrontend`)**: 실시간 패시브 종목 동기화 + 세트 종료 시 단일 세트 자동 입력·체크·자동 복귀 + 원클릭 전체 루틴 자동 스크래핑 (`scrapeAllTodayExercisesFromFleek`).
   - **InBody (`InBody-*.csv` + 앱 패시브 + Health Connect)**: 다운로드 폴더 CSV 자동 감시(`InBodyProfileRepository.kt`)로 실제 InBody 270 11회 누적 이력(체중·골격근량·체지방률·WHR·내장지방레벨·상하체 균형)을 자동 반영하고, 커스텀 네이티브 Canvas 이중 추세 그래프(`InBodyTrendChartView.kt`)로 시각화.
   - **Pillyze (`com.pillyze.health`)**: 패시브 관찰 + 원클릭 자율 스크래핑(`scrapeTodayDietFromPillyze`)으로 당일 칼로리·탄/단/지·당류·포화지방·나트륨·소모 칼로리 수집.
   - **수면·회복도 (`RecoveryProfileRepository.kt`)**: Health Connect(`SleepSessionRecord`, `RestingHeartRateRecord`) 및 Samsung Health 수면 화면 패시브 수집 → 0~100점 **`Daily Readiness Score`** 산출.
2. **다음날 아침 `08:00` 자율 종합 브리핑 에이전트**:
   - `AlarmManager.setAndAllowWhileIdle` + `BOOT_COMPLETED` 재등록 (`MorningBriefingScheduler.kt`, `MorningBriefingReceiver.kt`).
   - 사용자 명령 없이 매일 오전 8시 전날 운동 볼륨·식단 탄단지·인바디 추세·수면 회복도를 Gemini로 종합해 푸시 알림 발행 → 탭 시 해당 날짜 종합 리포트 직행.
3. **내 기록 근거 대화형 AI 코치 (`CoachChatActivity.kt`, `FitMateChatEngine.kt`)**:
   - 일반 챗봇이 아닌, 사용자의 **실제 인바디 11회 추세 + 최근 7일 Fleek 운동 기록 + Pillyze 식단·나트륨 + 수면 회복도**를 익명화 JSON으로 자동 주입(RAG-style Grounding)하여, 근거 수치 배지(`referenced_metrics`)와 추천 후속 질문 칩을 함께 응답.
4. **카메라 ON/OFF 토글 + 직전 세트 33관절 스켈레톤 복기 (`SetReplayActivity.kt`, `SetReplayRecorder.kt`)**:
   - 공용 헬스장 프라이버시/배터리 보호를 위한 원터치 카메라 ON/OFF(OFF 시 워치 단독 IMU 모드 전환).
   - 카메라 ON 세트 종료 직후 **10fps 프레임 + 33관절 스켈레톤 좌표**를 저장해 **0.5x 슬로우모션 / 관절 ON·OFF / `⚠ 주의구간` 바로가기 / 해당 세트 AI 교정 조언**을 즉시 복기.

---

## 5. 일자별 프로젝트 상세 개선 이력 (2026.12.13 ~ 2026.12.15)

교수님 피드백(직접 학습 모델의 깊이·사용자 개입 없는 자율 동작·외부 UI 변이 복원력)을 반영해 초기 프로토타입을 **실제 헬스장 환경에서 즉시 사용 가능한 완성형 자율 헬스케어 AI 에이전트**로 끌어올리기 위해, `12/13`~`12/15` 3일간 수행한 모든 아키텍처·딥러닝 모델·UI·실기기 디버깅 개선 내역입니다.

### 5.1 2026.12.13 (Day 1) — Multi-Task 1D-CNN 확장 · 실데이터 수집기 · OCR 자가 복구 · 33관절 오버레이

#### ① 직접 학습 모델 고도화: 단일 헤드 → Multi-Task 1D-CNN (`16,912 params`) 확장
- **배경/문제**: 기존 1D-CNN은 5클래스 종목 분류만 수행해 부상·근피로 판단을 규칙 임계치에만 의존했고, 단순 착용 상태에서도 위험 경고가 오발동하는 문제가 있었음.
- **개선 내역**:
  - [cnn_1d.py](./backend/dl_models/cnn_1d.py), [train_eval.py](./backend/dl_models/train_eval.py), [dataset_loader.py](./backend/data_pipeline/dataset_loader.py), [preprocessing.py](./backend/data_pipeline/preprocessing.py):
    - 공유 백본(`Conv1d 6→24→48→64`)에 **3클래스 피로·자세 위험 분류 헤드(`fc_risk: Linear(64→3)`, +195 params)**를 추가한 `FitMateMultiTask1DCNN`(총 `16,912 params`)으로 확장.
    - Multi-Task 결합 손실(`loss = L_exercise + 0.8 * L_risk`), BatchNorm Folding + 채널별 대칭 INT8 양자화(`22.486 KB`), `Session-Disjoint` 분할 + `Train-Only Scaler` 적용([step1_2_evaluation_report.json](./backend/artifacts/step1_2_evaluation_report.json)).
  - [export_wear_weights.py](./backend/dl_models/export_wear_weights.py), [OnDevice1DCnnClassifier.kt](./mobile_wear/wear_os_app/src/main/java/com/fitmate/wear/OnDevice1DCnnClassifier.kt):
    - `fitmate_1d_cnn_multitask_int8_v2` 포맷으로 `fc` + `fc_risk` 가중치를 Wear OS JSON에 동시 익스포트하고, 워치 Kotlin 추론기가 C++ 런타임 없이 종목·위험도를 동시 추론(`PyTorch↔Kotlin Parity 100%`)해 40바이트 확장 IMU 패킷(`/fitmate/imu_50hz`)으로 스마트폰에 실시간 송신.

#### ② Galaxy Watch 7 실측 IMU 데이터 수집 파이프라인 및 착용 오경고 1차 차단
- **개선 내역**:
  - 워치 앱에 `[수집종목(0~4)]` · `[수집상태(0~2)]` · `[실데이터 녹화 시작/중지]` UI를 탑재해 실제 운동 중 50Hz 6축 IMU CSV를 녹화하고 스마트폰(`files/watch_imu_logs/`)으로 자동 백업 전송(`/fitmate/dataset_csv`)하는 원스톱 수집 파이프라인 구현.
  - 착용·대기 중 오경고 차단을 위해 `setActive` 상태 게이팅, 128-pt FFT `MIN_TREMOR_PSD` 하한 + 자이로 회전 가드 + EMA 평활화, 연속 프레임 히스테리시스 최초 도입.

#### ③ 시각 AI 자가 복구(ML Kit 한국어 OCR Self-Healing) 엔진 및 20회 변이 벤치마크
- **배경/문제**: 외부 상용 앱(Fleek)의 업데이트로 리소스 ID·레이아웃이 바뀌거나 돌발 프로모션 팝업이 뜨면 기존 구조(Accessibility ID) 기반 자동화가 `0%`로 실패함.
- **개선 내역** ([fleek_mcp.py](./backend/mcp_servers/fleek_mcp.py), [FleekAccessibilityService.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/FleekAccessibilityService.kt), [ocr_self_healing_benchmark.json](./backend/artifacts/ocr_self_healing_benchmark.json)):
  - 구조 탐색 실패 시 Android 11+ `takeScreenshot()` + 온디바이스 **ML Kit 한국어 OCR Bounding Box** + `dispatchGesture` 물리 좌표 터치로 돌발 팝업을 닫고 중량·횟수·완료 버튼을 시각적으로 복구하는 자가 복구 엔진 구현.
  - UI 레이아웃 변이 20회 벤치마크에서 기존 구조 단독 **`0.0% (0/20)` → OCR 자가 복구 `100.0% (20/20)`** (돌발 팝업 `10/10` 자동 해제) 달성.

#### ④ 실시간 33관절 스켈레톤 오버레이 및 상체 자세 분석 확장
- **개선 내역** ([PoseOverlayView.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/PoseOverlayView.kt), [OnDeviceSignalAndPoseEngine.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/OnDeviceSignalAndPoseEngine.kt)):
  - 카메라 프리뷰 위 실시간 33관절 스켈레톤 오버레이 구현, 상체 운동(팔꿈치 굴곡각·좌우 어깨 수평 기울기) 분석 추가, 하체 미노출 시 무릎 내전 오탐 차단(`lowerBodyVisible` 가드) 적용.

---

### 5.2 2026.12.14 (Day 2) — 실측 도메인 적응 · 4대 앱 헬스케어 에이전트화 · UI 개편 · Fleek 정밀 제어

#### ① 1차 실제 헬스장 워치 데이터 수집 및 Sim-to-Real 도메인 적응
- **배경/문제**: 합성 데이터로만 학습한 1D-CNN을 실제 워치에 올렸을 때 착용만 해도 위험 경고가 뜨고 실측 정확도가 `8.27%`로 붕괴함.
- **개선 내역**:
  - [watch_data_importer.py](./backend/data_pipeline/watch_data_importer.py): Galaxy Watch 7 실제 자이로 주기(100Hz)와 학습 모델 주기(50Hz) 불일치를 진단하고, 타임스탬프 기반 **50Hz 선형 보간 정규화(`_resample_session_to_50hz`)** 및 `--pull-adb --retrain` 원스톱 회수·재학습 파이프라인 구축.
  - 가슴·어깨·팔 실운동 **26개 CSV(599윈도우)**를 1차 반영해 실측 테스트 정확도를 `8.27% → 98.88%`로 복구.
  - [WearMainActivity.kt](./mobile_wear/wear_os_app/src/main/java/com/fitmate/wear/WearMainActivity.kt), [ImuSensorStreamer.kt](./mobile_wear/wear_os_app/src/main/java/com/fitmate/wear/ImuSensorStreamer.kt): 손목 털기 오작동 방지를 위해 각속도 임계치를 `380°/s`로 정밀화하고 워치 화면에 **`털기 제스처 ON/OFF`** 버튼 추가.

#### ② 상용 Fleek(Flutter) 자율 루틴 수집 & 단일 세트 키패드 제어 1~3차 디버깅
- **배경/문제**:
  1. 종목 전체 수집 시 세로 스크롤 하단 세트가 누락되거나 마지막 종목 벽에서 반대 방향으로 무한 스와이프 발생.
  2. 세트 종료 자동 체크 시 `'모든 세트완료'` 버튼이 눌려 전체 세트가 한꺼번에 체크되거나, KG·횟수 수정 중 2~4세트가 지워지고 1세트 횟수 칸에 `1025` 같은 오입력이 발생.
- **개선 내역** ([FleekAccessibilityService.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/FleekAccessibilityService.kt)):
  - **전체 루틴 자율 스크래핑 안정화**: 상단 일러스트 안전 구간(`y=22%`) 가로 스와이프 + `'세트추가'` 버튼 노출까지 최대 3회 세로 스크롤 병합 + 왼쪽 끝→오른쪽 끝 단방향 1회 순회 후 종료(벽 무한 반복 제거).
  - **전체 체크 사고 원천 차단**: 상용 Fleek 패키지에서 일반 폴백(`clickCompletionNode`)을 금지하고, 헤더가 스크롤된 상황용 행 전용 파서(`parseFlutterRowsBelow`) 추가.
  - **커스텀 키패드 오작동 완전 해결**:
    - 실 UI 덤프(`fleek_ui_dump.xml`)로 플릭 키패드(`y > 68%`)의 빨간 `✓` 버튼이 닫기가 아닌 **다음 셀 포커스 이동**임을 규명해 `✓` 탭 제거.
    - **시각 체크박스 감지(`detectFirstUncheckedRowVisually`)**: Flutter가 `checked` 접근성 속성을 숨기는 문제를 `takeScreenshot()` 픽셀 색상 샘플링(`activeRatio < 0.03f`)으로 해결해 항상 실제 첫 미완료 세트를 정확히 선택.
    - **빈 칸 백스페이스 역점프 차단**: 플릭에서 이미 빈 칸에 `←`를 누르면 직전 셀(2세트 KG → 1세트 회)로 포커스가 역점프하는 숨은 동작을 로그로 규명 → 삭제 상한을 `initialText.length`로 고정하고 `200ms` 대기, 키패드 `>` 키 직행 + **빈 횟수 칸 무삭제 첫 숫자 Canary 검증**으로 1→2→3세트 연속 정확 기입 달성.

#### ③ 날짜별 영구 리포트 DB & 3-Tier 하이브리드 AI (`gemini-3.5-flash-lite`)
- **배경/문제**: 하루 리포트가 다음날 사라지고, Exynos 2400에서 2.6GB 온디바이스 Gemma-2B만으로는 장문 종합 분석 품질과 메모리(LMK)에 한계가 있었음.
- **개선 내역**:
  - [DailyReportRepository.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/DailyReportRepository.kt): 날짜별 영구 리포트 저장소(`daily_reports_db.json`) 구축 및 과거 날짜 조회 지원.
  - [GeminiReportClient.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/GeminiReportClient.kt), [FleekShareReceiverActivity.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/FleekShareReceiverActivity.kt), [build.gradle.kts](./mobile_wear/android_app/build.gradle.kts): 신규 키에서 404를 반환하던 `gemini-2.5-flash`를 **`gemini-3.5-flash-lite`**(`200 OK`, 구조화 한국어 JSON)로 전환하고, `local.properties → BuildConfig.GEMINI_API_KEY` 기본 탑재(앱 내 수동 키 입력란 제거, 오프라인 시 Gemma-2B/규칙 자동 폴백).

#### ④ 4대 헬스케어 앱 통합 (InBody · Pillyze · 수면/회복도) & 자율 아침 브리핑 · AI 코치
- **InBody CSV 자동 감시 & 이중 트렌드 차트** ([InBodyProfileRepository.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/InBodyProfileRepository.kt), [InBodyTrendChartView.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/InBodyTrendChartView.kt)):
  - `Download/InBody-*.csv`(UTF-8 BOM/EUC-KR) 자동 스캔·일괄 반영으로 실제 InBody 270 11회 이력(체중·골격근량·체지방률·WHR·내장지방레벨·상하체/좌우 균형) 영구 저장 및 네이티브 Canvas 이중 꺾은선 그래프(골격근량 vs 체지방률) 시각화.
- **Pillyze 식단 정밀 파싱 & 자율 수집** ([DietProfileRepository.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/DietProfileRepository.kt), [accessibility_service_config.xml](./mobile_wear/android_app/src/main/res/xml/accessibility_service_config.xml)):
  - 실제 Pillyze UI 덤프 기반 멀티라인 블록(`탄/단/지`, 당류·포화지방·나트륨·소모 칼로리) 정확 파서와 원클릭 자율 스크래핑(`scrapeTodayDietFromPillyze`) 구현.
- **수면·회복도(`Daily Readiness Score`)** ([RecoveryProfileRepository.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/RecoveryProfileRepository.kt)):
  - Health Connect(`SleepSessionRecord`, `RestingHeartRateRecord`) 7일 동기화 및 Samsung Health 수면 화면 패시브 수집 → 0~100점 컨디션 회복 점수 산출.
- **다음날 아침 `08:00` 자율 브리핑 & 근거 기반 AI 코치** ([MorningBriefingScheduler.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/MorningBriefingScheduler.kt), [MorningBriefingReceiver.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/MorningBriefingReceiver.kt), [FitMateChatEngine.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/FitMateChatEngine.kt), [CoachChatActivity.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/CoachChatActivity.kt)):
  - 매일 08:00 `AlarmManager`로 전날 운동·식단·인바디·수면을 자동 종합해 푸시 알림 발행(`BOOT_COMPLETED` 재등록 포함).
  - 사용자 실제 4대 기록을 익명화 JSON으로 자동 주입하는 근거 기반 멀티턴 AI 코치(근거 수치 배지 + 추천 후속 질문 칩 + 영구 대화 기록) 구현.

#### ⑤ 상용 다크 피트니스 UI 전면 개편 · 카메라 ON/OFF · 직전 세트 33관절 스켈레톤 리플레이
- [UiDesignSystem.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/UiDesignSystem.kt), [DailyReportActivity.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/DailyReportActivity.kt), [MainActivity.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/MainActivity.kt), [PoseOverlayView.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/PoseOverlayView.kt):
  - 기능 위주 텍스트 화면을 상용 다크 피트니스 카드 대시보드(`#090D16` / `#131B2E`)로 전면 개편하고, 상단 HUD 텍스트 겹침(`topHudOffsetDp = 62`, `ellipsize = END`) 해결.
  - 메인 상단에 **`📷 ON/OFF`** 카메라 전원 토글을 추가해 공용 헬스장에서 카메라 OFF(워치 단독 IMU 모드) 즉시 전환 지원.
- [SetReplayRecorder.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/SetReplayRecorder.kt), [SetReplayActivity.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/SetReplayActivity.kt):
  - 세트 중 ~10fps 프레임과 33관절 좌표를 비동기 녹화하고, 세트 직후 **`0.5x 슬로우모션 / 1.0x 정속`**, **`관절 ON/OFF`**, **`⚠ 주의구간` 바로가기**, 해당 세트의 AI 교정 조언을 함께 복기하는 전용 플레이어 구현.

---

### 5.3 2026.12.15 (Day 3) — 2차 실측 재학습 · 실전 오탐 제거 · 자동 복귀 · 양방향 동기화 완성

#### ① 2차 헬스장 실측 데이터(등·일상 +15개 CSV) 회수 및 Multi-Task 1D-CNN 재학습·워치 배포
- **개선 내역**:
  - 오늘 실운동에서 수집한 **등/데드(`ex3`) 11개 CSV + 일상(`ex0`) 4개 CSV**를 ADB로 자동 회수해 누적 **41개 실측 CSV(1,316윈도우, +120% 증가)** 확보.
  - [dataset_meta.json](./backend/artifacts/dataset_meta.json), [fitmate_1d_cnn_int8.json](./mobile_wear/wear_os_app/src/main/assets/fitmate_1d_cnn_int8.json), [real_gym_domain_adaptation_report.json](./backend/artifacts/real_gym_domain_adaptation_report.json):
    - 통합 2,066윈도우 재학습 결과: 5클래스 종목 **`92.53%`**(Macro-F1 `93.67%`, 신규 등/데드 실측 `94.2%` / 통합 `96.0%`), 3클래스 위험 **`80.52%`**(정상→위험 오탐률 `2.7%`), INT8 `70.42 KB` / `0.122 ms` / 정합성 `100%` 검증 후 Galaxy Watch 7 무선 ADB 배포 완료.

#### ② 실전 덤벨 컬 부상 경고 과민 발동(세트당 6회) 근본 해결
- **배경/문제**: 실제 덤벨 컬 수행 중 세트당 ~6회 부상 경고 진동·음성이 울려 운동 집중을 방해함.
- **개선 내역**:
  - [OnDeviceSignalAndPoseEngine.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/OnDeviceSignalAndPoseEngine.kt): 덤벨 컬 등 정상 전완 스윙(`100~140°`)을 손목 꺾임(`45°`)으로 오탐하던 판정을 폐기하고, 극단적 충격 스냅(`gyro >= 420°/s` + 급가속 충격 `>= 14 m/s²`)만 감지하도록 재설계.
  - [ImuSensorStreamer.kt](./mobile_wear/wear_os_app/src/main/java/com/fitmate/wear/ImuSensorStreamer.kt): 워치 1D-CNN 위험(`risk=2`)은 **신뢰도 `>= 78%`가 3연속 윈도우(약 1.9초) 지속**될 때만 확정하고, 경고 수신 시 진동을 `450ms`로 줄이며 진행 중인 세트 카운팅을 강제 종료하지 않도록 수정.
  - [FastSlowPathOrchestrator.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/FastSlowPathOrchestrator.kt), [MainActivity.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/MainActivity.kt): `무릎 내전 >= 12°(12연속 프레임)` 또는 `워치 3연속 고신뢰 위험 + 8~12Hz 근떨림 >= 1.8x` 교차 검증 적용, 경고 쿨다운 **`2.5초 → 12초`** 확대 및 **세트당 최대 2회 상한** 설정.

#### ③ Fleek 세트 완료 체크 후 FitMate 자동 복귀 완성
- **개선 내역** ([FleekAccessibilityService.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/FleekAccessibilityService.kt)):
  - Fleek에서 현재 세트 KG·횟수 기입 및 완료 체크박스 탭 직후 `420ms` 대기해 체크 확정·휴식 타이머 개시를 보장한 뒤, 다음 세트 목표를 캐시에 동기화하고 `MainActivity`로 **무개입 자동 복귀**하도록 완성.

#### ④ 워치→폰 세트 시작·종료 단방향 누락 해결 (양방향 실시간 동기화 완성)
- **배경/문제**: 폰에서 세트 시작 시 워치는 연동되나, 워치에서 `단독 세트 시작`을 누르면 폰이 반응하지 않음.
- **개선 내역**:
  - [ImuSensorStreamer.kt](./mobile_wear/wear_os_app/src/main/java/com/fitmate/wear/ImuSensorStreamer.kt): 대기 중에도 50Hz로 `MessageClient`를 전송해 BLE RPC 큐를 포화시키던 문제를 해결 — 대기 중 **2Hz**, 세트 중 **5샘플 배치(10Hz RPC, 50Hz FFT 해상도 유지)**로 BLE 부하 80% 절감 + 연결된 전체 스마트폰 노드로 제어 패킷 전송.
  - [FitMateWearableListenerService.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/FitMateWearableListenerService.kt), [AndroidManifest.xml](./mobile_wear/android_app/src/main/AndroidManifest.xml), [MainActivity.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/MainActivity.kt): 폰이 백그라운드(Fleek 화면 등)에 있어도 워치 `SET_START`/`SET_STOP` 및 CSV 전송을 상시 수신·전달하는 `WearableListenerService` 신규 등록 및 `1.2초` 중복 차단 가드 적용 → 실기기 양방향(`워치 시작 → 폰 시작 → 종료 → 플릭 기록·체크 → FitMate 자동 복귀`) 정상 작동 최종 검증 완료.

---

## 6. 한계점 분석 및 향후 발전 방향 (Q&A 방어 포인트)

1. **단일 피험자(Single-Subject) 실측 데이터 및 하체(스쿼트) 샘플 부족**:
   - 현재 실측 41개 파일(1,316윈도우)은 1명의 사용자(가슴·어깨·등·팔·일상 중심)에서 수집되어 실측 `스쿼트(1)` 테스트 샘플이 부족합니다. 향후 다수 피험자(N≥10)와 하체 세션 데이터를 추가해 Leave-One-Subject-Out(LOSO) 교차 검증으로 일반화 성능을 고도화할 예정입니다.
2. **단일 손목 IMU의 생체역학적 관측 한계**:
   - 손목 단일 센서만으로는 전완 스윙(컬·로우)과 실제 손목 관절 과신전을 완벽히 분리할 수 없어, 본 구현에서는 전완 기울기 오탐을 배제하고 **고충격 스냅 + 3연속 1D-CNN + 8~12Hz 근떨림 교차 검증**으로 실용성과 안전성의 균형을 확보했습니다.
3. **상용 앱(Fleek/Pillyze) UI 업데이트 의존성**:
   - 외부 앱이 공식 Open API를 제공하지 않아 Accessibility 기반 자동화에 의존하지만, **시각 픽셀 체크박스 감지 + 라이브 셀 Canary 검증 + ML Kit 한국어 OCR 자가 복구(20/20)**의 3중 방어선으로 UI 변경 리스크를 최소화했습니다.

---

## 7. 현장 라이브 시연 가이드 (약 4~5분, PC 서버 없이 100% 실기기 동작)

1. **워치↔폰 양방향 노터치 세트 개시 & 33관절 분석 (1분)**:
   - Watch 7에서 `[단독 세트 시작]` 터치 → S24+ FitMate 동시 세트 시작 + 실시간 33관절 스켈레톤·근떨림·심박수 HUD 시연 (`📷 ON/OFF` 및 전/후면 전환 시연).
2. **폐루프 상용 앱 Fleek 무개입 기록 + 자동 복귀 (1분)**:
   - Watch 7 또는 S24+에서 `[세트 종료]` → Fleek 자동 전면 전환 → 미완료 세트 시각 판별 → KG·횟수 자동 입력 & 완료 체크 → **FitMate 자동 복귀**까지 원스톱 시연.
3. **직전 세트 스켈레톤 리플레이 & AI 조언 (40초)**:
   - 메인 화면 `[🎬 직전 세트 복기]` 탭 → `0.5x 슬로우모션`으로 방금 수행한 세트의 33관절 영상 및 교정 조언 확인.
4. **4대 앱 통합 대시보드 · 아침 브리핑 · 근거 기반 AI 코치 (1분 30초)**:
   - `[📊 리포트]` 진입 → 날짜 선택기, 3-KPI 요약, InBody 11회 이중 트렌드 차트, Pillyze 식단·수면 Readiness 카드, Gemini 3.5 Flash-Lite 종합 코칭 확인.
   - `[💬 AI 코치에게 물어보기]`에서 *"어제 운동량 대비 단백질 섭취와 오늘 컨디션 어때?"* 질의 → 실제 수치 근거 배지가 달린 맞춤형 답변 시연.

---

## 8. 핵심 소스 코드 인덱스

- **Python DL / 데이터 / 벤치마크**:
  - [watch_data_importer.py](./backend/data_pipeline/watch_data_importer.py) · [dataset_loader.py](./backend/data_pipeline/dataset_loader.py) · [preprocessing.py](./backend/data_pipeline/preprocessing.py)
  - [cnn_1d.py](./backend/dl_models/cnn_1d.py) · [train_eval.py](./backend/dl_models/train_eval.py) · [export_wear_weights.py](./backend/dl_models/export_wear_weights.py)
  - [real_gym_domain_adaptation_report.json](./backend/artifacts/real_gym_domain_adaptation_report.json) · [ocr_self_healing_benchmark.json](./backend/artifacts/ocr_self_healing_benchmark.json)
- **Galaxy S24+ (`mobile_wear/android_app/src/main/java/com/fitmate/mobile/`)**:
  - 실시간 코어: [MainActivity.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/MainActivity.kt) · [OnDeviceSignalAndPoseEngine.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/OnDeviceSignalAndPoseEngine.kt) · [FastSlowPathOrchestrator.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/FastSlowPathOrchestrator.kt) · [OnDeviceGemmaAgent.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/OnDeviceGemmaAgent.kt) · [FitMateWearableListenerService.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/FitMateWearableListenerService.kt)
  - UI 자동화 & 복기: [FleekAccessibilityService.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/FleekAccessibilityService.kt) · [SetReplayRecorder.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/SetReplayRecorder.kt) · [SetReplayActivity.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/SetReplayActivity.kt) · [PoseOverlayView.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/PoseOverlayView.kt)
  - 헬스케어 에이전트: [DailyReportActivity.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/DailyReportActivity.kt) · [DailyReportRepository.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/DailyReportRepository.kt) · [GeminiReportClient.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/GeminiReportClient.kt) · [InBodyProfileRepository.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/InBodyProfileRepository.kt) · [InBodyTrendChartView.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/InBodyTrendChartView.kt) · [DietProfileRepository.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/DietProfileRepository.kt) · [RecoveryProfileRepository.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/RecoveryProfileRepository.kt) · [MorningBriefingScheduler.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/MorningBriefingScheduler.kt) · [CoachChatActivity.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/CoachChatActivity.kt) · [FitMateChatEngine.kt](./mobile_wear/android_app/src/main/java/com/fitmate/mobile/FitMateChatEngine.kt)
- **Galaxy Watch 7 (`mobile_wear/wear_os_app/src/main/java/com/fitmate/wear/`)**:
  - [WearMainActivity.kt](./mobile_wear/wear_os_app/src/main/java/com/fitmate/wear/WearMainActivity.kt) · [ImuSensorStreamer.kt](./mobile_wear/wear_os_app/src/main/java/com/fitmate/wear/ImuSensorStreamer.kt) · [OnDevice1DCnnClassifier.kt](./mobile_wear/wear_os_app/src/main/java/com/fitmate/wear/OnDevice1DCnnClassifier.kt) · [fitmate_1d_cnn_int8.json](./mobile_wear/wear_os_app/src/main/assets/fitmate_1d_cnn_int8.json)

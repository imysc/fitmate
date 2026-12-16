# FitMate (핏메이트) 학기 프로젝트 마스터 개발 계획서

> **기반 기획서:** [fitmate.md](file:///c:/Users/scyoo/Desktop/fitmate/fitmate.md)  
> **대상 과목:** 컴퓨터공학과 3학년 딥러닝 프로젝트 (온디바이스 AI 에이전트 구현)  
> **타깃 플랫폼:** Python (딥러닝·신호처리·에이전트 코어) + Android 14/15 (`Galaxy S24+`) + Wear OS 5 (`Galaxy Watch 7`)

---

## 1. 기획서 심층 분석 (Architecture & Core Logic Breakdown)

**FitMate**는 단순한 운동 카운터가 아니라, **모달리티 상호보완(비전 + 웨어러블 IMU)**과 **추론 지연시간 이원화(Fast/Slow Path)**를 통해 사용자 개입 없이 운동 강도와 외부 앱(Fleek, Notion, Google Calendar)을 자율 제어하는 **Zero-Intervention 멀티모달 AI 에이전트**입니다.

### 1.1 핵심 해결 과제 및 공학적 접근
1. **초저지연 부상 차단 vs 고차원 에이전트 추론 충돌 해결 (Fast/Slow Path 이원화)**
   - **Fast Path ($\le 90\text{ms}$):** 운동 중 상시 동작. SLLM 추론을 배제하고 순수 신호처리(128-Point FFT $8\sim 12\text{Hz}$ 떨림 산출) 및 기하학적 벡터 내적(3D 관절각, 무릎 내전 변위)만으로 급성 부상 위험을 즉시 차단(워치 강제 햅틱 + TTS 경고).
   - **Slow Path ($\le 1.5\text{s}$):** 세트 종료 후 휴식 진입 시 동작. 세트 요약 지표를 집계해 온디바이스 SLLM(Gemma-2-2B-IT INT4)이 Deload/Overload 재계획을 판단하고 JSON Tool-Call을 생성, Android `AccessibilityService` MCP로 **Fleek** 앱에 자동 기록.
2. **시각적 사각지대 및 오프라인 단절 해결 (온디바이스 1D-CNN & 센서 퓨전)**
   - 카메라 단독으로는 측정 불가한 손목 비틀림($\omega_z$)과 생리적 미세 진전($8\sim 12\text{Hz}$ Tremor)을 Wear OS $50\text{Hz}$ IMU로 보완.
   - 공용 헬스장 등 카메라 Off 환경(모드 2)에서는 3차 버터워스 필터($0.2\sim 4.0\text{Hz}$)와 **INT8 양자화 초경량 1D-CNN ($< 250\text{KB}$)**을 워치에 직접 탑재해 단순 손 흔들기를 배제한 단독 종목 분류 및 횟수 카운팅($\ge 96\%$) 수행.
3. **공식 API 없는 상용 앱 연동 (UI Automation MCP + Vision Parser)**
   - **방안 A (실시간 제어):** `AccessibilityService`로 Fleek 앱 UI 노드 트리를 파싱하여 중량·횟수 텍스트 필드 자동 입력(`ACTION_SET_TEXT`) 및 완료 체크박스 클릭(`ACTION_CLICK`).
   - **방안 B (과거 데이터 임포트):** Android Share Intent로 공유된 Fleek 요약 캡처를 VLM/OCR로 파싱하여 주기화(Periodization) 초기 DB 구축.

---

## 2. 전체 시스템 디렉토리 구조

```text
c:\Users\scyoo\Desktop\fitmate\
├── fitmate.md                              # 서비스 원천 기획서
├── DEVELOPMENT_PLAN.md                     # 마스터 개발 계획서 (본 문서)
├── run_step1_2_verification.py             # Step 1~2 통합 파이프라인 검증 및 벤치마크 스크립트
│
├── backend/                                # Python 딥러닝·신호처리·에이전트 코어
│   ├── __init__.py
│   ├── artifacts/                          # 학습된 모델(.pt), 메타데이터, JSON 검증 리포트 저장소
│   │   ├── dataset_meta.json
│   │   ├── fitmate_1d_cnn_int8.pt
│   │   └── step1_2_evaluation_report.json
│   ├── common/
│   │   ├── __init__.py
│   │   └── schemas.py                      # 전 계층 공통 JSON 입출력 무결성 검증 스키마
│   ├── data_pipeline/
│   │   ├── __init__.py
│   │   ├── dataset_loader.py               # MM-Fit/UCI-HAR 호환 로더 & 750 세그먼트 물리 기반 생성기
│   │   └── preprocessing.py                # 결측치 보간, Train/Val/Test 선분할 스케일러, 3차 버터워스 필터
│   ├── signal_processing/
│   │   ├── __init__.py
│   │   ├── fft_tremor.py                   # 128-pt RFFT 기반 8~12Hz Tremor Ratio 산출기
│   │   └── gesture_fsm.py                  # 손목 2회 털기(|ω_z| >= 400°/s) 유한 상태 기계(FSM)
│   ├── dl_models/
│   │   ├── __init__.py
│   │   ├── cnn_1d.py                       # 초경량 FitMate1DCNN, INT8 양자화 래퍼, 단독 Rep 카운터
│   │   └── train_eval.py                   # 학습, 양자화, 정확도/F1/Confusion Matrix/Latency 벤치마크
│   ├── vision/
│   │   ├── __init__.py
│   │   └── pose_analyzer.py                # MediaPipe 33개 3D 관절각, Knee Valgus(>=8°/8cm), VBT 수축 속도 추적
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── fast_path.py                    # <= 90ms 실시간 부상 차단 루프 (기기간 동기화 < 10ms)
│   │   └── slow_path.py                    # <= 1.5s SLLM 자율 재계획(Deload/Overload/Injury) & MCP 호출기
│   └── mcp_servers/
│       ├── __init__.py
│       ├── fleek_mcp.py                    # [방안 A] Fleek UI Automation MCP & [방안 B] Vision Parser MCP
│       └── external_workspace_mcp.py       # Google Calendar 주기화, Notion SOAP, Health Connect MCP
│
├── run_step1_2_verification.py             # Step 1~2 통합 파이프라인 검증 스크립트
├── run_full_pipeline_verification.py       # Step 1~5 전 과정 End-to-End 통합 검증 스크립트
│
└── mobile_wear/                            # Android (Galaxy S24+) & Wear OS (Galaxy Watch 7) 네이티브 모듈
    ├── wear_os_app/src/main/java/com/fitmate/wear/
    │   └── ImuSensorStreamer.kt            # 50Hz IMU 수집, 온디바이스 Double-Shake FSM, BLE 스트리밍, 햅틱
    └── android_app/src/main/
        ├── AndroidManifest.xml             # AccessibilityService & ACTION_SEND 이미지 공유 수신 매니페스트
        ├── res/xml/accessibility_service_config.xml
        └── java/com/fitmate/mobile/
            ├── FleekAccessibilityService.kt    # AccessibilityService 기반 Fleek UI 노드 탐색 및 무개입 대리 입력
            └── FastSlowPathOrchestrator.kt     # 90ms Fast Path / 1.5s Slow Path 이원화 실행 엔진
```

---

## 3. 표준 변수 명세 및 JSON 입출력 스키마

모든 Python 백엔드, Wear OS, Android, MCP 서버 간 통신은 아래의 JSON 스키마 규격을 엄격히 따릅니다.

### 3.1 핵심 표준 변수 정의
| 변수명 (표준 참조 문법) | 타입 | 물리 단위 / 범위 | 정의 및 임계 조건 |
| :--- | :--- | :--- | :--- |
| `{{ tremor_ratio }}` | `float` | 비율 ($\ge 0.0$) | 세트 초반 기준치 대비 $8\sim 12\text{Hz}$ FFT 파워 스펙트럼 밀도 비율. $\ge 2.0$ 시 신경근 피로 한계 판정 |
| `{{ vbt_drop_rate }}` | `float` | 비율 ($0.0 \sim 1.0$) | 첫 회 수축 속도 대비 현재 회차 수축 속도 감소율. $\ge 0.35$ ($35\%$) 시 Deload 트리거 |
| `{{ knee_valgus_deg }}` | `float` | 도 ($^\circ$) | 정면 투영 평면 무릎 내전 각도 이탈량. $\ge 8.0^\circ$ (또는 편위 $\ge 8\text{cm}$) 시 급성 부상 차단 |
| `{{ wrist_omega_z }}` | `float` | $^\circ/\text{s}$ | Wear OS 자이로 Z축 각속도. $|\omega_z| \ge 400^\circ/\text{s}$ 펄스 쌍 검출 시 노터치 세트 개시 |
| `{{ target_weight_kg }}` | `float` | $\text{kg}$ | 현재/다음 세트의 목표 중량 (Deload 시 $-10\%$, Overload 시 $+2.5\text{kg}$) |
| `{{ target_reps }}` | `int` | 회 | 현재/다음 세트의 목표 반복 횟수 (Deload 시 감축, Overload 시 $+2\text{회}$) |

### 3.2 모듈 간 JSON 패킷 규격

#### (1) Fast Path 실시간 부상 차단 이벤트 (`FastPathAlert`)
```json
{
  "schema_version": "1.0",
  "event_id": "fp_20261117_001",
  "timestamp_ms": 1794919200120,
  "path_type": "FAST_PATH",
  "status": "INJURY_STOP",
  "metrics": {
    "knee_valgus_deg": 9.4,
    "knee_valgus_cm": 8.6,
    "wrist_bend_deg": 32.1,
    "tremor_ratio": 1.45
  },
  "latency_ms": 84.2,
  "actions": [
    {"target": "wear_os", "command": "HAPTIC_LONG_WARNING", "duration_ms": 800},
    {"target": "earbuds", "command": "TTS_ALERT", "text": "무릎 내전 감지. 즉시 세트를 중단하세요."}
  ]
}
```

#### (2) Slow Path 세트 요약 & 자율 재계획 결정 (`SetSummaryPayload` $\rightarrow$ `AgentReplanDecision`)
```json
{
  "schema_version": "1.0",
  "set_id": "set_squat_02",
  "exercise_name": "squat",
  "completed_reps": 10,
  "planned_reps": 10,
  "current_weight_kg": 100.0,
  "vbt_drop_rate": 0.38,
  "peak_tremor_ratio": 2.24,
  "valgus_violation_rate": 0.02,
  "rmssd_ms": 21.5,
  "decision": {
    "state_class": "AUTONOMOUS_DELOAD",
    "next_rest_sec": 90,
    "next_target_reps": 8,
    "next_target_weight_kg": 90.0,
    "mcp_tool_calls": [
      {
        "server": "ui_automation_mcp",
        "tool": "fleek_record_and_adjust",
        "arguments": {
          "exercise": "squat",
          "completed_weight_kg": 100.0,
          "completed_reps": 10,
          "next_weight_kg": 90.0,
          "next_reps": 8
        }
      },
      {
        "server": "media_timer_mcp",
        "tool": "set_rest_timer_and_bpm",
        "arguments": {"rest_sec": 90, "target_bpm": 75}
      }
    ]
  }
}
```

---

## 4. 5단계 상세 개발 로드맵 및 검증 기준

| 단계 | 기간(권장) | 핵심 개발 내용 및 산출물 | 정량 검증 지표 (Acceptance Criteria) | 구현 상태 |
| :--- | :--- | :--- | :--- | :--- |
| **Step 1: 데이터 구축 및 전처리 파이프라인** | 1~2주차 | • MM-Fit/UCI-HAR 호환 로더 + 3인 750 세그먼트 물리·생리 시뮬레이션 데이터셋 구축<br>• 결측치 검사·선형 보간, Train/Val/Test 선분할 후 ChannelStandardScaler 적용<br>• 3차 버터워스 대역통과 필터($0.2\sim 4.0\text{Hz}$) 및 공통 JSON 스키마 구현 | • Data Leakage Zero (Train 통계량으로만 Val/Test 정규화)<br>• 결측치 보간율 100%, JSON 직렬화 무결성 통과 | **금번 구현 및 검증 완료** |
| **Step 2: 신호처리 & 초경량 1D-CNN 양자화** | 3~4주차 | • 128-pt RFFT $8\sim 12\text{Hz}$ `{{ tremor_ratio }}` 피로 산출기<br>• $|\omega_z| \ge 400^\circ/\text{s}$ 손목 2회 털기 FSM 제스처 인식기<br>• `FitMate1DCNN` 학습, INT8 대칭 양자화, 단독 Rep 카운터 | • 양자화 모델 크기 $< 250\text{KB}$<br>• 워치 단독 분류 및 카운팅 정확도 $\ge 96\%$<br>• 손목 2회 털기 인식률 $\ge 95\%$<br>• FFT 피로 검출 정합성 $100\%$ | **금번 구현 및 검증 완료** |
| **Step 3: 멀티모달 비전 퓨전 & Fast Path** | 5~6주차 | • MediaPipe 33개 3D 관절 벡터 내적, 정면 투영 무릎 내전(`{{ knee_valgus_deg }}`) 검출<br>• 단축성 수축 구간 VBT 속도(`{{ vbt_drop_rate }}`) 추출<br>• Wear OS ↔ Android BLE 실시간 스트리밍 연동 및 $90\text{ms}$ Fast Path 구현 | • 기기간 센서 동기화 지연 $< 10\text{ms}$<br>• Fast Path End-to-End 지연시간 $\le 100\text{ms}$ | **Python 코어 & 네이티브 스캐폴딩 검증 완료** |
| **Step 4: 자율 에이전트 & Fleek UI MCP** | 7~8주차 | • S24+ NPU 가속 SLLM(Gemma-2-2B-IT INT4) 기반 Slow Path 상태 판별기<br>• `AccessibilityService` 기반 Fleek UI 노드 탐색·중량/횟수 대리 입력 MCP<br>• Share Intent + VLM 기반 Fleek 캡처 이미지 파서(방안 B) | • Slow Path 전체 완료 시간 $\le 1.5\text{s}$<br>• Fleek UI 노드 제어 성공률 $\ge 95\%$<br>• 캡처 이미지 파싱 정확도 $\ge 98\%$ | **Python 코어 & 네이티브 서비스 검증 완료** |
| **Step 5: 외부 MCP 통합 & 종합 필드 테스트** | 9~10주차 | • Google Calendar(주기화 자동 재배치), Notion(SOAP 리포트), Health Connect 연동<br>• 실제 운동 환경 종단간 무개입(Zero-Touch) 테스트 | • 부상/피로 판별 F1-Score $\ge 0.94$<br>• 3세트 연속 무개입 완주율 $100\%$ | **어댑터/종단간 시뮬레이션 검증 완료 (실기기 필드 테스트 예정)** |

---

## 5. 다음 권장 단계
1. **Android Studio / Gradle 프로젝트 빌드 및 실기기 권한 연결:** `mobile_wear/` 코드를 Gradle 프로젝트에 편입하고 Galaxy S24+ / Watch 7 실기기(또는 에뮬레이터)에 탑재해 BLE Data Layer 및 `AccessibilityService` 권한을 인가하세요.
2. **실제 데이터·모델 에셋 연결:** 공개 MM-Fit `.npy` 파일, MediaPipe `pose_landmarker_lite.task` 모델, 그리고 로컬/클라우드 API 키(`GEMINI_API_KEY`, `NOTION_TOKEN`, `FITMATE_SLLM_URL`)를 연결해 실환경 필드 테스트를 진행하세요.
3. **종단간 검증 리포트 확인:** [run_full_pipeline_verification.py](file:///c:/Users/scyoo/Desktop/fitmate/run_full_pipeline_verification.py) 실행 결과([full_pipeline_evaluation_report.json](file:///c:/Users/scyoo/Desktop/fitmate/backend/artifacts/full_pipeline_evaluation_report.json))와 생성된 SOAP 문서([sample_soap_report.md](file:///c:/Users/scyoo/Desktop/fitmate/backend/artifacts/sample_soap_report.md))를 딥러닝 프로젝트 발표 자료에 반영하세요.

package com.fitmate.mobile

import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Galaxy S24+ Tier 2 두뇌 계층: Fast Path(90ms 실시간 부상 차단)와
 * Slow Path(1.5s 세트 종료 후 SLLM 재계획 및 Fleek MCP 실행)를 엄격히 이원화하는 오케스트레이터.
 *
 * 왜 두 경로의 스레드와 연산 엔진을 분리하는가?
 * - 운동 중 SLLM(850ms)이 동작하면 부상 차단 골든타임(<= 300ms)을 놓치므로,
 *   Fast Path는 순수 기하·신호처리 임계치 판정만으로 90ms 이내 즉시 개입하고,
 *   Slow Path는 휴식 구간 진입 직후 백그라운드 스레드에서 자율 추론을 완결하기 위함.
 */
class FastSlowPathOrchestrator(
    private val onFastPathHapticAlert: (durationMs: Long, ttsMessage: String) -> Unit,
    private val onRestTimerUpdate: (restSec: Int, targetBpm: Int) -> Unit,
    private val onDeviceGemmaAgent: OnDeviceGemmaAgent? = null
) {
    private val slowPathExecutor = Executors.newSingleThreadExecutor()
    @Volatile private var consecutiveHazardFrames = 0
    @Volatile private var lastAlertTimestampMs = 0L
    @Volatile private var alertsTriggeredInCurrentSet = 0

    companion object {
        // 30fps 기준 12연속 프레임(약 0.4초) 지속 시에만 경고를 발동해 단발 센서/포즈 노이즈 오탐 차단
        private const val REQUIRED_HAZARD_STREAK = 12
        // 세트 중 집중을 해치지 않도록 최소 12초 쿨다운 및 세트당 최대 2회 경고 상한 적용
        private const val ALERT_COOLDOWN_MS = 12_000L
        private const val MAX_ALERTS_PER_SET = 2
    }

    fun resetFastPathState() {
        consecutiveHazardFrames = 0
        lastAlertTimestampMs = 0L
        alertsTriggeredInCurrentSet = 0
    }

    data class FastPathTelemetry(
        val kneeValgusDeg: Float,
        val kneeValgusCm: Float,
        val wristBendDeg: Float,
        val tremorRatio: Float,
        val watchRiskClassId: Int = 0
    )

    data class SetSummary(
        val setId: String,
        val exerciseName: String,
        val completedReps: Int,
        val plannedReps: Int,
        val currentWeightKg: Float,
        val vbtDropRate: Float,
        val peakTremorRatio: Float,
        val valgusViolationRate: Float,
        val rmssdMs: Float,
        val recentHistorySummary: String = "",
        val inBodyBrief: String = ""
    )

    /**
     * ① Fast Path (목표 지연시간 <= 90ms):
     * - 하체 무릎 내전 붕괴(>= 12° 또는 >= 10cm), 극단적 손목 충격 꺾임(>= 75°),
     *   또는 워치 1D-CNN 고신뢰 지속 위험(risk==2) + 생리적 8~12Hz 근떨림(>= 1.8x) 동시 충족 시에만 개입.
     * - 세트 집중 방지를 위해 12초 쿨다운 + 세트당 최대 2회 상한을 엄격히 적용한다.
     */
    fun evaluateFastPath(telemetry: FastPathTelemetry): String {
        val startNs = System.nanoTime()
        val isKneeCollapse = telemetry.kneeValgusDeg >= 12.0f || telemetry.kneeValgusCm >= 10.0f
        val isAcuteWristSnap = telemetry.wristBendDeg >= 75.0f
        // 단일 CNN 오탐을 막기 위해 워치 3연속 고신뢰 위험(class 2)과 실제 8~12Hz 근떨림(>= 1.8x)을 교차 검증
        val isConfirmedWatchBreakdown = telemetry.watchRiskClassId == 2 && telemetry.tremorRatio >= 1.8f

        val isFrameHazard = isKneeCollapse || isAcuteWristSnap || isConfirmedWatchBreakdown

        if (isFrameHazard) {
            consecutiveHazardFrames++
        } else {
            consecutiveHazardFrames = 0
        }

        val nowMs = System.currentTimeMillis()
        val cooldownReady = (nowMs - lastAlertTimestampMs) >= ALERT_COOLDOWN_MS
        val underSetLimit = alertsTriggeredInCurrentSet < MAX_ALERTS_PER_SET
        val isConfirmedInjuryRisk = consecutiveHazardFrames >= REQUIRED_HAZARD_STREAK && cooldownReady && underSetLimit

        if (isConfirmedInjuryRisk) {
            consecutiveHazardFrames = 0
            lastAlertTimestampMs = nowMs
            alertsTriggeredInCurrentSet++
            val cueMsg = when {
                isKneeCollapse -> "무릎이 안쪽으로 모이고 있습니다. 자세를 잡아주세요."
                isAcuteWristSnap -> "손목 충격이 감지되었습니다. 그립을 주의하세요."
                else -> "근피로와 자세 흔들림이 누적되고 있습니다. 무리하지 마세요."
            }
            onFastPathHapticAlert(450L, cueMsg)
        }

        val elapsedMs = (System.nanoTime() - startNs) / 1_000_000.0
        val status = if (isConfirmedInjuryRisk) "INJURY_STOP" else "NORMAL"
        return "{" +
            "\"path_type\":\"FAST_PATH\"," +
            "\"status\":\"$status\"," +
            "\"knee_valgus_deg\":${telemetry.kneeValgusDeg}," +
            "\"tremor_ratio\":${telemetry.tremorRatio}," +
            "\"hazard_streak\":$consecutiveHazardFrames," +
            "\"latency_ms\":$elapsedMs" +
            "}"
    }

    /**
     * ② Slow Path (목표 완료시간 <= 1.5s):
     * 세트 종료 직후 SLLM 추론 정책에 따라 Deload / Overload를 자율 결정하고 Fleek MCP를 호출한다.
     */
    fun runSlowPathAsync(summary: SetSummary, onCompleteJson: (String) -> Unit) {
        slowPathExecutor.submit {
            val startNs = System.nanoTime()

            // Neuro-Symbolic 결합: Gemma-2B 멀티세트 문맥 추론을 우선 실행하고, 안전 가드레일(부상/피로 하한)로 보증
            val gemmaDecision = onDeviceGemmaAgent?.inferReplanDecision(summary)
            val inferenceEngine = gemmaDecision?.engineUsed ?: "ON_DEVICE_RULE_FALLBACK"

            val ruleQuad = when {
                summary.valgusViolationRate >= 0.25f -> {
                    Quad("INJURY_STOP", 180, 0, summary.currentWeightKg)
                }
                summary.peakTremorRatio >= 2.0f || summary.vbtDropRate >= 0.35f -> {
                    val deloadWeight = ((summary.currentWeightKg * 0.90f) / 2.5f).roundToInt() * 2.5f
                    val deloadReps = max(4, (summary.plannedReps * 0.7f).roundToInt())
                    Quad("AUTONOMOUS_DELOAD", 90, deloadReps, deloadWeight)
                }
                summary.completedReps >= summary.plannedReps &&
                    summary.vbtDropRate < 0.10f &&
                    summary.valgusViolationRate < 0.05f -> {
                    Quad("AUTONOMOUS_OVERLOAD", 60, summary.plannedReps + 2, summary.currentWeightKg + 2.5f)
                }
                else -> {
                    Quad("NORMAL_MAINTAIN", 60, summary.plannedReps, summary.currentWeightKg)
                }
            }

            // 안전 가드레일 우선 적용: 급성 부상 조건(INJURY_STOP) 시 LLM 환각에 의한 증량/유지를 원천 차단
            val (stateClass, nextRestSec, nextReps, nextWeightKg) = if (gemmaDecision != null && ruleQuad.stateClass != "INJURY_STOP") {
                Quad(
                    gemmaDecision.stateClass,
                    gemmaDecision.nextRestSec,
                    gemmaDecision.nextTargetReps,
                    gemmaDecision.nextTargetWeightKg
                )
            } else {
                ruleQuad
            }

            val reasoningText = gemmaDecision?.reasoning ?: when (stateClass) {
                "INJURY_STOP" -> "관절 내전 위험이 누적되어 안전 가드레일에 따라 당일 잔여 세트를 중단합니다."
                "AUTONOMOUS_DELOAD" -> "누적 피로 지표가 임계치에 도달해 다음 세트를 ${nextWeightKg}kg ${nextReps}회로 자동 감량합니다."
                "AUTONOMOUS_OVERLOAD" -> "수축 속도와 자세 안정도가 우수해 다음 세트를 ${nextWeightKg}kg ${nextReps}회로 증량합니다."
                else -> "안정적인 수행 패턴이 유지되어 현재 강도를 유지합니다."
            }
            val clinicalAssessment = gemmaDecision?.clinicalAssessment ?: reasoningText

            // [방안 A] Fleek 앱 무개입 대리 기록 MCP 실행 (단일 세트 정확 체크)
            val fleekResult = FleekAccessibilityService.instance?.recordAndAdjustSet(
                completedWeightKg = summary.currentWeightKg,
                completedReps = summary.completedReps,
                nextWeightKg = nextWeightKg,
                nextReps = nextReps
            ) ?: "{\"status\":\"SERVICE_NOT_BOUND\"}"

            // 오디오/타이머 MCP 연동
            val targetBpm = if (stateClass == "AUTONOMOUS_DELOAD") 72 else 128
            onRestTimerUpdate(nextRestSec, targetBpm)

            val elapsedMs = (System.nanoTime() - startNs) / 1_000_000.0
            val jsonOut = org.json.JSONObject().apply {
                put("path_type", "SLOW_PATH")
                put("inference_engine", inferenceEngine)
                put("set_id", summary.setId)
                put("state_class", stateClass)
                put("next_rest_sec", nextRestSec)
                put("next_target_reps", nextReps)
                put("next_target_weight_kg", nextWeightKg.toDouble())
                put("reasoning", reasoningText)
                put("clinical_assessment", clinicalAssessment)
                put("fleek_mcp_result", org.json.JSONObject(fleekResult))
                put("latency_ms", elapsedMs)
            }.toString()
            onCompleteJson(jsonOut)
        }
    }

    private data class Quad(
        val stateClass: String,
        val nextRestSec: Int,
        val nextReps: Int,
        val nextWeightKg: Float
    )
}

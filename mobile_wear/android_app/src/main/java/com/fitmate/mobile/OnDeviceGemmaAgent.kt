package com.fitmate.mobile

import android.content.Context
import android.util.Log
import com.google.mediapipe.tasks.genai.llminference.LlmInference
import org.json.JSONObject
import java.io.File
import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Galaxy S24+ Tier 2 순수 온디바이스 SLLM(Gemma-2-2B-IT INT8/INT4, GPU/NPU 가속) 추론 래퍼.
 *
 * 왜 Neuro-Symbolic 구조로 최근 멀티세트 히스토리를 Gemma-2B에 주입하는가?
 * - 단일 세트의 급성 부상/피로 안전 임계치는 결정론적 가드레일로 100% 보장하되,
 *   최근 3~5세트 누적 추세(중량·VBT·떨림 변화)를 종합 해석한 맥락 기반 처방,
 *   개인화 한국어 코칭 발화(coaching_tts), 정형외과 SOAP Assessment 소견 생성은
 *   온디바이스 SLLM의 고유 추론 능력으로 수행하기 위함.
 */
class OnDeviceGemmaAgent(context: Context) {

    data class GemmaDecision(
        val stateClass: String,
        val nextRestSec: Int,
        val nextTargetReps: Int,
        val nextTargetWeightKg: Float,
        val reasoning: String,
        val clinicalAssessment: String,
        val engineUsed: String
    )

    companion object {
        private const val TAG = "FitMateGemma"
        private val MODEL_CANDIDATE_NAMES = listOf(
            "gemma2-2b-it-gpu-int8.bin",
            "gemma2-2b-it-gpu-int4.bin",
            "gemma2-2b-it-cpu-int8.bin"
        )
        private val VALID_STATES = setOf(
            "INJURY_STOP",
            "AUTONOMOUS_DELOAD",
            "AUTONOMOUS_OVERLOAD",
            "NORMAL_MAINTAIN"
        )
    }

    private val appContext = context.applicationContext
    @Volatile
    private var llmInference: LlmInference? = null
    @Volatile
    var loadStatus: String = "STANDBY_LOW_RAM"
        private set
    private val initExecutor = Executors.newSingleThreadExecutor()

    val isModelLoaded: Boolean
        get() = llmInference != null

    /**
     * 12GB RAM 기기(가용 ~5GB)에서 2.6GB INT8 GPU 모델 상시 점유로 인한
     * Android LMK의 Fleek 백그라운드 강제 종료를 방지하기 위해 온디맨드 로드를 지원한다.
     */
    fun loadModelAsync(onStateChanged: (String) -> Unit = {}) {
        if (llmInference != null || loadStatus == "LOADING") {
            onStateChanged(loadStatus)
            return
        }
        loadStatus = "LOADING"
        onStateChanged(loadStatus)
        initExecutor.execute {
            val searchDirs = listOf(
                File("/data/local/tmp/llm"),
                File(appContext.filesDir, "llm")
            )
            val modelFile = findModelFile(searchDirs)
            if (modelFile != null) {
                try {
                    Log.i(TAG, "Loading On-Device Gemma-2B from ${modelFile.absolutePath} (${modelFile.length()} bytes)")
                    val options = LlmInference.LlmInferenceOptions.builder()
                        .setModelPath(modelFile.absolutePath)
                        .setMaxTokens(512)
                        .build()
                    llmInference = LlmInference.createFromOptions(appContext, options)
                    loadStatus = "LOADED:${modelFile.name}"
                    Log.i(TAG, "Gemma-2B LlmInference initialized successfully: $loadStatus")
                } catch (t: Throwable) {
                    llmInference = null
                    loadStatus = "ERROR:${t.javaClass.simpleName}"
                    Log.e(TAG, "Failed to initialize Gemma-2B LlmInference", t)
                }
            } else {
                loadStatus = "MODEL_NOT_FOUND"
                Log.w(TAG, "No Gemma model binary found in /data/local/tmp/llm or filesDir/llm")
            }
            onStateChanged(loadStatus)
        }
    }

    fun unloadModel(onStateChanged: (String) -> Unit = {}) {
        try {
            llmInference?.close()
        } catch (_: Throwable) {
        }
        llmInference = null
        loadStatus = "STANDBY_LOW_RAM"
        onStateChanged(loadStatus)
    }

    private fun findModelFile(searchDirs: List<File>): File? {
        for (dir in searchDirs) {
            for (name in MODEL_CANDIDATE_NAMES) {
                val f = File(dir, name)
                if (f.exists() && f.length() > 10_000_000L) return f
            }
            val anyGemmaBin = dir.listFiles()?.firstOrNull { f ->
                f.isFile &&
                    f.length() > 10_000_000L &&
                    f.name.lowercase().let { it.endsWith(".bin") || it.endsWith(".task") }
            }
            if (anyGemmaBin != null) return anyGemmaBin
        }
        return null
    }

    fun inferReplanDecision(summary: FastSlowPathOrchestrator.SetSummary): GemmaDecision? {
        val llm = llmInference ?: return null
        val prompt = buildPrompt(summary)
        return try {
            val raw = llm.generateResponse(prompt)
            Log.i(TAG, "Gemma raw response: ${raw.take(220)}")
            parseDecisionJson(raw, "ON_DEVICE_GEMMA_2B_NPU")
        } catch (t: Throwable) {
            Log.e(TAG, "Gemma inference failed", t)
            null
        }
    }

    /**
     * 온디바이스 Gemma-2B가 로드되어 있을 때, 오늘의 Fleek 종목 기록·FitMate 자세/피로 점수·
     * 최신 인바디 체성분을 통합해 개인화된 한국어 일일 종합 총평(2~3문장)을 생성한다.
     */
    fun generateDailyCoachingSummary(date: String, ctx: DailyReportRepository.PromptContext): String? {
        val llm = llmInference ?: return null
        val prompt = "You are FitMate On-Device Sports Science & Personal Training AI.\n" +
            "Write a concise, practical Korean daily workout evaluation (2 to 3 sentences, plain Korean text without markdown or JSON).\n" +
            "Explicitly connect the user's InBody body composition with today's workout volume/fatigue and give one concrete action for the next session.\n" +
            "Date: $date\n" +
            "InBody Profile: ${ctx.inbodyBrief}\n" +
            "Fleek Workouts: ${ctx.fleekBrief}\n" +
            "FitMate AI Telemetry: ${ctx.fitmateBrief}\n" +
            "Korean Coaching Summary:"
        return try {
            val raw = llm.generateResponse(prompt).trim()
            raw.takeIf { it.length >= 10 }?.take(420)
        } catch (t: Throwable) {
            Log.e(TAG, "Gemma daily coaching summary failed", t)
            null
        }
    }

    private fun buildPrompt(s: FastSlowPathOrchestrator.SetSummary): String {
        val deloadW = ((s.currentWeightKg * 0.90f) / 2.5f).roundToInt() * 2.5f
        val deloadR = max(4, (s.plannedReps * 0.70f).roundToInt())
        val overloadW = s.currentWeightKg + 2.5f
        val overloadR = s.plannedReps + 2
        val historyCtx = if (s.recentHistorySummary.isBlank()) "None (first set in session)" else s.recentHistorySummary
        val inBodyCtx = if (s.inBodyBrief.isBlank()) "Not available" else s.inBodyBrief

        return "You are FitMate Neuro-Symbolic On-Device Coaching Agent.\n" +
            "Analyze BOTH the multi-set cumulative trend, user InBody composition, AND the current set telemetry.\n" +
            "Safety Guardrail Policy:\n" +
            "1) INJURY_STOP if valgus_violation_rate >= 0.25 -> next_rest_sec=180, next_target_reps=0, next_target_weight_kg=${s.currentWeightKg}\n" +
            "2) AUTONOMOUS_DELOAD if peak_tremor_ratio >= 2.0 or vbt_drop_rate >= 0.35 or consecutive fatigue trend -> next_rest_sec=90, next_target_reps=$deloadR, next_target_weight_kg=$deloadW\n" +
            "3) AUTONOMOUS_OVERLOAD if completed_reps >= planned_reps and vbt_drop_rate < 0.10 and valgus_violation_rate < 0.05 and peak_tremor_ratio < 1.5 -> next_rest_sec=60, next_target_reps=$overloadR, next_target_weight_kg=$overloadW\n" +
            "4) NORMAL_MAINTAIN otherwise -> next_rest_sec=60, next_target_reps=${s.plannedReps}, next_target_weight_kg=${s.currentWeightKg}\n" +
            "Return ONLY valid JSON with keys: state_class, next_rest_sec, next_target_reps, next_target_weight_kg, reasoning (1 concise Korean coaching sentence referencing multi-set trend), clinical_assessment (1 concise Korean SOAP Assessment sentence).\n" +
            "User InBody Profile: $inBodyCtx\n" +
            "Recent Multi-Set History: $historyCtx\n" +
            "Current Set Telemetry: {\"exercise\":\"${s.exerciseName}\",\"completed_reps\":${s.completedReps}," +
            "\"planned_reps\":${s.plannedReps},\"current_weight_kg\":${s.currentWeightKg}," +
            "\"vbt_drop_rate\":${s.vbtDropRate},\"peak_tremor_ratio\":${s.peakTremorRatio}," +
            "\"valgus_violation_rate\":${s.valgusViolationRate},\"rmssd_ms\":${s.rmssdMs}}"
    }

    private fun parseDecisionJson(raw: String, engineUsed: String): GemmaDecision? {
        val start = raw.indexOf('{')
        val end = raw.lastIndexOf('}')
        if (start < 0 || end <= start) return null
        val obj = JSONObject(raw.substring(start, end + 1))

        val state = obj.optString("state_class")
        if (state !in VALID_STATES) return null
        if (!obj.has("next_rest_sec") || !obj.has("next_target_reps") || !obj.has("next_target_weight_kg")) {
            return null
        }

        val reasoning = obj.optString("reasoning", "멀티세트 누적 추세 기반 On-Device Gemma-2B 판정")
        val clinical = obj.optString("clinical_assessment", reasoning)
        return GemmaDecision(
            stateClass = state,
            nextRestSec = obj.getInt("next_rest_sec"),
            nextTargetReps = obj.getInt("next_target_reps"),
            nextTargetWeightKg = obj.getDouble("next_target_weight_kg").toFloat(),
            reasoning = reasoning,
            clinicalAssessment = clinical,
            engineUsed = engineUsed
        )
    }

    fun close() {
        initExecutor.shutdownNow()
        try {
            llmInference?.close()
        } catch (_: Throwable) {
        }
        llmInference = null
    }
}

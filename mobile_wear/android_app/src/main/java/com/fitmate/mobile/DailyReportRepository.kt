package com.fitmate.mobile

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.roundToInt

/**
 * 날짜별 종합 운동 리포트 영구 저장소(daily_reports_db.json) 및 인바디 연동 스포츠과학 분석 엔진.
 *
 * 왜 Fleek 캐시(fleek_today_workouts.json)와 별도로 날짜별 아카이브 DB를 두는가?
 * - 날짜가 바뀌더라도 과거의 플릭 운동 기록·FitMate 자세/피로 점수·당시 인바디 수치·AI 코칭 리포트를
 *   소실 없이 영구 보존해 사용자가 원하는 날짜의 리포트를 언제든 열람할 수 있게 하기 위함.
 */
object DailyReportRepository {

    private const val ARCHIVE_FILE = "daily_reports_db.json"
    private val dbLock = Any()

    data class ArchivedReportSummary(
        val date: String,
        val updatedAt: String,
        val exerciseCount: Int,
        val setCount: Int,
        val totalVolumeKg: Double,
        val aiScore: Int?,
        val inbodyBrief: String?
    )

    data class ArchivedDailyReport(
        val date: String,
        val updatedAt: String,
        val exerciseCount: Int,
        val setCount: Int,
        val totalVolumeKg: Double,
        val aiScore: Int?,
        val inbodyBrief: String?,
        val renderedReport: String
    )

    data class PromptContext(
        val fleekBrief: String,
        val fitmateBrief: String,
        val inbodyBrief: String
    )

    data class ExerciseSetItem(
        val setNo: Int,
        val weightKg: Double,
        val reps: Int
    )

    data class ExerciseCardItem(
        val title: String,
        val sets: List<ExerciseSetItem>,
        val totalVolumeKg: Double
    )

    data class StructuredAiCoaching(
        val engineLabel: String,
        val headline: String,
        val overallEvaluation: String,
        val inbodySynergy: String,
        val dietBalance: String,
        val trend7Day: String,
        val prescriptions: List<String>,
        val nutritionPlan: String
    )

    data class FitMateSensorSummary(
        val measuredSets: Int,
        val aiScore: Int,
        val gradeLabel: String,
        val avgVbtDropPct: Double,
        val avgTremorRatio: Double,
        val avgValgusPct: Double,
        val overloadCount: Int,
        val deloadCount: Int,
        val injuryCount: Int
    )

    data class DailyReportViewData(
        val date: String,
        val isToday: Boolean,
        val updatedAt: String,
        val inbody: InBodyProfileRepository.InBodySnapshot?,
        val inbodyDelta: InBodyProfileRepository.InBodyDelta?,
        val inbodyHistory: List<InBodyProfileRepository.InBodySnapshot>,
        val diet: DietProfileRepository.DailyDietSnapshot?,
        val recovery: RecoveryProfileRepository.DailyRecoverySnapshot?,
        val readiness: RecoveryProfileRepository.ReadinessAssessment,
        val goalModeTitle: String,
        val goalModeAdvice: String,
        val proteinRangeText: String?,
        val calorieTargetText: String?,
        val exercises: List<ExerciseCardItem>,
        val totalSets: Int,
        val totalVolumeKg: Double,
        val maxWeightExercise: String?,
        val maxWeightKg: Double,
        val relativeStrengthBw: Double?,
        val sensorSummary: FitMateSensorSummary?,
        val aiCoaching: StructuredAiCoaching?,
        val fallbackFatigueAdvice: String,
        val soapText: String
    )

    fun todayDate(): String = SimpleDateFormat("yyyy-MM-dd", Locale.KOREA).format(Date())

    private fun loadRootLocked(context: Context): JSONObject {
        val file = File(context.filesDir, ARCHIVE_FILE)
        if (!file.exists()) return JSONObject().put("reports", JSONObject())
        return try {
            val loaded = JSONObject(file.readText())
            if (!loaded.has("reports")) loaded.put("reports", JSONObject())
            loaded
        } catch (_: Exception) {
            JSONObject().put("reports", JSONObject())
        }
    }

    private fun saveRootLocked(context: Context, root: JSONObject) {
        File(context.filesDir, ARCHIVE_FILE).writeText(root.toString(2))
    }

    /**
     * 기존 fleek_today_workouts.json 및 workout_history_db.json에 존재하는 날짜들을
     * 날짜별 아카이브 DB에 자동 마이그레이션해 누락 없이 기록함에 노출한다.
     */
    fun bootstrapMigration(context: Context) {
        val candidateDates = linkedSetOf<String>()
        try {
            val fleekFile = File(context.filesDir, "fleek_today_workouts.json")
            if (fleekFile.exists()) {
                val d = JSONObject(fleekFile.readText()).optString("date")
                if (d.matches(Regex("""\d{4}-\d{2}-\d{2}"""))) candidateDates.add(d)
            }
        } catch (_: Exception) {
        }
        try {
            val dbFile = File(context.filesDir, "workout_history_db.json")
            if (dbFile.exists()) {
                val sessions = JSONObject(dbFile.readText()).optJSONArray("sessions") ?: JSONArray()
                for (i in 0 until sessions.length()) {
                    val rec = sessions.getJSONObject(i).optString("recorded_at")
                    if (rec.length >= 10) candidateDates.add(rec.substring(0, 10))
                }
            }
        } catch (_: Exception) {
        }

        val existingDates = synchronized(dbLock) {
            val reports = loadRootLocked(context).optJSONObject("reports") ?: JSONObject()
            val set = mutableSetOf<String>()
            val it = reports.keys()
            while (it.hasNext()) set.add(it.next())
            set
        }

        for (d in candidateDates) {
            if (d !in existingDates) {
                refreshAndSaveReport(context, d, useLatestInBody = (d == todayDate()))
            }
        }
    }

    /**
     * Fleek 자율 수집 또는 패시브 동기화 직후 해당 날짜의 종목 데이터를 영구 아카이브에 즉시 반영한다.
     */
    fun upsertFleekExercisesForDate(context: Context, date: String, exercisesObj: JSONObject) {
        synchronized(dbLock) {
            val root = loadRootLocked(context)
            val reports = root.optJSONObject("reports") ?: JSONObject().also { root.put("reports", it) }
            val entry = reports.optJSONObject(date) ?: JSONObject().put("date", date)
            val existingEx = entry.optJSONObject("fleek_exercises") ?: JSONObject()

            val keys = exercisesObj.keys()
            while (keys.hasNext()) {
                val k = keys.next()
                existingEx.put(k, exercisesObj.getJSONObject(k))
            }
            entry.put("fleek_exercises", existingEx)
            reports.put(date, entry)
            saveRootLocked(context, root)
        }
        refreshAndSaveReport(context, date, useLatestInBody = (date == todayDate()))
    }

    /**
     * 지정 날짜의 Fleek 기록, FitMate 센서/자세 이력, 인바디 스냅샷, 선택적 Gemma-2B 서술을 통합해
     * 종합 리포트를 생성하고 daily_reports_db.json에 영구 저장한다.
     */
    fun refreshAndSaveReport(
        context: Context,
        date: String,
        gemmaNarrative: String? = null,
        aiEngineTag: String? = null,
        aiStructuredJson: String? = null,
        useLatestInBody: Boolean = (date == todayDate())
    ): ArchivedDailyReport = synchronized(dbLock) {
        val root = loadRootLocked(context)
        val reports = root.optJSONObject("reports") ?: JSONObject().also { root.put("reports", it) }
        val entry = reports.optJSONObject(date) ?: JSONObject().put("date", date)

        // 1. 해당 날짜의 Fleek 종목 병합 (아카이브 기존값 + fleek_today_workouts.json이 동일 날짜이면 최신 반영)
        val mergedFleek = JSONObject()
        entry.optJSONObject("fleek_exercises")?.let { oldEx ->
            val it = oldEx.keys()
            while (it.hasNext()) {
                val k = it.next()
                mergedFleek.put(k, oldEx.getJSONObject(k))
            }
        }
        try {
            val fleekFile = File(context.filesDir, "fleek_today_workouts.json")
            if (fleekFile.exists()) {
                val fObj = JSONObject(fleekFile.readText())
                if (fObj.optString("date") == date) {
                    val liveEx = fObj.optJSONObject("exercises")
                    if (liveEx != null) {
                        val it = liveEx.keys()
                        while (it.hasNext()) {
                            val k = it.next()
                            mergedFleek.put(k, liveEx.getJSONObject(k))
                        }
                    }
                }
            }
        } catch (_: Exception) {
        }

        // 2. 해당 날짜의 FitMate AI 자세·피로 텔레메트리 집계
        var fitmateSets = 0
        var avgVbt = 0.0
        var avgTr = 0.0
        var avgValgus = 0.0
        var deloadCount = 0
        var overloadCount = 0
        var injuryCount = 0
        try {
            val dbFile = File(context.filesDir, "workout_history_db.json")
            if (dbFile.exists()) {
                val sessions = JSONObject(dbFile.readText()).optJSONArray("sessions") ?: JSONArray()
                for (i in 0 until sessions.length()) {
                    val s = sessions.getJSONObject(i)
                    if (!s.optString("recorded_at").startsWith(date)) continue
                    fitmateSets++
                    avgVbt += s.optDouble("vbt_drop_rate", 0.0)
                    avgTr += s.optDouble("peak_tremor_ratio", 1.0)
                    avgValgus += s.optDouble("valgus_violation_rate", 0.0)
                    when (s.optJSONObject("decision")?.optString("state_class")) {
                        "AUTONOMOUS_DELOAD" -> deloadCount++
                        "AUTONOMOUS_OVERLOAD" -> overloadCount++
                        "INJURY_STOP" -> injuryCount++
                    }
                }
            }
        } catch (_: Exception) {
        }

        var aiScore: Int? = null
        if (fitmateSets > 0) {
            avgVbt /= fitmateSets
            avgTr /= fitmateSets
            avgValgus /= fitmateSets
            aiScore = (100.0 - avgValgus * 60.0 - avgVbt * 30.0 - injuryCount * 15.0)
                .coerceIn(40.0, 100.0).toInt()
        }

        // 3. 인바디 스냅샷 결정 (오늘 리포트는 최신 인바디 자동 반영, 과거 리포트는 당시 저장본 우선 유지)
        val inbodySnapshot: InBodyProfileRepository.InBodySnapshot? = if (useLatestInBody) {
            InBodyProfileRepository.getLatest(context)
                ?: entry.optJSONObject("inbody_snapshot")?.let { parseStoredInBody(it) }
        } else {
            entry.optJSONObject("inbody_snapshot")?.let { parseStoredInBody(it) }
                ?: InBodyProfileRepository.getLatest(context)
        }
        val inbodyDelta = if (date == todayDate()) InBodyProfileRepository.getDeltaFromPrevious(context) else null

        // 4. SOAP 리포트 (오늘 날짜면 최신 SOAP 저장, 과거 날짜면 기존 아카이브 SOAP 보존)
        val soapText = if (date == todayDate()) {
            val soapFile = File(context.filesDir, "latest_soap_report.md")
            if (soapFile.exists()) soapFile.readText().trim() else entry.optString("soap_report", "")
        } else {
            entry.optString("soap_report", "")
        }

        val finalNarrative = gemmaNarrative?.takeIf { it.isNotBlank() }
            ?: entry.optString("ai_narrative", "").takeIf { it.isNotBlank() }
        val finalEngineTag = aiEngineTag?.takeIf { it.isNotBlank() }
            ?: entry.optString("ai_engine_tag", "").takeIf { it.isNotBlank() }

        // 5. 렌더링 리포트 구성 (인바디 + 플릭 + FitMate + 맞춤 영양·회복 가이드)
        val sb = StringBuilder()
        val nowTime = SimpleDateFormat("HH:mm:ss", Locale.KOREA).format(Date())
        val isToday = (date == todayDate())
        sb.appendLine("📅 날짜: $date ${if (isToday) "(오늘)" else "(저장된 기록)"}")
        sb.appendLine("🕒 갱신 시각: $nowTime")
        sb.appendLine()

        // [섹션 1] 인바디 체성분 현황 및 목표 모드
        sb.appendLine("━━ 1. 인바디(체성분) 프로필 ━━")
        val goalMode = evaluateInBodyGoalMode(inbodySnapshot)
        if (inbodySnapshot != null) {
            sb.appendLine("• 최신 체성분: ${inbodySnapshot.shortSummary()}")
            val detailParts = mutableListOf<String>()
            inbodySnapshot.bodyFatKg?.let { detailParts.add("체지방량 ${fmt1(it)}kg") }
            inbodySnapshot.bmi?.let { detailParts.add("BMI ${fmt1(it)}") }
            inbodySnapshot.bmrKcal?.let { detailParts.add("기초대사량 ${it}kcal") }
            if (detailParts.isNotEmpty()) {
                sb.appendLine("• 세부 지표: ${detailParts.joinToString(" | ")}")
            }
            sb.appendLine("• 측정/갱신: ${inbodySnapshot.measuredAt} (${InBodyProfileRepository.sourceLabel(inbodySnapshot.source)})")
            if (inbodyDelta != null) {
                val deltaParts = mutableListOf("체중 ${fmtSigned(inbodyDelta.weightDiffKg)}kg")
                inbodyDelta.muscleDiffKg?.let { deltaParts.add("골격근 ${fmtSigned(it)}kg") }
                inbodyDelta.fatPercentDiff?.let { deltaParts.add("체지방률 ${fmtSigned(it)}%p") }
                sb.appendLine("• 직전 측정(${inbodyDelta.previousMeasuredAt}) 대비: ${deltaParts.joinToString(" | ")}")
            }
            sb.appendLine("• AI 목표 모드: [${goalMode.title}]")
        } else {
            sb.appendLine("• 등록된 인바디 기록이 아직 없습니다.")
            sb.appendLine("  → InBody 앱이나 Samsung Health 체성분 화면을 한 번 열면 자동 최신화됩니다.")
        }

        // [섹션 2] Fleek 운동 기록 + 체중 대비 상대 스트렝스
        sb.appendLine()
        sb.appendLine("━━ 2. Fleek 운동 기록 ━━")
        var fleekExCount = 0
        var fleekSetCount = 0
        var fleekTotalVol = 0.0
        var maxWeightKg = 0.0
        var maxWeightExercise = ""

        val exKeys = mergedFleek.keys()
        while (exKeys.hasNext()) {
            val title = exKeys.next()
            val exObj = mergedFleek.getJSONObject(title)
            val setsArr = exObj.optJSONArray("sets") ?: JSONArray()
            val vol = exObj.optDouble("total_volume_kg", 0.0)
            fleekExCount++
            fleekSetCount += setsArr.length()
            fleekTotalVol += vol

            val setSummary = (0 until setsArr.length()).joinToString(", ") { i ->
                val s = setsArr.getJSONObject(i)
                val setNo = s.optInt("set_no", i + 1)
                val wKg = s.optDouble("weight_kg", 0.0)
                val reps = s.optInt("reps", 0)
                if (wKg > maxWeightKg) {
                    maxWeightKg = wKg
                    maxWeightExercise = title
                }
                val prefix = if (setNo == 0) "W:" else ""
                if (wKg <= 0.0) "${prefix}${reps}회(맨몸)" else "${prefix}${wKg.toInt()}kg×${reps}"
            }
            val volLabel = if (vol > 0.0) "총 ${vol.toInt()}kg" else "맨몸"
            sb.appendLine("• $title (${setsArr.length()}세트 | $volLabel)")
            sb.appendLine("  └ $setSummary")
        }

        if (fleekExCount == 0) {
            sb.appendLine("• 해당 날짜에 저장된 Fleek 기록이 없습니다.")
            if (isToday) {
                sb.appendLine("  → 하단 [플릭 전체 자동 수집]을 눌러 오늘 종목을 자동으로 저장하세요.")
            }
        } else {
            sb.appendLine("▶ Fleek 합계: ${fleekExCount}종목 / ${fleekSetCount}세트 / 총 볼륨 ${fleekTotalVol.toInt()} kg")
            if (inbodySnapshot != null && maxWeightKg > 0.0) {
                val bwRatio = maxWeightKg / inbodySnapshot.weightKg
                val volPerBw = fleekTotalVol / inbodySnapshot.weightKg
                sb.appendLine(
                    "▶ 체중 대비 강도: 최고중량 $maxWeightExercise ${maxWeightKg.toInt()}kg " +
                        "(체중의 ${String.format(Locale.US, "%.2f", bwRatio)}배) | 체중당 볼륨 ${volPerBw.roundToInt()}kg/kg"
                )
            }
        }

        // [섹션 3] FitMate AI 자세·피로 텔레메트리 평가
        sb.appendLine()
        sb.appendLine("━━ 3. FitMate AI 자세·피로 평가 ━━")
        if (fitmateSets > 0 && aiScore != null) {
            val grade = when {
                aiScore >= 90 -> "S (최상)"
                aiScore >= 80 -> "A (우수)"
                aiScore >= 70 -> "B (양호)"
                else -> "C (피로/자세 보완 필요)"
            }
            sb.appendLine("• 종합 AI 점수: ${aiScore}점 / 100점 [$grade]")
            sb.appendLine("• FitMate 계측 세트: ${fitmateSets}세트 (증량 ${overloadCount} / 감량 ${deloadCount} / 부상경고 ${injuryCount})")
            sb.appendLine("• 평균 VBT 저하율: ${String.format(Locale.US, "%.1f%%", avgVbt * 100.0)}")
            sb.appendLine("• 평균 8~12Hz 떨림(TR): ${String.format(Locale.US, "%.2fx", avgTr)}")
            sb.appendLine("• 무릎 내전 위험률: ${String.format(Locale.US, "%.1f%%", avgValgus * 100.0)}")
        } else {
            sb.appendLine("• 해당 날짜에 FitMate 실시간 계측 세트가 없습니다.")
        }

        // [섹션 4] 인바디 × 운동기록 맞춤 AI 평가 및 영양·회복 가이드
        sb.appendLine()
        sb.appendLine("━━ 4. 인바디 맞춤 AI 총평 및 회복 처방 ━━")
        if (!finalNarrative.isNullOrBlank()) {
            if (finalEngineTag?.startsWith("GEMINI") == true || finalNarrative.startsWith("✨")) {
                sb.appendLine(finalNarrative)
            } else {
                sb.appendLine("🤖 On-Device Gemma-2B 종합 분석:")
                sb.appendLine("  $finalNarrative")
            }
            sb.appendLine()
            sb.appendLine("── 정량 기준선(Neuro-Symbolic) ──")
        }
        sb.appendLine(
            buildInBodyTailoredGuidance(
                inbody = inbodySnapshot,
                goalMode = goalMode,
                fleekExCount = fleekExCount,
                fleekSetCount = fleekSetCount,
                fleekTotalVol = fleekTotalVol,
                deloadCount = deloadCount,
                overloadCount = overloadCount,
                injuryCount = injuryCount,
                avgTr = avgTr
            )
        )

        // [섹션 5] 정형외과 SOAP 리포트
        if (soapText.isNotBlank()) {
            sb.appendLine()
            sb.appendLine("━━ 5. 정형외과 SOAP 리포트 ━━")
            sb.appendLine(soapText)
        }

        val rendered = sb.toString().trim()

        // 영구 JSON 갱신 저장
        entry.put("date", date)
        entry.put("updated_at", nowTime)
        entry.put("fleek_exercises", mergedFleek)
        entry.put("fleek_exercise_count", fleekExCount)
        entry.put("fleek_set_count", fleekSetCount)
        entry.put("fleek_total_volume_kg", fleekTotalVol)
        if (aiScore != null) entry.put("ai_score", aiScore) else entry.remove("ai_score")
        if (inbodySnapshot != null) entry.put("inbody_snapshot", inbodySnapshot.toJson())
        DietProfileRepository.getDietForDate(context, date)?.let { dietSnap ->
            entry.put("diet_snapshot", dietSnap.toJson())
        }
        if (!finalNarrative.isNullOrBlank()) entry.put("ai_narrative", finalNarrative)
        if (!finalEngineTag.isNullOrBlank()) entry.put("ai_engine_tag", finalEngineTag)
        if (!aiStructuredJson.isNullOrBlank()) entry.put("ai_structured_json", aiStructuredJson)
        if (soapText.isNotBlank()) entry.put("soap_report", soapText)
        entry.put("rendered_report", rendered)

        reports.put(date, entry)
        saveRootLocked(context, root)

        ArchivedDailyReport(
            date = date,
            updatedAt = nowTime,
            exerciseCount = fleekExCount,
            setCount = fleekSetCount,
            totalVolumeKg = fleekTotalVol,
            aiScore = aiScore,
            inbodyBrief = inbodySnapshot?.shortSummary(),
            renderedReport = rendered
        )
    }

    fun getReport(context: Context, date: String): ArchivedDailyReport? = synchronized(dbLock) {
        val reports = loadRootLocked(context).optJSONObject("reports") ?: return null
        val entry = reports.optJSONObject(date) ?: return null
        val inbodyObj = entry.optJSONObject("inbody_snapshot")
        val inbodyBrief = inbodyObj?.let { parseStoredInBody(it)?.shortSummary() }
        ArchivedDailyReport(
            date = date,
            updatedAt = entry.optString("updated_at", ""),
            exerciseCount = entry.optInt("fleek_exercise_count", 0),
            setCount = entry.optInt("fleek_set_count", 0),
            totalVolumeKg = entry.optDouble("fleek_total_volume_kg", 0.0),
            aiScore = if (entry.has("ai_score")) entry.optInt("ai_score") else null,
            inbodyBrief = inbodyBrief,
            renderedReport = entry.optString("rendered_report", "")
        )
    }

    fun listSavedReports(context: Context): List<ArchivedReportSummary> = synchronized(dbLock) {
        val reports = loadRootLocked(context).optJSONObject("reports") ?: return emptyList()
        val list = mutableListOf<ArchivedReportSummary>()
        val keys = reports.keys()
        while (keys.hasNext()) {
            val date = keys.next()
            val entry = reports.optJSONObject(date) ?: continue
            val inbodyBrief = entry.optJSONObject("inbody_snapshot")?.let { parseStoredInBody(it)?.shortSummary() }
            list.add(
                ArchivedReportSummary(
                    date = date,
                    updatedAt = entry.optString("updated_at", ""),
                    exerciseCount = entry.optInt("fleek_exercise_count", 0),
                    setCount = entry.optInt("fleek_set_count", 0),
                    totalVolumeKg = entry.optDouble("fleek_total_volume_kg", 0.0),
                    aiScore = if (entry.has("ai_score")) entry.optInt("ai_score") else null,
                    inbodyBrief = inbodyBrief
                )
            )
        }
        list.sortedByDescending { it.date }
    }

    fun buildPromptContextForDate(context: Context, date: String): PromptContext = synchronized(dbLock) {
        val reports = loadRootLocked(context).optJSONObject("reports") ?: JSONObject()
        val entry = reports.optJSONObject(date)
        val fleekObj = entry?.optJSONObject("fleek_exercises")
        val fleekParts = mutableListOf<String>()
        if (fleekObj != null) {
            val keys = fleekObj.keys()
            while (keys.hasNext()) {
                val title = keys.next()
                val ex = fleekObj.getJSONObject(title)
                fleekParts.add("$title(${ex.optInt("set_count")}sets, ${ex.optDouble("total_volume_kg").toInt()}kg)")
            }
        }
        val fleekBrief = if (fleekParts.isEmpty()) "No Fleek sets logged" else fleekParts.joinToString("; ")
        val aiScore = entry?.takeIf { it.has("ai_score") }?.optInt("ai_score")
        val fitmateBrief = if (aiScore != null) "FitMate AI score=$aiScore/100" else "No FitMate sensor sets logged"
        val inbodySnap = InBodyProfileRepository.getLatest(context)
            ?: entry?.optJSONObject("inbody_snapshot")?.let { parseStoredInBody(it) }
        val inbodyBrief = inbodySnap?.promptBrief() ?: "No InBody data available"
        PromptContext(fleekBrief, fitmateBrief, inbodyBrief)
    }

    /**
     * Gemini Cloud API(Tier 3)로 전송할 100% 비식별 수치 요약 JSON을 조립한다.
     * 카메라 영상/사진·개인식별정보(PII)를 일절 포함하지 않고,
     * 당일 운동 볼륨·FitMate 생체역학 지표·인바디 변화·최근 7일 아카이브 추세만 담는다.
     */
    fun buildGeminiPayloadForDate(context: Context, date: String): JSONObject {
        // 최신 Fleek/FitMate/인바디가 아카이브에 반영되도록 먼저 동기화
        refreshAndSaveReport(context, date, useLatestInBody = (date == todayDate()))

        return synchronized(dbLock) {
            val root = loadRootLocked(context)
            val reports = root.optJSONObject("reports") ?: JSONObject()
            val entry = reports.optJSONObject(date) ?: JSONObject()

            val payload = JSONObject()
            payload.put("target_date", date)

            // 1. 인바디 최신 수치 및 직전 측정 대비 변화량
            val inbodySnap = if (date == todayDate()) {
                InBodyProfileRepository.getLatest(context)
                    ?: entry.optJSONObject("inbody_snapshot")?.let { parseStoredInBody(it) }
            } else {
                entry.optJSONObject("inbody_snapshot")?.let { parseStoredInBody(it) }
                    ?: InBodyProfileRepository.getLatest(context)
            }
            if (inbodySnap != null) {
                payload.put("inbody_profile", inbodySnap.toJson())
            } else {
                payload.put("inbody_profile", JSONObject.NULL)
            }

            val delta = InBodyProfileRepository.getDeltaFromPrevious(context)
            if (delta != null) {
                payload.put(
                    "inbody_delta_from_previous",
                    JSONObject().apply {
                        put("previous_measured_at", delta.previousMeasuredAt)
                        put("weight_diff_kg", delta.weightDiffKg.toDouble())
                        delta.muscleDiffKg?.let { put("skeletal_muscle_diff_kg", it.toDouble()) }
                        delta.fatPercentDiff?.let { put("body_fat_percent_diff", it.toDouble()) }
                    }
                )
            }

            // 장기 인바디 시계열 추세 (최대 12회 측정 — 골격근·체지방·내장지방·복부지방률·상하체 균형 변화 포함)
            val inbodyHist = InBodyProfileRepository.getHistory(context).takeLast(12)
            if (inbodyHist.isNotEmpty()) {
                val histArr = JSONArray()
                for (h in inbodyHist) {
                    histArr.put(
                        JSONObject().apply {
                            put("measured_at", h.measuredAt)
                            put("weight_kg", h.weightKg.toDouble())
                            h.skeletalMuscleKg?.let { put("skeletal_muscle_kg", it.toDouble()) }
                            h.bodyFatKg?.let { put("body_fat_kg", it.toDouble()) }
                            h.bodyFatPercent?.let { put("body_fat_percent", it.toDouble()) }
                            h.visceralFatLevel?.let { put("visceral_fat_level", it) }
                            h.whr?.let { put("whr", it.toDouble()) }
                            h.inbodyScore?.let { put("inbody_score", it) }
                            h.upperLowerBalance?.let {
                                put("upper_lower_balance", InBodyProfileRepository.balanceCodeLabel(it))
                            }
                            h.upperLrBalance?.let {
                                put("upper_lr_balance", InBodyProfileRepository.balanceCodeLabel(it))
                            }
                            h.lowerLrBalance?.let {
                                put("lower_lr_balance", InBodyProfileRepository.balanceCodeLabel(it))
                            }
                        }
                    )
                }
                payload.put("inbody_history_trend", histArr)
            }

            // 2. 당일 Fleek 전체 종목 및 세트 상세
            val fleekObj = entry.optJSONObject("fleek_exercises") ?: JSONObject()
            val fleekArr = JSONArray()
            val exKeys = fleekObj.keys()
            while (exKeys.hasNext()) {
                val title = exKeys.next()
                fleekArr.put(fleekObj.getJSONObject(title))
            }
            payload.put("today_fleek_workouts", fleekArr)
            payload.put("today_total_exercises", entry.optInt("fleek_exercise_count", 0))
            payload.put("today_total_sets", entry.optInt("fleek_set_count", 0))
            payload.put("today_total_volume_kg", entry.optDouble("fleek_total_volume_kg", 0.0))

            // 2-B. 당일 필라이즈(Pillyze) / Health Connect 식단·영양 섭취량
            val dietSnap = DietProfileRepository.getDietForDate(context, date)
            if (dietSnap != null) {
                payload.put("today_pillyze_diet", dietSnap.toJson())
            } else {
                payload.put("today_pillyze_diet", JSONObject.NULL)
            }

            // 2-C. 수면·회복(Sleep/RHR) 및 오늘 회복 점수(Daily Readiness Score)
            val recoverySnap = RecoveryProfileRepository.getRecoveryForDate(context, date)
                ?: RecoveryProfileRepository.getRecoveryForDate(context, todayDate())
            if (recoverySnap != null) {
                payload.put("today_sleep_recovery", recoverySnap.toJson())
            } else {
                payload.put("today_sleep_recovery", JSONObject.NULL)
            }
            val readiness = RecoveryProfileRepository.computeReadiness(
                recovery = recoverySnap,
                totalSets = entry.optInt("fleek_set_count", 0),
                totalVolumeKg = entry.optDouble("fleek_total_volume_kg", 0.0),
                deloadCount = 0,
                injuryCount = 0,
                diet = dietSnap,
                inbodyWeightKg = inbodySnap?.weightKg
            )
            payload.put(
                "daily_readiness",
                JSONObject().apply {
                    put("score_100", readiness.score)
                    put("grade_label", readiness.gradeLabel)
                    put("intensity_guidance", readiness.intensityGuidance)
                    put("reason_summary", readiness.reasonSummary)
                }
            )

            // 3. 당일 FitMate 실시간 자세·피로 텔레메트리 집계
            var fitSets = 0
            var sumVbt = 0.0
            var sumTr = 0.0
            var sumValgus = 0.0
            var overloadCnt = 0
            var deloadCnt = 0
            var injuryCnt = 0
            try {
                val dbFile = File(context.filesDir, "workout_history_db.json")
                if (dbFile.exists()) {
                    val sessions = JSONObject(dbFile.readText()).optJSONArray("sessions") ?: JSONArray()
                    for (i in 0 until sessions.length()) {
                        val s = sessions.getJSONObject(i)
                        if (!s.optString("recorded_at").startsWith(date)) continue
                        fitSets++
                        sumVbt += s.optDouble("vbt_drop_rate", 0.0)
                        sumTr += s.optDouble("peak_tremor_ratio", 1.0)
                        sumValgus += s.optDouble("valgus_violation_rate", 0.0)
                        when (s.optJSONObject("decision")?.optString("state_class")) {
                            "AUTONOMOUS_OVERLOAD" -> overloadCnt++
                            "AUTONOMOUS_DELOAD" -> deloadCnt++
                            "INJURY_STOP" -> injuryCnt++
                        }
                    }
                }
            } catch (_: Exception) {
            }
            val telemetryObj = JSONObject().apply {
                put("measured_sets", fitSets)
                if (entry.has("ai_score")) put("ai_score_100", entry.optInt("ai_score"))
                if (fitSets > 0) {
                    put("avg_vbt_drop_pct", (sumVbt / fitSets) * 100.0)
                    put("avg_tremor_ratio", sumTr / fitSets)
                    put("avg_valgus_violation_pct", (sumValgus / fitSets) * 100.0)
                }
                put("overload_count", overloadCnt)
                put("deload_count", deloadCnt)
                put("injury_stop_count", injuryCnt)
            }
            payload.put("today_fitmate_telemetry", telemetryObj)

            // 4. 최근 7일 누적 운동 기록 추세 (날짜 내림차순 최대 7일)
            val allDates = mutableListOf<String>()
            val rKeys = reports.keys()
            while (rKeys.hasNext()) allDates.add(rKeys.next())
            val recentDates = allDates.sortedDescending().take(7)

            val historyArr = JSONArray()
            for (d in recentDates) {
                val r = reports.optJSONObject(d) ?: continue
                val exNames = JSONArray()
                val exMap = r.optJSONObject("fleek_exercises")
                if (exMap != null) {
                    val kIt = exMap.keys()
                    while (kIt.hasNext()) exNames.put(kIt.next())
                }
                historyArr.put(
                    JSONObject().apply {
                        put("date", d)
                        put("exercise_titles", exNames)
                        put("set_count", r.optInt("fleek_set_count", 0))
                        put("total_volume_kg", r.optDouble("fleek_total_volume_kg", 0.0))
                        if (r.has("ai_score")) put("ai_score_100", r.optInt("ai_score"))
                        DietProfileRepository.getDietForDate(context, d)?.let { ds ->
                            put("diet_kcal", ds.totalKcal)
                            ds.proteinG?.let { put("diet_protein_g", it.toDouble()) }
                        }
                    }
                )
            }
            payload.put("recent_7day_history", historyArr)
            payload
        }
    }

    private data class InBodyGoalMode(
        val title: String,
        val proteinMinPerKg: Float,
        val proteinMaxPerKg: Float,
        val kcalOffset: Int,
        val trainingAdvice: String
    )

    private fun evaluateInBodyGoalMode(inbody: InBodyProfileRepository.InBodySnapshot?): InBodyGoalMode {
        if (inbody == null) {
            return InBodyGoalMode(
                title = "표준 근성장 모드 (인바디 미연동)",
                proteinMinPerKg = 1.6f,
                proteinMaxPerKg = 2.0f,
                kcalOffset = 0,
                trainingAdvice = "인바디 수치가 연동되면 체지방률·골격근량 비율에 맞춘 정밀 볼륨/영양 처방이 활성화됩니다."
            )
        }
        val fatPct = inbody.bodyFatPercent
        val smmRatio = inbody.skeletalMuscleKg?.let { (it / inbody.weightKg) * 100f }

        return when {
            fatPct != null && fatPct >= 22.0f -> InBodyGoalMode(
                title = "체지방 감량 · 리컴포지션",
                proteinMinPerKg = 2.0f,
                proteinMaxPerKg = 2.2f,
                kcalOffset = -300,
                trainingAdvice = "체지방률(${fmt1(fatPct)}%)을 낮추면서 근손실을 방어하는 구간입니다. 대근육 복합관절 중심의 고볼륨·짧은 휴식(60초)과 운동 후 20분 유산소 병행을 권장합니다."
            )
            (smmRatio != null && smmRatio < 43.0f) || (fatPct != null && fatPct < 13.0f && (inbody.bmi == null || inbody.bmi < 21.5f)) -> InBodyGoalMode(
                title = "근비대 벌크업(점진적 과부하)",
                proteinMinPerKg = 1.8f,
                proteinMaxPerKg = 2.2f,
                kcalOffset = 250,
                trainingAdvice = "골격근량 증대가 최우선인 체성분입니다. 주 종목 6~12회 근비대 구간에서 매주 +2.5kg 점진적 과부하를 노리고 충분한 탄수화물·잉여 열량을 확보하세요."
            )
            smmRatio != null && smmRatio >= 46.0f && (fatPct == null || fatPct <= 17.0f) -> InBodyGoalMode(
                title = "스트렝스 · 퍼포먼스 최적화",
                proteinMinPerKg = 1.8f,
                proteinMaxPerKg = 2.0f,
                kcalOffset = 100,
                trainingAdvice = "골격근 비율(${fmt1(smmRatio)}%)이 매우 우수한 상급 체성분입니다. 고중량 수행 시 VBT 저하율과 8~12Hz 떨림(TR)을 모니터링하며 계획적 디로딩으로 관절 피로를 관리하세요."
            )
            else -> InBodyGoalMode(
                title = "린매스업(균형 근성장)",
                proteinMinPerKg = 1.8f,
                proteinMaxPerKg = 2.0f,
                kcalOffset = 50,
                trainingAdvice = "체지방과 골격근 균형이 안정적입니다. 현재 볼륨을 유지하면서 주 종목 위주로 점진적 증량(Progressive Overload)을 이어가기에 최적의 상태입니다."
            )
        }
    }

    private fun buildInBodyTailoredGuidance(
        inbody: InBodyProfileRepository.InBodySnapshot?,
        goalMode: InBodyGoalMode,
        fleekExCount: Int,
        fleekSetCount: Int,
        fleekTotalVol: Double,
        deloadCount: Int,
        overloadCount: Int,
        injuryCount: Int,
        avgTr: Double
    ): String {
        val sb = StringBuilder()
        sb.appendLine("• 체성분 전략: ${goalMode.trainingAdvice}")

        val fatigueNote = when {
            injuryCount > 0 -> "오늘 부상 위험 자세가 감지되었습니다. 다음 동일 부위 세션은 중량을 10% 감량하고 관절 정렬을 우선하세요."
            deloadCount >= 2 || avgTr >= 2.0 -> "후반부 신경근 피로(떨림/VBT 저하)가 누적되었습니다. 해당 부위는 최소 48~72시간 회복 후 재훈련하세요."
            overloadCount >= 1 -> "수축 속도와 폼 안정도가 우수합니다. 차회 주 종목 +2.5kg 증량을 권장합니다."
            fleekSetCount >= 20 -> "총 ${fleekSetCount}세트(${fleekExCount}종목, ${fleekTotalVol.toInt()}kg)의 고볼륨 세션입니다. 수면 7시간 이상과 충분한 수분·전해질 보충이 중요합니다."
            fleekSetCount in 1..19 -> "총 ${fleekSetCount}세트(${fleekExCount}종목) 수행 완료. 컨디션이 양호하면 다음 세션에서 핵심 복합관절 종목 1~2세트를 추가해 보세요."
            else -> "오늘 수행 기록을 수집하면 체성분과 결합된 정밀 볼륨 평가가 생성됩니다."
        }
        sb.appendLine("• 운동·피로 피드백: $fatigueNote")

        if (inbody != null) {
            val pMin = (inbody.weightKg * goalMode.proteinMinPerKg).roundToInt()
            val pMax = (inbody.weightKg * goalMode.proteinMaxPerKg).roundToInt()
            val baseBmr = inbody.bmrKcal ?: (inbody.weightKg * 23.0f).roundToInt()
            val workoutBonusKcal = (fleekSetCount * 16).coerceIn(0, 480)
            val targetKcal = ((baseBmr * 1.35f).roundToInt() + workoutBonusKcal + goalMode.kcalOffset).coerceAtLeast(1400)
            sb.appendLine("• 맞춤 영양 가이드: 일일 단백질 ${pMin}~${pMax}g | 오늘 권장 섭취열량 약 ${targetKcal}kcal (기초대사량 ${baseBmr}kcal + 운동보정)")
        }
        return sb.toString().trimEnd()
    }

    private fun parseStoredInBody(obj: JSONObject): InBodyProfileRepository.InBodySnapshot? {
        val w = obj.optDouble("weight_kg", Double.NaN)
        if (w.isNaN() || w <= 0.0) return null
        return InBodyProfileRepository.InBodySnapshot(
            measuredAt = obj.optString("measured_at", ""),
            updatedAt = obj.optString("updated_at", ""),
            source = obj.optString("source", "UNKNOWN"),
            weightKg = w.toFloat(),
            skeletalMuscleKg = if (obj.has("skeletal_muscle_kg")) obj.optDouble("skeletal_muscle_kg").toFloat() else null,
            bodyFatKg = if (obj.has("body_fat_kg")) obj.optDouble("body_fat_kg").toFloat() else null,
            bodyFatPercent = if (obj.has("body_fat_percent")) obj.optDouble("body_fat_percent").toFloat() else null,
            bmi = if (obj.has("bmi")) obj.optDouble("bmi").toFloat() else null,
            bmrKcal = if (obj.has("bmr_kcal")) obj.optInt("bmr_kcal") else null,
            inbodyScore = if (obj.has("inbody_score")) obj.optInt("inbody_score") else null,
            heightCm = if (obj.has("height_cm")) obj.optDouble("height_cm").toFloat() else null,
            deviceModel = obj.optString("device_model", "").takeIf { it.isNotBlank() },
            whr = if (obj.has("whr")) obj.optDouble("whr").toFloat() else null,
            visceralFatLevel = if (obj.has("visceral_fat_level")) obj.optInt("visceral_fat_level") else null,
            bodyWaterL = if (obj.has("body_water_l")) obj.optDouble("body_water_l").toFloat() else null,
            proteinKg = if (obj.has("protein_kg")) obj.optDouble("protein_kg").toFloat() else null,
            mineralKg = if (obj.has("mineral_kg")) obj.optDouble("mineral_kg").toFloat() else null,
            upperLowerBalance = if (obj.has("upper_lower_balance")) obj.optInt("upper_lower_balance") else null,
            upperLrBalance = if (obj.has("upper_lr_balance")) obj.optInt("upper_lr_balance") else null,
            lowerLrBalance = if (obj.has("lower_lr_balance")) obj.optInt("lower_lr_balance") else null
        )
    }

    private fun fmt1(v: Float): String = String.format(Locale.US, "%.1f", v)

    private fun fmtSigned(v: Float): String = if (v >= 0f) "+${fmt1(v)}" else fmt1(v)

    /**
     * 전체화면 카드형 리포트 UI(DailyReportActivity)를 위한 구조화 뷰 데이터를 반환한다.
     * 기존 저장본(ai_narrative 텍스트)도 카드 섹션으로 자동 파싱해 과거/현재 리포트 모두 깔끔하게 렌더링한다.
     */
    fun getStructuredReportViewData(context: Context, date: String): DailyReportViewData {
        val isToday = (date == todayDate())
        if (isToday || getReport(context, date) == null) {
            refreshAndSaveReport(context, date, useLatestInBody = isToday)
        }

        return synchronized(dbLock) {
            val root = loadRootLocked(context)
            val reports = root.optJSONObject("reports") ?: JSONObject()
            val entry = reports.optJSONObject(date) ?: JSONObject()

            val inbody = if (isToday) {
                InBodyProfileRepository.getLatest(context)
                    ?: entry.optJSONObject("inbody_snapshot")?.let { parseStoredInBody(it) }
            } else {
                entry.optJSONObject("inbody_snapshot")?.let { parseStoredInBody(it) }
            }
            val delta = if (isToday) InBodyProfileRepository.getDeltaFromPrevious(context) else null
            val goalMode = evaluateInBodyGoalMode(inbody)

            // Fleek 종목 카드 목록 조립
            val exercises = mutableListOf<ExerciseCardItem>()
            var totalSets = 0
            var totalVol = 0.0
            var maxW = 0.0
            var maxEx: String? = null
            val fleekObj = entry.optJSONObject("fleek_exercises")
            if (fleekObj != null) {
                val keys = fleekObj.keys()
                while (keys.hasNext()) {
                    val title = keys.next()
                    val ex = fleekObj.getJSONObject(title)
                    val setsArr = ex.optJSONArray("sets") ?: JSONArray()
                    val setList = mutableListOf<ExerciseSetItem>()
                    for (i in 0 until setsArr.length()) {
                        val s = setsArr.getJSONObject(i)
                        val w = s.optDouble("weight_kg", 0.0)
                        val r = s.optInt("reps", 0)
                        val no = s.optInt("set_no", i + 1)
                        if (w > maxW) {
                            maxW = w
                            maxEx = title
                        }
                        setList.add(ExerciseSetItem(no, w, r))
                    }
                    val vol = ex.optDouble("total_volume_kg", 0.0)
                    totalSets += setList.size
                    totalVol += vol
                    exercises.add(ExerciseCardItem(title, setList, vol))
                }
            }

            // FitMate 당일 센서 텔레메트리 집계
            var fitSets = 0
            var sumVbt = 0.0
            var sumTr = 0.0
            var sumValgus = 0.0
            var overloadCnt = 0
            var deloadCnt = 0
            var injuryCnt = 0
            try {
                val dbFile = File(context.filesDir, "workout_history_db.json")
                if (dbFile.exists()) {
                    val sessions = JSONObject(dbFile.readText()).optJSONArray("sessions") ?: JSONArray()
                    for (i in 0 until sessions.length()) {
                        val s = sessions.getJSONObject(i)
                        if (!s.optString("recorded_at").startsWith(date)) continue
                        fitSets++
                        sumVbt += s.optDouble("vbt_drop_rate", 0.0)
                        sumTr += s.optDouble("peak_tremor_ratio", 1.0)
                        sumValgus += s.optDouble("valgus_violation_rate", 0.0)
                        when (s.optJSONObject("decision")?.optString("state_class")) {
                            "AUTONOMOUS_OVERLOAD" -> overloadCnt++
                            "AUTONOMOUS_DELOAD" -> deloadCnt++
                            "INJURY_STOP" -> injuryCnt++
                        }
                    }
                }
            } catch (_: Exception) {
            }

            val sensorSummary = if (fitSets > 0) {
                val avgVbt = sumVbt / fitSets
                val avgTr = sumTr / fitSets
                val avgValgus = sumValgus / fitSets
                val score = (100.0 - avgValgus * 60.0 - avgVbt * 30.0 - injuryCnt * 15.0)
                    .coerceIn(40.0, 100.0).toInt()
                val grade = when {
                    score >= 90 -> "S등급 · 최상"
                    score >= 80 -> "A등급 · 우수"
                    score >= 70 -> "B등급 · 양호"
                    else -> "C등급 · 보완 필요"
                }
                FitMateSensorSummary(
                    measuredSets = fitSets,
                    aiScore = score,
                    gradeLabel = grade,
                    avgVbtDropPct = avgVbt * 100.0,
                    avgTremorRatio = avgTr,
                    avgValgusPct = avgValgus * 100.0,
                    overloadCount = overloadCnt,
                    deloadCount = deloadCnt,
                    injuryCount = injuryCnt
                )
            } else {
                null
            }

            // 영양 가이드 산출
            val proteinRangeText = inbody?.let {
                val pMin = (it.weightKg * goalMode.proteinMinPerKg).roundToInt()
                val pMax = (it.weightKg * goalMode.proteinMaxPerKg).roundToInt()
                "단백질 ${pMin}~${pMax}g/일"
            }
            val calorieTargetText = inbody?.let {
                val baseBmr = it.bmrKcal ?: (it.weightKg * 23.0f).roundToInt()
                val workoutBonus = (totalSets * 16).coerceIn(0, 480)
                val targetKcal = ((baseBmr * 1.35f).roundToInt() + workoutBonus + goalMode.kcalOffset).coerceAtLeast(1400)
                "권장 열량 약 ${String.format(Locale.US, "%,d", targetKcal)}kcal"
            }

            // 구조화 AI 코칭 파싱 (신규 raw JSON 우선, 기존 저장본 텍스트 자동 파싱 지원)
            val engineTag = entry.optString("ai_engine_tag", "")
            val structuredJsonStr = entry.optString("ai_structured_json", "")
            val narrativeStr = entry.optString("ai_narrative", "")
            val aiCoaching = parseStructuredAiCoaching(engineTag, structuredJsonStr, narrativeStr)

            val fallbackAdvice = when {
                injuryCnt > 0 -> "부상 위험 자세가 감지되었습니다. 차회 동일 부위는 중량을 10% 낮추고 관절 정렬에 집중하세요."
                deloadCnt >= 2 || (sensorSummary != null && sensorSummary.avgTremorRatio >= 2.0) ->
                    "후반부 신경근 피로 누적이 뚜렷했습니다. 해당 부위는 48~72시간 충분히 회복한 뒤 재훈련하세요."
                overloadCnt >= 1 -> "수축 속도와 자세 안정도가 매우 우수합니다. 다음 세션에서 주 종목 +2.5kg 증량을 권장합니다."
                totalSets >= 20 -> "총 ${totalSets}세트(${String.format(Locale.US, "%,d", totalVol.toInt())}kg)의 고볼륨 세션입니다. 수면 7시간 이상과 수분·단백질 보충에 집중하세요."
                totalSets in 1..19 -> "총 ${totalSets}세트 수행 완료. 컨디션이 양호하면 다음 세션에서 핵심 복합관절 1~2세트를 증량해 보세요."
                else -> "오늘 플릭 운동 기록을 가져오면 인바디와 결합된 맞춤 분석이 생성됩니다."
            }

            val relBw = if (inbody != null && maxW > 0.0) maxW / inbody.weightKg else null

            val dietSnap = DietProfileRepository.getDietForDate(context, date)
            val recoverySnap = RecoveryProfileRepository.getRecoveryForDate(context, date)
                ?: if (isToday) RecoveryProfileRepository.getRecoveryForDate(context, todayDate()) else null
            val readiness = RecoveryProfileRepository.computeReadiness(
                recovery = recoverySnap,
                totalSets = totalSets,
                totalVolumeKg = totalVol,
                deloadCount = deloadCnt,
                injuryCount = injuryCnt,
                diet = dietSnap,
                inbodyWeightKg = inbody?.weightKg
            )

            DailyReportViewData(
                date = date,
                isToday = isToday,
                updatedAt = entry.optString("updated_at", ""),
                inbody = inbody,
                inbodyDelta = delta,
                inbodyHistory = InBodyProfileRepository.getHistory(context),
                diet = dietSnap,
                recovery = recoverySnap,
                readiness = readiness,
                goalModeTitle = goalMode.title,
                goalModeAdvice = goalMode.trainingAdvice,
                proteinRangeText = proteinRangeText,
                calorieTargetText = calorieTargetText,
                exercises = exercises,
                totalSets = totalSets,
                totalVolumeKg = totalVol,
                maxWeightExercise = maxEx,
                maxWeightKg = maxW,
                relativeStrengthBw = relBw,
                sensorSummary = sensorSummary,
                aiCoaching = aiCoaching,
                fallbackFatigueAdvice = fallbackAdvice,
                soapText = entry.optString("soap_report", "")
            )
        }
    }

    private fun parseStructuredAiCoaching(
        engineTag: String,
        structuredJsonStr: String,
        narrativeStr: String
    ): StructuredAiCoaching? {
        val cleanEngine = when {
            engineTag.startsWith("GEMINI_CLOUD:") -> engineTag.removePrefix("GEMINI_CLOUD:")
            engineTag.isNotBlank() -> engineTag
            narrativeStr.contains("gemini-3.5-flash-lite") -> "gemini-3.5-flash-lite"
            narrativeStr.isNotBlank() -> "On-Device Gemma-2B"
            else -> ""
        }

        if (structuredJsonStr.isNotBlank()) {
            try {
                val obj = JSONObject(structuredJsonStr)
                val rxList = mutableListOf<String>()
                val rxArr = obj.optJSONArray("next_session_prescription")
                if (rxArr != null) {
                    for (i in 0 until rxArr.length()) {
                        val item = rxArr.optString(i).trim()
                        if (item.isNotBlank()) rxList.add(item)
                    }
                }
                return StructuredAiCoaching(
                    engineLabel = cleanEngine.ifBlank { "Gemini AI" },
                    headline = obj.optString("headline").trim(),
                    overallEvaluation = obj.optString("overall_evaluation").trim(),
                    inbodySynergy = obj.optString("inbody_workout_synergy").trim(),
                    dietBalance = obj.optString("diet_workout_balance").trim(),
                    trend7Day = obj.optString("trend_7day_insight").trim(),
                    prescriptions = rxList,
                    nutritionPlan = obj.optString("nutrition_recovery_plan").trim()
                )
            } catch (_: Exception) {
            }
        }

        if (narrativeStr.isBlank()) return null

        // 기존 저장된 Gemini 서식 텍스트도 카드 섹션별로 깔끔하게 분해
        val lines = narrativeStr.lines()
        var headline = ""
        val sections = linkedMapOf<String, StringBuilder>()
        var currentKey = "overall"
        for (rawLine in lines) {
            val line = rawLine.trim()
            if (line.isEmpty() || line.startsWith("✨")) continue
            when {
                line.startsWith("▶") -> headline = line.removePrefix("▶").trim()
                line.startsWith("• 종합 평가") -> currentKey = "overall"
                line.startsWith("• 인바디") -> currentKey = "inbody"
                line.startsWith("• 식단") -> currentKey = "diet"
                line.startsWith("• 최근 7일") -> currentKey = "trend"
                line.startsWith("• 다음 세션") -> currentKey = "rx"
                line.startsWith("• 영양") -> currentKey = "nutrition"
                else -> {
                    val sb = sections.getOrPut(currentKey) { StringBuilder() }
                    if (sb.isNotEmpty()) sb.append("\n")
                    sb.append(line)
                }
            }
        }

        val rxLines = sections["rx"]?.toString()?.lines()?.map {
            it.trim().replaceFirst(Regex("""^\d+\)\s*"""), "")
        }?.filter { it.isNotBlank() } ?: emptyList()

        return StructuredAiCoaching(
            engineLabel = cleanEngine.ifBlank { "AI 코칭" },
            headline = headline.ifBlank { "맞춤 운동 종합 분석" },
            overallEvaluation = sections["overall"]?.toString()?.trim().orEmpty(),
            inbodySynergy = sections["inbody"]?.toString()?.trim().orEmpty(),
            dietBalance = sections["diet"]?.toString()?.trim().orEmpty(),
            trend7Day = sections["trend"]?.toString()?.trim().orEmpty(),
            prescriptions = rxLines,
            nutritionPlan = sections["nutrition"]?.toString()?.trim().orEmpty()
        )
    }
}

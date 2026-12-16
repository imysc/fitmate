package com.fitmate.mobile

import android.content.Context
import android.content.pm.PackageManager
import android.health.connect.HealthConnectException
import android.health.connect.HealthConnectManager
import android.health.connect.ReadRecordsRequestUsingFilters
import android.health.connect.ReadRecordsResponse
import android.health.connect.TimeInstantRangeFilter
import android.health.connect.datatypes.RestingHeartRateRecord
import android.health.connect.datatypes.SleepSessionRecord
import android.os.Build
import android.os.OutcomeReceiver
import androidx.core.content.ContextCompat
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.time.Duration
import java.time.LocalDate
import java.time.ZoneId
import java.util.Date
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.roundToInt

/**
 * 수면(Sleep) 및 안정시 심박수(RHR) 저장소 + 오늘의 회복 점수(Daily Readiness Score) 산출 엔진.
 *
 * 왜 운동·식단·체성분 외에 수면·회복 축을 통합하는가?
 * - 근성장 및 과훈련 예방은 '훈련 부하 - 영양 보충 - 자율신경 회복(수면/RHR)' 3축의 균형으로 결정되므로,
 *   갤럭시 워치7 → Samsung Health / Health Connect 수면 데이터를 자동 연동해
 *   매일 아침 컨디션 기반의 동적 운동 강도(Readiness)를 처방하기 위함.
 */
object RecoveryProfileRepository {

    private const val FILE_NAME = "recovery_sleep_db.json"
    private const val PREF_NAME = "fitmate_prefs"
    private const val KEY_LAST_RECOVERY_BANNER = "recovery_last_auto_sync_msg"

    private val dbLock = Any()
    private val syncExecutor = Executors.newSingleThreadExecutor()

    data class DailyRecoverySnapshot(
        val date: String,
        val updatedAt: String,
        val source: String,
        val sleepMinutes: Int,
        val deepSleepMinutes: Int? = null,
        val remSleepMinutes: Int? = null,
        val sleepScore: Int? = null,
        val restingHrBpm: Int? = null
    ) {
        fun toJson(): JSONObject = JSONObject().apply {
            put("date", date)
            put("updated_at", updatedAt)
            put("source", source)
            put("sleep_minutes", sleepMinutes)
            deepSleepMinutes?.let { put("deep_sleep_minutes", it) }
            remSleepMinutes?.let { put("rem_sleep_minutes", it) }
            sleepScore?.let { put("sleep_score", it) }
            restingHrBpm?.let { put("resting_hr_bpm", it) }
        }

        fun formattedDuration(): String {
            val h = sleepMinutes / 60
            val m = sleepMinutes % 60
            return if (m > 0) "${h}시간 ${m}분" else "${h}시간"
        }

        fun shortSummary(): String {
            val parts = mutableListOf("수면 ${formattedDuration()}")
            sleepScore?.let { parts.add("점수 ${it}점") }
            restingHrBpm?.let { parts.add("안정심박 ${it}bpm") }
            return parts.joinToString(" · ")
        }
    }

    data class ReadinessAssessment(
        val score: Int,
        val gradeLabel: String,
        val intensityGuidance: String,
        val reasonSummary: String
    )

    private fun fromJson(obj: JSONObject): DailyRecoverySnapshot? {
        val date = obj.optString("date", "")
        val mins = obj.optInt("sleep_minutes", -1)
        if (date.isBlank() || mins <= 0) return null
        return DailyRecoverySnapshot(
            date = date,
            updatedAt = obj.optString("updated_at", ""),
            source = obj.optString("source", "UNKNOWN"),
            sleepMinutes = mins,
            deepSleepMinutes = if (obj.has("deep_sleep_minutes")) obj.optInt("deep_sleep_minutes") else null,
            remSleepMinutes = if (obj.has("rem_sleep_minutes")) obj.optInt("rem_sleep_minutes") else null,
            sleepScore = if (obj.has("sleep_score")) obj.optInt("sleep_score") else null,
            restingHrBpm = if (obj.has("resting_hr_bpm")) obj.optInt("resting_hr_bpm") else null
        )
    }

    fun sourceLabel(source: String): String = when (source) {
        "HEALTH_CONNECT_SLEEP" -> "Health Connect 자동동기화"
        "SAMSUNG_HEALTH_AUTO" -> "Samsung Health 자동감지"
        "MANUAL" -> "직접 입력"
        else -> source
    }

    fun getRecoveryForDate(context: Context, date: String): DailyRecoverySnapshot? = synchronized(dbLock) {
        val file = File(context.filesDir, FILE_NAME)
        if (!file.exists()) return null
        return try {
            val root = JSONObject(file.readText())
            root.optJSONObject("days")?.optJSONObject(date)?.let { fromJson(it) }
        } catch (_: Exception) {
            null
        }
    }

    fun saveIfChanged(context: Context, candidate: DailyRecoverySnapshot, forceOverwrite: Boolean = false): Boolean = synchronized(dbLock) {
        val file = File(context.filesDir, FILE_NAME)
        val root = if (file.exists()) {
            try { JSONObject(file.readText()) } catch (_: Exception) { JSONObject() }
        } else {
            JSONObject()
        }
        val days = root.optJSONObject("days") ?: JSONObject().also { root.put("days", it) }
        val existing = days.optJSONObject(candidate.date)?.let { fromJson(it) }

        val merged = if (existing != null && !forceOverwrite) {
            DailyRecoverySnapshot(
                date = candidate.date,
                updatedAt = candidate.updatedAt,
                source = candidate.source,
                sleepMinutes = if (candidate.sleepMinutes > 0) candidate.sleepMinutes else existing.sleepMinutes,
                deepSleepMinutes = candidate.deepSleepMinutes ?: existing.deepSleepMinutes,
                remSleepMinutes = candidate.remSleepMinutes ?: existing.remSleepMinutes,
                sleepScore = candidate.sleepScore ?: existing.sleepScore,
                restingHrBpm = candidate.restingHrBpm ?: existing.restingHrBpm
            )
        } else {
            candidate
        }

        if (existing != null && !forceOverwrite &&
            existing.sleepMinutes == merged.sleepMinutes &&
            existing.deepSleepMinutes == merged.deepSleepMinutes &&
            existing.remSleepMinutes == merged.remSleepMinutes &&
            existing.sleepScore == merged.sleepScore &&
            existing.restingHrBpm == merged.restingHrBpm
        ) {
            return false
        }

        days.put(merged.date, merged.toJson())
        root.put("days", days)
        file.writeText(root.toString(2))

        context.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE).edit()
            .putString(KEY_LAST_RECOVERY_BANNER, "수면·회복 자동 갱신 (${merged.date}): ${merged.shortSummary()}")
            .apply()
        return true
    }

    fun consumeLastSyncBanner(context: Context): String? {
        val prefs = context.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
        val msg = prefs.getString(KEY_LAST_RECOVERY_BANNER, null)
        if (!msg.isNullOrBlank()) {
            prefs.edit().remove(KEY_LAST_RECOVERY_BANNER).apply()
            return msg
        }
        return null
    }

    /**
     * 수면 시간·수면 점수·안정시 심박수·운동 볼륨/피로·식단 회복 지표를 종합해
     * 0~100점의 오늘 회복 점수(Daily Readiness Score)와 동적 운동 강도 처방을 계산한다.
     */
    fun computeReadiness(
        recovery: DailyRecoverySnapshot?,
        totalSets: Int,
        totalVolumeKg: Double,
        deloadCount: Int,
        injuryCount: Int,
        diet: DietProfileRepository.DailyDietSnapshot?,
        inbodyWeightKg: Float?
    ): ReadinessAssessment {
        var score = 78.0
        val reasons = mutableListOf<String>()

        if (recovery != null) {
            val hours = recovery.sleepMinutes / 60.0
            when {
                hours >= 7.5 -> {
                    score += 14.0
                    reasons.add("충분한 수면(${recovery.formattedDuration()})")
                }
                hours >= 6.5 -> {
                    score += 6.0
                    reasons.add("양호한 수면(${recovery.formattedDuration()})")
                }
                hours >= 5.5 -> {
                    score -= 10.0
                    reasons.add("수면 다소 부족(${recovery.formattedDuration()})")
                }
                else -> {
                    score -= 22.0
                    reasons.add("심각한 수면 부족(${recovery.formattedDuration()})")
                }
            }

            recovery.sleepScore?.let { s ->
                when {
                    s >= 85 -> score += 6.0
                    s < 65 -> score -= 8.0
                    else -> Unit
                }
            }

            recovery.restingHrBpm?.let { rhr ->
                when {
                    rhr <= 60 -> score += 4.0
                    rhr >= 76 -> {
                        score -= 8.0
                        reasons.add("안정시 심박수 상승(${rhr}bpm)")
                    }
                    else -> Unit
                }
            }
        } else {
            reasons.add("수면 미연동(운동·식단 기반 추정)")
        }

        // 운동 부하 및 신경근 피로 반영
        if (injuryCount > 0) {
            score -= 16.0
            reasons.add("부상경고 ${injuryCount}회 감지")
        } else if (deloadCount >= 2 || totalSets >= 28 || totalVolumeKg >= 22000.0) {
            score -= 9.0
            reasons.add("고볼륨 훈련 부하 누적")
        }

        // 식단 회복 기여도 반영
        if (diet != null) {
            val targetProtein = (inbodyWeightKg ?: 75f) * 1.8f
            val p = diet.proteinG
            if (p != null && p >= targetProtein) {
                score += 4.0
                reasons.add("단백질 회복 목표 충족(${p.roundToInt()}g)")
            } else if (p != null && p < targetProtein * 0.7f) {
                score -= 5.0
                reasons.add("단백질 섭취 부족(${p.roundToInt()}g)")
            }
            if ((diet.sodiumMg ?: 0) >= 3500) {
                score -= 3.0
                reasons.add("나트륨 과다(${diet.sodiumMg}mg)")
            }
        }

        val finalScore = score.roundToInt().coerceIn(30, 100)
        val (grade, guidance) = when {
            finalScore >= 85 -> "최상 · 고강도 가능" to "회복도가 최상입니다. 주 종목 점진적 과부하(+2.5kg)에 도전하기 좋은 컨디션입니다."
            finalScore >= 70 -> "양호 · 정상 훈련" to "전반적 컨디션이 안정적입니다. 계획된 정상 볼륨과 강도로 훈련하세요."
            finalScore >= 55 -> "주의 · 볼륨 -15%" to "피로가 다소 누적되었습니다. 고중량 대신 총 세트 수를 15% 줄이고 수면·수분 보충을 우선하세요."
            else -> "회복 우선 · 디로딩" to "자율신경·근피로 회복이 최우선입니다. 오늘은 중량을 20% 낮춘 가벼운 디로딩이나 스트레칭을 권장합니다."
        }

        return ReadinessAssessment(
            score = finalScore,
            gradeLabel = grade,
            intensityGuidance = guidance,
            reasonSummary = reasons.take(3).joinToString(" · ")
        )
    }

    /**
     * Samsung Health 수면 화면을 사용자가 열람할 때 수면 시간·점수·안정시 심박수를 패시브 추출한다.
     */
    fun parseFromSamsungHealthSleepEntries(
        rawEntries: List<String>,
        fallbackDate: String = DailyReportRepository.todayDate()
    ): DailyRecoverySnapshot? {
        val joined = rawEntries.joinToString("\n")
        if (!joined.contains("수면") && !joined.contains("잠") && !joined.contains("Sleep", ignoreCase = true)) {
            return null
        }

        var sleepMinutes: Int? = null
        var sleepScore: Int? = null
        var restingHr: Int? = null

        val hmRegex = Regex("""(\d{1,2})\s*시간\s*(\d{1,2})?\s*분?""")
        for (entry in rawEntries) {
            if (sleepMinutes == null && (entry.contains("시간") && !entry.contains("휴식"))) {
                hmRegex.find(entry)?.let { m ->
                    val h = m.groupValues[1].toIntOrNull() ?: 0
                    val min = m.groupValues[2].toIntOrNull() ?: 0
                    val total = h * 60 + min
                    if (total in 90..900) sleepMinutes = total
                }
            }
            if (sleepScore == null && entry.contains("수면 점수")) {
                Regex("""(\d{2,3})\s*점?""").find(entry)?.let { m ->
                    val v = m.groupValues[1].toIntOrNull()
                    if (v != null && v in 10..100) sleepScore = v
                }
            }
            if (restingHr == null && (entry.contains("안정시 심박수") || entry.contains("안정 심박"))) {
                Regex("""(\d{2,3})\s*bpm""", RegexOption.IGNORE_CASE).find(entry)?.let { m ->
                    val v = m.groupValues[1].toIntOrNull()
                    if (v != null && v in 35..120) restingHr = v
                }
            }
        }

        val mins = sleepMinutes ?: return null
        val nowFull = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.KOREA).format(Date())
        return DailyRecoverySnapshot(
            date = fallbackDate,
            updatedAt = nowFull,
            source = "SAMSUNG_HEALTH_AUTO",
            sleepMinutes = mins,
            sleepScore = sleepScore,
            restingHrBpm = restingHr
        )
    }

    fun hasSleepPermission(context: Context): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.UPSIDE_DOWN_CAKE) return false
        return ContextCompat.checkSelfPermission(
            context,
            "android.permission.health.READ_SLEEP"
        ) == PackageManager.PERMISSION_GRANTED
    }

    /**
     * Android 14+ 내장 Health Connect에서 최근 7일간의 Samsung Health(갤럭시 워치7) 수면 세션과
     * 안정시 심박수를 기상 날짜별로 일괄 동기화한다.
     *
     * 왜 당일 1일만 보지 않고 최근 7일을 함께 동기화하는가?
     * - 과거 날짜 리포트 열람 시에도 해당 날짜의 수면·회복 점수가 즉시 채워지고,
     *   권한 허용 직후 바로 실데이터가 반영되었는지 사용자가 즉시 확인할 수 있게 하기 위함.
     */
    fun syncRecoveryFromHealthConnectAsync(
        context: Context,
        targetDate: String,
        onComplete: (Boolean, DailyRecoverySnapshot?) -> Unit = { _, _ -> }
    ) {
        syncRecentDaysFromHealthConnectAsync(context, daysBack = 7) { syncedCount, latestDate ->
            val targetSnap = getRecoveryForDate(context, targetDate)
                ?: latestDate?.let { getRecoveryForDate(context, it) }
            onComplete(syncedCount > 0, targetSnap)
        }
    }

    fun syncRecentDaysFromHealthConnectAsync(
        context: Context,
        daysBack: Int = 7,
        onComplete: (Int, String?) -> Unit = { _, _ -> }
    ) {
        if (!hasSleepPermission(context)) {
            onComplete(0, null)
            return
        }

        syncExecutor.execute {
            try {
                val manager = context.getSystemService(HealthConnectManager::class.java)
                if (manager == null) {
                    onComplete(0, null)
                    return@execute
                }
                val zone = ZoneId.systemDefault()
                val today = LocalDate.now()
                val startInstant = today.minusDays(daysBack.toLong()).atStartOfDay(zone).toInstant()
                val endInstant = today.plusDays(1).atStartOfDay(zone).toInstant()
                val range = TimeInstantRangeFilter.Builder()
                    .setStartTime(startInstant)
                    .setEndTime(endInstant)
                    .build()

                val sleepRecords = readRecordsSync(manager, SleepSessionRecord::class.java, range)
                if (sleepRecords.isEmpty()) {
                    onComplete(0, null)
                    return@execute
                }

                // 안정시 심박수(RHR)도 최근 7일치 날짜별 맵으로 동시 조회
                val rhrByDate = mutableMapOf<String, Int>()
                val hasRhrPerm = ContextCompat.checkSelfPermission(
                    context,
                    "android.permission.health.READ_RESTING_HEART_RATE"
                ) == PackageManager.PERMISSION_GRANTED
                if (hasRhrPerm) {
                    val rhrList = readRecordsSync(manager, RestingHeartRateRecord::class.java, range)
                    for (r in rhrList) {
                        val d = r.time.atZone(zone).toLocalDate().toString()
                        rhrByDate[d] = r.beatsPerMinute.toInt()
                    }
                }

                // 기상 시각(endTime)의 날짜를 기준으로 같은 날 수면 세션 합산 (야간수면 + 낮잠)
                data class Acc(var totalMin: Long = 0L, var deepMin: Long = 0L, var remMin: Long = 0L)
                val byWakeDate = linkedMapOf<String, Acc>()
                for (session in sleepRecords) {
                    val wakeDate = session.endTime.atZone(zone).toLocalDate().toString()
                    val acc = byWakeDate.getOrPut(wakeDate) { Acc() }
                    val stages = session.stages
                    if (stages.isNotEmpty()) {
                        for (st in stages) {
                            val dMin = Duration.between(st.startTime, st.endTime).toMinutes().coerceAtLeast(0L)
                            when (st.type) {
                                SleepSessionRecord.StageType.STAGE_TYPE_SLEEPING_DEEP -> {
                                    acc.deepMin += dMin
                                    acc.totalMin += dMin
                                }
                                SleepSessionRecord.StageType.STAGE_TYPE_SLEEPING_REM -> {
                                    acc.remMin += dMin
                                    acc.totalMin += dMin
                                }
                                SleepSessionRecord.StageType.STAGE_TYPE_SLEEPING_LIGHT,
                                SleepSessionRecord.StageType.STAGE_TYPE_SLEEPING -> {
                                    acc.totalMin += dMin
                                }
                            }
                        }
                    } else {
                        acc.totalMin += Duration.between(session.startTime, session.endTime).toMinutes().coerceAtLeast(0L)
                    }
                }

                val nowFull = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.KOREA).format(Date())
                var changedCount = 0
                var newestDate: String? = null

                for ((wakeDate, acc) in byWakeDate.entries.sortedBy { it.key }) {
                    if (acc.totalMin < 60L) continue
                    val snap = DailyRecoverySnapshot(
                        date = wakeDate,
                        updatedAt = nowFull,
                        source = "HEALTH_CONNECT_SLEEP",
                        sleepMinutes = acc.totalMin.toInt(),
                        deepSleepMinutes = if (acc.deepMin > 0L) acc.deepMin.toInt() else null,
                        remSleepMinutes = if (acc.remMin > 0L) acc.remMin.toInt() else null,
                        restingHrBpm = rhrByDate[wakeDate]
                    )
                    if (saveIfChanged(context, snap)) changedCount++
                    newestDate = wakeDate
                }
                onComplete(changedCount, newestDate)
            } catch (_: Throwable) {
                onComplete(0, null)
            }
        }
    }

    private fun <T : android.health.connect.datatypes.Record> readRecordsSync(
        manager: HealthConnectManager,
        recordClass: Class<T>,
        range: TimeInstantRangeFilter
    ): List<T> {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.UPSIDE_DOWN_CAKE) return emptyList()
        val latch = CountDownLatch(1)
        var out: List<T> = emptyList()
        try {
            val req = ReadRecordsRequestUsingFilters.Builder(recordClass)
                .setTimeRangeFilter(range)
                .setAscending(true)
                .setPageSize(30)
                .build()
            manager.readRecords(
                req,
                Executors.newSingleThreadExecutor(),
                object : OutcomeReceiver<ReadRecordsResponse<T>, HealthConnectException> {
                    override fun onResult(response: ReadRecordsResponse<T>) {
                        out = response.records
                        latch.countDown()
                    }

                    override fun onError(error: HealthConnectException) {
                        latch.countDown()
                    }
                }
            )
            latch.await(2500L, TimeUnit.MILLISECONDS)
        } catch (_: Throwable) {
            return emptyList()
        }
        return out
    }
}

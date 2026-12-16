package com.fitmate.mobile

import android.content.Context
import android.content.pm.PackageManager
import android.health.connect.HealthConnectException
import android.health.connect.HealthConnectManager
import android.health.connect.ReadRecordsRequestUsingFilters
import android.health.connect.ReadRecordsResponse
import android.health.connect.TimeInstantRangeFilter
import android.health.connect.datatypes.NutritionRecord
import android.os.Build
import android.os.OutcomeReceiver
import androidx.core.content.ContextCompat
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.time.LocalDate
import java.time.ZoneId
import java.util.Date
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * 필라이즈(Pillyze, com.pillyze.health) 및 Health Connect 기반 날짜별 식단·영양 영구 저장소.
 *
 * 왜 날짜별(YYYY-MM-DD)로 식단 스냅샷을 누적 관리하는가?
 * - 운동 당일 저녁까지 필라이즈에 기록된 칼로리·탄/단/지·식사 항목을 자동으로 모아 두고,
 *   다음날 아침 자율 브리핑 에이전트가 전날의 운동(Fleek/FitMate)·식단(Pillyze)·인바디를
 *   한 번에 교차 분석해 리포트를 작성할 수 있도록 하기 위함.
 */
object DietProfileRepository {

    private const val FILE_NAME = "pillyze_diet_db.json"
    private const val PREF_NAME = "fitmate_prefs"
    private const val KEY_LAST_DIET_BANNER = "pillyze_last_auto_sync_msg"

    private val dbLock = Any()
    private val syncExecutor = Executors.newSingleThreadExecutor()

    data class DailyDietSnapshot(
        val date: String,
        val updatedAt: String,
        val source: String,
        val totalKcal: Int,
        val targetKcal: Int? = null,
        val burnedKcal: Int? = null,
        val carbsG: Float? = null,
        val targetCarbsG: Float? = null,
        val proteinG: Float? = null,
        val targetProteinG: Float? = null,
        val fatG: Float? = null,
        val targetFatG: Float? = null,
        val sugarG: Float? = null,
        val saturatedFatG: Float? = null,
        val sodiumMg: Int? = null,
        val dietScore: Int? = null,
        val waterMl: Int? = null,
        val mealNotes: List<String> = emptyList()
    ) {
        fun toJson(): JSONObject = JSONObject().apply {
            put("date", date)
            put("updated_at", updatedAt)
            put("source", source)
            put("total_kcal", totalKcal)
            targetKcal?.let { put("target_kcal", it) }
            burnedKcal?.let { put("burned_kcal", it) }
            carbsG?.let { put("carbs_g", it.toDouble()) }
            targetCarbsG?.let { put("target_carbs_g", it.toDouble()) }
            proteinG?.let { put("protein_g", it.toDouble()) }
            targetProteinG?.let { put("target_protein_g", it.toDouble()) }
            fatG?.let { put("fat_g", it.toDouble()) }
            targetFatG?.let { put("target_fat_g", it.toDouble()) }
            sugarG?.let { put("sugar_g", it.toDouble()) }
            saturatedFatG?.let { put("saturated_fat_g", it.toDouble()) }
            sodiumMg?.let { put("sodium_mg", it) }
            dietScore?.let { put("diet_score", it) }
            waterMl?.let { put("water_ml", it) }
            val arr = JSONArray()
            for (m in mealNotes) arr.put(m)
            put("meal_notes", arr)
        }

        fun shortSummary(): String {
            val parts = mutableListOf("${String.format(Locale.US, "%,d", totalKcal)}kcal")
            carbsG?.let { parts.add("탄 ${it.roundToInt()}g") }
            proteinG?.let { parts.add("단 ${it.roundToInt()}g") }
            fatG?.let { parts.add("지 ${it.roundToInt()}g") }
            return parts.joinToString(" · ")
        }
    }

    private fun fromJson(obj: JSONObject): DailyDietSnapshot? {
        val date = obj.optString("date", "")
        val kcal = obj.optInt("total_kcal", -1)
        if (date.isBlank() || kcal < 0) return null
        val notes = mutableListOf<String>()
        val arr = obj.optJSONArray("meal_notes")
        if (arr != null) {
            for (i in 0 until arr.length()) {
                val t = arr.optString(i).trim()
                if (t.isNotBlank()) notes.add(t)
            }
        }
        return DailyDietSnapshot(
            date = date,
            updatedAt = obj.optString("updated_at", ""),
            source = obj.optString("source", "UNKNOWN"),
            totalKcal = kcal,
            targetKcal = if (obj.has("target_kcal")) obj.optInt("target_kcal") else null,
            burnedKcal = if (obj.has("burned_kcal")) obj.optInt("burned_kcal") else null,
            carbsG = if (obj.has("carbs_g")) obj.optDouble("carbs_g").toFloat() else null,
            targetCarbsG = if (obj.has("target_carbs_g")) obj.optDouble("target_carbs_g").toFloat() else null,
            proteinG = if (obj.has("protein_g")) obj.optDouble("protein_g").toFloat() else null,
            targetProteinG = if (obj.has("target_protein_g")) obj.optDouble("target_protein_g").toFloat() else null,
            fatG = if (obj.has("fat_g")) obj.optDouble("fat_g").toFloat() else null,
            targetFatG = if (obj.has("target_fat_g")) obj.optDouble("target_fat_g").toFloat() else null,
            sugarG = if (obj.has("sugar_g")) obj.optDouble("sugar_g").toFloat() else null,
            saturatedFatG = if (obj.has("saturated_fat_g")) obj.optDouble("saturated_fat_g").toFloat() else null,
            sodiumMg = if (obj.has("sodium_mg")) obj.optInt("sodium_mg") else null,
            dietScore = if (obj.has("diet_score")) obj.optInt("diet_score") else null,
            waterMl = if (obj.has("water_ml")) obj.optInt("water_ml") else null,
            mealNotes = notes
        )
    }

    fun sourceLabel(source: String): String = when (source) {
        "PILLYZE_APP_AUTO" -> "필라이즈 앱 자동감지"
        "PILLYZE_OCR_AUTO" -> "필라이즈 OCR 자동감지"
        "HEALTH_CONNECT_NUTRITION" -> "Health Connect 자동동기화"
        "MANUAL" -> "직접 입력"
        else -> source
    }

    fun getDietForDate(context: Context, date: String): DailyDietSnapshot? = synchronized(dbLock) {
        val file = File(context.filesDir, FILE_NAME)
        if (!file.exists()) return null
        return try {
            val root = JSONObject(file.readText())
            root.optJSONObject("days")?.optJSONObject(date)?.let { fromJson(it) }
        } catch (_: Exception) {
            null
        }
    }

    /**
     * 해당 날짜 식단 기록이 신규이거나 탄/단/지·칼로리가 갱신된 경우에만 병합 저장한다.
     * 기존에 확보된 보조 지표(예: 식단점수·목표칼로리·식사메모)가 누락되지 않도록 보강 병합한다.
     */
    fun saveIfChanged(context: Context, candidate: DailyDietSnapshot, forceOverwrite: Boolean = false): Boolean = synchronized(dbLock) {
        val file = File(context.filesDir, FILE_NAME)
        val root = if (file.exists()) {
            try { JSONObject(file.readText()) } catch (_: Exception) { JSONObject() }
        } else {
            JSONObject()
        }
        val days = root.optJSONObject("days") ?: JSONObject().also { root.put("days", it) }
        val existing = days.optJSONObject(candidate.date)?.let { fromJson(it) }

        val merged = if (existing != null && !forceOverwrite) {
            val mergedNotes = (existing.mealNotes + candidate.mealNotes).distinct().take(12)
            // 상단 화면(실측 totalKcal/targetKcal)과 하단 탄단지 카드(탄/단/지/당/포/나)가
            // 서로 다른 스크롤 위치에서 들어오더라도 정밀 측정값을 덮어쓰지 않고 보완 병합
            val keepExactTotalKcal = when {
                candidate.targetKcal != null && candidate.totalKcal > 0 -> candidate.totalKcal
                existing.targetKcal != null && existing.totalKcal > 0 -> existing.totalKcal
                candidate.totalKcal > 0 -> candidate.totalKcal
                else -> existing.totalKcal
            }
            DailyDietSnapshot(
                date = candidate.date,
                updatedAt = candidate.updatedAt,
                source = candidate.source,
                totalKcal = keepExactTotalKcal,
                targetKcal = candidate.targetKcal ?: existing.targetKcal,
                burnedKcal = candidate.burnedKcal ?: existing.burnedKcal,
                carbsG = candidate.carbsG ?: existing.carbsG,
                targetCarbsG = candidate.targetCarbsG ?: existing.targetCarbsG,
                proteinG = candidate.proteinG ?: existing.proteinG,
                targetProteinG = candidate.targetProteinG ?: existing.targetProteinG,
                fatG = candidate.fatG ?: existing.fatG,
                targetFatG = candidate.targetFatG ?: existing.targetFatG,
                sugarG = candidate.sugarG ?: existing.sugarG,
                saturatedFatG = candidate.saturatedFatG ?: existing.saturatedFatG,
                sodiumMg = candidate.sodiumMg ?: existing.sodiumMg,
                dietScore = candidate.dietScore ?: existing.dietScore,
                waterMl = candidate.waterMl ?: existing.waterMl,
                mealNotes = mergedNotes
            )
        } else {
            candidate
        }

        if (existing != null && !forceOverwrite && isSameDiet(existing, merged)) {
            return false
        }

        days.put(merged.date, merged.toJson())
        root.put("days", days)
        file.writeText(root.toString(2))

        val banner = "필라이즈 식단 자동 갱신 (${merged.date}): ${merged.shortSummary()}"
        context.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
            .edit()
            .putString(KEY_LAST_DIET_BANNER, banner)
            .apply()
        return true
    }

    fun consumeLastSyncBanner(context: Context): String? {
        val prefs = context.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
        val msg = prefs.getString(KEY_LAST_DIET_BANNER, null)
        if (!msg.isNullOrBlank()) {
            prefs.edit().remove(KEY_LAST_DIET_BANNER).apply()
            return msg
        }
        return null
    }

    private fun isSameDiet(a: DailyDietSnapshot, b: DailyDietSnapshot): Boolean {
        if (abs(a.totalKcal - b.totalKcal) >= 5) return false
        if (a.targetKcal != b.targetKcal) return false
        if (a.burnedKcal != b.burnedKcal) return false
        if (a.carbsG != null && b.carbsG != null && abs(a.carbsG - b.carbsG) >= 0.5f) return false
        if (a.proteinG != null && b.proteinG != null && abs(a.proteinG - b.proteinG) >= 0.5f) return false
        if (a.fatG != null && b.fatG != null && abs(a.fatG - b.fatG) >= 0.5f) return false
        if ((a.carbsG == null) != (b.carbsG == null)) return false
        if ((a.proteinG == null) != (b.proteinG == null)) return false
        if ((a.fatG == null) != (b.fatG == null)) return false
        if (a.sugarG != b.sugarG || a.saturatedFatG != b.saturatedFatG || a.sodiumMg != b.sodiumMg) return false
        if (a.dietScore != b.dietScore) return false
        if (a.mealNotes.size != b.mealNotes.size) return false
        return true
    }

    /**
     * 필라이즈(com.pillyze.health, Flutter) 실제 UI 노드 구조에 100% 맞춘 정밀 파서.
     *
     * 실제 덤프된 필라이즈 카드 블록 형식:
     * - 탄수화물: "탄\n53%\n358\n / 443g"
     * - 단백질:   "단\n24%\n164\n / 258g"
     * - 지방:     "지\n23%\n68\n / 98g"
     * - 당류/포화지방/나트륨: "당\n당류\n42 / 184g", "포\n포화지방\n25 / 41g", "나\n나트륨\n4,300 / 3,000mg"
     * - 활동소모: "1101kcal 태웠어요", 날짜: "12.14 오늘"
     * - 식사카드: "흰쌀밥\n 외 1개\n620 kcal"
     */
    fun parseFromPillyzeTextEntries(
        rawEntries: List<String>,
        source: String,
        fallbackDate: String = DailyReportRepository.todayDate()
    ): DailyDietSnapshot? {
        if (rawEntries.isEmpty()) return null

        // 필라이즈 문장 내 제로폭 문자(\uFEFF, \u200B) 정리
        val cleanBlocks = rawEntries.map {
            it.replace("\uFEFF", "").replace("\u200B", "").trim()
        }.filter { it.isNotEmpty() }

        var totalKcal: Int? = null
        var targetKcal: Int? = null
        var burnedKcal: Int? = null
        var carbsG: Float? = null
        var targetCarbsG: Float? = null
        var proteinG: Float? = null
        var targetProteinG: Float? = null
        var fatG: Float? = null
        var targetFatG: Float? = null
        var sugarG: Float? = null
        var saturatedFatG: Float? = null
        var sodiumMg: Int? = null
        var dietScore: Int? = null
        var waterMl: Int? = null
        var detectedDate: String? = null
        val mealNotes = linkedSetOf<String>()

        val slashKcalRegex = Regex("""(\d{1,2},?\d{2,3})\s*/\s*(\d{1,2},?\d{2,3})\s*k?cal""", RegexOption.IGNORE_CASE)
        val burnedRegex = Regex("""(\d{1,2},?\d{2,3})\s*kcal\s*태웠어요""", RegexOption.IGNORE_CASE)
        val macroBlockRegex = Regex("""^(탄|단|지)\s*\n\s*\d{1,3}%\s*\n\s*(\d{1,4}(?:\.\d+)?)\s*\n?\s*/\s*(\d{1,4}(?:\.\d+)?)\s*g""", RegexOption.IGNORE_CASE)
        val sugarBlockRegex = Regex("""당류\s*\n\s*(\d{1,4}(?:\.\d+)?)\s*/\s*(\d{1,4}(?:\.\d+)?)\s*g""", RegexOption.IGNORE_CASE)
        val satFatBlockRegex = Regex("""포화지방\s*\n\s*(\d{1,4}(?:\.\d+)?)\s*/\s*(\d{1,4}(?:\.\d+)?)\s*g""", RegexOption.IGNORE_CASE)
        val sodiumBlockRegex = Regex("""나트륨\s*\n\s*([\d,]+)\s*/\s*([\d,]+)\s*mg""", RegexOption.IGNORE_CASE)
        val mmDdRegex = Regex("""^(\d{1,2})\.(\d{1,2})(?:\s+(오늘|어제|[월화수목금토일]))?$""")
        val mealCardRegex = Regex("""^([^\n]{2,28})\n\s*(?:(외\s*\d+개)\n\s*)?(\d{1,4},?\d*)\s*kcal$""", RegexOption.IGNORE_CASE)

        // 1단계: 필라이즈 Flutter 멀티라인 카드 블록 정밀 매칭 (오인식 0%)
        for (block in cleanBlocks) {
            if (detectedDate == null) {
                mmDdRegex.find(block)?.let { m ->
                    val mo = m.groupValues[1].toIntOrNull()
                    val da = m.groupValues[2].toIntOrNull()
                    if (mo in 1..12 && da in 1..31) {
                        val year = LocalDate.now().year
                        detectedDate = String.format(Locale.US, "%04d-%02d-%02d", year, mo, da)
                    }
                }
            }

            if (burnedKcal == null) {
                burnedRegex.find(block)?.let { m ->
                    burnedKcal = m.groupValues[1].replace(",", "").toIntOrNull()?.takeIf { it in 10..5000 }
                }
            }

            macroBlockRegex.find(block)?.let { m ->
                val kind = m.groupValues[1]
                val cur = m.groupValues[2].toFloatOrNull()
                val goal = m.groupValues[3].toFloatOrNull()
                when (kind) {
                    "탄" -> {
                        if (cur != null && cur in 0f..900f) carbsG = cur
                        if (goal != null && goal in 10f..1000f) targetCarbsG = goal
                    }
                    "단" -> {
                        if (cur != null && cur in 0f..450f) proteinG = cur
                        if (goal != null && goal in 10f..500f) targetProteinG = goal
                    }
                    "지" -> {
                        if (cur != null && cur in 0f..300f) fatG = cur
                        if (goal != null && goal in 10f..350f) targetFatG = goal
                    }
                }
            }

            if (sugarG == null) {
                sugarBlockRegex.find(block)?.let { m ->
                    sugarG = m.groupValues[1].toFloatOrNull()?.takeIf { it in 0f..400f }
                }
            }
            if (saturatedFatG == null) {
                satFatBlockRegex.find(block)?.let { m ->
                    saturatedFatG = m.groupValues[1].toFloatOrNull()?.takeIf { it in 0f..200f }
                }
            }
            if (sodiumMg == null) {
                sodiumBlockRegex.find(block)?.let { m ->
                    sodiumMg = m.groupValues[1].replace(",", "").toIntOrNull()?.takeIf { it in 0..20000 }
                }
            }

            if (totalKcal == null) {
                slashKcalRegex.find(block)?.let { m ->
                    val eaten = m.groupValues[1].replace(",", "").toIntOrNull()
                    val goal = m.groupValues[2].replace(",", "").toIntOrNull()
                    if (eaten != null && eaten in 50..7000) totalKcal = eaten
                    if (goal != null && goal in 1000..6000) targetKcal = goal
                }
            }

            mealCardRegex.find(block)?.let { m ->
                val food = m.groupValues[1].trim()
                val extra = m.groupValues[2].trim()
                val kcalStr = m.groupValues[3].replace(",", "")
                val label = if (extra.isNotEmpty()) "$food $extra (${kcalStr}kcal)" else "$food (${kcalStr}kcal)"
                mealNotes.add(label)
            }
        }

        // 2단계: 상단 요약/점수/수분 보조 라인 토큰 파싱 (OCR 폴백 및 기타 화면 대응)
        val tokens = mutableListOf<String>()
        for (b in cleanBlocks) {
            b.split('\n').forEach { line ->
                val cleaned = line.trim()
                if (cleaned.isNotEmpty() && cleaned.length <= 90) tokens.add(cleaned)
            }
        }
        val singleKcalRegex = Regex("""(\d{1,2},?\d{2,3})\s*kcal""", RegexOption.IGNORE_CASE)
        val plainNumRegex = Regex("""(\d{1,4}(?:\.\d)?)""")

        for (i in tokens.indices) {
            val t = tokens[i]
            if (totalKcal == null && (t.contains("섭취") || t.contains("먹은") || t.contains("총 칼로리"))) {
                val end = (i + 2).coerceAtMost(tokens.lastIndex)
                for (k in i..end) {
                    if (tokens[k].contains("태웠")) continue
                    val v = singleKcalRegex.find(tokens[k])?.groupValues?.get(1)?.replace(",", "")?.toIntOrNull()
                    if (v != null && v in 50..7000) {
                        totalKcal = v
                        break
                    }
                }
            }
            if (dietScore == null && (t.contains("식단 점수") || t.contains("식단점수") || t.contains("영양 점수"))) {
                val end = (i + 2).coerceAtMost(tokens.lastIndex)
                for (k in i..end) {
                    val v = plainNumRegex.find(tokens[k])?.groupValues?.get(1)?.toFloatOrNull()?.roundToInt()
                    if (v != null && v in 1..100) {
                        dietScore = v
                        break
                    }
                }
            }
            if (waterMl == null && (t.contains("물") || t.contains("수분"))) {
                Regex("""(\d{3,4})\s*ml""", RegexOption.IGNORE_CASE).find(t)?.let { m ->
                    waterMl = m.groupValues[1].toIntOrNull()?.takeIf { it in 100..6000 }
                }
            }
        }

        // 탄/단/지 블록이 모두 잡혔는데 상단 total_kcal이 스크롤 위로 가려져 있으면 탄4·단4·지9로 즉시 산출
        val macroCount = listOfNotNull(carbsG, proteinG, fatG).size
        if (totalKcal == null && macroCount >= 2) {
            val estimated = ((carbsG ?: 0f) * 4f + (proteinG ?: 0f) * 4f + (fatG ?: 0f) * 9f).roundToInt()
            if (estimated >= 80) totalKcal = estimated
        }

        val finalKcal = totalKcal ?: return null
        if (macroCount == 0 && mealNotes.isEmpty() && dietScore == null && targetKcal == null) {
            return null
        }

        val parsedDate = detectedDate ?: extractDateIfVisible(tokens) ?: fallbackDate
        val nowFull = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.KOREA).format(Date())
        return DailyDietSnapshot(
            date = parsedDate,
            updatedAt = nowFull,
            source = source,
            totalKcal = finalKcal,
            targetKcal = targetKcal,
            burnedKcal = burnedKcal,
            carbsG = carbsG,
            targetCarbsG = targetCarbsG,
            proteinG = proteinG,
            targetProteinG = targetProteinG,
            fatG = fatG,
            targetFatG = targetFatG,
            sugarG = sugarG,
            saturatedFatG = saturatedFatG,
            sodiumMg = sodiumMg,
            dietScore = dietScore,
            waterMl = waterMl,
            mealNotes = mealNotes.toList()
        )
    }

    private fun isMacroLabelOnly(t: String): Boolean {
        val kws = listOf("탄수화물", "단백질", "지방", "칼로리", "식단 점수", "나트륨", "당류")
        return kws.any { t.contains(it) } && !Regex("""\d""").containsMatchIn(t)
    }

    private fun extractDateIfVisible(tokens: List<String>): String? {
        val full = Regex("""(20\d{2})[.\-/년]\s*(\d{1,2})[.\-/월]\s*(\d{1,2})""")
        for (t in tokens) {
            val m = full.find(t) ?: continue
            return "${m.groupValues[1]}-${m.groupValues[2].padStart(2, '0')}-${m.groupValues[3].padStart(2, '0')}"
        }
        return null
    }

    /**
     * Android 14+ 내장 Health Connect에서 지정 날짜의 NutritionRecord(칼로리·탄/단/지)를
     * 백그라운드로 합산 조회한다 (필라이즈/Samsung Health가 Health Connect에 영양 데이터를 동기화한 경우).
     */
    fun syncNutritionFromHealthConnectAsync(
        context: Context,
        targetDate: String,
        onComplete: (Boolean, DailyDietSnapshot?) -> Unit = { _, _ -> }
    ) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            onComplete(false, getDietForDate(context, targetDate))
            return
        }
        val hasPerm = ContextCompat.checkSelfPermission(
            context,
            "android.permission.health.READ_NUTRITION"
        ) == PackageManager.PERMISSION_GRANTED
        if (!hasPerm) {
            onComplete(false, getDietForDate(context, targetDate))
            return
        }

        syncExecutor.execute {
            try {
                val manager = context.getSystemService(HealthConnectManager::class.java)
                if (manager == null) {
                    onComplete(false, getDietForDate(context, targetDate))
                    return@execute
                }
                val localDate = LocalDate.parse(targetDate)
                val zone = ZoneId.systemDefault()
                val startInstant = localDate.atStartOfDay(zone).toInstant()
                val endInstant = localDate.plusDays(1).atStartOfDay(zone).toInstant()
                val range = TimeInstantRangeFilter.Builder()
                    .setStartTime(startInstant)
                    .setEndTime(endInstant)
                    .build()

                val latch = CountDownLatch(1)
                var records: List<NutritionRecord> = emptyList()
                val req = ReadRecordsRequestUsingFilters.Builder(NutritionRecord::class.java)
                    .setTimeRangeFilter(range)
                    .setAscending(true)
                    .setPageSize(100)
                    .build()
                manager.readRecords(
                    req,
                    Executors.newSingleThreadExecutor(),
                    object : OutcomeReceiver<ReadRecordsResponse<NutritionRecord>, HealthConnectException> {
                        override fun onResult(response: ReadRecordsResponse<NutritionRecord>) {
                            records = response.records
                            latch.countDown()
                        }

                        override fun onError(error: HealthConnectException) {
                            latch.countDown()
                        }
                    }
                )
                latch.await(2500L, TimeUnit.MILLISECONDS)

                if (records.isEmpty()) {
                    onComplete(false, getDietForDate(context, targetDate))
                    return@execute
                }

                var sumKcal = 0.0
                var sumCarbs = 0.0
                var sumProtein = 0.0
                var sumFat = 0.0
                val notes = linkedSetOf<String>()
                for (r in records) {
                    // Energy.getInCalories()는 소칼로리(cal) 단위이므로 1000으로 나눠 kcal 환산
                    r.energy?.inCalories?.let { sumKcal += it / 1000.0 }
                    r.totalCarbohydrate?.inGrams?.let { sumCarbs += it }
                    r.protein?.inGrams?.let { sumProtein += it }
                    r.totalFat?.inGrams?.let { sumFat += it }
                    val mealName = r.mealName?.trim().orEmpty()
                    if (mealName.isNotBlank()) notes.add(mealName)
                }

                if (sumKcal < 30.0 && sumProtein < 2.0) {
                    onComplete(false, getDietForDate(context, targetDate))
                    return@execute
                }

                val snap = DailyDietSnapshot(
                    date = targetDate,
                    updatedAt = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.KOREA).format(Date()),
                    source = "HEALTH_CONNECT_NUTRITION",
                    totalKcal = sumKcal.roundToInt(),
                    carbsG = if (sumCarbs > 0.0) sumCarbs.toFloat() else null,
                    proteinG = if (sumProtein > 0.0) sumProtein.toFloat() else null,
                    fatG = if (sumFat > 0.0) sumFat.toFloat() else null,
                    mealNotes = notes.take(10)
                )
                val changed = saveIfChanged(context, snap)
                onComplete(changed, getDietForDate(context, targetDate))
            } catch (_: Throwable) {
                onComplete(false, getDietForDate(context, targetDate))
            }
        }
    }
}

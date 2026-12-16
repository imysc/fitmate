package com.fitmate.mobile

import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.health.connect.HealthConnectException
import android.health.connect.HealthConnectManager
import android.health.connect.ReadRecordsRequestUsingFilters
import android.health.connect.ReadRecordsResponse
import android.health.connect.TimeInstantRangeFilter
import android.health.connect.datatypes.BasalMetabolicRateRecord
import android.health.connect.datatypes.BodyFatRecord
import android.health.connect.datatypes.HeightRecord
import android.health.connect.datatypes.LeanBodyMassRecord
import android.health.connect.datatypes.WeightRecord
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.OutcomeReceiver
import android.provider.Settings
import androidx.core.content.ContextCompat
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.time.temporal.ChronoUnit
import java.util.Date
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * 인바디(체성분) 프로필 영구 저장소 및 이벤트 기반 자동 최신화 엔진.
 *
 * 왜 매일 수동 수집하지 않고 '변경 감지(Change-Detection) 자동 최신화' 방식을 채택했는가?
 * - 체성분은 매 운동마다 측정하는 지표가 아니므로, 사용자가 InBody 앱이나 Samsung Health(워치7 BIA)로
 *   새 측정을 확인하거나 Health Connect에 신규 레코드가 기록될 때만 이전 값과 비교해 자동으로
 *   최신 프로필과 이력(inbody_profile_history.json)을 갱신하기 위함.
 */
object InBodyProfileRepository {

    private const val FILE_NAME = "inbody_profile_history.json"
    private const val PREF_NAME = "fitmate_prefs"
    private const val KEY_LAST_SYNC_BANNER = "inbody_last_auto_sync_msg"
    private const val KEY_LAST_CSV_SIG = "inbody_last_auto_csv_sig"

    private val syncExecutor = Executors.newSingleThreadExecutor()
    private val fileLock = Any()

    data class InBodySnapshot(
        val measuredAt: String,
        val updatedAt: String,
        val source: String,
        val weightKg: Float,
        val skeletalMuscleKg: Float? = null,
        val bodyFatKg: Float? = null,
        val bodyFatPercent: Float? = null,
        val bmi: Float? = null,
        val bmrKcal: Int? = null,
        val inbodyScore: Int? = null,
        val heightCm: Float? = null,
        val deviceModel: String? = null,
        val whr: Float? = null,
        val visceralFatLevel: Int? = null,
        val bodyWaterL: Float? = null,
        val proteinKg: Float? = null,
        val mineralKg: Float? = null,
        val upperLowerBalance: Int? = null,
        val upperLrBalance: Int? = null,
        val lowerLrBalance: Int? = null
    ) {
        fun toJson(): JSONObject = JSONObject().apply {
            put("measured_at", measuredAt)
            put("updated_at", updatedAt)
            put("source", source)
            put("weight_kg", weightKg.toDouble())
            skeletalMuscleKg?.let { put("skeletal_muscle_kg", it.toDouble()) }
            bodyFatKg?.let { put("body_fat_kg", it.toDouble()) }
            bodyFatPercent?.let { put("body_fat_percent", it.toDouble()) }
            bmi?.let { put("bmi", it.toDouble()) }
            bmrKcal?.let { put("bmr_kcal", it) }
            inbodyScore?.let { put("inbody_score", it) }
            heightCm?.let { put("height_cm", it.toDouble()) }
            deviceModel?.let { put("device_model", it) }
            whr?.let { put("whr", it.toDouble()) }
            visceralFatLevel?.let { put("visceral_fat_level", it) }
            bodyWaterL?.let { put("body_water_l", it.toDouble()) }
            proteinKg?.let { put("protein_kg", it.toDouble()) }
            mineralKg?.let { put("mineral_kg", it.toDouble()) }
            upperLowerBalance?.let { put("upper_lower_balance", it) }
            upperLrBalance?.let { put("upper_lr_balance", it) }
            lowerLrBalance?.let { put("lower_lr_balance", it) }
        }

        fun shortSummary(): String {
            val parts = mutableListOf<String>()
            parts.add("체중 ${fmt1(weightKg)}kg")
            skeletalMuscleKg?.let { parts.add("골격근 ${fmt1(it)}kg") }
            bodyFatPercent?.let { parts.add("체지방 ${fmt1(it)}%") }
            inbodyScore?.let { parts.add("점수 ${it}점") }
            return parts.joinToString(" | ")
        }

        fun promptBrief(): String {
            val parts = mutableListOf("Weight=${fmt1(weightKg)}kg")
            skeletalMuscleKg?.let { parts.add("SMM=${fmt1(it)}kg") }
            bodyFatKg?.let { parts.add("BFM=${fmt1(it)}kg") }
            bodyFatPercent?.let { parts.add("PBF=${fmt1(it)}%") }
            bmi?.let { parts.add("BMI=${fmt1(it)}") }
            bmrKcal?.let { parts.add("BMR=${it}kcal") }
            inbodyScore?.let { parts.add("InBodyScore=$it") }
            visceralFatLevel?.let { parts.add("VisceralFatLv=$it") }
            whr?.let { parts.add("WHR=${String.format(Locale.US, "%.2f", it)}") }
            upperLowerBalance?.let { parts.add("UpperLowerBalance=${balanceCodeLabel(it)}") }
            return parts.joinToString(", ")
        }
    }

    data class CsvImportResult(
        val importedCount: Int,
        val totalHistoryCount: Int,
        val latestSnapshot: InBodySnapshot?,
        val errorMessage: String? = null
    )

    fun balanceCodeLabel(code: Int?): String = when (code) {
        0 -> "균형"
        1 -> "약간 불균형"
        2 -> "심한 불균형"
        else -> "미측정"
    }

    data class InBodyDelta(
        val previousMeasuredAt: String,
        val weightDiffKg: Float,
        val muscleDiffKg: Float?,
        val fatPercentDiff: Float?
    )

    private fun fmt1(v: Float): String = String.format(Locale.US, "%.1f", v)

    private fun fromJson(obj: JSONObject): InBodySnapshot? {
        val w = obj.optDouble("weight_kg", Double.NaN)
        if (w.isNaN() || w <= 0.0) return null
        return InBodySnapshot(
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

    fun getLatest(context: Context): InBodySnapshot? = synchronized(fileLock) {
        val file = File(context.filesDir, FILE_NAME)
        if (!file.exists()) return null
        return try {
            val root = JSONObject(file.readText())
            root.optJSONObject("latest")?.let { fromJson(it) }
        } catch (_: Exception) {
            null
        }
    }

    fun getHistory(context: Context): List<InBodySnapshot> = synchronized(fileLock) {
        val file = File(context.filesDir, FILE_NAME)
        if (!file.exists()) return emptyList()
        return try {
            val root = JSONObject(file.readText())
            val arr = root.optJSONArray("history") ?: return emptyList()
            val out = mutableListOf<InBodySnapshot>()
            for (i in 0 until arr.length()) {
                fromJson(arr.getJSONObject(i))?.let { out.add(it) }
            }
            out
        } catch (_: Exception) {
            emptyList()
        }
    }

    /**
     * 직전 유의미한 측정 대비 체중·골격근량·체지방률 변화량을 계산해 추세 평가에 활용한다.
     * 동일 측정의 부분 보강 스냅샷(+0.0 변화)은 건너뛰어 노이즈 표시를 방지한다.
     */
    fun getDeltaFromPrevious(context: Context): InBodyDelta? {
        val hist = getHistory(context)
        if (hist.size < 2) return null
        val curr = hist.last()
        val prev = hist.dropLast(1).lastOrNull { p ->
            abs(curr.weightKg - p.weightKg) >= 0.1f ||
                (curr.skeletalMuscleKg != null && p.skeletalMuscleKg != null && abs(curr.skeletalMuscleKg - p.skeletalMuscleKg) >= 0.1f) ||
                (curr.bodyFatPercent != null && p.bodyFatPercent != null && abs(curr.bodyFatPercent - p.bodyFatPercent) >= 0.1f)
        } ?: return null

        val muscleDiff = if (curr.skeletalMuscleKg != null && prev.skeletalMuscleKg != null) {
            curr.skeletalMuscleKg - prev.skeletalMuscleKg
        } else {
            null
        }
        val fatDiff = if (curr.bodyFatPercent != null && prev.bodyFatPercent != null) {
            curr.bodyFatPercent - prev.bodyFatPercent
        } else {
            null
        }
        return InBodyDelta(
            previousMeasuredAt = prev.measuredAt,
            weightDiffKg = curr.weightKg - prev.weightKg,
            muscleDiffKg = muscleDiff,
            fatPercentDiff = fatDiff
        )
    }

    /**
     * 새 인바디 측정값이 기존 최신값과 유의미하게 다르거나 누락 필드를 보강할 때만 자동 저장한다.
     * 반환값: true = 신규 측정값으로 최신화됨, false = 기존과 동일해 저장 생략
     */
    fun saveIfChanged(context: Context, candidate: InBodySnapshot, forceRecord: Boolean = false): Boolean = synchronized(fileLock) {
        val file = File(context.filesDir, FILE_NAME)
        val root = if (file.exists()) {
            try { JSONObject(file.readText()) } catch (_: Exception) { JSONObject() }
        } else {
            JSONObject()
        }
        val existingLatest = root.optJSONObject("latest")?.let { fromJson(it) }

        // 기존 최신값에 있던 보조 필드(예: 신장·기초대사량)가 새 스캔 화면에 잠시 안 보일 경우 손실 방지
        val merged = if (existingLatest != null && !forceRecord && isSameMeasurement(existingLatest, candidate)) {
            val enriched = enrichMissingFields(existingLatest, candidate)
            if (enriched == existingLatest) {
                return false
            }
            enriched
        } else {
            candidate
        }

        val history = root.optJSONArray("history") ?: JSONArray()
        val isBrandNewMeasurement = existingLatest == null || forceRecord || !isSameMeasurement(existingLatest, merged)
        if (isBrandNewMeasurement) {
            history.put(merged.toJson())
        } else if (history.length() > 0) {
            // 동일 측정의 누락 필드(예: 화면 스크롤로 추가 감지된 기초대사량/점수) 보강 업데이트
            history.put(history.length() - 1, merged.toJson())
        } else {
            history.put(merged.toJson())
        }

        root.put("latest", merged.toJson())
        root.put("history", history)
        file.writeText(root.toString(2))

        val banner = "인바디 자동 최신화 (${sourceLabel(merged.source)}): ${merged.shortSummary()}"
        context.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
            .edit()
            .putString(KEY_LAST_SYNC_BANNER, banner)
            .apply()
        return true
    }

    fun consumeLastSyncBanner(context: Context): String? {
        val prefs = context.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
        val msg = prefs.getString(KEY_LAST_SYNC_BANNER, null)
        if (!msg.isNullOrBlank()) {
            prefs.edit().remove(KEY_LAST_SYNC_BANNER).apply()
            return msg
        }
        return null
    }

    fun sourceLabel(source: String): String = when (source) {
        "INBODY_CSV_EXPORT" -> "InBody CSV 일괄가져오기"
        "INBODY_APP_AUTO" -> "InBody 앱 자동감지"
        "INBODY_OCR_AUTO" -> "InBody OCR 자동감지"
        "SAMSUNG_HEALTH_AUTO" -> "Samsung Health 자동감지"
        "HEALTH_CONNECT_AUTO" -> "Health Connect 자동동기화"
        "MANUAL" -> "직접 입력"
        else -> source
    }

    /**
     * 공식 InBody 앱 '데이터 내보내기(.csv)' 파일을 파싱해 전체 과거 측정 이력을 일괄 병합한다.
     *
     * 왜 헤더 이름으로 컬럼을 동적 매핑하는가?
     * - InBody 앱 버전이나 기기(InBody 270/570/770/970)에 따라 세부 컬럼 순서가 달라져도
     *   날짜·체중·골격근량·체지방률·내장지방·복부지방률·상하체/좌우 균형을 안정적으로 추출하기 위함.
     */
    fun importFromInBodyCsv(context: Context, rawBytes: ByteArray): CsvImportResult {
        if (rawBytes.isEmpty()) {
            return CsvImportResult(0, getHistory(context).size, getLatest(context), "빈 CSV 파일입니다.")
        }

        // UTF-8 BOM 우선 디코딩, 한글 깨짐 시 EUC-KR 폴백
        var decoded = String(rawBytes, Charsets.UTF_8).removePrefix("\uFEFF")
        if (!decoded.contains("날짜") && !decoded.contains("체중") && !decoded.contains("Weight", ignoreCase = true)) {
            try {
                val cp949 = String(rawBytes, java.nio.charset.Charset.forName("EUC-KR"))
                if (cp949.contains("날짜") || cp949.contains("체중")) decoded = cp949
            } catch (_: Exception) {
            }
        }

        val lines = decoded.lines().map { it.trim() }.filter { it.isNotEmpty() }
        if (lines.size < 2) {
            return CsvImportResult(0, getHistory(context).size, getLatest(context), "CSV에 측정 행이 없습니다.")
        }

        val headers = splitCsvLine(lines[0]).map { it.trim().removePrefix("\uFEFF") }
        fun colIdx(vararg keywords: String): Int {
            for (kw in keywords) {
                val exact = headers.indexOfFirst { it.equals(kw, ignoreCase = true) }
                if (exact >= 0) return exact
            }
            for (kw in keywords) {
                val partial = headers.indexOfFirst { it.contains(kw, ignoreCase = true) }
                if (partial >= 0) return partial
            }
            return -1
        }

        val idxDate = colIdx("날짜", "Date", "Test Date")
        val idxDevice = colIdx("측정장비", "Device")
        val idxWeight = colIdx("체중(kg)", "체중", "Weight")
        val idxSmm = colIdx("골격근량(kg)", "골격근량", "Skeletal Muscle Mass")
        val idxFatKg = colIdx("체지방량(kg)", "체지방량", "Body Fat Mass")
        val idxBmi = colIdx("BMI(kg/m²)", "BMI")
        val idxPbf = colIdx("체지방률(%)", "체지방률", "Percent Body Fat")
        val idxBmr = colIdx("기초대사량(kcal)", "기초대사량", "BMR")
        val idxScore = colIdx("인바디점수", "인바디 점수", "InBody Score")
        val idxWhr = colIdx("복부지방률", "WHR")
        val idxVisceral = colIdx("내장지방레벨(Level)", "내장지방레벨", "Visceral Fat Level")
        val idxWater = colIdx("체수분(L)", "체수분")
        val idxProtein = colIdx("단백질(kg)", "단백질")
        val idxMineral = colIdx("무기질(kg)", "무기질")
        val idxUpperLower = colIdx("상체하체")
        val idxUpperLr = colIdx("상체좌우")
        val idxLowerLr = colIdx("하체좌우")

        if (idxDate < 0 || idxWeight < 0) {
            return CsvImportResult(0, getHistory(context).size, getLatest(context), "인바디 CSV 헤더(날짜/체중)를 찾지 못했습니다.")
        }

        val nowFull = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.KOREA).format(Date())
        val parsedRows = mutableListOf<InBodySnapshot>()

        for (i in 1 until lines.size) {
            val cols = splitCsvLine(lines[i])
            fun cell(idx: Int): String = if (idx in cols.indices) cols[idx].trim() else ""
            fun flt(idx: Int): Float? = cell(idx).takeIf { it.isNotEmpty() && it != "-" }?.toFloatOrNull()
            fun intVal(idx: Int): Int? = flt(idx)?.roundToInt()

            val weight = flt(idxWeight)?.takeIf { it in 30f..220f } ?: continue
            val rawDate = cell(idxDate)
            val isoDate = normalizeInBodyCsvDate(rawDate) ?: continue
            val deviceRaw = cell(idxDevice).takeIf { it.isNotEmpty() && it != "-" }
            val deviceLabel = when {
                deviceRaw == null -> null
                deviceRaw.all { it.isDigit() } -> "InBody $deviceRaw"
                else -> deviceRaw
            }

            parsedRows.add(
                InBodySnapshot(
                    measuredAt = isoDate,
                    updatedAt = nowFull,
                    source = "INBODY_CSV_EXPORT",
                    weightKg = weight,
                    skeletalMuscleKg = flt(idxSmm),
                    bodyFatKg = flt(idxFatKg),
                    bodyFatPercent = flt(idxPbf),
                    bmi = flt(idxBmi),
                    bmrKcal = intVal(idxBmr),
                    inbodyScore = intVal(idxScore),
                    deviceModel = deviceLabel,
                    whr = flt(idxWhr),
                    visceralFatLevel = intVal(idxVisceral),
                    bodyWaterL = flt(idxWater),
                    proteinKg = flt(idxProtein),
                    mineralKg = flt(idxMineral),
                    upperLowerBalance = intVal(idxUpperLower),
                    upperLrBalance = intVal(idxUpperLr),
                    lowerLrBalance = intVal(idxLowerLr)
                )
            )
        }

        if (parsedRows.isEmpty()) {
            return CsvImportResult(0, getHistory(context).size, getLatest(context), "유효한 인바디 측정 행을 파싱하지 못했습니다.")
        }

        synchronized(fileLock) {
            val existing = getHistory(context)
            val byDate = linkedMapOf<String, InBodySnapshot>()

            // 기존 비-CSV 기록 중 CSV의 최신 측정과 수치상 동일한 중복 패시브 캡처(날짜만 오늘로 찍힌 건)는 정식 CSV 측정일로 통합
            val csvLatest = parsedRows.maxByOrNull { it.measuredAt }
            for (old in existing) {
                if (old.source != "INBODY_CSV_EXPORT" && csvLatest != null && isSameMeasurement(old, csvLatest)) {
                    continue
                }
                byDate[old.measuredAt] = old
            }
            for (row in parsedRows) {
                // 정식 CSV 데이터가 세부 지표(내장지방·복부지방률·상하체균형·인바디점수)가 훨씬 풍부하므로 동일 날짜 우선 덮어쓰기
                byDate[row.measuredAt] = row
            }

            val mergedSorted = byDate.values.sortedBy { it.measuredAt }
            val latest = mergedSorted.last()

            val historyArr = JSONArray()
            for (item in mergedSorted) historyArr.put(item.toJson())

            val root = JSONObject().apply {
                put("latest", latest.toJson())
                put("history", historyArr)
            }
            File(context.filesDir, FILE_NAME).writeText(root.toString(2))

            val banner = "인바디 CSV ${parsedRows.size}회 이력 반영 완료 (최신 ${latest.measuredAt}: ${latest.shortSummary()})"
            context.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
                .edit()
                .putString(KEY_LAST_SYNC_BANNER, banner)
                .apply()

            return CsvImportResult(
                importedCount = parsedRows.size,
                totalHistoryCount = mergedSorted.size,
                latestSnapshot = latest
            )
        }
    }

    private fun splitCsvLine(line: String): List<String> {
        val out = mutableListOf<String>()
        val cur = StringBuilder()
        var inQuotes = false
        for (ch in line) {
            when {
                ch == '"' -> inQuotes = !inQuotes
                ch == ',' && !inQuotes -> {
                    out.add(cur.toString())
                    cur.clear()
                }
                else -> cur.append(ch)
            }
        }
        out.add(cur.toString())
        return out
    }

    private fun normalizeInBodyCsvDate(raw: String): String? {
        val digits = raw.filter { it.isDigit() }
        if (digits.length >= 8) {
            val y = digits.substring(0, 4)
            val m = digits.substring(4, 6)
            val d = digits.substring(6, 8)
            return "$y-$m-$d"
        }
        val m = Regex("""(20\d{2})[.\-/](\d{1,2})[.\-/](\d{1,2})""").find(raw) ?: return null
        return "${m.groupValues[1]}-${m.groupValues[2].padStart(2, '0')}-${m.groupValues[3].padStart(2, '0')}"
    }

    private fun isSameMeasurement(a: InBodySnapshot, b: InBodySnapshot): Boolean {
        if (abs(a.weightKg - b.weightKg) >= 0.15f) return false
        if (a.skeletalMuscleKg != null && b.skeletalMuscleKg != null &&
            abs(a.skeletalMuscleKg - b.skeletalMuscleKg) >= 0.15f
        ) return false
        if (a.bodyFatPercent != null && b.bodyFatPercent != null &&
            abs(a.bodyFatPercent - b.bodyFatPercent) >= 0.15f
        ) return false
        if (a.bodyFatKg != null && b.bodyFatKg != null &&
            abs(a.bodyFatKg - b.bodyFatKg) >= 0.15f
        ) return false
        if (a.inbodyScore != null && b.inbodyScore != null && a.inbodyScore != b.inbodyScore) return false
        return true
    }

    private fun enrichMissingFields(base: InBodySnapshot, incoming: InBodySnapshot): InBodySnapshot {
        return base.copy(
            updatedAt = incoming.updatedAt,
            skeletalMuscleKg = base.skeletalMuscleKg ?: incoming.skeletalMuscleKg,
            bodyFatKg = base.bodyFatKg ?: incoming.bodyFatKg,
            bodyFatPercent = base.bodyFatPercent ?: incoming.bodyFatPercent,
            bmi = base.bmi ?: incoming.bmi,
            bmrKcal = base.bmrKcal ?: incoming.bmrKcal,
            inbodyScore = base.inbodyScore ?: incoming.inbodyScore,
            heightCm = base.heightCm ?: incoming.heightCm,
            deviceModel = base.deviceModel ?: incoming.deviceModel,
            whr = base.whr ?: incoming.whr,
            visceralFatLevel = base.visceralFatLevel ?: incoming.visceralFatLevel,
            bodyWaterL = base.bodyWaterL ?: incoming.bodyWaterL,
            proteinKg = base.proteinKg ?: incoming.proteinKg,
            mineralKg = base.mineralKg ?: incoming.mineralKg,
            upperLowerBalance = base.upperLowerBalance ?: incoming.upperLowerBalance,
            upperLrBalance = base.upperLrBalance ?: incoming.upperLrBalance,
            lowerLrBalance = base.lowerLrBalance ?: incoming.lowerLrBalance
        )
    }

    /**
     * InBody 앱(com.inbody2014.inbody) 또는 Samsung Health 체성분 화면의 텍스트 목록에서
     * 생리학적 타당 범위 검증을 거쳐 체성분 지표를 추출한다.
     *
     * 왜 최소 2개 이상 지표(체중 포함)가 동시 확인될 때만 스냅샷을 생성하는가?
     * - 앱의 홈 배너, 설정 메뉴, 광고 등에서 우연히 나타나는 숫자를 체성분 측정값으로 오저장하지 않기 위함.
     */
    fun parseFromTextEntries(rawEntries: List<String>, source: String): InBodySnapshot? {
        // 줄바꿈을 분리해 '라벨'과 '수치'가 같은 노드 또는 인접 노드에 있는 모든 레이아웃을 일관되게 토큰화
        val tokens = mutableListOf<String>()
        for (raw in rawEntries) {
            raw.split('\n').forEach { line ->
                val cleaned = line.trim()
                if (cleaned.isNotEmpty() && cleaned.length <= 80) {
                    tokens.add(cleaned)
                }
            }
        }
        if (tokens.isEmpty()) return null

        var weightKg: Float? = null
        var skeletalMuscleKg: Float? = null
        var bodyFatKg: Float? = null
        var bodyFatPercent: Float? = null
        var bmi: Float? = null
        var bmrKcal: Int? = null
        var inbodyScore: Int? = null
        var heightCm: Float? = null

        val numRegex = Regex("""(\d{1,4}(?:\.\d{1,2})?)""")

        fun findValueNear(index: Int, minVal: Float, maxVal: Float, rejectKeyword: String? = null): Float? {
            // 같은 줄(index)과 다음 2개 인접 토큰까지 탐색 (표/카드 레이아웃 대응)
            val end = (index + 2).coerceAtMost(tokens.lastIndex)
            for (k in index..end) {
                val t = tokens[k]
                if (k > index && isMetricLabelOnly(t)) break
                if (rejectKeyword != null && t.contains(rejectKeyword, ignoreCase = true) && k == index) {
                    continue
                }
                // 날짜(2026.12.14)나 시간(19:20) 문자열 제외
                if (t.contains(":") || Regex("""\d{4}[.\-/]\d{1,2}[.\-/]\d{1,2}""").containsMatchIn(t)) {
                    continue
                }
                for (m in numRegex.findAll(t)) {
                    val v = m.groupValues[1].toFloatOrNull() ?: continue
                    if (v in minVal..maxVal) return v
                }
            }
            return null
        }

        for (i in tokens.indices) {
            val t = tokens[i]
            val lower = t.lowercase(Locale.ROOT)

            if (weightKg == null && (t.contains("체중") || lower == "weight" || lower.startsWith("weight "))) {
                weightKg = findValueNear(i, 30f, 200f)
            }
            if (skeletalMuscleKg == null && (t.contains("골격근량") || t.contains("골격근") || lower.contains("skeletal muscle"))) {
                skeletalMuscleKg = findValueNear(i, 10f, 80f)
            }
            if (bodyFatPercent == null && (t.contains("체지방률") || lower.contains("percent body fat") || lower.contains("pbf"))) {
                bodyFatPercent = findValueNear(i, 3f, 60f)
            }
            if (bodyFatKg == null && (t.contains("체지방량") || (t.contains("체지방") && !t.contains("체지방률") && !t.contains("%")))) {
                bodyFatKg = findValueNear(i, 2f, 100f, rejectKeyword = "%")
            }
            if (bmi == null && (lower.contains("bmi") || t.contains("체질량지수"))) {
                bmi = findValueNear(i, 12f, 50f)
            }
            if (bmrKcal == null && (t.contains("기초대사량") || lower.contains("bmr") || lower.contains("basal metabolic"))) {
                bmrKcal = findValueNear(i, 800f, 4000f)?.roundToInt()
            }
            if (inbodyScore == null && (t.contains("인바디 점수") || t.contains("인바디점수") || lower.contains("inbody score"))) {
                inbodyScore = findValueNear(i, 30f, 100f)?.roundToInt()
            }
            if (heightCm == null && (t.contains("신장") || t == "키")) {
                heightCm = findValueNear(i, 120f, 230f)
            }
        }

        val w = weightKg ?: return null
        // 생리학적 교차 검증: 골격근량·체지방량은 체중보다 클 수 없음
        val validMuscle = skeletalMuscleKg?.takeIf { it < w * 0.75f }
        val validFatKg = bodyFatKg?.takeIf { it < w * 0.75f }
        val validFatPct = bodyFatPercent?.takeIf { it in 3f..60f }
            ?: if (validFatKg != null) ((validFatKg / w) * 100f).takeIf { it in 3f..60f } else null
        val derivedFatKg = validFatKg
            ?: if (validFatPct != null) (w * validFatPct / 100f) else null

        val extraCount = listOfNotNull(validMuscle, derivedFatKg, validFatPct, bmi, bmrKcal, inbodyScore).size
        if (extraCount < 1) return null

        val nowFull = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.KOREA).format(Date())
        val measuredDate = extractDateFromTokens(tokens) ?: SimpleDateFormat("yyyy-MM-dd", Locale.KOREA).format(Date())

        return InBodySnapshot(
            measuredAt = measuredDate,
            updatedAt = nowFull,
            source = source,
            weightKg = w,
            skeletalMuscleKg = validMuscle,
            bodyFatKg = derivedFatKg,
            bodyFatPercent = validFatPct,
            bmi = bmi,
            bmrKcal = bmrKcal,
            inbodyScore = inbodyScore,
            heightCm = heightCm
        )
    }

    private fun isMetricLabelOnly(text: String): Boolean {
        val keywords = listOf("체중", "골격근", "체지방률", "체지방량", "BMI", "기초대사량", "인바디 점수", "신장")
        return keywords.any { text.contains(it, ignoreCase = true) } && !Regex("""\d""").containsMatchIn(text)
    }

    private fun extractDateFromTokens(tokens: List<String>): String? {
        val dateRegex = Regex("""(20\d{2})[.\-/](\d{1,2})[.\-/](\d{1,2})""")
        for (t in tokens) {
            val m = dateRegex.find(t) ?: continue
            val y = m.groupValues[1]
            val mo = m.groupValues[2].padStart(2, '0')
            val d = m.groupValues[3].padStart(2, '0')
            return "$y-$mo-$d"
        }
        return null
    }

    /**
     * Android 14+ 내장 Health Connect에서 Samsung Health(워치7 BIA) 또는 연동된 InBody 최신 레코드를
     * 화면 전환 없이 백그라운드로 조회해 신규 측정값이 있을 때만 자동 반영한다.
     */
    fun syncFromHealthConnectAsync(context: Context, onComplete: (Boolean, InBodySnapshot?) -> Unit = { _, _ -> }) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            onComplete(false, getLatest(context))
            return
        }
        val hasWeightPerm = ContextCompat.checkSelfPermission(
            context,
            "android.permission.health.READ_WEIGHT"
        ) == PackageManager.PERMISSION_GRANTED
        if (!hasWeightPerm) {
            onComplete(false, getLatest(context))
            return
        }

        syncExecutor.execute {
            try {
                val manager = context.getSystemService(HealthConnectManager::class.java)
                if (manager == null) {
                    onComplete(false, getLatest(context))
                    return@execute
                }

                val now = Instant.now()
                val start = now.minus(365, ChronoUnit.DAYS)
                val range = TimeInstantRangeFilter.Builder()
                    .setStartTime(start)
                    .setEndTime(now)
                    .build()

                val latestWeight = readLatestRecord(manager, WeightRecord::class.java, range)
                    ?: run {
                        onComplete(false, getLatest(context))
                        return@execute
                    }

                val weightKg = (latestWeight.weight.inGrams / 1000.0).toFloat()
                val latestFat = readLatestRecord(manager, BodyFatRecord::class.java, range)
                val latestLean = readLatestRecord(manager, LeanBodyMassRecord::class.java, range)
                val latestBmr = readLatestRecord(manager, BasalMetabolicRateRecord::class.java, range)
                val latestHeight = readLatestRecord(manager, HeightRecord::class.java, range)

                val fatPct = latestFat?.percentage?.value?.toFloat()
                val fatKg = fatPct?.let { weightKg * it / 100f }
                // Health Connect는 제지방량(LeanBodyMass)을 제공하므로 골격근량이 별도 없을 때 생리학 근사치(제지방×0.56)가 아닌 실측 제지방 기반 보정
                val leanKg = latestLean?.mass?.inGrams?.div(1000.0)?.toFloat()
                val estimatedSmmKg = leanKg?.let { (it * 0.56f).takeIf { smm -> smm in 12f..75f } }
                val bmrKcal = latestBmr?.basalMetabolicRate?.inWatts?.let { (it * 86400.0 / 4184.0).roundToInt() }
                val heightCm = latestHeight?.height?.inMeters?.times(100.0)?.toFloat()
                val bmi = if (heightCm != null && heightCm > 100f) {
                    val hm = heightCm / 100f
                    weightKg / (hm * hm)
                } else {
                    null
                }

                val measuredAt = DateTimeFormatter.ofPattern("yyyy-MM-dd")
                    .withZone(ZoneId.systemDefault())
                    .format(latestWeight.time)
                val updatedAt = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.KOREA).format(Date())

                val candidate = InBodySnapshot(
                    measuredAt = measuredAt,
                    updatedAt = updatedAt,
                    source = "HEALTH_CONNECT_AUTO",
                    weightKg = weightKg,
                    skeletalMuscleKg = estimatedSmmKg,
                    bodyFatKg = fatKg,
                    bodyFatPercent = fatPct,
                    bmi = bmi,
                    bmrKcal = bmrKcal,
                    heightCm = heightCm
                )
                val changed = saveIfChanged(context, candidate)
                onComplete(changed, getLatest(context))
            } catch (_: Throwable) {
                onComplete(false, getLatest(context))
            }
        }
    }

    private fun <T : android.health.connect.datatypes.Record> readLatestRecord(
        manager: HealthConnectManager,
        recordClass: Class<T>,
        range: TimeInstantRangeFilter
    ): T? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.UPSIDE_DOWN_CAKE) return null
        val latch = CountDownLatch(1)
        var result: T? = null
        try {
            val req = ReadRecordsRequestUsingFilters.Builder(recordClass)
                .setTimeRangeFilter(range)
                .setAscending(false)
                .setPageSize(1)
                .build()
            manager.readRecords(
                req,
                Executors.newSingleThreadExecutor(),
                object : OutcomeReceiver<ReadRecordsResponse<T>, HealthConnectException> {
                    override fun onResult(response: ReadRecordsResponse<T>) {
                        result = response.records.firstOrNull()
                        latch.countDown()
                    }

                    override fun onError(error: HealthConnectException) {
                        latch.countDown()
                    }
                }
            )
            latch.await(2500L, TimeUnit.MILLISECONDS)
        } catch (_: Throwable) {
            return null
        }
        return result
    }

    fun buildHealthConnectPermissionIntent(context: Context): Intent {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            val manageIntent = Intent(HealthConnectManager.ACTION_MANAGE_HEALTH_PERMISSIONS)
                .putExtra(Intent.EXTRA_PACKAGE_NAME, context.packageName)
            if (manageIntent.resolveActivity(context.packageManager) != null) {
                return manageIntent
            }
            return Intent("android.health.connect.action.HEALTH_HOME_SETTINGS")
        }
        return Intent("androidx.health.ACTION_HEALTH_CONNECT_SETTINGS")
    }

    /**
     * Android 11+ Download 폴더의 타 앱(InBody) 생성 CSV 자동 감시 권한 보유 여부를 확인한다.
     */
    fun hasAllFilesAccess(context: Context): Boolean {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            Environment.isExternalStorageManager()
        } else {
            ContextCompat.checkSelfPermission(
                context,
                android.Manifest.permission.READ_EXTERNAL_STORAGE
            ) == PackageManager.PERMISSION_GRANTED
        }
    }

    fun buildAllFilesAccessIntent(context: Context): Intent {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val appIntent = Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION).apply {
                data = Uri.parse("package:${context.packageName}")
            }
            if (appIntent.resolveActivity(context.packageManager) != null) {
                return appIntent
            }
            return Intent(Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION)
        }
        return Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS).apply {
            data = Uri.parse("package:${context.packageName}")
        }
    }

    /**
     * Download(및 Documents) 폴더에서 가장 최신 InBody-*.csv 파일을 백그라운드로 탐색해
     * 이전 반영 파일과 시그니처(파일명·크기·수정시각)가 다를 때만 자동으로 전체 이력을 최신화한다.
     */
    fun autoScanDownloadsForInBodyCsvAsync(
        context: Context,
        forceRescan: Boolean = false,
        onComplete: (CsvImportResult?) -> Unit = {}
    ) {
        if (!hasAllFilesAccess(context)) {
            onComplete(null)
            return
        }
        syncExecutor.execute {
            try {
                val searchDirs = listOfNotNull(
                    Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS),
                    Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOCUMENTS)
                )
                val candidates = mutableListOf<File>()
                for (dir in searchDirs) {
                    if (!dir.exists() || !dir.isDirectory) continue
                    dir.listFiles()?.forEach { f ->
                        val lower = f.name.lowercase(Locale.ROOT)
                        if (f.isFile && lower.startsWith("inbody") && lower.endsWith(".csv") && f.length() > 30L) {
                            candidates.add(f)
                        }
                    }
                }
                val newest = candidates.maxWithOrNull(compareBy<File>({ it.lastModified() }, { it.name }))
                if (newest == null) {
                    onComplete(null)
                    return@execute
                }

                val sig = "${newest.name}|${newest.length()}|${newest.lastModified()}"
                val prefs = context.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
                val prevSig = prefs.getString(KEY_LAST_CSV_SIG, null)
                if (!forceRescan && sig == prevSig) {
                    onComplete(null)
                    return@execute
                }

                val res = importFromInBodyCsv(context, newest.readBytes())
                if (res.importedCount > 0) {
                    prefs.edit().putString(KEY_LAST_CSV_SIG, sig).apply()
                    onComplete(res)
                } else {
                    onComplete(null)
                }
            } catch (_: Throwable) {
                onComplete(null)
            }
        }
    }
}

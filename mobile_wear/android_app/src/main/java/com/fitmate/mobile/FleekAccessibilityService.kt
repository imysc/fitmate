package com.fitmate.mobile

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Path
import android.graphics.Rect
import android.os.Build
import android.os.Bundle
import android.util.Log
import android.view.Display
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.korean.KoreanTextRecognizerOptions
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.hypot

/**
 * [방안 A] UI Automation MCP: Android AccessibilityService 기반 Fleek 앱 무개입 자동 기록기.
 *
 * 왜 Fleek이 백그라운드일 때 launchIntent로 포그라운드 전환까지 자동 수행하는가?
 * - FitMate 전체 화면으로 카메라 자세 분석을 진행한 뒤 세트가 종료되면, 사용자가 직접 앱을
 *   전환하거나 화면 분할을 켜지 않아도 Fleek을 즉시 전면 호출해 1.5초 이내 대리 입력을 완결하기 위함.
 */
class FleekAccessibilityService : AccessibilityService() {

    private data class PendingFleekRecord(
        val completedWeightKg: Float,
        val completedReps: Int,
        val nextWeightKg: Float,
        val nextReps: Int,
        val createdAtMs: Long = System.currentTimeMillis()
    )

    companion object {
        private val FLEEK_CANDIDATE_PACKAGES = listOf(
            "com.primero.fleekfrontend",
            "com.fleek",
            "com.fleek.app",
            "kr.co.fleek"
        )

        @Volatile
        var instance: FleekAccessibilityService? = null
            private set
    }

    private val recordLock = Any()
    @Volatile
    private var pendingRecord: PendingFleekRecord? = null
    @Volatile
    private var lastAppliedJson: String? = null
    // 상용 Fleek(Flutter)에서 종목별로 다음 완료할 단일 세트 번호(1, 2, 3...)를 추적
    private val nextSetIndexByExercise = mutableMapOf<String, Int>()
    private val scraperExecutor = Executors.newSingleThreadExecutor()
    private val inBodyOcrExecutor = Executors.newSingleThreadExecutor()
    @Volatile private var isAutoScraping = false
    @Volatile private var lastPassiveSyncMs = 0L
    @Volatile private var lastInBodySyncMs = 0L
    @Volatile private var lastInBodyOcrMs = 0L
    @Volatile private var lastPillyzeSyncMs = 0L
    @Volatile private var lastPillyzeOcrMs = 0L

    data class FleekSetEntry(
        val setNumber: Int,
        val weightKg: Float,
        val reps: Int
    )

    data class FleekExerciseSnapshot(
        val title: String,
        val sets: List<FleekSetEntry>,
        val totalVolumeKg: Float
    )

    private data class FlutterSetRow(
        val setNumber: Int,
        val weightKg: Float,
        val reps: Int,
        val hasWeightColumn: Boolean,
        val kgNode: AccessibilityNodeInfo,
        val kgBounds: Rect,
        val repsNode: AccessibilityNodeInfo,
        val repsBounds: Rect,
        val checkboxNode: AccessibilityNodeInfo,
        val checkboxBounds: Rect
    )

    override fun onServiceConnected() {
        super.onServiceConnected()
        instance = this
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        val pkg = event?.packageName?.toString()?.lowercase().orEmpty()

        // 패시브 인바디 자동 최신화: 사용자가 InBody 앱이나 Samsung Health 체성분 화면을 열 때마다
        // 별도 명령 없이 신규 측정값 변경 여부를 감지해 프로필을 자동 갱신한다.
        if (pkg.contains("inbody") || pkg.contains("shealth")) {
            handlePassiveInBodyObservation(pkg)
            return
        }

        // 패시브 식단 자동 수집: 사용자가 필라이즈(com.pillyze.health)에서 식단을 기록·열람할 때마다
        // 당일 칼로리·탄/단/지·식사 내역을 무개입으로 캐싱해 다음날 아침 종합 리포트에 공급한다.
        if (pkg.contains("pillyze")) {
            handlePassivePillyzeObservation()
            return
        }

        if (!pkg.contains("fleek")) return

        val fleekRoot = findFleekRoot() ?: return

        // 패시브 실시간 동기화: 사용자가 Fleek에서 운동 화면을 열어볼 때마다 현재 종목·중량·횟수를 자동 캐싱
        val now = System.currentTimeMillis()
        if (!isAutoScraping && now - lastPassiveSyncMs >= 1500L) {
            lastPassiveSyncMs = now
            val snap = parseFleekWorkoutScreen(fleekRoot)
            if (snap != null) {
                persistFleekSnapshotToTodayCache(snap, updateActivePrefs = true)
            }
        }

        val pending = synchronized(recordLock) {
            val current = pendingRecord ?: return
            if (System.currentTimeMillis() - current.createdAtMs > 5000L) {
                pendingRecord = null
                return
            }
            current
        }

        val consumed = synchronized(recordLock) {
            if (pendingRecord == pending) {
                pendingRecord = null
                true
            } else {
                false
            }
        }
        if (consumed) {
            scraperExecutor.execute {
                val freshRoot = findFleekRoot() ?: fleekRoot
                lastAppliedJson = applyValuesToFleekRoot(freshRoot, pending, launchedToForeground = true)
            }
        }
    }

    override fun onInterrupt() {
        instance = null
    }

    override fun onDestroy() {
        instance = null
        inBodyOcrExecutor.shutdownNow()
        scraperExecutor.shutdownNow()
        super.onDestroy()
    }

    /**
     * 사용자가 InBody 앱 또는 Samsung Health 체성분 화면을 열람할 때 백그라운드에서 조용히 수치를 읽어
     * 이전 측정값과 달라진 경우에만 자동으로 최신 인바디 프로필 및 오늘 리포트를 갱신한다.
     */
    private fun handlePassiveInBodyObservation(pkg: String) {
        if (isAutoScraping) return
        val now = System.currentTimeMillis()
        if (now - lastInBodySyncMs < 1800L) return
        lastInBodySyncMs = now

        val root = rootInActiveWindow ?: return
        val nodes = collectNodes(root) { true }
        val entries = mutableListOf<Pair<Rect, String>>()
        for (n in nodes) {
            val rect = Rect().also { n.getBoundsInScreen(it) }
            val text = n.text?.toString()?.trim().orEmpty()
            val desc = n.contentDescription?.toString()?.trim().orEmpty()
            if (text.isNotEmpty()) entries.add(rect to text)
            if (desc.isNotEmpty() && desc != text) entries.add(rect to desc)
        }
        // 읽기 순서(상단→하단, 좌→우)로 정렬해 라벨-수치 인접 파싱 정확도를 높임
        val orderedTexts = entries
            .sortedWith(compareBy<Pair<Rect, String>>({ it.first.top / 32 }, { it.first.left }))
            .map { it.second }

        val source = if (pkg.contains("inbody")) "INBODY_APP_AUTO" else "SAMSUNG_HEALTH_AUTO"
        val parsed = InBodyProfileRepository.parseFromTextEntries(orderedTexts, source)
        if (parsed != null) {
            val changed = InBodyProfileRepository.saveIfChanged(this, parsed)
            if (changed) {
                DailyReportRepository.refreshAndSaveReport(this, DailyReportRepository.todayDate(), useLatestInBody = true)
            }
            return
        }

        // Samsung Health 수면 화면 열람 시 수면 시간·수면 점수·안정시 심박수를 패시브 자동 수집
        if (pkg.contains("shealth")) {
            val sleepSnap = RecoveryProfileRepository.parseFromSamsungHealthSleepEntries(orderedTexts)
            if (sleepSnap != null) {
                val changed = RecoveryProfileRepository.saveIfChanged(this, sleepSnap)
                if (changed) {
                    DailyReportRepository.refreshAndSaveReport(this, sleepSnap.date, useLatestInBody = true)
                }
                return
            }
        }

        // InBody 앱이 WebView/커스텀 캔버스로 텍스트를 숨긴 경우에만 8초 간격으로 백그라운드 OCR 폴백 수행
        if (pkg.contains("inbody") && now - lastInBodyOcrMs >= 8000L) {
            lastInBodyOcrMs = now
            inBodyOcrExecutor.execute {
                val bitmap = captureScreenBitmap() ?: return@execute
                try {
                    val boxes = extractOcrBoxes(bitmap)
                        .sortedWith(compareBy<OcrVisualBox>({ it.rect.top / 35 }, { it.rect.left }))
                    val ocrSnap = InBodyProfileRepository.parseFromTextEntries(
                        boxes.map { it.text },
                        "INBODY_OCR_AUTO"
                    )
                    if (ocrSnap != null) {
                        val changed = InBodyProfileRepository.saveIfChanged(this, ocrSnap)
                        if (changed) {
                            DailyReportRepository.refreshAndSaveReport(this, DailyReportRepository.todayDate(), useLatestInBody = true)
                        }
                    }
                } catch (_: Exception) {
                    // 백그라운드 OCR 실패 시 사용자 앱 조작에 영향 없이 조용히 무시
                } finally {
                    bitmap.recycle()
                }
            }
        }
    }

    /**
     * 필라이즈(com.pillyze.health) 화면을 열람할 때 백그라운드에서 칼로리·탄/단/지·식사 요약을
     * 무개입으로 추출해 날짜별 식단 DB(pillyze_diet_db.json)에 자동 갱신한다.
     */
    private fun findPillyzeRoot(): AccessibilityNodeInfo? {
        val active = rootInActiveWindow
        if (active?.packageName?.toString()?.lowercase()?.contains("pillyze") == true) {
            return active
        }
        for (win in windows.orEmpty()) {
            val winRoot = win.root ?: continue
            if (winRoot.packageName?.toString()?.lowercase()?.contains("pillyze") == true) {
                return winRoot
            }
        }
        return null
    }

    /**
     * [자율 식단 수집 에이전트]
     * 필라이즈(com.pillyze.health)를 전면 복귀시킨 뒤 상단 총 칼로리 영역과 하단 탄/단/지·당/포/나 영역을
     * 자동으로 1회 스크롤 순회·병합해 pillyze_diet_db.json에 저장하고 FitMate 리포트로 자동 복귀한다.
     */
    fun scrapeTodayDietFromPillyze(onCompleteJson: (String) -> Unit) {
        scraperExecutor.submit {
            if (isAutoScraping) {
                onCompleteJson("{\"status\":\"BUSY\"}")
                return@submit
            }
            isAutoScraping = true
            try {
                if (findPillyzeRoot() == null) {
                    val launch = packageManager.getLaunchIntentForPackage("com.pillyze.health")
                    if (launch == null) {
                        onCompleteJson("{\"status\":\"ERROR\",\"reason\":\"PILLYZE_NOT_INSTALLED\"}")
                        return@submit
                    }
                    launch.addFlags(
                        Intent.FLAG_ACTIVITY_NEW_TASK or
                            Intent.FLAG_ACTIVITY_REORDER_TO_FRONT or
                            Intent.FLAG_ACTIVITY_SINGLE_TOP
                    )
                    startActivity(launch)
                    val waitEnd = System.currentTimeMillis() + 2600L
                    while (System.currentTimeMillis() < waitEnd && findPillyzeRoot() == null) {
                        Thread.sleep(200L)
                    }
                }

                val dm = resources.displayMetrics
                val screenW = dm.widthPixels.toFloat()
                val screenH = dm.heightPixels.toFloat()

                fun parseCurrentPillyze(): DietProfileRepository.DailyDietSnapshot? {
                    val r = findPillyzeRoot() ?: return null
                    val nodes = collectNodes(r) { true }
                    val entries = mutableListOf<Pair<Rect, String>>()
                    for (n in nodes) {
                        val rect = Rect().also { n.getBoundsInScreen(it) }
                        val t = n.text?.toString()?.trim().orEmpty()
                        val d = n.contentDescription?.toString()?.trim().orEmpty()
                        if (t.isNotEmpty()) entries.add(rect to t)
                        if (d.isNotEmpty() && d != t) entries.add(rect to d)
                    }
                    val ordered = entries
                        .sortedWith(compareBy<Pair<Rect, String>>({ it.first.top / 32 }, { it.first.left }))
                        .map { it.second }
                    return DietProfileRepository.parseFromPillyzeTextEntries(ordered, "PILLYZE_APP_AUTO")
                }

                var capturedDate = DailyReportRepository.todayDate()
                var capturedAny = false
                var hasMacros = false
                var hasTargetKcal = false

                fun ingest(snap: DietProfileRepository.DailyDietSnapshot?) {
                    if (snap == null) return
                    capturedAny = true
                    capturedDate = snap.date
                    if (snap.carbsG != null && snap.proteinG != null && snap.fatG != null) hasMacros = true
                    if (snap.targetKcal != null) hasTargetKcal = true
                    DietProfileRepository.saveIfChanged(this, snap)
                }

                // 1차: 현재 화면 즉시 파싱
                Thread.sleep(350L)
                ingest(parseCurrentPillyze())

                // 2차: 탄/단/지 카드가 아직 안 보이면 아래로 1~2회 부드럽게 스크롤하며 확보
                if (!hasMacros) {
                    for (step in 0 until 2) {
                        if (!dispatchSwipeGesture(screenW * 0.5f, screenH * 0.72f, screenW * 0.5f, screenH * 0.30f, 340L)) break
                        Thread.sleep(520L)
                        ingest(parseCurrentPillyze())
                        if (hasMacros) break
                    }
                }

                // 3차: 상단 총/목표 칼로리가 안 보였으면 위로 1~2회 복귀하며 정확 칼로리 확보
                if (!hasTargetKcal) {
                    for (step in 0 until 2) {
                        if (!dispatchSwipeGesture(screenW * 0.5f, screenH * 0.30f, screenW * 0.5f, screenH * 0.74f, 340L)) break
                        Thread.sleep(520L)
                        ingest(parseCurrentPillyze())
                        if (hasTargetKcal) break
                    }
                }

                if (capturedAny) {
                    DailyReportRepository.refreshAndSaveReport(
                        this,
                        capturedDate,
                        useLatestInBody = (capturedDate == DailyReportRepository.todayDate())
                    )
                }

                // 수집 완료 후 FitMate 리포트 화면으로 자동 복귀
                val backIntent = Intent(this, DailyReportActivity::class.java).apply {
                    putExtra(DailyReportActivity.EXTRA_DATE, capturedDate)
                    addFlags(
                        Intent.FLAG_ACTIVITY_NEW_TASK or
                            Intent.FLAG_ACTIVITY_REORDER_TO_FRONT or
                            Intent.FLAG_ACTIVITY_SINGLE_TOP
                    )
                }
                startActivity(backIntent)

                val finalSnap = DietProfileRepository.getDietForDate(this, capturedDate)
                val status = if (finalSnap != null) "OK" else "EMPTY"
                val summary = finalSnap?.shortSummary().orEmpty()
                onCompleteJson("{\"status\":\"$status\",\"date\":\"$capturedDate\",\"summary\":\"$summary\"}")
            } catch (e: Exception) {
                onCompleteJson("{\"status\":\"ERROR\",\"reason\":\"${e.message}\"}")
            } finally {
                isAutoScraping = false
            }
        }
    }

    private fun handlePassivePillyzeObservation() {
        if (isAutoScraping) return
        val now = System.currentTimeMillis()
        if (now - lastPillyzeSyncMs < 1800L) return
        lastPillyzeSyncMs = now

        val root = rootInActiveWindow ?: return
        val nodes = collectNodes(root) { true }
        val entries = mutableListOf<Pair<Rect, String>>()
        for (n in nodes) {
            val rect = Rect().also { n.getBoundsInScreen(it) }
            val text = n.text?.toString()?.trim().orEmpty()
            val desc = n.contentDescription?.toString()?.trim().orEmpty()
            if (text.isNotEmpty()) entries.add(rect to text)
            if (desc.isNotEmpty() && desc != text) entries.add(rect to desc)
        }
        val orderedTexts = entries
            .sortedWith(compareBy<Pair<Rect, String>>({ it.first.top / 32 }, { it.first.left }))
            .map { it.second }

        val parsed = DietProfileRepository.parseFromPillyzeTextEntries(orderedTexts, "PILLYZE_APP_AUTO")
        if (parsed != null) {
            val changed = DietProfileRepository.saveIfChanged(this, parsed)
            if (changed) {
                DailyReportRepository.refreshAndSaveReport(
                    this,
                    parsed.date,
                    useLatestInBody = (parsed.date == DailyReportRepository.todayDate())
                )
            }
            return
        }

        // 필라이즈 식단 그래프/요약이 WebView·커스텀 뷰로 텍스트를 숨긴 경우 8초 간격 백그라운드 OCR 폴백
        if (now - lastPillyzeOcrMs >= 8000L) {
            lastPillyzeOcrMs = now
            inBodyOcrExecutor.execute {
                val bitmap = captureScreenBitmap() ?: return@execute
                try {
                    val boxes = extractOcrBoxes(bitmap)
                        .sortedWith(compareBy<OcrVisualBox>({ it.rect.top / 35 }, { it.rect.left }))
                    val ocrDiet = DietProfileRepository.parseFromPillyzeTextEntries(
                        boxes.map { it.text },
                        "PILLYZE_OCR_AUTO"
                    )
                    if (ocrDiet != null) {
                        val changed = DietProfileRepository.saveIfChanged(this, ocrDiet)
                        if (changed) {
                            DailyReportRepository.refreshAndSaveReport(
                                this,
                                ocrDiet.date,
                                useLatestInBody = (ocrDiet.date == DailyReportRepository.todayDate())
                            )
                        }
                    }
                } catch (_: Exception) {
                } finally {
                    bitmap.recycle()
                }
            }
        }
    }

    /**
     * Slow Path 에이전트의 MCP Tool-Call 결과를 받아 Fleek 활성 화면에 중량·횟수를 대리 입력한다.
     * Fleek이 화면에 없으면 자동으로 포그라운드로 호출(launchIntent)한 뒤 최대 1.2초 내 기입을 완료한다.
     */
    fun recordAndAdjustSet(
        completedWeightKg: Float,
        completedReps: Int,
        nextWeightKg: Float,
        nextReps: Int
    ): String {
        val existingRoot = findFleekRoot()
        val request = PendingFleekRecord(completedWeightKg, completedReps, nextWeightKg, nextReps)
        if (existingRoot != null) {
            return applyValuesToFleekRoot(existingRoot, request, launchedToForeground = false)
        }

        // Fleek이 전면에 없으면 대기 요청을 등록하고 즉시 포그라운드로 호출
        synchronized(recordLock) {
            pendingRecord = request
            lastAppliedJson = null
        }

        val launched = launchFleekToForeground()
        if (!launched) {
            synchronized(recordLock) { pendingRecord = null }
            return "{\"status\":\"ERROR\",\"reason\":\"FLEEK_APP_NOT_INSTALLED\"}"
        }

        // Slow Path 백그라운드 스레드에서 최대 9초간 Flutter Fleek 시각 감지·자가검증 입력·체크 완료 대기
        val deadline = System.currentTimeMillis() + 9000L
        while (System.currentTimeMillis() < deadline) {
            lastAppliedJson?.let { return it }
            val rootAfterLaunch = findFleekRoot()
            if (rootAfterLaunch != null) {
                val popped = synchronized(recordLock) {
                    val p = pendingRecord
                    if (p == request) {
                        pendingRecord = null
                        p
                    } else {
                        null
                    }
                }
                if (popped != null) {
                    val result = applyValuesToFleekRoot(rootAfterLaunch, popped, launchedToForeground = true)
                    lastAppliedJson = result
                    return result
                }
            }
            try {
                Thread.sleep(150L)
            } catch (_: InterruptedException) {
                break
            }
        }

        return lastAppliedJson
            ?: "{\"status\":\"DEFERRED\",\"reason\":\"FLEEK_LAUNCHED_WAITING_UI\",\"launched_to_foreground\":true}"
    }

    private fun launchFleekToForeground(): Boolean {
        val pm = packageManager

        // 1순위: 알려진 Fleek 패키지명 조회 — 기존 운동 기록 태스크를 재시작 없이 그대로 최상단 복귀
        for (pkg in FLEEK_CANDIDATE_PACKAGES) {
            val intent = pm.getLaunchIntentForPackage(pkg)
            if (intent != null) {
                intent.addFlags(
                    Intent.FLAG_ACTIVITY_NEW_TASK or
                        Intent.FLAG_ACTIVITY_REORDER_TO_FRONT or
                        Intent.FLAG_ACTIVITY_SINGLE_TOP
                )
                startActivity(intent)
                return true
            }
        }

        // 2순위: 설치된 런처 액티비티 중 패키지명 또는 앱 이름에 "fleek"이 포함된 앱 자동 탐색
        val mainIntent = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
        val activities = pm.queryIntentActivities(mainIntent, 0)
        val matched = activities.firstOrNull { resolveInfo ->
            val pkg = resolveInfo.activityInfo?.packageName?.lowercase().orEmpty()
            val label = resolveInfo.loadLabel(pm).toString().lowercase()
            pkg.contains("fleek") || label.contains("fleek") || label.contains("플릭")
        } ?: return false

        val pkgName = matched.activityInfo.packageName
        val launchIntent = pm.getLaunchIntentForPackage(pkgName) ?: return false
        launchIntent.addFlags(
            Intent.FLAG_ACTIVITY_NEW_TASK or
                Intent.FLAG_ACTIVITY_REORDER_TO_FRONT or
                Intent.FLAG_ACTIVITY_SINGLE_TOP
        )
        startActivity(launchIntent)
        return true
    }

    private fun findFleekRoot(): AccessibilityNodeInfo? {
        val active = rootInActiveWindow
        if (active?.packageName?.toString()?.lowercase()?.contains("fleek") == true) {
            return active
        }
        for (win in windows.orEmpty()) {
            val winRoot = win.root ?: continue
            if (winRoot.packageName?.toString()?.lowercase()?.contains("fleek") == true) {
                return winRoot
            }
        }
        return null
    }

    private data class OcrVisualBox(
        val text: String,
        val rect: Rect
    )

    private data class SelfHealingReport(
        val triggered: Boolean,
        val recoveredWeight: Boolean,
        val recoveredReps: Boolean,
        val recoveredComplete: Boolean,
        val dismissedPopup: Boolean,
        val ocrElementsDetected: Int,
        val recoveredFields: List<String>
    )

    private fun applyValuesToFleekRoot(
        root: AccessibilityNodeInfo,
        record: PendingFleekRecord,
        launchedToForeground: Boolean
    ): String {
        // 1순위: 실제 상용 Fleek(Flutter) 표 구조(세트/KG/회/완료 헤더 아래 개별 세트 행) 정밀 매칭
        val flutterResult = tryApplyOnFlutterFleekTable(root, record, launchedToForeground)
        if (flutterResult != null) {
            return flutterResult
        }
        // 상용 Fleek 패키지인 경우 절대 일반 폴백(clickCompletionNode → '모든 세트완료' 버튼 오클릭 위험)으로 넘기지 않음
        if (root.packageName?.toString()?.lowercase()?.contains("fleek") == true) {
            return "{" +
                "\"status\":\"DEFERRED\"," +
                "\"reason\":\"FLEEK_TABLE_NOT_VISIBLE\"," +
                "\"launched_to_foreground\":$launchedToForeground," +
                "\"completion_checked\":false" +
                "}"
        }

        // 2순위: 표준 Android EditText / CheckBox 구조 매칭
        var weightApplied = setNodeTextByHintOrId(root, listOf("weight", "kg", "중량", "무게"), record.completedWeightKg.toString())
        var repsApplied = setNodeTextByHintOrId(root, listOf("reps", "count", "횟수", "회"), record.completedReps.toString())
        var checked = clickCompletionNode(root)
        val nextAdjusted = adjustNextSetFields(root, record.nextWeightKg, record.nextReps)

        // 3순위: 시각 자가 복구(Visual OCR Self-Healing) — 단, 표 상단 '완료' 전체체크 헤더는 절대 클릭 금지
        var healing = SelfHealingReport(
            triggered = false,
            recoveredWeight = false,
            recoveredReps = false,
            recoveredComplete = false,
            dismissedPopup = false,
            ocrElementsDetected = 0,
            recoveredFields = emptyList()
        )
        if (!weightApplied || !repsApplied || !checked) {
            healing = runVisualOcrSelfHealing(
                root = root,
                record = record,
                needWeight = !weightApplied,
                needReps = !repsApplied,
                needComplete = !checked
            )
            if (healing.recoveredWeight) weightApplied = true
            if (healing.recoveredReps) repsApplied = true
            if (healing.recoveredComplete) checked = true
        }

        val recoveredAny = healing.recoveredFields.isNotEmpty()
        val recoveredJson = healing.recoveredFields.joinToString(prefix = "[", postfix = "]") { "\"$it\"" }
        return "{" +
            "\"status\":\"${if (weightApplied && repsApplied && checked) "OK" else "PARTIAL"}\"," +
            "\"launched_to_foreground\":$launchedToForeground," +
            "\"weight_applied\":$weightApplied," +
            "\"reps_applied\":$repsApplied," +
            "\"completion_checked\":$checked," +
            "\"next_set_adjusted\":$nextAdjusted," +
            "\"self_healing_triggered\":${healing.triggered}," +
            "\"self_healing_recovered\":$recoveredAny," +
            "\"self_healing_method\":\"MLKIT_KOREAN_OCR_BBOX_GESTURE\"," +
            "\"popup_dismissed\":${healing.dismissedPopup}," +
            "\"ocr_elements_detected\":${healing.ocrElementsDetected}," +
            "\"recovered_fields\":$recoveredJson" +
            "}"
    }

    private fun parseFlutterRowsAndTitle(root: AccessibilityNodeInfo): Pair<String, List<FlutterSetRow>>? {
        val allNodes = collectNodes(root) { true }
        val headerNode = allNodes.firstOrNull { node ->
            val desc = node.contentDescription?.toString().orEmpty()
            desc.contains("세트") && desc.contains("완료")
        } ?: return null

        val headerBounds = Rect()
        headerNode.getBoundsInScreen(headerBounds)
        if (headerBounds.isEmpty) return null

        val headerDesc = headerNode.contentDescription?.toString().orEmpty()
        // 풀업 등 맨몸 운동은 헤더에 KG 칼럼이 없고 '세트 / 회 / 완료' 3칼럼으로 구성됨
        val hasWeightColumn = headerDesc.contains("kg", ignoreCase = true)

        // 종목명(헤더 상단 본문 영역 y>=500) 추출 — 상단 운동 경과 타이머(07:21 등) 및 숫자 오인식 원천 차단
        val exerciseTitle = allNodes.firstOrNull { node ->
            val desc = node.contentDescription?.toString()?.trim().orEmpty()
            val b = Rect().also { node.getBoundsInScreen(it) }
            desc.length in 2..30 &&
                desc.any { it.isLetter() } &&
                !desc.contains("\n") &&
                !desc.contains(":") &&
                !desc.contains("볼륨") &&
                !desc.contains("기록") &&
                !desc.contains("메모") &&
                !desc.contains("AD", ignoreCase = true) &&
                !desc.contains("kg", ignoreCase = true) &&
                b.bottom in 500..headerBounds.top
        }?.contentDescription?.toString()?.trim() ?: "fleek_default"

        val setRows = parseFlutterRowsBelow(allNodes, minTopY = headerBounds.bottom - 10, hasWeightColumn = hasWeightColumn)
        if (setRows.isEmpty()) return null
        return exerciseTitle to setRows
    }

    /**
     * 헤더가 화면 위로 스크롤되어 사라진 하단 세트(6세트 이상)까지 빠짐없이 추출하기 위한 행 전용 파서.
     * 좌측 X좌표 칼럼 경계(< screenW * 0.24)를 검증해 워밍업(W) 행에서 KG 값이 세트번호로 밀리는 현상을 차단한다.
     */
    private fun parseFlutterRowsBelow(
        allNodes: List<AccessibilityNodeInfo>,
        minTopY: Int,
        hasWeightColumn: Boolean
    ): List<FlutterSetRow> {
        val screenW = resources.displayMetrics.widthPixels.toFloat().coerceAtLeast(720f)
        val minChildren = if (hasWeightColumn) 4 else 3
        val seenByKey = linkedMapOf<Int, FlutterSetRow>()

        for (node in allNodes) {
            if (node.childCount < minChildren) continue
            val rowBounds = Rect().also { node.getBoundsInScreen(it) }
            if (rowBounds.top < minTopY || rowBounds.height() !in 30..420) continue

            val clickableChildren = mutableListOf<Pair<AccessibilityNodeInfo, Rect>>()
            for (i in 0 until node.childCount) {
                val child = node.getChild(i) ?: continue
                if (!child.isClickable) continue
                val cb = Rect().also { child.getBoundsInScreen(it) }
                if (!cb.isEmpty) clickableChildren.add(child to cb)
            }
            if (clickableChildren.size < minChildren) continue
            clickableChildren.sortBy { it.second.left }

            // 첫 번째 셀이 반드시 좌측 '세트' 칼럼(< 화면 너비 24%)에 위치해야 유효한 세트 행으로 인정
            if (clickableChildren[0].second.centerX() > screenW * 0.24f) continue

            val setLabel = clickableChildren[0].first.contentDescription?.toString()?.trim().orEmpty()
            val setNum = when {
                setLabel.toIntOrNull() in 1..30 -> setLabel.toInt()
                setLabel.equals("W", ignoreCase = true) || setLabel.equals("D", ignoreCase = true) || setLabel.equals("F", ignoreCase = true) -> 0
                else -> continue
            }

            val weightKg: Float
            val reps: Int
            val kgNode: AccessibilityNodeInfo
            val kgBounds: Rect
            val repsNode: AccessibilityNodeInfo
            val repsBounds: Rect
            val checkboxNode: AccessibilityNodeInfo
            val checkboxBounds: Rect

            if (hasWeightColumn && clickableChildren.size >= 4) {
                weightKg = clickableChildren[1].first.contentDescription?.toString()?.trim()?.toFloatOrNull() ?: 0.0f
                reps = clickableChildren[2].first.contentDescription?.toString()?.trim()?.toIntOrNull() ?: 0
                kgNode = clickableChildren[1].first
                kgBounds = clickableChildren[1].second
                repsNode = clickableChildren[2].first
                repsBounds = clickableChildren[2].second
                checkboxNode = clickableChildren[3].first
                checkboxBounds = clickableChildren[3].second
            } else {
                // 맨몸 운동(풀업 등): [0]=세트번호, [1]=회, [2]=개별 완료 체크박스
                weightKg = 0.0f
                reps = clickableChildren[1].first.contentDescription?.toString()?.trim()?.toIntOrNull() ?: 0
                kgNode = clickableChildren[1].first
                kgBounds = clickableChildren[1].second
                repsNode = clickableChildren[1].first
                repsBounds = clickableChildren[1].second
                checkboxNode = clickableChildren[2].first
                checkboxBounds = clickableChildren[2].second
            }

            val dedupKey = if (setNum == 0) -(rowBounds.top / 40) else setNum
            if (dedupKey !in seenByKey) {
                seenByKey[dedupKey] = FlutterSetRow(
                    setNum, weightKg, reps, hasWeightColumn,
                    kgNode, kgBounds, repsNode, repsBounds, checkboxNode, checkboxBounds
                )
            }
        }

        return seenByKey.values.sortedWith(compareBy<FlutterSetRow> { if (it.setNumber == 0) 0 else it.setNumber })
    }

    fun parseFleekWorkoutScreen(root: AccessibilityNodeInfo): FleekExerciseSnapshot? {
        val parsed = parseFlutterRowsAndTitle(root) ?: return null
        val (title, rows) = parsed
        val entries = rows.map { FleekSetEntry(it.setNumber, it.weightKg, it.reps) }
        val vol = entries.sumOf { (it.weightKg * it.reps).toDouble() }.toFloat()
        return FleekExerciseSnapshot(title = title, sets = entries, totalVolumeKg = vol)
    }

    private fun persistFleekSnapshotToTodayCache(snapshot: FleekExerciseSnapshot, updateActivePrefs: Boolean) {
        try {
            val today = SimpleDateFormat("yyyy-MM-dd", Locale.KOREA).format(Date())
            val cacheFile = File(filesDir, "fleek_today_workouts.json")
            val rootObj = if (cacheFile.exists()) {
                val loaded = JSONObject(cacheFile.readText())
                if (loaded.optString("date") == today) loaded else JSONObject().put("date", today).put("exercises", JSONObject())
            } else {
                JSONObject().put("date", today).put("exercises", JSONObject())
            }
            val exMap = rootObj.optJSONObject("exercises") ?: JSONObject()
            val setsArr = JSONArray()
            for (s in snapshot.sets) {
                setsArr.put(
                    JSONObject()
                        .put("set_no", s.setNumber)
                        .put("weight_kg", s.weightKg.toDouble())
                        .put("reps", s.reps)
                )
            }
            exMap.put(
                snapshot.title,
                JSONObject()
                    .put("title", snapshot.title)
                    .put("sets", setsArr)
                    .put("set_count", snapshot.sets.size)
                    .put("total_volume_kg", snapshot.totalVolumeKg.toDouble())
                    .put("updated_at", SimpleDateFormat("HH:mm:ss", Locale.KOREA).format(Date()))
            )
            rootObj.put("date", today)
            rootObj.put("exercises", exMap)
            cacheFile.writeText(rootObj.toString(2))
            // 날짜가 바뀌어도 소실되지 않도록 날짜별 영구 리포트 DB에도 즉시 반영
            DailyReportRepository.upsertFleekExercisesForDate(this, today, exMap)

            if (updateActivePrefs && snapshot.sets.isNotEmpty()) {
                val targetSetNo = synchronized(recordLock) { nextSetIndexByExercise[snapshot.title] ?: snapshot.sets.first().setNumber }
                val activeSet = snapshot.sets.firstOrNull { it.setNumber == targetSetNo } ?: snapshot.sets.first()
                getSharedPreferences("fitmate_prefs", MODE_PRIVATE).edit()
                    .putString("current_exercise", snapshot.title)
                    .putFloat("target_weight_kg", if (activeSet.weightKg > 0f) activeSet.weightKg else 20f)
                    .putInt("target_reps", if (activeSet.reps > 0) activeSet.reps else 10)
                    .apply()
            }
        } catch (_: Exception) {
            // 캐시 저장 오류 시에도 실시간 제어 루프 유지
        }
    }

    /**
     * [자율 멀티페이지 수집 에이전트]
     * Fleek 앱을 전면 복귀시킨 뒤 좌/우 스와이프 제스처(dispatchGesture)로 오늘 루틴의
     * 모든 운동 종목 페이지를 무개입으로 순회 수집해 fleek_today_workouts.json에 저장하고 FitMate로 복귀한다.
     */
    fun scrapeAllTodayExercisesFromFleek(onCompleteJson: (String) -> Unit) {
        scraperExecutor.submit {
            if (isAutoScraping) {
                onCompleteJson("{\"status\":\"BUSY\"}")
                return@submit
            }
            isAutoScraping = true
            val collected = linkedMapOf<String, FleekExerciseSnapshot>()
            try {
                if (findFleekRoot() == null) {
                    if (!launchFleekToForeground()) {
                        onCompleteJson("{\"status\":\"ERROR\",\"reason\":\"FLEEK_NOT_INSTALLED\"}")
                        return@submit
                    }
                    val waitEnd = System.currentTimeMillis() + 2500L
                    while (System.currentTimeMillis() < waitEnd && findFleekRoot() == null) {
                        Thread.sleep(200L)
                    }
                }

                val dm = resources.displayMetrics
                val screenW = dm.widthPixels.toFloat()
                val screenH = dm.heightPixels.toFloat()
                // 상단 운동 일러스트 안전 구간(y=22%)을 가로 스와이프해 광고·세트행·세로스크롤 간섭을 차단
                val swipeY = screenH * 0.22f
                val visibleBottomLimitY = (screenH * 0.80f).toInt()

                fun isAddSetButtonActuallyVisible(nodes: List<AccessibilityNodeInfo>): Boolean {
                    val btn = nodes.firstOrNull {
                        it.contentDescription?.toString()?.contains("세트추가") == true
                    } ?: return false
                    val b = Rect().also { btn.getBoundsInScreen(it) }
                    return !b.isEmpty && b.top >= 200 && b.bottom <= visibleBottomLimitY
                }

                fun captureCurrentWithVerticalScroll(): String? {
                    var root = findFleekRoot() ?: return null
                    var initialNodes = collectNodes(root) { true }
                    var initialSnap = parseFleekWorkoutScreen(root)

                    // 사용자가 미리 아래로 스크롤해 둔 페이지라면 먼저 최상단으로 끌어올려 종목명·헤더를 확보
                    if (initialSnap == null) {
                        dispatchSwipeGesture(screenW * 0.50f, screenH * 0.34f, screenW * 0.50f, screenH * 0.76f, 320L)
                        Thread.sleep(420L)
                        root = findFleekRoot() ?: return null
                        initialNodes = collectNodes(root) { true }
                        initialSnap = parseFleekWorkoutScreen(root) ?: return null
                    }

                    // 이미 완전히 수집된 종목이면 불필요한 중복 스크롤 생략
                    if (initialSnap.title in collected) {
                        return initialSnap.title
                    }

                    val headerNode = initialNodes.firstOrNull { n ->
                        val d = n.contentDescription?.toString().orEmpty()
                        d.contains("세트") && d.contains("완료")
                    }
                    val hasWeight = headerNode?.contentDescription?.toString()?.contains("kg", ignoreCase = true) ?: true

                    val mergedSets = linkedMapOf<Int, FleekSetEntry>()
                    for (s in initialSnap.sets) {
                        mergedSets[s.setNumber] = s
                    }

                    // '세트추가' 버튼이 하단 휴식바 위(y <= 80%)에 실제로 보일 때까지 최대 3회 천천히 세로 드래그하며 하단 세트 병합
                    var scrolledSteps = 0
                    if (!isAddSetButtonActuallyVisible(initialNodes)) {
                        for (vStep in 0 until 3) {
                            val beforeCount = mergedSets.size
                            if (!dispatchSwipeGesture(screenW * 0.50f, screenH * 0.68f, screenW * 0.50f, screenH * 0.34f, 360L)) {
                                break
                            }
                            scrolledSteps++
                            Thread.sleep(500L)
                            val scrolledRoot = findFleekRoot() ?: break
                            val scrolledNodes = collectNodes(scrolledRoot) { true }
                            val extraRows = parseFlutterRowsBelow(scrolledNodes, minTopY = 200, hasWeightColumn = hasWeight)
                            for (r in extraRows) {
                                if (r.setNumber !in mergedSets) {
                                    mergedSets[r.setNumber] = FleekSetEntry(r.setNumber, r.weightKg, r.reps)
                                }
                            }
                            if (isAddSetButtonActuallyVisible(scrolledNodes) || mergedSets.size == beforeCount) break
                        }
                    }

                    // 세로 스크롤 후 다음 종목 가로 스와이프가 안정적으로 먹히도록 최상단 복귀
                    repeat(scrolledSteps) {
                        dispatchSwipeGesture(screenW * 0.50f, screenH * 0.34f, screenW * 0.50f, screenH * 0.74f, 320L)
                        Thread.sleep(380L)
                    }

                    val finalSets = mergedSets.values.sortedBy { it.setNumber }
                    val finalVol = finalSets.sumOf { (it.weightKg * it.reps).toDouble() }.toFloat()
                    val mergedSnap = FleekExerciseSnapshot(initialSnap.title, finalSets, finalVol)
                    collected[mergedSnap.title] = mergedSnap
                    persistFleekSnapshotToTodayCache(mergedSnap, updateActivePrefs = false)
                    return mergedSnap.title
                }

                fun readCurrentTitleFast(): String? {
                    val root = findFleekRoot() ?: return null
                    return parseFleekWorkoutScreen(root)?.title
                }

                var lastTitle = captureCurrentWithVerticalScroll()

                // 0단계: 왼쪽 끝(1번 종목) 탐색 — 이미 1번 종목이면 1회 확인으로 끝내고 역주행 생략
                var nullStreak = 0
                for (step in 0 until 12) {
                    if (!dispatchSwipeGesture(screenW * 0.15f, swipeY, screenW * 0.85f, swipeY, 260L)) break
                    Thread.sleep(520L)
                    val cur = captureCurrentWithVerticalScroll()
                    when {
                        cur == null -> {
                            nullStreak++
                            if (nullStreak >= 2) break
                        }
                        cur == lastTitle -> {
                            // 왼쪽 벽(1번 종목) 도달 즉시 중단 (벽 반복 스와이프 방지)
                            break
                        }
                        else -> {
                            lastTitle = cur
                            nullStreak = 0
                        }
                    }
                }

                // 1단계: 1번 종목에서 마지막 종목까지 단방향으로 깔끔하게 1회 순회 (이미 수집된 종목은 스크롤 생략 후 통과)
                nullStreak = 0
                for (step in 0 until 14) {
                    if (!dispatchSwipeGesture(screenW * 0.85f, swipeY, screenW * 0.15f, swipeY, 260L)) break
                    Thread.sleep(520L)
                    val fastTitle = readCurrentTitleFast()
                    val cur = if (fastTitle != null && fastTitle in collected) {
                        fastTitle
                    } else {
                        captureCurrentWithVerticalScroll()
                    }
                    when {
                        cur == null -> {
                            nullStreak++
                            if (nullStreak >= 2) break
                        }
                        cur == lastTitle -> {
                            // 오른쪽 벽(마지막 종목) 도달 즉시 종료 — 반대로 되돌아가지 않음
                            break
                        }
                        else -> {
                            lastTitle = cur
                            nullStreak = 0
                        }
                    }
                }

                // 수집 완료 후 FitMate 메인 화면으로 자동 복귀
                val backIntent = Intent(this, MainActivity::class.java).apply {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_REORDER_TO_FRONT)
                }
                startActivity(backIntent)

                val totalSets = collected.values.sumOf { it.sets.size }
                val totalVol = collected.values.sumOf { it.totalVolumeKg.toDouble() }
                onCompleteJson(
                    JSONObject()
                        .put("status", "OK")
                        .put("exercises_collected", collected.size)
                        .put("total_sets", totalSets)
                        .put("total_volume_kg", totalVol)
                        .toString()
                )
            } catch (e: Exception) {
                onCompleteJson("{\"status\":\"ERROR\",\"reason\":\"${e.message}\"}")
            } finally {
                isAutoScraping = false
            }
        }
    }

    /**
     * 상용 Fleek(com.primero.fleekfrontend, Flutter)의 실제 운동 표 구조를 파싱해
     * 1) 화면이 안정화된 뒤 시각적 체크박스 상태로 '첫 번째 미완료 세트'를 정확히 식별하고
     * 2) KG 입력 후 키패드의 '>' 버튼으로 같은 세트의 횟수(회) 칸으로 안전하게 이동·실시간 검증하며
     * 3) 키패드를 닫은 뒤 해당 단일 세트의 완료 체크박스 1칸만 체크한다.
     */
    private fun tryApplyOnFlutterFleekTable(
        root: AccessibilityNodeInfo,
        record: PendingFleekRecord,
        launchedToForeground: Boolean
    ): String? {
        val screenW = resources.displayMetrics.widthPixels.toFloat().coerceAtLeast(720f)
        val screenH = resources.displayMetrics.heightPixels.toFloat().coerceAtLeast(1600f)

        // 포그라운드 전환 직후 Flutter Semantics 트리가 부분 렌더링(1행만 노출)되는 레이스 컨디션 차단
        if (launchedToForeground) {
            try { Thread.sleep(650L) } catch (_: InterruptedException) {}
        }

        // 이전 조작에서 열려 남아있던 커스텀 키패드가 표 좌표를 가리지 않도록 먼저 닫음
        dismissFleekKeypadSafely(screenW, screenH)

        // 표 행이 완전히 안정화될 때까지 최대 3회 재조회 (1행만 잡히는 과도기 프레임 방지)
        var parsed: Pair<String, List<FlutterSetRow>>? = null
        var activeRoot: AccessibilityNodeInfo = findFleekRoot() ?: root
        for (attempt in 0 until 3) {
            activeRoot = findFleekRoot() ?: activeRoot
            val candidate = parseFlutterRowsAndTitle(activeRoot) ?: run {
                val allNodes = collectNodes(activeRoot) { true }
                val rowsOnly = parseFlutterRowsBelow(allNodes, minTopY = 200, hasWeightColumn = true)
                if (rowsOnly.isEmpty()) null else {
                    val fallbackTitle = getSharedPreferences("fitmate_prefs", MODE_PRIVATE)
                        .getString("current_exercise", "fleek_default") ?: "fleek_default"
                    fallbackTitle to rowsOnly
                }
            }
            if (candidate != null) {
                parsed = candidate
                if (candidate.second.size >= 2 || attempt == 2) break
            }
            try { Thread.sleep(220L) } catch (_: InterruptedException) {}
        }
        val (exerciseTitle, setRows) = parsed ?: return null

        // 시각적 체크박스 색상으로 실제 첫 번째 미완료 세트를 우선 식별 (메모리 커서 어긋남 원천 해결)
        val visualTargetRow = detectFirstUncheckedRowVisually(setRows)
        val targetSetNo = synchronized(recordLock) {
            val resolved = if (visualTargetRow != null) {
                visualTargetRow.setNumber
            } else {
                val current = nextSetIndexByExercise[exerciseTitle] ?: setRows.first().setNumber
                setRows.firstOrNull { it.setNumber >= current }?.setNumber ?: setRows.first().setNumber
            }
            val nextCursor = setRows.firstOrNull { it.setNumber > resolved }?.setNumber ?: setRows.first().setNumber
            nextSetIndexByExercise[exerciseTitle] = nextCursor
            resolved
        }
        val targetRow = setRows.firstOrNull { it.setNumber == targetSetNo } ?: setRows.first()
        Log.i(
            "FleekA11y",
            "Target set resolved: ex=$exerciseTitle set=$targetSetNo/${setRows.size} " +
                "(visual=${visualTargetRow?.setNumber}) curKg=${targetRow.weightKg} curReps=${targetRow.reps} " +
                "-> newKg=${record.completedWeightKg} newReps=${record.completedReps}"
        )

        val needWeightEdit = targetRow.hasWeightColumn && record.completedWeightKg > 0f &&
            kotlin.math.abs(targetRow.weightKg - record.completedWeightKg) >= 0.1f
        val needRepsEdit = record.completedReps > 0 && targetRow.reps != record.completedReps

        var weightEdited = true
        var repsEdited = true
        val newWeightStr = formatFleekNumber(record.completedWeightKg)
        val newRepsStr = record.completedReps.toString()

        if (needWeightEdit || needRepsEdit) {
            val editOutcome = editSingleSetWeightAndReps(
                targetRow = targetRow,
                needWeight = needWeightEdit,
                newWeightStr = newWeightStr,
                needReps = needRepsEdit,
                newRepsStr = newRepsStr,
                screenW = screenW,
                screenH = screenH
            )
            weightEdited = editOutcome.first
            repsEdited = editOutcome.second
        }

        // 키패드가 완전히 닫혀 표 좌표가 원복된 상태에서 대상 세트의 체크박스 1칸만 정밀 탭
        dismissFleekKeypadSafely(screenW, screenH)
        val refreshedForCheck = findFleekRoot()?.let { parseFlutterRowsAndTitle(it)?.second } ?: setRows
        val rowForCheck = refreshedForCheck.firstOrNull { it.setNumber == targetSetNo } ?: targetRow
        val clicked = dispatchTapGesture(
            rowForCheck.checkboxBounds.centerX().toFloat(),
            rowForCheck.checkboxBounds.centerY().toFloat()
        ) || rowForCheck.checkboxNode.performAction(AccessibilityNodeInfo.ACTION_CLICK)
        Log.i("FleekA11y", "Done set=$targetSetNo weightOk=$weightEdited repsOk=$repsEdited checked=$clicked")

        // Fleek이 체크 상태와 휴식 타이머를 내부 상태에 확정 반영할 수 있도록 잠시 대기 후 캐시 동기화
        try { Thread.sleep(420L) } catch (_: InterruptedException) {}

        // 최종 수정된 Fleek 표 스냅샷을 오늘 리포트 캐시에 동기화 (다음 세트 중량·횟수도 자동 갱신)
        findFleekRoot()?.let { fresh ->
            parseFleekWorkoutScreen(fresh)?.let { snap ->
                persistFleekSnapshotToTodayCache(snap, updateActivePrefs = true)
            }
        }

        // FitMate가 세트 종료 후 Fleek을 자동 호출한 경우, 기록·체크 완료 직후 FitMate로 무개입 자동 복귀
        var returnedToFitMate = false
        if (launchedToForeground) {
            try {
                val backIntent = Intent(this, MainActivity::class.java).apply {
                    addFlags(
                        Intent.FLAG_ACTIVITY_NEW_TASK or
                            Intent.FLAG_ACTIVITY_REORDER_TO_FRONT or
                            Intent.FLAG_ACTIVITY_SINGLE_TOP
                    )
                }
                startActivity(backIntent)
                returnedToFitMate = true
            } catch (e: Exception) {
                Log.w("FleekA11y", "Auto-return to FitMate failed: ${e.message}")
            }
        }

        return "{" +
            "\"status\":\"${if (clicked) "OK" else "PARTIAL"}\"," +
            "\"fleek_mode\":\"FLUTTER_SINGLE_SET_ROW\"," +
            "\"exercise_title\":\"${exerciseTitle.replace("\"", "")}\"," +
            "\"checked_set_number\":${targetRow.setNumber}," +
            "\"total_sets_visible\":${setRows.size}," +
            "\"launched_to_foreground\":$launchedToForeground," +
            "\"returned_to_fitmate\":$returnedToFitMate," +
            "\"weight_applied\":$weightEdited," +
            "\"reps_applied\":$repsEdited," +
            "\"completion_checked\":$clicked," +
            "\"next_set_adjusted\":false," +
            "\"self_healing_triggered\":false," +
            "\"self_healing_recovered\":false" +
            "}"
    }

    private fun formatFleekNumber(v: Float): String {
        return if (v % 1.0f == 0.0f) v.toInt().toString() else String.format(Locale.US, "%.1f", v)
    }

    /**
     * Fleek(Flutter) 체크박스는 Accessibility checked 속성을 노출하지 않으므로,
     * Android 11+ takeScreenshot()으로 각 행 체크박스 내부 픽셀 색상을 샘플링해
     * 미완료(어두운 회색)인 첫 번째 세트를 정확히 찾아낸다.
     */
    private fun detectFirstUncheckedRowVisually(rows: List<FlutterSetRow>): FlutterSetRow? {
        if (rows.isEmpty()) return null
        val bmp = captureScreenBitmap() ?: return null
        return try {
            for (row in rows) {
                val b = row.checkboxBounds
                if (b.isEmpty) continue
                val x0 = (b.left + b.width() * 0.25f).toInt().coerceIn(0, bmp.width - 1)
                val x1 = (b.left + b.width() * 0.75f).toInt().coerceIn(x0, bmp.width - 1)
                val y0 = (b.top + b.height() * 0.25f).toInt().coerceIn(0, bmp.height - 1)
                val y1 = (b.top + b.height() * 0.75f).toInt().coerceIn(y0, bmp.height - 1)

                var total = 0
                var activePixels = 0
                val stepX = ((x1 - x0) / 6).coerceAtLeast(1)
                val stepY = ((y1 - y0) / 6).coerceAtLeast(1)
                var y = y0
                while (y <= y1) {
                    var x = x0
                    while (x <= x1) {
                        val px = bmp.getPixel(x, y)
                        val r = Color.red(px)
                        val g = Color.green(px)
                        val bl = Color.blue(px)
                        total++
                        // 완료 체크박스는 붉은/주황 배경 또는 밝은 흰색 체크 마크가 표시됨 (미완료는 R,G,B < 80 암회색)
                        val isColored = (r > 120 && r - bl > 35) || (g > 120 && g - r > 30)
                        val isBrightCheck = (r > 155 && g > 155 && bl > 155)
                        if (isColored || isBrightCheck) activePixels++
                        x += stepX
                    }
                    y += stepY
                }
                val activeRatio = if (total > 0) activePixels.toFloat() / total else 0f
                Log.i("FleekA11y", "Visual checkbox set=${row.setNumber} activeRatio=${String.format(Locale.US, "%.2f", activeRatio)}")
                // 실측 결과: 미완료 체크박스는 0.00, 완료 체크박스는 ~0.08 이상이므로 0.03 기준으로 여유 있게 판별
                if (activeRatio < 0.03f) {
                    return row
                }
            }
            rows.first()
        } catch (e: Exception) {
            Log.w("FleekA11y", "Visual checkbox detection failed: ${e.message}")
            null
        } finally {
            bmp.recycle()
        }
    }

    /**
     * 현재 Fleek 화면에서 특정 세트 번호의 KG 또는 횟수 셀 텍스트를 실시간 조회한다.
     * 입력 도중 포커스가 실제로 원하는 칸에 있는지 자가 검증(Self-Verification)하기 위한 핵심 함수.
     */
    private fun readLiveFlutterCellText(setNumber: Int, isKg: Boolean): String? {
        val root = findFleekRoot() ?: return null
        val rows = parseFlutterRowsAndTitle(root)?.second ?: run {
            val allNodes = collectNodes(root) { true }
            parseFlutterRowsBelow(allNodes, minTopY = 200, hasWeightColumn = true)
        }
        val row = rows.firstOrNull { it.setNumber == setNumber } ?: return null
        val node = if (isKg) row.kgNode else row.repsNode
        return node.contentDescription?.toString()?.trim().orEmpty()
    }

    private data class FleekKeypadLayout(
        val digitMap: Map<String, Rect>,
        val backspaceX: Float,
        val backspaceY: Float,
        val nextCellKey: Rect?
    )

    private fun readFleekKeypadLayout(screenH: Float): FleekKeypadLayout? {
        val root = findFleekRoot() ?: return null
        val allNodes = collectNodes(root) { true }
        val keypadNodes = allNodes.filter { n ->
            if (!n.isClickable) return@filter false
            val b = Rect().also { n.getBoundsInScreen(it) }
            !b.isEmpty && b.top > screenH * 0.68f
        }
        val digitMap = mutableMapOf<String, Rect>()
        var nextKey: Rect? = null
        for (n in keypadNodes) {
            val label = (n.contentDescription?.toString() ?: n.text?.toString() ?: "").trim()
            val b = Rect().also { n.getBoundsInScreen(it) }
            if (label in listOf("0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ".")) {
                val prev = digitMap[label]
                if (prev == null || b.top > prev.top) {
                    digitMap[label] = b
                }
            } else if (label == ">") {
                nextKey = b
            }
        }
        if (digitMap.size < 8) return null
        val rect9 = digitMap["9"] ?: digitMap["6"] ?: digitMap["3"] ?: return null
        val rect0 = digitMap["0"] ?: digitMap["."] ?: return null
        return FleekKeypadLayout(
            digitMap = digitMap,
            backspaceX = rect9.centerX().toFloat(),
            backspaceY = rect0.centerY().toFloat(),
            nextCellKey = nextKey
        )
    }

    /**
     * 단일 세트의 KG와 횟수(회)를 키패드 오작동·포커스 이탈 없이 자가 검증하며 수정한다.
     *
     * 왜 KG 입력 후 키패드를 닫고 횟수 칸을 다시 탭하지 않고 '>' 키를 우선 사용하는가?
     * - 실측 결과 Fleek 커스텀 키패드와 하단 휴식 타이머 바(y=2052~2224)가 3~4세트 행을 가리기 때문에
     *   키패드가 열린 상태에서 repsBounds를 좌표 탭하면 휴식바가 눌려 포커스가 KG에 그대로 남고
     *   방금 적은 KG를 지운 뒤 KG 칸에 횟수를 덮어쓰는 사고가 발생한다.
     * - 키패드 우상단 '>' 버튼으로 같은 세트의 횟수 칸으로 직행한 뒤, 라이브 Accessibility 텍스트로
     *   KG가 변경되지 않았음을 검증(Canary Check)해 오입력을 원천 차단한다.
     */
    private fun editSingleSetWeightAndReps(
        targetRow: FlutterSetRow,
        needWeight: Boolean,
        newWeightStr: String,
        needReps: Boolean,
        newRepsStr: String,
        screenW: Float,
        screenH: Float
    ): Pair<Boolean, Boolean> {
        var weightOk = !needWeight
        var repsOk = !needReps

        fun clearAndTypeIntoActiveCell(
            setNo: Int,
            isKg: Boolean,
            newValueStr: String,
            layout: FleekKeypadLayout,
            alreadyTypedPrefix: String = ""
        ): Boolean {
            // [핵심 안전 규칙] Fleek은 이미 빈 칸에서 '←' 백스페이스를 누르면 직전 셀(예: 2세트 KG → 1세트 회)로
            // 포커스가 역점프한다. 따라서 최초 자릿수(initialLen)를 절대 초과하지 않도록 상한을 고정하고,
            // Flutter Semantics 반영 지연(200ms)을 충분히 기다려 과다 삭제를 100% 차단한다.
            if (alreadyTypedPrefix.isEmpty()) {
                val initialText = readLiveFlutterCellText(setNo, isKg).orEmpty()
                val maxDeletes = initialText.length.coerceIn(0, 5)
                var deleted = 0
                while (deleted < maxDeletes) {
                    val cur = readLiveFlutterCellText(setNo, isKg).orEmpty()
                    if (cur.isEmpty()) break
                    dispatchTapGesture(layout.backspaceX, layout.backspaceY)
                    try { Thread.sleep(200L) } catch (_: InterruptedException) {}
                    deleted++
                }
            }
            val remaining = if (alreadyTypedPrefix.isNotEmpty() && newValueStr.startsWith(alreadyTypedPrefix)) {
                newValueStr.removePrefix(alreadyTypedPrefix)
            } else {
                newValueStr
            }
            for (ch in remaining) {
                val keyRect = layout.digitMap[ch.toString()] ?: continue
                dispatchTapGesture(keyRect.centerX().toFloat(), keyRect.centerY().toFloat())
                try { Thread.sleep(120L) } catch (_: InterruptedException) {}
            }
            try { Thread.sleep(220L) } catch (_: InterruptedException) {}
            val verified = readLiveFlutterCellText(setNo, isKg)
            Log.i("FleekA11y", "Typed set=$setNo isKg=$isKg target=$newValueStr live=$verified")
            return verified == newValueStr || verified?.toFloatOrNull() == newValueStr.toFloatOrNull()
        }

        // 1) KG 수정이 필요한 경우: 닫힌 표에서 정확히 KG 셀을 탭해 키패드 오픈
        var keypad: FleekKeypadLayout? = null
        if (needWeight) {
            if (!dispatchTapGesture(targetRow.kgBounds.centerX().toFloat(), targetRow.kgBounds.centerY().toFloat())) {
                return false to !needReps
            }
            try { Thread.sleep(480L) } catch (_: InterruptedException) {}
            keypad = readFleekKeypadLayout(screenH)
            if (keypad == null) {
                Log.w("FleekA11y", "Keypad did not open after KG tap")
                return false to !needReps
            }
            weightOk = clearAndTypeIntoActiveCell(targetRow.setNumber, isKg = true, newWeightStr, keypad)
        }

        // 2) 횟수(회) 수정이 필요한 경우
        if (needReps) {
            var movedToRepsSafely = false
            var repsTypedPrefix = ""

            // 경로 A: 방금 KG를 수정해 키패드가 열려 있다면 '>' 키로 같은 세트의 횟수 칸으로 직행
            // (빈 횟수 칸에서 백스페이스를 누르면 직전 셀로 역점프하므로, 빈 칸이면 첫 숫자 1자리로 무삭제 Canary 검증!)
            val activeKeypad = keypad
            val nextBtn = activeKeypad?.nextCellKey
            if (needWeight && weightOk && activeKeypad != null && nextBtn != null) {
                val kgSnapshot = readLiveFlutterCellText(targetRow.setNumber, isKg = true) ?: newWeightStr
                dispatchTapGesture(nextBtn.centerX().toFloat(), nextBtn.centerY().toFloat())
                try { Thread.sleep(360L) } catch (_: InterruptedException) {}

                val repsBefore = readLiveFlutterCellText(targetRow.setNumber, isKg = false).orEmpty()
                if (repsBefore.isNotEmpty()) {
                    // 횟수 칸에 기존 숫자가 있을 때만 백스페이스 1회로 Canary 검증 (빈 칸 역점프 위험 0)
                    dispatchTapGesture(activeKeypad.backspaceX, activeKeypad.backspaceY)
                    try { Thread.sleep(210L) } catch (_: InterruptedException) {}
                    val kgAfterCanary = readLiveFlutterCellText(targetRow.setNumber, isKg = true)
                    if (kgAfterCanary == kgSnapshot) {
                        movedToRepsSafely = true
                        Log.i("FleekA11y", "'>' key moved focus to non-empty Reps safely (kg=$kgSnapshot intact)")
                    } else {
                        Log.w("FleekA11y", "'>' did NOT leave KG ($kgSnapshot -> $kgAfterCanary), restoring KG and falling back")
                        weightOk = clearAndTypeIntoActiveCell(targetRow.setNumber, isKg = true, newWeightStr, activeKeypad)
                    }
                } else {
                    // 횟수 칸이 이미 비어 있으면 백스페이스를 절대 누르지 않고 첫 숫자 1자리만 탭해 KG 불변 검증
                    val firstChar = newRepsStr.firstOrNull()?.toString()
                    val firstKey = firstChar?.let { activeKeypad.digitMap[it] }
                    if (firstKey != null) {
                        dispatchTapGesture(firstKey.centerX().toFloat(), firstKey.centerY().toFloat())
                        try { Thread.sleep(220L) } catch (_: InterruptedException) {}
                        val kgAfterDigit = readLiveFlutterCellText(targetRow.setNumber, isKg = true)
                        val repsAfterDigit = readLiveFlutterCellText(targetRow.setNumber, isKg = false)
                        if (kgAfterDigit == kgSnapshot && repsAfterDigit == firstChar) {
                            movedToRepsSafely = true
                            repsTypedPrefix = firstChar
                            Log.i("FleekA11y", "'>' key moved focus to empty Reps safely (kg=$kgSnapshot, reps=$repsAfterDigit)")
                        } else {
                            Log.w("FleekA11y", "'>' empty-Reps canary mismatch (kg=$kgAfterDigit, reps=$repsAfterDigit), falling back")
                            if (kgAfterDigit != kgSnapshot) {
                                // KG 칸에 첫 숫자가 잘못 들어갔다면 정확히 1회만 지워 복구
                                dispatchTapGesture(activeKeypad.backspaceX, activeKeypad.backspaceY)
                                try { Thread.sleep(200L) } catch (_: InterruptedException) {}
                            }
                        }
                    }
                }
            }

            // 경로 B: 키패드를 완전히 닫고 표가 원복된 뒤 횟수(회) 셀 좌표를 직접 탭해 오픈
            if (!movedToRepsSafely) {
                dismissFleekKeypadSafely(screenW, screenH)
                val freshRows = findFleekRoot()?.let { parseFlutterRowsAndTitle(it)?.second }
                val freshRow = freshRows?.firstOrNull { it.setNumber == targetRow.setNumber } ?: targetRow
                if (dispatchTapGesture(freshRow.repsBounds.centerX().toFloat(), freshRow.repsBounds.centerY().toFloat())) {
                    try { Thread.sleep(480L) } catch (_: InterruptedException) {}
                    keypad = readFleekKeypadLayout(screenH)
                    movedToRepsSafely = (keypad != null)
                }
            }

            if (movedToRepsSafely && keypad != null) {
                repsOk = clearAndTypeIntoActiveCell(
                    setNo = targetRow.setNumber,
                    isKg = false,
                    newValueStr = newRepsStr,
                    layout = keypad,
                    alreadyTypedPrefix = repsTypedPrefix
                )
            } else {
                repsOk = false
            }
        }

        // 키패드 안전 종료 (빨간 '✓' 금지 — 다음 세트 포커스 이동 사고 차단)
        dismissFleekKeypadSafely(screenW, screenH)
        return weightOk to repsOk
    }

    /**
     * Fleek 커스텀 키패드가 열려 있을 때 상단 운동 일러스트 빈 영역을 탭(Flutter unfocus)해 안전하게 닫는다.
     * 상단 일러스트 탭으로도 닫히지 않을 때만 BACK 키를 폴백으로 사용한다.
     */
    private fun dismissFleekKeypadSafely(screenW: Float, screenH: Float) {
        fun isKeypadOpen(): Boolean {
            val root = findFleekRoot() ?: return false
            return collectNodes(root) { n ->
                if (!n.isClickable) return@collectNodes false
                val b = Rect().also { n.getBoundsInScreen(it) }
                val label = (n.contentDescription?.toString() ?: n.text?.toString() ?: "").trim()
                !b.isEmpty && b.top > screenH * 0.68f && label in listOf("0", "5", "8", "9")
            }.size >= 3
        }

        if (!isKeypadOpen()) return

        // 1순위: 상단 운동 일러스트 중앙(y=23%, 광고·표·버튼과 무관한 비클릭 영역) 탭으로 Flutter 키패드 unfocus
        dispatchTapGesture(screenW * 0.50f, screenH * 0.23f)
        try { Thread.sleep(360L) } catch (_: InterruptedException) {}

        // 2순위: 여전히 열려 있으면 시스템 BACK 키 1회 폴백
        if (isKeypadOpen()) {
            performGlobalAction(GLOBAL_ACTION_BACK)
            try { Thread.sleep(360L) } catch (_: InterruptedException) {}
        }
    }

    /**
     * [시각 AI 자가 복구 엔진]
     * Android 11+ AccessibilityService.takeScreenshot()으로 현재 화면을 캡처하고,
     * 온디바이스 ML Kit 한국어 OCR로 텍스트 좌표(Bounding Box)를 추출한 뒤
     * 인접 Editable 노드 입력 또는 dispatchGesture 좌표 터치로 UI 변경을 자동 복구한다.
     */
    private fun runVisualOcrSelfHealing(
        root: AccessibilityNodeInfo,
        record: PendingFleekRecord,
        needWeight: Boolean,
        needReps: Boolean,
        needComplete: Boolean
    ): SelfHealingReport {
        val bitmap = captureScreenBitmap() ?: return SelfHealingReport(
            triggered = true,
            recoveredWeight = false,
            recoveredReps = false,
            recoveredComplete = false,
            dismissedPopup = false,
            ocrElementsDetected = 0,
            recoveredFields = emptyList()
        )

        val boxes = try {
            extractOcrBoxes(bitmap)
        } catch (_: Exception) {
            emptyList()
        } finally {
            bitmap.recycle()
        }

        val recoveredFields = mutableListOf<String>()
        var dismissedPopup = false
        var recWeight = false
        var recReps = false
        var recComplete = false

        // 0단계: 갑작스러운 프로모션/알림 팝업이 화면을 가린 경우 닫기 버튼을 시각적으로 찾아 제거
        val popupCloseBox = findBestOcrBox(boxes, listOf("닫기", "나중에", "건너뛰기", "close", "dismiss"))
        if (popupCloseBox != null && dispatchTapGesture(popupCloseBox.rect.centerX().toFloat(), popupCloseBox.rect.centerY().toFloat())) {
            dismissedPopup = true
            recoveredFields.add("popup_dismissed")
        }

        val editableNodes = collectNodes(root) { it.isEditable }
        val usedNodes = mutableSetOf<AccessibilityNodeInfo>()

        if (needWeight) {
            val weightAnchor = findBestOcrBox(boxes, listOf("kg", "중량", "무게", "weight"))
            if (weightAnchor != null && applyTextNearVisualAnchor(weightAnchor.rect, editableNodes, usedNodes, record.completedWeightKg.toString())) {
                recWeight = true
                recoveredFields.add("weight")
            }
        }

        if (needReps) {
            val repsAnchor = findBestOcrBox(boxes, listOf("회", "횟수", "reps", "rep"))
            if (repsAnchor != null && applyTextNearVisualAnchor(repsAnchor.rect, editableNodes, usedNodes, record.completedReps.toString())) {
                recReps = true
                recoveredFields.add("reps")
            }
        }

        if (needComplete) {
            val completeAnchor = findBestOcrBox(boxes, listOf("완료", "체크", "저장", "기록", "done", "complete", "✓", "✔"))
            if (completeAnchor != null) {
                // 표 헤더의 '완료' 텍스트를 직접 누르면 Fleek에서 전체 세트가 일괄 체크되므로,
                // '완료' 아래 좌측 세트 번호(1, 2, 3...) 행의 Y좌표와 교차시켜 개별 세트 체크박스 1칸만 탭함
                val rowNumBoxes = boxes.filter { b ->
                    b.text.toIntOrNull() in 1..20 &&
                        b.rect.top > completeAnchor.rect.bottom - 10 &&
                        b.rect.centerX() < (completeAnchor.rect.left * 0.45f)
                }.sortedBy { it.rect.top }

                val targetY = if (rowNumBoxes.isNotEmpty()) {
                    val idx = synchronized(recordLock) {
                        val cur = nextSetIndexByExercise["ocr_default"] ?: 0
                        val picked = cur % rowNumBoxes.size
                        nextSetIndexByExercise["ocr_default"] = (picked + 1) % rowNumBoxes.size
                        picked
                    }
                    rowNumBoxes[idx].rect.centerY().toFloat()
                } else {
                    // 세트 번호가 OCR에 안 잡혀도 상단 헤더 자체가 아닌 첫 번째 세트 행 위치(헤더 아래 +110px)를 탭
                    (completeAnchor.rect.bottom + 110).toFloat()
                }

                if (dispatchTapGesture(completeAnchor.rect.centerX().toFloat(), targetY)) {
                    recComplete = true
                    recoveredFields.add("complete_single_set")
                }
            }
        }

        return SelfHealingReport(
            triggered = true,
            recoveredWeight = recWeight,
            recoveredReps = recReps,
            recoveredComplete = recComplete,
            dismissedPopup = dismissedPopup,
            ocrElementsDetected = boxes.size,
            recoveredFields = recoveredFields
        )
    }

    private fun captureScreenBitmap(): Bitmap? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return null
        val latch = CountDownLatch(1)
        var captured: Bitmap? = null

        takeScreenshot(
            Display.DEFAULT_DISPLAY,
            mainExecutor,
            object : TakeScreenshotCallback {
                override fun onSuccess(screenshot: ScreenshotResult) {
                    try {
                        val hwBuffer = screenshot.hardwareBuffer
                        val hwBitmap = Bitmap.wrapHardwareBuffer(hwBuffer, screenshot.colorSpace)
                        captured = hwBitmap?.copy(Bitmap.Config.ARGB_8888, false)
                        hwBitmap?.recycle()
                        hwBuffer.close()
                    } catch (_: Throwable) {
                        captured = null
                    } finally {
                        latch.countDown()
                    }
                }

                override fun onFailure(errorCode: Int) {
                    latch.countDown()
                }
            }
        )

        try {
            latch.await(1200L, TimeUnit.MILLISECONDS)
        } catch (_: InterruptedException) {
            return null
        }
        return captured
    }

    private fun extractOcrBoxes(bitmap: Bitmap): List<OcrVisualBox> {
        val recognizer = TextRecognition.getClient(KoreanTextRecognizerOptions.Builder().build())
        return try {
            val visionText = Tasks.await(recognizer.process(InputImage.fromBitmap(bitmap, 0)), 1500L, TimeUnit.MILLISECONDS)
            val result = mutableListOf<OcrVisualBox>()
            for (block in visionText.textBlocks) {
                for (line in block.lines) {
                    val lineBox = line.boundingBox
                    if (lineBox != null && line.text.isNotBlank()) {
                        result.add(OcrVisualBox(line.text.trim().lowercase(Locale.ROOT), lineBox))
                    }
                    for (elem in line.elements) {
                        val eBox = elem.boundingBox
                        if (eBox != null && elem.text.isNotBlank()) {
                            result.add(OcrVisualBox(elem.text.trim().lowercase(Locale.ROOT), eBox))
                        }
                    }
                }
            }
            result
        } finally {
            recognizer.close()
        }
    }

    private fun findBestOcrBox(boxes: List<OcrVisualBox>, keywords: List<String>): OcrVisualBox? {
        // 정확히 일치하는 짧은 라벨(버튼/단위 텍스트)을 우선 선택하고, 없으면 부분 일치 텍스트를 선택
        return boxes.firstOrNull { box -> keywords.any { kw -> box.text == kw } }
            ?: boxes.firstOrNull { box -> keywords.any { kw -> box.text.contains(kw) } }
    }

    private fun applyTextNearVisualAnchor(
        anchorRect: Rect,
        editableNodes: List<AccessibilityNodeInfo>,
        usedNodes: MutableSet<AccessibilityNodeInfo>,
        value: String
    ): Boolean {
        val anchorX = anchorRect.centerX().toDouble()
        val anchorY = anchorRect.centerY().toDouble()
        var bestNode: AccessibilityNodeInfo? = null
        var bestDist = Double.MAX_VALUE

        for (node in editableNodes) {
            if (node in usedNodes) continue
            val bounds = Rect()
            node.getBoundsInScreen(bounds)
            if (bounds.isEmpty) continue
            val dist = hypot(bounds.centerX() - anchorX, bounds.centerY() - anchorY)
            if (dist < bestDist && dist <= 360.0) {
                bestDist = dist
                bestNode = node
            }
        }

        if (bestNode != null) {
            val args = Bundle().apply {
                putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, value)
            }
            if (bestNode.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)) {
                usedNodes.add(bestNode)
                return true
            }
        }

        // 커스텀 캔버스 입력 필드라 Editable 노드가 노출되지 않으면 라벨 인접 좌표를 직접 탭해 포커스 복구
        return dispatchTapGesture(anchorRect.centerX().toFloat(), (anchorRect.bottom + 36).toFloat())
    }

    private fun dispatchSwipeGesture(
        startX: Float,
        startY: Float,
        endX: Float,
        endY: Float,
        durationMs: Long = 240L
    ): Boolean {
        val path = Path().apply {
            moveTo(startX, startY)
            lineTo(endX, endY)
        }
        val stroke = GestureDescription.StrokeDescription(path, 0L, durationMs)
        val gesture = GestureDescription.Builder().addStroke(stroke).build()
        val latch = CountDownLatch(1)
        var ok = false
        val dispatched = dispatchGesture(
            gesture,
            object : GestureResultCallback() {
                override fun onCompleted(gestureDescription: GestureDescription?) {
                    ok = true
                    latch.countDown()
                }

                override fun onCancelled(gestureDescription: GestureDescription?) {
                    latch.countDown()
                }
            },
            null
        )
        if (!dispatched) return false
        try {
            latch.await(durationMs + 400L, TimeUnit.MILLISECONDS)
        } catch (_: InterruptedException) {
            return false
        }
        return ok
    }

    private fun dispatchTapGesture(x: Float, y: Float): Boolean {
        if (x < 0f || y < 0f) return false
        val path = Path().apply { moveTo(x, y) }
        val stroke = GestureDescription.StrokeDescription(path, 0L, 60L)
        val gesture = GestureDescription.Builder().addStroke(stroke).build()
        val latch = CountDownLatch(1)
        var ok = false
        val dispatched = dispatchGesture(
            gesture,
            object : GestureResultCallback() {
                override fun onCompleted(gestureDescription: GestureDescription?) {
                    ok = true
                    latch.countDown()
                }

                override fun onCancelled(gestureDescription: GestureDescription?) {
                    latch.countDown()
                }
            },
            null
        )
        if (!dispatched) return false
        try {
            latch.await(400L, TimeUnit.MILLISECONDS)
        } catch (_: InterruptedException) {
            return false
        }
        return ok
    }

    private fun setNodeTextByHintOrId(
        root: AccessibilityNodeInfo,
        keywords: List<String>,
        value: String
    ): Boolean {
        val editableNodes = collectNodes(root) { it.isEditable }
        val target = editableNodes.firstOrNull { node ->
            val id = node.viewIdResourceName?.lowercase().orEmpty()
            val hint = node.hintText?.toString()?.lowercase().orEmpty()
            keywords.any { kw -> id.contains(kw) || hint.contains(kw) }
        } ?: return false

        val args = Bundle().apply {
            putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, value)
        }
        return target.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)
    }

    private fun clickCompletionNode(root: AccessibilityNodeInfo): Boolean {
        val clickableNodes = collectNodes(root) { it.isClickable || it.isCheckable }
        val checkNode = clickableNodes.firstOrNull { node ->
            val id = node.viewIdResourceName?.lowercase().orEmpty()
            val desc = node.contentDescription?.toString()?.lowercase().orEmpty()
            // 상용 Fleek의 '모든 세트완료' / 표 헤더 '완료' 전체선택 오클릭 원천 차단
            if (desc.contains("모든") || desc.contains("전체") || desc.contains("세트완료") || desc.contains("\n")) {
                return@firstOrNull false
            }
            id.contains("complete") || id.contains("check") || desc == "체크"
        } ?: return false

        return checkNode.performAction(AccessibilityNodeInfo.ACTION_CLICK)
    }

    private fun adjustNextSetFields(
        root: AccessibilityNodeInfo,
        nextWeightKg: Float,
        nextReps: Int
    ): Boolean {
        val editableNodes = collectNodes(root) { it.isEditable }
        if (editableNodes.size < 4) return false

        val wArgs = Bundle().apply {
            putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, nextWeightKg.toString())
        }
        val rArgs = Bundle().apply {
            putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, nextReps.toString())
        }
        val wOk = editableNodes[2].performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, wArgs)
        val rOk = editableNodes[3].performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, rArgs)
        return wOk && rOk
    }

    private fun collectNodes(
        node: AccessibilityNodeInfo,
        predicate: (AccessibilityNodeInfo) -> Boolean
    ): List<AccessibilityNodeInfo> {
        val result = mutableListOf<AccessibilityNodeInfo>()
        if (predicate(node)) result.add(node)
        for (i in 0 until node.childCount) {
            node.getChild(i)?.let { child ->
                result.addAll(collectNodes(child, predicate))
            }
        }
        return result
    }
}

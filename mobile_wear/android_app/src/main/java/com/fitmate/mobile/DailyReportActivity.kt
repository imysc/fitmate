package com.fitmate.mobile

import android.app.DatePickerDialog
import android.app.TimePickerDialog
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.EditText
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Date
import java.util.Locale

/**
 * 전체화면 카드형 종합 운동 리포트 화면.
 *
 * 왜 AlertDialog 대신 전용 전체화면 카드 대시보드를 사용하는가?
 * - 장문의 운동·인바디·AI 코칭 텍스트를 단일 TextView로 나열하면 시선 흐름이 깨지므로,
 *   핵심 KPI → AI 심층 코칭 → 인바디 체성분 → 종목별 세트 칩 → 센서/SOAP 순의
 *   시각적 위계로 재구성해 한눈에 핵심 인사이트를 파악할 수 있게 하기 위함.
 */
class DailyReportActivity : AppCompatActivity() {

    companion object {
        const val EXTRA_DATE = "extra_report_date"
    }

    private var selectedDate: String = DailyReportRepository.todayDate()
    private lateinit var datePillView: TextView
    private lateinit var bannerView: TextView
    private lateinit var contentColumn: LinearLayout

    // Android 파일 선택기(SAF)로 공식 InBody 내보내기(.csv) 파일을 1클릭 일괄 가져오기
    private val csvPickerLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        if (uri != null) {
            importSelectedInBodyCsv(uri)
        }
    }

    // Android 14+ Health Connect 수면·안정심박·체성분·영양 권한 1클릭 허용 런처
    private val healthPermLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { granted ->
        val sleepOk = granted["android.permission.health.READ_SLEEP"] == true ||
            RecoveryProfileRepository.hasSleepPermission(this)
        if (sleepOk) {
            triggerHealthConnectSleepSync()
        } else {
            showBanner("Health Connect 수면 권한이 허용되지 않았습니다. 설정에서 허용해 주세요.", UiDesignSystem.ACCENT_AMBER)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        selectedDate = intent.getStringExtra(EXTRA_DATE)?.takeIf { it.isNotBlank() }
            ?: DailyReportRepository.todayDate()

        window.statusBarColor = UiDesignSystem.BG_CANVAS
        window.navigationBarColor = UiDesignSystem.BG_CANVAS

        buildRootShell()
        renderReportForCurrentDate()
        handleIncomingSharedCsvIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleIncomingSharedCsvIntent(intent)
    }

    private fun handleIncomingSharedCsvIntent(incoming: Intent?) {
        if (incoming?.action != Intent.ACTION_SEND) return
        val sharedUri: Uri? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            incoming.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
        } else {
            @Suppress("DEPRECATION")
            incoming.getParcelableExtra(Intent.EXTRA_STREAM)
        }
        if (sharedUri != null) {
            importSelectedInBodyCsv(sharedUri)
        }
    }

    override fun onResume() {
        super.onResume()
        InBodyProfileRepository.consumeLastSyncBanner(this)?.let { banner ->
            showBanner(banner, UiDesignSystem.ACCENT_EMERALD)
            DailyReportRepository.refreshAndSaveReport(this, selectedDate, useLatestInBody = (selectedDate == DailyReportRepository.todayDate()))
            renderReportForCurrentDate()
        }
        DietProfileRepository.consumeLastSyncBanner(this)?.let { banner ->
            showBanner(banner, UiDesignSystem.ACCENT_EMERALD)
            DailyReportRepository.refreshAndSaveReport(this, selectedDate, useLatestInBody = (selectedDate == DailyReportRepository.todayDate()))
            renderReportForCurrentDate()
        }
        DietProfileRepository.syncNutritionFromHealthConnectAsync(this, selectedDate) { changed, diet ->
            if (changed && diet != null) {
                DailyReportRepository.refreshAndSaveReport(this, selectedDate, useLatestInBody = (selectedDate == DailyReportRepository.todayDate()))
                runOnUiThread {
                    showBanner("식단 자동 동기화 완료: ${diet.shortSummary()}", UiDesignSystem.ACCENT_EMERALD)
                    renderReportForCurrentDate()
                }
            }
        }
        RecoveryProfileRepository.consumeLastSyncBanner(this)?.let { banner ->
            showBanner(banner, UiDesignSystem.ACCENT_CYAN)
            renderReportForCurrentDate()
        }
        RecoveryProfileRepository.syncRecoveryFromHealthConnectAsync(this, selectedDate) { changed, rec ->
            if (changed && rec != null) {
                runOnUiThread {
                    showBanner("수면·회복 자동 동기화: ${rec.shortSummary()}", UiDesignSystem.ACCENT_CYAN)
                    renderReportForCurrentDate()
                }
            }
        }
        InBodyProfileRepository.syncFromHealthConnectAsync(this) { changed, snap ->
            if (changed && snap != null) {
                DailyReportRepository.refreshAndSaveReport(this, DailyReportRepository.todayDate(), useLatestInBody = true)
                runOnUiThread {
                    showBanner("인바디 자동 최신화 완료: ${snap.shortSummary()}", UiDesignSystem.ACCENT_EMERALD)
                    renderReportForCurrentDate()
                }
            }
        }
        // Download 폴더 자동 감시 권한이 켜져 있으면 최신 InBody-*.csv를 무개입 자동 불러오기
        InBodyProfileRepository.autoScanDownloadsForInBodyCsvAsync(this) { res ->
            if (res != null && res.importedCount > 0) {
                DailyReportRepository.refreshAndSaveReport(this, DailyReportRepository.todayDate(), useLatestInBody = true)
                runOnUiThread {
                    showBanner(
                        "Download 인바디 CSV 자동 반영 완료 (${res.importedCount}회 · 누적 ${res.totalHistoryCount}회)",
                        UiDesignSystem.ACCENT_EMERALD
                    )
                    renderReportForCurrentDate()
                }
            }
        }
    }

    private fun buildRootShell() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(UiDesignSystem.BG_CANVAS)
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT
            )
        }

        // 상단 네비게이션 헤더
        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(
                UiDesignSystem.dp(this@DailyReportActivity, 16),
                UiDesignSystem.dp(this@DailyReportActivity, 16),
                UiDesignSystem.dp(this@DailyReportActivity, 16),
                UiDesignSystem.dp(this@DailyReportActivity, 12)
            )
        }

        val backBtn = UiDesignSystem.actionPillButton(
            context = this,
            label = "←",
            fillColor = UiDesignSystem.BG_CARD,
            textColor = UiDesignSystem.TEXT_PRIMARY,
            strokeColor = UiDesignSystem.STROKE_SUBTLE,
            textSizeSp = 16f,
            heightDp = 40
        ) { finish() }.apply {
            layoutParams = LinearLayout.LayoutParams(
                UiDesignSystem.dp(this@DailyReportActivity, 44),
                UiDesignSystem.dp(this@DailyReportActivity, 40)
            )
        }

        datePillView = TextView(this).apply {
            setTextColor(UiDesignSystem.TEXT_PRIMARY)
            textSize = 15.5f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            background = UiDesignSystem.roundedBg(
                UiDesignSystem.BG_CARD,
                50,
                UiDesignSystem.STROKE_SUBTLE,
                1,
                this@DailyReportActivity
            )
            setPadding(
                UiDesignSystem.dp(this@DailyReportActivity, 16),
                UiDesignSystem.dp(this@DailyReportActivity, 8),
                UiDesignSystem.dp(this@DailyReportActivity, 16),
                UiDesignSystem.dp(this@DailyReportActivity, 8)
            )
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginStart = UiDesignSystem.dp(this@DailyReportActivity, 10)
                marginEnd = UiDesignSystem.dp(this@DailyReportActivity, 10)
            }
            setOnClickListener { showReportDatePickerDialog() }
        }

        val syncMenuBtn = UiDesignSystem.actionPillButton(
            context = this,
            label = "연동·알림",
            fillColor = UiDesignSystem.BG_CARD,
            textColor = UiDesignSystem.ACCENT_CYAN,
            strokeColor = UiDesignSystem.STROKE_SUBTLE,
            textSizeSp = 12f,
            heightDp = 40
        ) { showIntegrationHubDialog() }.apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                UiDesignSystem.dp(this@DailyReportActivity, 40)
            )
        }

        header.addView(backBtn)
        header.addView(datePillView)
        header.addView(syncMenuBtn)
        root.addView(header)

        // 진행/안내 배너 (평상시 숨김)
        bannerView = TextView(this).apply {
            visibility = View.GONE
            setTextColor(UiDesignSystem.TEXT_PRIMARY)
            textSize = 12.5f
            gravity = Gravity.CENTER
            setPadding(
                UiDesignSystem.dp(this@DailyReportActivity, 14),
                UiDesignSystem.dp(this@DailyReportActivity, 9),
                UiDesignSystem.dp(this@DailyReportActivity, 14),
                UiDesignSystem.dp(this@DailyReportActivity, 9)
            )
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply {
                marginStart = UiDesignSystem.dp(this@DailyReportActivity, 16)
                marginEnd = UiDesignSystem.dp(this@DailyReportActivity, 16)
                bottomMargin = UiDesignSystem.dp(this@DailyReportActivity, 8)
            }
        }
        root.addView(bannerView)

        // 본문 카드 스크롤 컨테이너
        contentColumn = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(
                UiDesignSystem.dp(this@DailyReportActivity, 16),
                UiDesignSystem.dp(this@DailyReportActivity, 4),
                UiDesignSystem.dp(this@DailyReportActivity, 16),
                UiDesignSystem.dp(this@DailyReportActivity, 28)
            )
        }
        val scroll = ScrollView(this).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f)
            isVerticalScrollBarEnabled = false
            addView(contentColumn)
        }
        root.addView(scroll)

        setContentView(root)
    }

    private fun showBanner(message: String, strokeColor: Int = UiDesignSystem.ACCENT_CYAN) {
        bannerView.text = message
        bannerView.background = UiDesignSystem.roundedBg(
            Color.parseColor("#16223A"),
            12,
            strokeColor,
            1,
            this
        )
        bannerView.visibility = View.VISIBLE
    }

    private fun renderReportForCurrentDate() {
        val data = DailyReportRepository.getStructuredReportViewData(this, selectedDate)
        val prettyDate = formatKoreanDate(data.date)
        datePillView.text = if (data.isToday) "$prettyDate (오늘) ▾" else "$prettyDate ▾"

        contentColumn.removeAllViews()

        // 0. 핵심 실행 버튼 행 (2개 깔끔한 액션)
        val actionRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply {
                bottomMargin = UiDesignSystem.dp(this@DailyReportActivity, 14)
            }
        }
        val fleekBtn = UiDesignSystem.actionPillButton(
            context = this,
            label = "플릭 기록 가져오기",
            fillColor = UiDesignSystem.BG_CARD,
            textColor = UiDesignSystem.ACCENT_CYAN,
            strokeColor = Color.parseColor("#1E4B63"),
            textSizeSp = 13f
        ) { triggerFleekScrape() }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = UiDesignSystem.dp(this@DailyReportActivity, 8)
            }
        }
        val aiBtn = UiDesignSystem.actionPillButton(
            context = this,
            label = "✨ AI 심층 리포트",
            fillColor = UiDesignSystem.ACCENT_INDIGO,
            textColor = Color.WHITE,
            strokeColor = UiDesignSystem.ACCENT_VIOLET,
            textSizeSp = 13f
        ) { triggerGeminiDeepReport() }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        actionRow.addView(fleekBtn)
        actionRow.addView(aiBtn)
        contentColumn.addView(actionRow)

        // 1. 한눈에 보는 3-KPI 요약 카드
        contentColumn.addView(buildHeroKpiRow(data))

        // 1-B. 내 기록 기반 대화형 AI 코치 바로가기 배너 (1클릭 진입)
        val askCoachBtn = UiDesignSystem.actionPillButton(
            context = this,
            label = "💬 내 기록 기반 AI 코치에게 물어보기  →",
            fillColor = Color.parseColor("#16233E"),
            textColor = UiDesignSystem.ACCENT_CYAN,
            strokeColor = UiDesignSystem.STROKE_AI,
            textSizeSp = 13.5f,
            heightDp = 44
        ) {
            startActivity(Intent(this, CoachChatActivity::class.java).apply {
                putExtra(CoachChatActivity.EXTRA_FOCUS_DATE, selectedDate)
            })
        }.apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply {
                bottomMargin = UiDesignSystem.dp(this@DailyReportActivity, 14)
            }
        }
        contentColumn.addView(askCoachBtn)

        // 2. AI 심층 코칭 카드 (가장 눈에 띄는 핵심 영역)
        contentColumn.addView(buildAiCoachingCard(data))

        // 3. 수면 · 회복 점수(Daily Readiness) 카드
        contentColumn.addView(buildRecoveryCard(data))

        // 4. 필라이즈 식단 · 영양 밸런스 카드
        contentColumn.addView(buildDietCard(data))

        // 5. 인바디 체성분 카드
        contentColumn.addView(buildInBodyCard(data))

        // 6. Fleek 종목별 세트 칩 카드
        contentColumn.addView(buildExercisesCard(data))

        // 7. FitMate 센서·자세 및 SOAP 카드 (데이터 있을 때만 깔끔하게 노출)
        if (data.sensorSummary != null || data.soapText.isNotBlank()) {
            contentColumn.addView(buildSensorAndSoapCard(data))
        }
    }

    private fun buildHeroKpiRow(data: DailyReportRepository.DailyReportViewData): LinearLayout {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply {
                bottomMargin = UiDesignSystem.dp(this@DailyReportActivity, 14)
            }
        }

        val volText = if (data.totalVolumeKg > 0.0) {
            "${String.format(Locale.US, "%,d", data.totalVolumeKg.toInt())}kg"
        } else {
            if (data.totalSets > 0) "맨몸" else "--"
        }
        val volSub = if (data.exercises.isNotEmpty()) "${data.exercises.size}종목 · ${data.totalSets}세트" else "수집 대기"

        val readiness = data.readiness
        val scoreTitle = if (data.sensorSummary != null) "회복 / 자세" else "오늘 회복점수"
        val scoreText = if (data.sensorSummary != null) "${readiness.score} / ${data.sensorSummary.aiScore}" else "${readiness.score}점"
        val scoreSub = data.recovery?.formattedDuration()?.let { "수면 $it" } ?: readiness.gradeLabel.substringBefore(" ·")
        val scoreColor = when {
            readiness.score >= 85 -> UiDesignSystem.ACCENT_EMERALD
            readiness.score >= 70 -> UiDesignSystem.ACCENT_CYAN
            readiness.score >= 55 -> UiDesignSystem.ACCENT_AMBER
            else -> UiDesignSystem.ACCENT_CORAL
        }

        val bodyText = data.inbody?.let { "${fmt1(it.weightKg)}kg" } ?: "--"
        val bodySub = data.inbody?.let { ib ->
            val parts = mutableListOf<String>()
            ib.skeletalMuscleKg?.let { parts.add("근 ${fmt1(it)}") }
            ib.bodyFatPercent?.let { parts.add("지방 ${fmt1(it)}%") }
            parts.joinToString(" · ").ifBlank { "자동 연동" }
        } ?: "미연동"

        val t1 = UiDesignSystem.kpiTile(this, "총 볼륨", volText, volSub, UiDesignSystem.ACCENT_CYAN).apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f).apply {
                marginEnd = UiDesignSystem.dp(this@DailyReportActivity, 8)
            }
        }
        val t2 = UiDesignSystem.kpiTile(this, scoreTitle, scoreText, scoreSub, scoreColor).apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f).apply {
                marginEnd = UiDesignSystem.dp(this@DailyReportActivity, 8)
            }
        }
        val t3 = UiDesignSystem.kpiTile(this, "체성분", bodyText, bodySub, UiDesignSystem.TEXT_PRIMARY).apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f)
        }

        row.addView(t1)
        row.addView(t2)
        row.addView(t3)
        return row
    }

    private fun buildAiCoachingCard(data: DailyReportRepository.DailyReportViewData): LinearLayout {
        val ai = data.aiCoaching
        val card = UiDesignSystem.cardContainer(
            context = this,
            fillColor = Color.parseColor("#131C33"),
            strokeColor = if (ai != null) UiDesignSystem.STROKE_AI else UiDesignSystem.STROKE_SUBTLE
        )

        card.addView(
            UiDesignSystem.sectionHeaderRow(
                context = this,
                title = "✨ AI 심층 코칭 리포트",
                badgeText = ai?.engineLabel ?: "대기 중",
                badgeBg = Color.parseColor("#242254"),
                badgeTextColor = UiDesignSystem.ACCENT_VIOLET
            )
        )

        if (ai == null) {
            card.addView(bodyParagraph("상단 [✨ AI 심층 리포트] 버튼을 누르면 인바디 수치·오늘 운동 볼륨·최근 7일 추세를 결합한 맞춤형 리포트가 생성됩니다.", UiDesignSystem.TEXT_SECONDARY))
            card.addView(UiDesignSystem.divider(this))
            card.addView(subSectionBlock("기본 전략 요약", data.goalModeAdvice, UiDesignSystem.ACCENT_CYAN))
            card.addView(subSectionBlock("운동 · 피로 피드백", data.fallbackFatigueAdvice, UiDesignSystem.ACCENT_EMERALD))
            return card
        }

        // 헤드라인 (크고 직관적인 한 줄 결론)
        if (ai.headline.isNotBlank()) {
            card.addView(TextView(this).apply {
                text = ai.headline
                setTextColor(Color.WHITE)
                textSize = 18f
                typeface = Typeface.DEFAULT_BOLD
                setLineSpacing(0f, 1.3f)
                setPadding(0, 0, 0, UiDesignSystem.dp(this@DailyReportActivity, 12))
            })
        }

        if (ai.overallEvaluation.isNotBlank()) {
            card.addView(subSectionBlock("종합 평가", ai.overallEvaluation, UiDesignSystem.ACCENT_CYAN))
        }
        if (ai.inbodySynergy.isNotBlank()) {
            card.addView(UiDesignSystem.divider(this))
            card.addView(subSectionBlock("인바디 × 운동 시너지", ai.inbodySynergy, UiDesignSystem.ACCENT_VIOLET))
        }
        if (ai.dietBalance.isNotBlank()) {
            card.addView(UiDesignSystem.divider(this))
            card.addView(subSectionBlock("식단 × 운동 밸런스", ai.dietBalance, UiDesignSystem.ACCENT_EMERALD))
        }
        if (ai.trend7Day.isNotBlank()) {
            card.addView(UiDesignSystem.divider(this))
            card.addView(subSectionBlock("최근 7일 추세 분석", ai.trend7Day, UiDesignSystem.ACCENT_AMBER))
        }

        // 다음 세션 처방 (번호가 붙은 카드형 체크리스트)
        if (ai.prescriptions.isNotEmpty()) {
            card.addView(UiDesignSystem.divider(this))
            card.addView(TextView(this).apply {
                text = "다음 세션 추천 처방"
                setTextColor(UiDesignSystem.ACCENT_EMERALD)
                textSize = 13f
                typeface = Typeface.DEFAULT_BOLD
                setPadding(0, 0, 0, UiDesignSystem.dp(this@DailyReportActivity, 8))
            })
            ai.prescriptions.forEachIndexed { idx, item ->
                val row = LinearLayout(this).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.TOP
                    background = UiDesignSystem.roundedBg(
                        UiDesignSystem.BG_CARD_INNER,
                        12,
                        null,
                        0,
                        this@DailyReportActivity
                    )
                    setPadding(
                        UiDesignSystem.dp(this@DailyReportActivity, 12),
                        UiDesignSystem.dp(this@DailyReportActivity, 10),
                        UiDesignSystem.dp(this@DailyReportActivity, 12),
                        UiDesignSystem.dp(this@DailyReportActivity, 10)
                    )
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.WRAP_CONTENT
                    ).apply {
                        bottomMargin = UiDesignSystem.dp(this@DailyReportActivity, 8)
                    }
                }
                val numBadge = UiDesignSystem.pillText(
                    context = this,
                    label = "${idx + 1}",
                    bgColor = Color.parseColor("#133A3A"),
                    textColor = UiDesignSystem.ACCENT_EMERALD,
                    textSizeSp = 11.5f,
                    padH = 8,
                    padV = 3
                ).apply {
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                        ViewGroup.LayoutParams.WRAP_CONTENT
                    ).apply {
                        marginEnd = UiDesignSystem.dp(this@DailyReportActivity, 10)
                        topMargin = UiDesignSystem.dp(this@DailyReportActivity, 2)
                    }
                }
                val txt = bodyParagraph(item, UiDesignSystem.TEXT_PRIMARY, 13.5f).apply {
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                }
                row.addView(numBadge)
                row.addView(txt)
                card.addView(row)
            }
        }

        // 영양 및 회복 가이드 (하이라이트 박스)
        if (ai.nutritionPlan.isNotBlank() || data.proteinRangeText != null) {
            card.addView(UiDesignSystem.divider(this))
            val nutBox = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                background = UiDesignSystem.roundedBg(
                    Color.parseColor("#0F272B"),
                    14,
                    Color.parseColor("#1D4E4F"),
                    1,
                    this@DailyReportActivity
                )
                setPadding(
                    UiDesignSystem.dp(this@DailyReportActivity, 14),
                    UiDesignSystem.dp(this@DailyReportActivity, 12),
                    UiDesignSystem.dp(this@DailyReportActivity, 14),
                    UiDesignSystem.dp(this@DailyReportActivity, 12)
                )
            }
            nutBox.addView(TextView(this).apply {
                text = "영양 · 회복 가이드"
                setTextColor(UiDesignSystem.ACCENT_EMERALD)
                textSize = 13f
                typeface = Typeface.DEFAULT_BOLD
                setPadding(0, 0, 0, UiDesignSystem.dp(this@DailyReportActivity, 6))
            })
            if (data.proteinRangeText != null || data.calorieTargetText != null) {
                val badgeRow = LinearLayout(this).apply {
                    orientation = LinearLayout.HORIZONTAL
                    setPadding(0, 0, 0, UiDesignSystem.dp(this@DailyReportActivity, 8))
                }
                data.proteinRangeText?.let {
                    badgeRow.addView(UiDesignSystem.pillText(this, it, Color.parseColor("#164345"), UiDesignSystem.ACCENT_CYAN, 11.5f).apply {
                        layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                            marginEnd = UiDesignSystem.dp(this@DailyReportActivity, 6)
                        }
                    })
                }
                data.calorieTargetText?.let {
                    badgeRow.addView(UiDesignSystem.pillText(this, it, Color.parseColor("#164345"), UiDesignSystem.ACCENT_EMERALD, 11.5f))
                }
                nutBox.addView(badgeRow)
            }
            if (ai.nutritionPlan.isNotBlank()) {
                nutBox.addView(bodyParagraph(ai.nutritionPlan, UiDesignSystem.TEXT_PRIMARY, 13.5f))
            }
            card.addView(nutBox)
        }

        return card
    }

    private fun buildRecoveryCard(data: DailyReportRepository.DailyReportViewData): LinearLayout {
        val card = UiDesignSystem.cardContainer(this)
        val rec = data.recovery
        val r = data.readiness
        val badgeColor = when {
            r.score >= 85 -> UiDesignSystem.ACCENT_EMERALD
            r.score >= 70 -> UiDesignSystem.ACCENT_CYAN
            r.score >= 55 -> UiDesignSystem.ACCENT_AMBER
            else -> UiDesignSystem.ACCENT_CORAL
        }
        val badgeBg = when {
            r.score >= 85 -> Color.parseColor("#11342C")
            r.score >= 70 -> Color.parseColor("#11263B")
            r.score >= 55 -> Color.parseColor("#3B2B11")
            else -> Color.parseColor("#3B1520")
        }

        card.addView(
            UiDesignSystem.sectionHeaderRow(
                context = this,
                title = "😴 수면 · 회복 (Readiness)",
                badgeText = "${r.score}점 · ${r.gradeLabel}",
                badgeBg = badgeBg,
                badgeTextColor = badgeColor
            )
        )

        if (rec != null) {
            val grid = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply {
                    bottomMargin = UiDesignSystem.dp(this@DailyReportActivity, 10)
                }
            }
            val c1 = compactMetricCell("총 수면", rec.formattedDuration(), UiDesignSystem.ACCENT_CYAN)
            val c2 = compactMetricCell("깊은 수면", rec.deepSleepMinutes?.let { "${it}분" } ?: "--", UiDesignSystem.ACCENT_VIOLET)
            val c3 = compactMetricCell("수면 점수", rec.sleepScore?.let { "${it}점" } ?: "--", UiDesignSystem.ACCENT_EMERALD)
            val c4 = compactMetricCell("안정 심박", rec.restingHrBpm?.let { "${it}bpm" } ?: "--", UiDesignSystem.ACCENT_CORAL)
            listOf(c1, c2, c3, c4).forEachIndexed { idx, v ->
                v.layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                    if (idx < 3) marginEnd = UiDesignSystem.dp(this@DailyReportActivity, 6)
                }
                grid.addView(v)
            }
            card.addView(grid)
        }

        // 회복도 기반 오늘의 동적 강도 처방 박스
        val guideBox = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = UiDesignSystem.roundedBg(UiDesignSystem.BG_CARD_INNER, 12, null, 0, this@DailyReportActivity)
            setPadding(
                UiDesignSystem.dp(this@DailyReportActivity, 12),
                UiDesignSystem.dp(this@DailyReportActivity, 10),
                UiDesignSystem.dp(this@DailyReportActivity, 12),
                UiDesignSystem.dp(this@DailyReportActivity, 10)
            )
        }
        guideBox.addView(TextView(this).apply {
            text = r.reasonSummary
            setTextColor(badgeColor)
            textSize = 11.5f
            typeface = Typeface.DEFAULT_BOLD
            setPadding(0, 0, 0, UiDesignSystem.dp(this@DailyReportActivity, 4))
        })
        guideBox.addView(bodyParagraph(r.intensityGuidance, UiDesignSystem.TEXT_PRIMARY, 13f))
        card.addView(guideBox)

        val btnRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, UiDesignSystem.dp(this@DailyReportActivity, 10), 0, 0)
        }
        val hasSleepPerm = RecoveryProfileRepository.hasSleepPermission(this)
        val shBtn = UiDesignSystem.actionPillButton(
            context = this,
            label = if (hasSleepPerm) "🔄 삼성헬스 수면 동기화" else "⚡ 삼성헬스 자동연동 켜기",
            fillColor = UiDesignSystem.BG_CARD_INNER,
            textColor = UiDesignSystem.ACCENT_CYAN,
            strokeColor = Color.parseColor("#1E4B63"),
            textSizeSp = 12f,
            heightDp = 38
        ) {
            if (RecoveryProfileRepository.hasSleepPermission(this)) {
                triggerHealthConnectSleepSync()
            } else {
                healthPermLauncher.launch(
                    arrayOf(
                        "android.permission.health.READ_SLEEP",
                        "android.permission.health.READ_RESTING_HEART_RATE",
                        "android.permission.health.READ_WEIGHT",
                        "android.permission.health.READ_BODY_FAT",
                        "android.permission.health.READ_NUTRITION"
                    )
                )
            }
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1.35f).apply {
                marginEnd = UiDesignSystem.dp(this@DailyReportActivity, 8)
            }
        }
        val manualSleepBtn = UiDesignSystem.actionPillButton(
            context = this,
            label = "직접 입력",
            fillColor = UiDesignSystem.BG_CARD_INNER,
            textColor = UiDesignSystem.TEXT_SECONDARY,
            strokeColor = UiDesignSystem.STROKE_SUBTLE,
            textSizeSp = 12f,
            heightDp = 38
        ) { showManualSleepInputDialog() }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 0.75f)
        }
        btnRow.addView(shBtn)
        btnRow.addView(manualSleepBtn)
        card.addView(btnRow)
        return card
    }

    private fun triggerHealthConnectSleepSync() {
        showBanner("삼성헬스(Health Connect) 최근 7일 수면·안정심박 동기화 중...", UiDesignSystem.ACCENT_CYAN)
        RecoveryProfileRepository.syncRecentDaysFromHealthConnectAsync(this, daysBack = 7) { changedCount, latestDate ->
            runOnUiThread {
                val existing = RecoveryProfileRepository.getRecoveryForDate(this, selectedDate)
                    ?: latestDate?.let { RecoveryProfileRepository.getRecoveryForDate(this, it) }
                if (existing != null) {
                    showBanner(
                        "삼성헬스 수면 자동연동 완료: ${existing.shortSummary()} (${latestDate ?: selectedDate})",
                        UiDesignSystem.ACCENT_EMERALD
                    )
                    renderReportForCurrentDate()
                } else {
                    AlertDialog.Builder(this)
                        .setTitle("삼성헬스 → Health Connect 연동 확인")
                        .setMessage(
                            "FitMate의 Health Connect 권한은 켜졌지만, 아직 공유된 수면 기록이 없습니다.\n\n" +
                                "삼성 헬스 앱에서 [설정 → 헬스 커넥트 → 앱 권한 → Samsung Health]의 '수면' 쓰기를 켜두시면 이후 매일 자동으로 수면이 동기화됩니다.\n" +
                                "(또는 삼성 헬스 수면 화면을 열기만 해도 패시브 자동 수집됩니다.)"
                        )
                        .setPositiveButton("삼성 헬스 열기") { _, _ ->
                            val launch = packageManager.getLaunchIntentForPackage("com.sec.android.app.shealth")
                            if (launch != null) {
                                launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_REORDER_TO_FRONT)
                                startActivity(launch)
                            }
                        }
                        .setNegativeButton("닫기", null)
                        .show()
                }
            }
        }
    }

    private fun showManualSleepInputDialog() {
        val existing = RecoveryProfileRepository.getRecoveryForDate(this, selectedDate)
        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(48, 24, 48, 8)
        }
        fun numInput(hintText: String, prefill: String?): EditText = EditText(this).apply {
            hint = hintText
            inputType = InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_FLAG_DECIMAL
            if (!prefill.isNullOrBlank()) setText(prefill)
        }
        val hoursEt = numInput("총 수면 시간 (예: 7.5)", existing?.let { String.format(Locale.US, "%.1f", it.sleepMinutes / 60f) })
        val scoreEt = numInput("워치 수면 점수 (0~100, 선택)", existing?.sleepScore?.toString())
        val rhrEt = numInput("안정시 심박수 (bpm, 선택)", existing?.restingHrBpm?.toString())
        layout.addView(hoursEt)
        layout.addView(scoreEt)
        layout.addView(rhrEt)

        AlertDialog.Builder(this)
            .setTitle("수면 · 회복 수치 입력 ($selectedDate)")
            .setView(layout)
            .setPositiveButton("저장") { _, _ ->
                val hrs = hoursEt.text.toString().toFloatOrNull() ?: return@setPositiveButton
                val mins = (hrs * 60f).toInt()
                if (mins !in 60..960) return@setPositiveButton
                val snap = RecoveryProfileRepository.DailyRecoverySnapshot(
                    date = selectedDate,
                    updatedAt = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.KOREA).format(Date()),
                    source = "MANUAL",
                    sleepMinutes = mins,
                    sleepScore = scoreEt.text.toString().toIntOrNull()?.takeIf { it in 1..100 },
                    restingHrBpm = rhrEt.text.toString().toIntOrNull()?.takeIf { it in 35..120 }
                )
                RecoveryProfileRepository.saveIfChanged(this, snap, forceOverwrite = true)
                showBanner("수면·회복 저장 완료: ${snap.shortSummary()}", UiDesignSystem.ACCENT_CYAN)
                renderReportForCurrentDate()
            }
            .setNegativeButton("취소", null)
            .show()
    }

    private fun buildDietCard(data: DailyReportRepository.DailyReportViewData): LinearLayout {
        val card = UiDesignSystem.cardContainer(this)
        val diet = data.diet
        val badge = when {
            diet?.dietScore != null -> "식단 ${diet.dietScore}점"
            diet != null -> DietProfileRepository.sourceLabel(diet.source)
            else -> "필라이즈 대기"
        }
        card.addView(
            UiDesignSystem.sectionHeaderRow(
                context = this,
                title = "🥗 필라이즈 식단 · 영양",
                badgeText = badge,
                badgeBg = Color.parseColor("#11342C"),
                badgeTextColor = UiDesignSystem.ACCENT_EMERALD
            )
        )

        if (diet == null) {
            card.addView(
                bodyParagraph(
                    "필라이즈 앱에서 오늘 식단 화면을 열람하면 칼로리·탄/단/지가 자동으로 수집됩니다. 다음날 아침 브리핑 시 전날 운동과 자동 교차 분석됩니다.",
                    UiDesignSystem.TEXT_MUTED,
                    12.8f
                )
            )
        } else {
            val grid = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply {
                    bottomMargin = UiDesignSystem.dp(this@DailyReportActivity, 10)
                }
            }
            val c1 = compactMetricCell(
                "섭취 열량",
                "${String.format(Locale.US, "%,d", diet.totalKcal)}",
                UiDesignSystem.TEXT_PRIMARY
            )
            val c2 = compactMetricCell(
                "탄수화물",
                diet.carbsG?.let { "${it.toInt()}g" } ?: "--",
                UiDesignSystem.ACCENT_CYAN
            )
            val c3 = compactMetricCell(
                "단백질",
                diet.proteinG?.let { "${it.toInt()}g" } ?: "--",
                UiDesignSystem.ACCENT_EMERALD
            )
            val c4 = compactMetricCell(
                "지방",
                diet.fatG?.let { "${it.toInt()}g" } ?: "--",
                UiDesignSystem.ACCENT_AMBER
            )
            listOf(c1, c2, c3, c4).forEachIndexed { idx, v ->
                v.layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                    if (idx < 3) marginEnd = UiDesignSystem.dp(this@DailyReportActivity, 6)
                }
                grid.addView(v)
            }
            card.addView(grid)

            // 필라이즈 세부 영양·활동 칩 (목표열량·활동소모·당류·포화지방·나트륨)
            val microChips = mutableListOf<Triple<String, Int, Int>>()
            diet.targetKcal?.let {
                microChips.add(Triple("목표 ${String.format(Locale.US, "%,d", it)}kcal", UiDesignSystem.BG_CARD_INNER, UiDesignSystem.TEXT_SECONDARY))
            }
            diet.burnedKcal?.let {
                microChips.add(Triple("활동소모 ${String.format(Locale.US, "%,d", it)}kcal", Color.parseColor("#11263B"), UiDesignSystem.ACCENT_CYAN))
            }
            diet.sugarG?.let {
                microChips.add(Triple("당류 ${it.toInt()}g", UiDesignSystem.BG_CARD_INNER, UiDesignSystem.TEXT_SECONDARY))
            }
            diet.saturatedFatG?.let { sf ->
                val bg = if (sf >= 20f) Color.parseColor("#3B2B11") else UiDesignSystem.BG_CARD_INNER
                val fg = if (sf >= 20f) UiDesignSystem.ACCENT_AMBER else UiDesignSystem.TEXT_SECONDARY
                microChips.add(Triple("포화지방 ${sf.toInt()}g", bg, fg))
            }
            diet.sodiumMg?.let { na ->
                val bg = if (na >= 3000) Color.parseColor("#3B1520") else UiDesignSystem.BG_CARD_INNER
                val fg = if (na >= 3000) UiDesignSystem.ACCENT_CORAL else UiDesignSystem.TEXT_SECONDARY
                microChips.add(Triple("나트륨 ${String.format(Locale.US, "%,d", na)}mg", bg, fg))
            }
            if (microChips.isNotEmpty()) {
                val mRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
                microChips.forEachIndexed { idx, (label, bg, fg) ->
                    mRow.addView(
                        UiDesignSystem.pillText(this, label, bg, fg, 11.5f, 10, 5).apply {
                            layoutParams = LinearLayout.LayoutParams(
                                ViewGroup.LayoutParams.WRAP_CONTENT,
                                ViewGroup.LayoutParams.WRAP_CONTENT
                            ).apply {
                                if (idx < microChips.lastIndex) marginEnd = UiDesignSystem.dp(this@DailyReportActivity, 6)
                            }
                        }
                    )
                }
                val mScroll = HorizontalScrollView(this).apply {
                    isHorizontalScrollBarEnabled = false
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.WRAP_CONTENT
                    ).apply {
                        bottomMargin = UiDesignSystem.dp(this@DailyReportActivity, 8)
                    }
                    addView(mRow)
                }
                card.addView(mScroll)
            }

            if (diet.mealNotes.isNotEmpty()) {
                val chipRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
                diet.mealNotes.forEachIndexed { idx, note ->
                    chipRow.addView(
                        UiDesignSystem.pillText(this, note, UiDesignSystem.BG_CARD_INNER, UiDesignSystem.TEXT_SECONDARY, 11.5f, 10, 5).apply {
                            layoutParams = LinearLayout.LayoutParams(
                                ViewGroup.LayoutParams.WRAP_CONTENT,
                                ViewGroup.LayoutParams.WRAP_CONTENT
                            ).apply {
                                if (idx < diet.mealNotes.lastIndex) marginEnd = UiDesignSystem.dp(this@DailyReportActivity, 6)
                            }
                        }
                    )
                }
                val hScroll = HorizontalScrollView(this).apply {
                    isHorizontalScrollBarEnabled = false
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.WRAP_CONTENT
                    ).apply {
                        bottomMargin = UiDesignSystem.dp(this@DailyReportActivity, 8)
                    }
                    addView(chipRow)
                }
                card.addView(hScroll)
            }
        }

        // 빠른 식단 연동 버튼 2개 (필라이즈 열기 / 직접 보정)
        val btnRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, UiDesignSystem.dp(this@DailyReportActivity, 6), 0, 0)
        }
        val openPillyzeBtn = UiDesignSystem.actionPillButton(
            context = this,
            label = "⚡ 필라이즈 자동 수집",
            fillColor = UiDesignSystem.BG_CARD_INNER,
            textColor = UiDesignSystem.ACCENT_EMERALD,
            strokeColor = Color.parseColor("#1D4E4F"),
            textSizeSp = 12f,
            heightDp = 38
        ) { triggerPillyzeAutoScrape() }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1.3f).apply {
                marginEnd = UiDesignSystem.dp(this@DailyReportActivity, 8)
            }
        }
        val manualDietBtn = UiDesignSystem.actionPillButton(
            context = this,
            label = "직접 입력",
            fillColor = UiDesignSystem.BG_CARD_INNER,
            textColor = UiDesignSystem.TEXT_SECONDARY,
            strokeColor = UiDesignSystem.STROKE_SUBTLE,
            textSizeSp = 12f,
            heightDp = 38
        ) { showManualDietInputDialog() }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 0.8f)
        }
        btnRow.addView(openPillyzeBtn)
        btnRow.addView(manualDietBtn)
        card.addView(btnRow)

        return card
    }

    private fun triggerPillyzeAutoScrape() {
        val svc = FleekAccessibilityService.instance
        if (svc == null) {
            showBanner("접근성 서비스가 꺼져 있어 필라이즈 앱만 엽니다.", UiDesignSystem.ACCENT_AMBER)
            launchPillyzeApp()
            return
        }
        showBanner("⚡ 필라이즈 칼로리 · 탄/단/지 · 나트륨을 자동 수집하는 중...", UiDesignSystem.ACCENT_EMERALD)
        svc.scrapeTodayDietFromPillyze { resJson ->
            val obj = try { JSONObject(resJson) } catch (_: Exception) { JSONObject() }
            val status = obj.optString("status")
            val summary = obj.optString("summary")
            val dt = obj.optString("date", DailyReportRepository.todayDate())
            runOnUiThread {
                if (status == "OK") {
                    selectedDate = dt
                    showBanner("필라이즈 자동 수집 완료: $summary", UiDesignSystem.ACCENT_EMERALD)
                    renderReportForCurrentDate()
                } else {
                    showBanner("필라이즈 식단 화면을 한 번 열어 주세요 ($status)", UiDesignSystem.ACCENT_AMBER)
                }
            }
        }
    }

    private fun launchPillyzeApp() {
        val intent = packageManager.getLaunchIntentForPackage("com.pillyze.health")
        if (intent != null) {
            intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_REORDER_TO_FRONT)
            startActivity(intent)
        } else {
            showBanner("필라이즈 앱(com.pillyze.health)이 설치되어 있지 않습니다.", UiDesignSystem.ACCENT_AMBER)
        }
    }

    private fun showIntegrationHubDialog() {
        val cfg = MorningBriefingScheduler.getConfig(this)
        val items = arrayOf(
            "⏰ 다음날 아침 자동 브리핑 (${if (cfg.enabled) "매일 ${cfg.formattedTime()} ON" else "OFF"})",
            "🚀 지금 아침 브리핑 즉시 실행 (알림 + 리포트 데모)",
            "🥗 필라이즈 식단 관리 (앱 열기 / 직접 입력)",
            "📊 인바디 관리 (CSV 자동감시 · 불러오기 · 수동입력)"
        )
        AlertDialog.Builder(this)
            .setTitle("FitMate 에이전트 연동 · 브리핑")
            .setItems(items) { _, which ->
                when (which) {
                    0 -> showMorningBriefingSettingsDialog()
                    1 -> runMorningBriefingDemoNow()
                    2 -> showDietManageDialog()
                    3 -> showInBodyProfileDialog()
                }
            }
            .setNegativeButton("닫기", null)
            .show()
    }

    private fun showMorningBriefingSettingsDialog() {
        val cfg = MorningBriefingScheduler.getConfig(this)
        val items = arrayOf(
            if (cfg.enabled) "🔕 아침 자동 브리핑 끄기 (현재 매일 ${cfg.formattedTime()})" else "🔔 아침 자동 브리핑 켜기 (매일 ${cfg.formattedTime()})",
            "🕒 브리핑 시간 변경 (현재 ${cfg.formattedTime()})",
            "🚀 지금 아침 브리핑 즉시 테스트 (현재 화면 날짜로 알림 발송)"
        )
        AlertDialog.Builder(this)
            .setTitle("다음날 아침 자율 브리핑 에이전트")
            .setItems(items) { _, which ->
                when (which) {
                    0 -> {
                        val nextState = !cfg.enabled
                        MorningBriefingScheduler.updateConfig(this, nextState, cfg.hour, cfg.minute)
                        showBanner(
                            if (nextState) "매일 아침 ${cfg.formattedTime()} 자동 브리핑 예약됨" else "아침 자동 브리핑이 꺼졌습니다",
                            UiDesignSystem.ACCENT_CYAN
                        )
                    }
                    1 -> {
                        TimePickerDialog(
                            this,
                            { _, h, m ->
                                MorningBriefingScheduler.updateConfig(this, true, h, m)
                                val t = String.format(Locale.US, "%02d:%02d", h, m)
                                showBanner("매일 아침 $t 전날 운동·식단 자동 브리핑 예약 완료", UiDesignSystem.ACCENT_EMERALD)
                            },
                            cfg.hour,
                            cfg.minute,
                            true
                        ).show()
                    }
                    2 -> runMorningBriefingDemoNow()
                }
            }
            .setNegativeButton("닫기", null)
            .show()
    }

    private fun runMorningBriefingDemoNow() {
        showBanner("☀️ 자율 브리핑 에이전트가 운동·식단·인바디를 종합해 알림을 생성 중...", UiDesignSystem.ACCENT_VIOLET)
        MorningBriefingScheduler.runAutonomousBriefingAsync(
            context = this,
            targetDate = selectedDate,
            isManualDemo = true
        ) { ok, msg ->
            runOnUiThread {
                showBanner(msg, if (ok) UiDesignSystem.ACCENT_EMERALD else UiDesignSystem.ACCENT_AMBER)
                renderReportForCurrentDate()
            }
        }
    }

    private fun showDietManageDialog() {
        val items = arrayOf(
            "🥗 필라이즈 앱 열기 (식단 화면 열람 시 자동 수집)",
            "🔗 Health Connect 영양 데이터 권한 설정",
            "✏️ 식단 칼로리 · 탄/단/지 직접 입력"
        )
        AlertDialog.Builder(this)
            .setTitle("필라이즈 식단 연동 관리")
            .setItems(items) { _, which ->
                when (which) {
                    0 -> launchPillyzeApp()
                    1 -> {
                        try {
                            startActivity(InBodyProfileRepository.buildHealthConnectPermissionIntent(this))
                        } catch (_: Exception) {
                        }
                    }
                    2 -> showManualDietInputDialog()
                }
            }
            .setNegativeButton("닫기", null)
            .show()
    }

    private fun showManualDietInputDialog() {
        val existing = DietProfileRepository.getDietForDate(this, selectedDate)
        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(48, 24, 48, 8)
        }
        fun numInput(hintText: String, prefill: String?): EditText = EditText(this).apply {
            hint = hintText
            inputType = InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_FLAG_DECIMAL
            if (!prefill.isNullOrBlank()) setText(prefill)
        }
        val kcalEt = numInput("총 섭취 칼로리 (kcal, 필수)", existing?.totalKcal?.toString())
        val proteinEt = numInput("단백질 (g)", existing?.proteinG?.toInt()?.toString())
        val carbsEt = numInput("탄수화물 (g)", existing?.carbsG?.toInt()?.toString())
        val fatEt = numInput("지방 (g)", existing?.fatG?.toInt()?.toString())
        val scoreEt = numInput("필라이즈 식단 점수 (0~100, 선택)", existing?.dietScore?.toString())
        layout.addView(kcalEt)
        layout.addView(proteinEt)
        layout.addView(carbsEt)
        layout.addView(fatEt)
        layout.addView(scoreEt)

        AlertDialog.Builder(this)
            .setTitle("식단 수치 입력 ($selectedDate)")
            .setView(layout)
            .setPositiveButton("저장") { _, _ ->
                val kcal = kcalEt.text.toString().toFloatOrNull()?.toInt() ?: return@setPositiveButton
                if (kcal !in 50..7000) return@setPositiveButton
                val snap = DietProfileRepository.DailyDietSnapshot(
                    date = selectedDate,
                    updatedAt = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.KOREA).format(Date()),
                    source = "MANUAL",
                    totalKcal = kcal,
                    carbsG = carbsEt.text.toString().toFloatOrNull(),
                    proteinG = proteinEt.text.toString().toFloatOrNull(),
                    fatG = fatEt.text.toString().toFloatOrNull(),
                    dietScore = scoreEt.text.toString().toIntOrNull()?.takeIf { it in 0..100 },
                    mealNotes = existing?.mealNotes ?: emptyList()
                )
                DietProfileRepository.saveIfChanged(this, snap, forceOverwrite = true)
                DailyReportRepository.refreshAndSaveReport(
                    this,
                    selectedDate,
                    useLatestInBody = (selectedDate == DailyReportRepository.todayDate())
                )
                showBanner("식단 저장 완료: ${snap.shortSummary()}", UiDesignSystem.ACCENT_EMERALD)
                renderReportForCurrentDate()
            }
            .setNegativeButton("취소", null)
            .show()
    }

    private fun buildInBodyCard(data: DailyReportRepository.DailyReportViewData): LinearLayout {
        val card = UiDesignSystem.cardContainer(this)
        card.addView(
            UiDesignSystem.sectionHeaderRow(
                context = this,
                title = "📊 인바디 체성분",
                badgeText = data.goalModeTitle,
                badgeBg = Color.parseColor("#12313A"),
                badgeTextColor = UiDesignSystem.ACCENT_CYAN
            )
        )

        val ib = data.inbody
        if (ib == null) {
            card.addView(bodyParagraph("연동된 인바디 기록이 없습니다. 우측 상단 [인바디]에서 InBody 앱을 한 번 열면 측정 시마다 자동 최신화됩니다.", UiDesignSystem.TEXT_MUTED))
            return card
        }

        // 4열 체성분 지표 그리드
        val grid = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply {
                bottomMargin = UiDesignSystem.dp(this@DailyReportActivity, 10)
            }
        }
        val m1 = compactMetricCell("체중", "${fmt1(ib.weightKg)}kg", UiDesignSystem.TEXT_PRIMARY)
        val m2 = compactMetricCell("골격근량", ib.skeletalMuscleKg?.let { "${fmt1(it)}kg" } ?: "--", UiDesignSystem.ACCENT_CYAN)
        val m3 = compactMetricCell("체지방률", ib.bodyFatPercent?.let { "${fmt1(it)}%" } ?: "--", UiDesignSystem.ACCENT_AMBER)
        val m4 = compactMetricCell("기초대사", ib.bmrKcal?.let { "${String.format(Locale.US, "%,d", it)}" } ?: "--", UiDesignSystem.ACCENT_EMERALD)
        listOf(m1, m2, m3, m4).forEachIndexed { i, v ->
            v.layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                if (i < 3) marginEnd = UiDesignSystem.dp(this@DailyReportActivity, 6)
            }
            grid.addView(v)
        }
        card.addView(grid)

        // CSV 세부 지표(인바디 점수 · 내장지방 · 복부지방률 · 상하체 균형) 칩 스트립
        val detailChips = mutableListOf<Triple<String, Int, Int>>()
        ib.inbodyScore?.let {
            detailChips.add(Triple("인바디 ${it}점", Color.parseColor("#11342C"), UiDesignSystem.ACCENT_EMERALD))
        }
        ib.visceralFatLevel?.let { lv ->
            val bg = if (lv >= 10) Color.parseColor("#3B1520") else Color.parseColor("#1E293B")
            val fg = if (lv >= 10) UiDesignSystem.ACCENT_CORAL else UiDesignSystem.TEXT_SECONDARY
            detailChips.add(Triple("내장지방 Lv.$lv", bg, fg))
        }
        ib.whr?.let { whr ->
            val bg = if (whr >= 0.90f) Color.parseColor("#3B2B11") else Color.parseColor("#1E293B")
            val fg = if (whr >= 0.90f) UiDesignSystem.ACCENT_AMBER else UiDesignSystem.TEXT_SECONDARY
            detailChips.add(Triple("복부지방률 ${String.format(Locale.US, "%.2f", whr)}", bg, fg))
        }
        ib.upperLowerBalance?.let { code ->
            val label = "상·하체 ${InBodyProfileRepository.balanceCodeLabel(code)}"
            val bg = if (code > 0) Color.parseColor("#3B2B11") else Color.parseColor("#11342C")
            val fg = if (code > 0) UiDesignSystem.ACCENT_AMBER else UiDesignSystem.ACCENT_EMERALD
            detailChips.add(Triple(label, bg, fg))
        }
        if (detailChips.isNotEmpty()) {
            val chipRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
            detailChips.forEachIndexed { idx, (label, bg, fg) ->
                chipRow.addView(
                    UiDesignSystem.pillText(this, label, bg, fg, 11.5f, 10, 5).apply {
                        layoutParams = LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                            ViewGroup.LayoutParams.WRAP_CONTENT
                        ).apply {
                            if (idx < detailChips.lastIndex) marginEnd = UiDesignSystem.dp(this@DailyReportActivity, 6)
                        }
                    }
                )
            }
            val hScroll = HorizontalScrollView(this).apply {
                isHorizontalScrollBarEnabled = false
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply {
                    bottomMargin = UiDesignSystem.dp(this@DailyReportActivity, 10)
                }
                addView(chipRow)
            }
            card.addView(hScroll)
        }

        // 다회 측정 이력이 2회 이상이면 골격근량 vs 체지방률 장기 추세 그래프 렌더링
        if (data.inbodyHistory.size >= 2) {
            val chartBox = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                background = UiDesignSystem.roundedBg(UiDesignSystem.BG_CARD_INNER, 13, null, 0, this@DailyReportActivity)
                setPadding(
                    UiDesignSystem.dp(this@DailyReportActivity, 10),
                    UiDesignSystem.dp(this@DailyReportActivity, 10),
                    UiDesignSystem.dp(this@DailyReportActivity, 10),
                    UiDesignSystem.dp(this@DailyReportActivity, 6)
                )
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply {
                    bottomMargin = UiDesignSystem.dp(this@DailyReportActivity, 10)
                }
            }
            val chartView = InBodyTrendChartView(this).apply {
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    UiDesignSystem.dp(this@DailyReportActivity, 152)
                )
                setHistory(data.inbodyHistory)
            }
            chartBox.addView(chartView)
            card.addView(chartBox)
        }

        // 상대 스트렝스 하이라이트
        if (data.relativeStrengthBw != null && data.maxWeightExercise != null) {
            card.addView(TextView(this).apply {
                text = "💪 최고중량 ${data.maxWeightExercise} ${data.maxWeightKg.toInt()}kg · 체중의 ${String.format(Locale.US, "%.2f", data.relativeStrengthBw)}배"
                setTextColor(UiDesignSystem.ACCENT_CYAN)
                textSize = 12.5f
                typeface = Typeface.DEFAULT_BOLD
                background = UiDesignSystem.roundedBg(UiDesignSystem.BG_CARD_INNER, 10, null, 0, this@DailyReportActivity)
                setPadding(
                    UiDesignSystem.dp(this@DailyReportActivity, 12),
                    UiDesignSystem.dp(this@DailyReportActivity, 8),
                    UiDesignSystem.dp(this@DailyReportActivity, 12),
                    UiDesignSystem.dp(this@DailyReportActivity, 8)
                )
            })
        }

        // 직전 측정 대비 유의미한 변화량 (있을 때만 표시)
        data.inbodyDelta?.let { d ->
            val parts = mutableListOf("체중 ${fmtSigned(d.weightDiffKg)}kg")
            d.muscleDiffKg?.let { parts.add("골격근 ${fmtSigned(it)}kg") }
            d.fatPercentDiff?.let { parts.add("체지방률 ${fmtSigned(it)}%p") }
            card.addView(TextView(this).apply {
                text = "직전(${d.previousMeasuredAt}) 대비: ${parts.joinToString(" · ")}"
                setTextColor(UiDesignSystem.TEXT_SECONDARY)
                textSize = 12f
                setPadding(0, UiDesignSystem.dp(this@DailyReportActivity, 8), 0, 0)
            })
        }

        card.addView(TextView(this).apply {
            text = "자동 최신화: ${ib.measuredAt} (${InBodyProfileRepository.sourceLabel(ib.source)})"
            setTextColor(UiDesignSystem.TEXT_MUTED)
            textSize = 11.5f
            setPadding(0, UiDesignSystem.dp(this@DailyReportActivity, 8), 0, 0)
        })
        return card
    }

    private fun buildExercisesCard(data: DailyReportRepository.DailyReportViewData): LinearLayout {
        val card = UiDesignSystem.cardContainer(this)
        val badge = if (data.exercises.isNotEmpty()) "${data.exercises.size}종목 · ${data.totalSets}세트" else "기록 없음"
        card.addView(
            UiDesignSystem.sectionHeaderRow(
                context = this,
                title = "🏋️ 운동 기록 상세",
                badgeText = badge,
                badgeBg = UiDesignSystem.BG_CARD_INNER,
                badgeTextColor = UiDesignSystem.TEXT_SECONDARY
            )
        )

        if (data.exercises.isEmpty()) {
            card.addView(bodyParagraph("이 날짜에 저장된 Fleek 운동 기록이 없습니다. 상단 [플릭 기록 가져오기]를 눌러 오늘 루틴을 자동 수집할 수 있습니다.", UiDesignSystem.TEXT_MUTED))
            return card
        }

        for (ex in data.exercises) {
            val exBox = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                background = UiDesignSystem.roundedBg(UiDesignSystem.BG_CARD_INNER, 13, null, 0, this@DailyReportActivity)
                setPadding(
                    UiDesignSystem.dp(this@DailyReportActivity, 14),
                    UiDesignSystem.dp(this@DailyReportActivity, 12),
                    UiDesignSystem.dp(this@DailyReportActivity, 14),
                    UiDesignSystem.dp(this@DailyReportActivity, 12)
                )
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply {
                    bottomMargin = UiDesignSystem.dp(this@DailyReportActivity, 10)
                }
            }

            val topRow = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setPadding(0, 0, 0, UiDesignSystem.dp(this@DailyReportActivity, 8))
            }
            topRow.addView(TextView(this).apply {
                text = ex.title
                setTextColor(UiDesignSystem.TEXT_PRIMARY)
                textSize = 14.5f
                typeface = Typeface.DEFAULT_BOLD
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            })
            val volText = if (ex.totalVolumeKg > 0.0) {
                "${String.format(Locale.US, "%,d", ex.totalVolumeKg.toInt())} kg"
            } else {
                "맨몸 · ${ex.sets.size}세트"
            }
            topRow.addView(
                UiDesignSystem.pillText(
                    this,
                    volText,
                    Color.parseColor("#11263B"),
                    UiDesignSystem.ACCENT_CYAN,
                    11.5f,
                    9,
                    4
                )
            )
            exBox.addView(topRow)

            // 세트별 칩을 가로 스크롤 행으로 깔끔하게 배치
            val chipRow = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }
            for (s in ex.sets) {
                val isWarmup = (s.setNo == 0)
                val label = when {
                    s.weightKg <= 0.0 -> "${if (isWarmup) "W " else "${s.setNo}세트 "}${s.reps}회"
                    isWarmup -> "W ${s.weightKg.toInt()}kg×${s.reps}"
                    else -> "${s.weightKg.toInt()}kg×${s.reps}"
                }
                val bg = if (isWarmup) Color.parseColor("#3B2A12") else Color.parseColor("#0F172A")
                val fg = if (isWarmup) UiDesignSystem.ACCENT_AMBER else UiDesignSystem.TEXT_SECONDARY
                chipRow.addView(
                    UiDesignSystem.pillText(this, label, bg, fg, 12f, 10, 5).apply {
                        layoutParams = LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                            ViewGroup.LayoutParams.WRAP_CONTENT
                        ).apply {
                            marginEnd = UiDesignSystem.dp(this@DailyReportActivity, 6)
                        }
                    }
                )
            }
            val hScroll = HorizontalScrollView(this).apply {
                isHorizontalScrollBarEnabled = false
                addView(chipRow)
            }
            exBox.addView(hScroll)
            card.addView(exBox)
        }

        return card
    }

    private fun buildSensorAndSoapCard(data: DailyReportRepository.DailyReportViewData): LinearLayout {
        val card = UiDesignSystem.cardContainer(this)
        val badge = data.sensorSummary?.let { "${it.measuredSets}세트 계측" } ?: "SOAP 기록"
        card.addView(
            UiDesignSystem.sectionHeaderRow(
                context = this,
                title = "🎯 FitMate 자세 · 생체신호",
                badgeText = badge,
                badgeBg = UiDesignSystem.BG_CARD_INNER,
                badgeTextColor = UiDesignSystem.ACCENT_EMERALD
            )
        )

        data.sensorSummary?.let { s ->
            val grid = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply {
                    bottomMargin = UiDesignSystem.dp(this@DailyReportActivity, 10)
                }
            }
            val c1 = compactMetricCell("VBT 저하", String.format(Locale.US, "%.1f%%", s.avgVbtDropPct), UiDesignSystem.ACCENT_CYAN)
            val c2 = compactMetricCell("근떨림(TR)", String.format(Locale.US, "%.2fx", s.avgTremorRatio), UiDesignSystem.ACCENT_AMBER)
            val c3 = compactMetricCell("관절 이탈", String.format(Locale.US, "%.1f%%", s.avgValgusPct), UiDesignSystem.ACCENT_EMERALD)
            listOf(c1, c2, c3).forEachIndexed { idx, v ->
                v.layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                    if (idx < 2) marginEnd = UiDesignSystem.dp(this@DailyReportActivity, 6)
                }
                grid.addView(v)
            }
            card.addView(grid)

            val pillRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
            pillRow.addView(UiDesignSystem.pillText(this, "증량 ${s.overloadCount}", Color.parseColor("#11342C"), UiDesignSystem.ACCENT_EMERALD, 11.5f).apply {
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    marginEnd = UiDesignSystem.dp(this@DailyReportActivity, 6)
                }
            })
            pillRow.addView(UiDesignSystem.pillText(this, "감량 ${s.deloadCount}", Color.parseColor("#3B2B11"), UiDesignSystem.ACCENT_AMBER, 11.5f).apply {
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    marginEnd = UiDesignSystem.dp(this@DailyReportActivity, 6)
                }
            })
            pillRow.addView(UiDesignSystem.pillText(this, "부상경고 ${s.injuryCount}", Color.parseColor("#3B1520"), UiDesignSystem.ACCENT_CORAL, 11.5f))
            card.addView(pillRow)
        }

        if (data.soapText.isNotBlank()) {
            card.addView(UiDesignSystem.divider(this))
            card.addView(TextView(this).apply {
                text = "최근 정형외과 SOAP 요약"
                setTextColor(UiDesignSystem.TEXT_MUTED)
                textSize = 12f
                typeface = Typeface.DEFAULT_BOLD
                setPadding(0, 0, 0, UiDesignSystem.dp(this@DailyReportActivity, 6))
            })
            val cleanedSoap = data.soapText
                .lines()
                .map { it.trim() }
                .filter { it.isNotBlank() && !it.startsWith("# [FitMate") }
                .joinToString("\n") { line ->
                    when {
                        line.startsWith("## O") -> "▸ 객관적 계측 (Objective)"
                        line.startsWith("## A") -> "▸ 임상 평가 (Assessment)"
                        line.startsWith("## P") -> "▸ 차세트 처방 (Plan)"
                        line.startsWith("- ") -> "  · ${line.removePrefix("- ")}"
                        else -> line
                    }
                }
            card.addView(bodyParagraph(cleanedSoap, UiDesignSystem.TEXT_SECONDARY, 12.5f))
        }

        return card
    }

    private fun subSectionBlock(title: String, body: String, accentColor: Int): LinearLayout {
        return LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(TextView(this@DailyReportActivity).apply {
                text = title
                setTextColor(accentColor)
                textSize = 12.5f
                typeface = Typeface.DEFAULT_BOLD
                setPadding(0, 0, 0, UiDesignSystem.dp(this@DailyReportActivity, 5))
            })
            addView(bodyParagraph(body, UiDesignSystem.TEXT_PRIMARY, 13.8f))
        }
    }

    private fun bodyParagraph(textStr: String, color: Int, sizeSp: Float = 13.5f): TextView {
        return TextView(this).apply {
            text = textStr
            setTextColor(color)
            textSize = sizeSp
            setLineSpacing(0f, 1.48f)
        }
    }

    private fun compactMetricCell(label: String, value: String, valueColor: Int): LinearLayout {
        return LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            background = UiDesignSystem.roundedBg(UiDesignSystem.BG_CARD_INNER, 11, null, 0, this@DailyReportActivity)
            setPadding(
                UiDesignSystem.dp(this@DailyReportActivity, 6),
                UiDesignSystem.dp(this@DailyReportActivity, 9),
                UiDesignSystem.dp(this@DailyReportActivity, 6),
                UiDesignSystem.dp(this@DailyReportActivity, 9)
            )
            addView(TextView(this@DailyReportActivity).apply {
                text = label
                setTextColor(UiDesignSystem.TEXT_MUTED)
                textSize = 10.5f
            })
            addView(TextView(this@DailyReportActivity).apply {
                text = value
                setTextColor(valueColor)
                textSize = 14f
                typeface = Typeface.DEFAULT_BOLD
                setPadding(0, UiDesignSystem.dp(this@DailyReportActivity, 3), 0, 0)
            })
        }
    }

    private fun triggerFleekScrape() {
        val svc = FleekAccessibilityService.instance
        if (svc == null) {
            showBanner("Fleek 접근성 서비스를 먼저 켜주세요 (메인 화면 우측 상단 ⚙ 설정)", UiDesignSystem.ACCENT_AMBER)
            return
        }
        showBanner("플릭 오늘 전체 종목을 자동으로 수집하는 중...", UiDesignSystem.ACCENT_CYAN)
        svc.scrapeAllTodayExercisesFromFleek { resultJson ->
            val obj = try { JSONObject(resultJson) } catch (_: Exception) { JSONObject() }
            val cnt = obj.optInt("exercises_collected", 0)
            val sets = obj.optInt("total_sets", 0)
            val today = DailyReportRepository.todayDate()
            DailyReportRepository.refreshAndSaveReport(this, today, useLatestInBody = true)
            runOnUiThread {
                selectedDate = today
                showBanner("플릭 수집 완료: ${cnt}종목 · ${sets}세트 반영됨", UiDesignSystem.ACCENT_EMERALD)
                renderReportForCurrentDate()
            }
        }
    }

    private fun triggerGeminiDeepReport() {
        val apiKey = BuildConfig.GEMINI_API_KEY.trim()
        if (apiKey.isEmpty()) {
            showBanner("내장 Gemini API 키가 설정되지 않아 기본 분석으로 갱신합니다.", UiDesignSystem.ACCENT_AMBER)
            DailyReportRepository.refreshAndSaveReport(this, selectedDate, useLatestInBody = (selectedDate == DailyReportRepository.todayDate()))
            renderReportForCurrentDate()
            return
        }
        showBanner("✨ Gemini AI가 인바디 · 운동볼륨 · 7일 추세를 분석 중입니다...", UiDesignSystem.ACCENT_VIOLET)
        CoroutineScope(Dispatchers.IO).launch {
            val payload = DailyReportRepository.buildGeminiPayloadForDate(this@DailyReportActivity, selectedDate)
            val res = GeminiReportClient.generateStructuredDailyReport(apiKey, payload)
            if (res.success && res.formattedSection.isNotBlank()) {
                DailyReportRepository.refreshAndSaveReport(
                    context = this@DailyReportActivity,
                    date = selectedDate,
                    gemmaNarrative = res.formattedSection,
                    aiEngineTag = "GEMINI_CLOUD:${res.modelUsed}",
                    aiStructuredJson = res.rawJson,
                    useLatestInBody = (selectedDate == DailyReportRepository.todayDate())
                )
                runOnUiThread {
                    showBanner("✨ AI 심층 리포트 생성 및 저장 완료 (${res.modelUsed})", UiDesignSystem.ACCENT_EMERALD)
                    renderReportForCurrentDate()
                }
            } else {
                val err = res.errorMessage ?: "네트워크 오류"
                DailyReportRepository.refreshAndSaveReport(
                    this@DailyReportActivity,
                    selectedDate,
                    useLatestInBody = (selectedDate == DailyReportRepository.todayDate())
                )
                runOnUiThread {
                    showBanner("AI 호출 실패($err) — 기본 분석 유지", UiDesignSystem.ACCENT_AMBER)
                    renderReportForCurrentDate()
                }
            }
        }
    }

    private fun showReportDatePickerDialog() {
        val saved = DailyReportRepository.listSavedReports(this)
        val items = mutableListOf<String>()
        for (s in saved) {
            val volLabel = if (s.totalVolumeKg > 0.0) "${String.format(Locale.US, "%,d", s.totalVolumeKg.toInt())}kg" else "볼륨없음"
            val scoreLabel = s.aiScore?.let { " · AI ${it}점" } ?: ""
            items.add("${formatKoreanDate(s.date)}  (${s.exerciseCount}종목 · $volLabel$scoreLabel)")
        }
        items.add("📅 달력에서 원하는 날짜 선택...")

        AlertDialog.Builder(this)
            .setTitle("리포트 기록함 (${saved.size}일 저장됨)")
            .setItems(items.toTypedArray()) { _, which ->
                if (which < saved.size) {
                    selectedDate = saved[which].date
                    bannerView.visibility = View.GONE
                    renderReportForCurrentDate()
                } else {
                    openCalendarDatePicker()
                }
            }
            .setNegativeButton("닫기", null)
            .show()
    }

    private fun openCalendarDatePicker() {
        val cal = Calendar.getInstance()
        val parts = selectedDate.split("-")
        if (parts.size == 3) {
            val y = parts[0].toIntOrNull()
            val m = parts[1].toIntOrNull()
            val d = parts[2].toIntOrNull()
            if (y != null && m != null && d != null) cal.set(y, m - 1, d)
        }
        DatePickerDialog(
            this,
            { _, year, month, dayOfMonth ->
                selectedDate = String.format(Locale.US, "%04d-%02d-%02d", year, month + 1, dayOfMonth)
                bannerView.visibility = View.GONE
                renderReportForCurrentDate()
            },
            cal.get(Calendar.YEAR),
            cal.get(Calendar.MONTH),
            cal.get(Calendar.DAY_OF_MONTH)
        ).show()
    }

    private fun showInBodyProfileDialog() {
        val history = InBodyProfileRepository.getHistory(this)
        val allFilesGranted = InBodyProfileRepository.hasAllFilesAccess(this)
        val menuItems = arrayOf(
            "⚡ Download 폴더 CSV 자동 감시 (${if (allFilesGranted) "활성됨 · 지금 즉시 스캔" else "1회 권한 켜기"})",
            "📂 인바디 CSV 파일 직접 선택해 불러오기",
            "📱 InBody 앱 열기 (신규 측정 열람 시 자동 최신화)",
            "🔗 Health Connect 자동동기화 권한 설정",
            "✏️ 인바디 수치 직접 입력 / 보정"
        )

        AlertDialog.Builder(this)
            .setTitle("인바디 관리 (${history.size}회 이력 보유)")
            .setItems(menuItems) { _, which ->
                when (which) {
                    0 -> {
                        if (allFilesGranted) {
                            showBanner("Download 폴더의 최신 InBody-*.csv를 스캔하는 중...", UiDesignSystem.ACCENT_CYAN)
                            InBodyProfileRepository.autoScanDownloadsForInBodyCsvAsync(this, forceRescan = true) { res ->
                                runOnUiThread {
                                    if (res != null && res.importedCount > 0) {
                                        DailyReportRepository.refreshAndSaveReport(
                                            this,
                                            selectedDate,
                                            useLatestInBody = (selectedDate == DailyReportRepository.todayDate())
                                        )
                                        showBanner(
                                            "Download 인바디 CSV 자동 반영 완료 (${res.importedCount}회 · 누적 ${res.totalHistoryCount}회)",
                                            UiDesignSystem.ACCENT_EMERALD
                                        )
                                        renderReportForCurrentDate()
                                    } else {
                                        showBanner("Download 폴더에서 InBody-*.csv 파일을 찾지 못했습니다.", UiDesignSystem.ACCENT_AMBER)
                                    }
                                }
                            }
                        } else {
                            startActivity(InBodyProfileRepository.buildAllFilesAccessIntent(this))
                        }
                    }
                    1 -> csvPickerLauncher.launch(arrayOf("text/*", "application/csv", "application/octet-stream", "*/*"))
                    2 -> {
                        val launch = packageManager.getLaunchIntentForPackage("com.inbody2014.inbody")
                            ?: packageManager.getLaunchIntentForPackage("com.sec.android.app.shealth")
                        if (launch != null) {
                            launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_REORDER_TO_FRONT)
                            startActivity(launch)
                        }
                    }
                    3 -> {
                        try {
                            startActivity(InBodyProfileRepository.buildHealthConnectPermissionIntent(this))
                        } catch (_: Exception) {
                        }
                    }
                    4 -> showManualInBodyInputDialog()
                }
            }
            .setNegativeButton("닫기", null)
            .show()
    }

    private fun importSelectedInBodyCsv(uri: Uri) {
        showBanner("인바디 CSV 전체 측정 이력을 분석하는 중...", UiDesignSystem.ACCENT_CYAN)
        CoroutineScope(Dispatchers.IO).launch {
            val bytes = try {
                contentResolver.openInputStream(uri)?.use { it.readBytes() }
            } catch (_: Exception) {
                null
            }
            if (bytes == null) {
                runOnUiThread {
                    showBanner("CSV 파일을 읽지 못했습니다. 다시 선택해 주세요.", UiDesignSystem.ACCENT_CORAL)
                }
                return@launch
            }
            val result = InBodyProfileRepository.importFromInBodyCsv(this@DailyReportActivity, bytes)
            DailyReportRepository.refreshAndSaveReport(
                this@DailyReportActivity,
                selectedDate,
                useLatestInBody = (selectedDate == DailyReportRepository.todayDate())
            )
            runOnUiThread {
                if (result.importedCount > 0) {
                    showBanner(
                        "인바디 CSV ${result.importedCount}회 이력 일괄 반영 완료! (누적 ${result.totalHistoryCount}회)",
                        UiDesignSystem.ACCENT_EMERALD
                    )
                    renderReportForCurrentDate()
                } else {
                    showBanner(result.errorMessage ?: "CSV 파싱 실패", UiDesignSystem.ACCENT_CORAL)
                }
            }
        }
    }

    private fun showManualInBodyInputDialog() {
        val latest = InBodyProfileRepository.getLatest(this)
        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(48, 24, 48, 8)
        }
        fun numInput(hintText: String, prefill: String?): EditText = EditText(this).apply {
            hint = hintText
            inputType = InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_FLAG_DECIMAL
            if (!prefill.isNullOrBlank()) setText(prefill)
        }
        val wEt = numInput("체중 (kg, 필수)", latest?.weightKg?.toString())
        val smmEt = numInput("골격근량 (kg)", latest?.skeletalMuscleKg?.toString())
        val pbfEt = numInput("체지방률 (%)", latest?.bodyFatPercent?.toString())
        val bmrEt = numInput("기초대사량 (kcal)", latest?.bmrKcal?.toString())
        layout.addView(wEt)
        layout.addView(smmEt)
        layout.addView(pbfEt)
        layout.addView(bmrEt)

        AlertDialog.Builder(this)
            .setTitle("인바디 수치 직접 입력")
            .setView(layout)
            .setPositiveButton("저장") { _, _ ->
                val w = wEt.text.toString().toFloatOrNull() ?: return@setPositiveButton
                if (w !in 30f..200f) return@setPositiveButton
                val smm = smmEt.text.toString().toFloatOrNull()
                val pbf = pbfEt.text.toString().toFloatOrNull()
                val bmr = bmrEt.text.toString().toIntOrNull()
                val snap = InBodyProfileRepository.InBodySnapshot(
                    measuredAt = DailyReportRepository.todayDate(),
                    updatedAt = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.KOREA).format(Date()),
                    source = "MANUAL",
                    weightKg = w,
                    skeletalMuscleKg = smm,
                    bodyFatKg = pbf?.let { w * it / 100f },
                    bodyFatPercent = pbf,
                    bmrKcal = bmr
                )
                InBodyProfileRepository.saveIfChanged(this, snap, forceRecord = true)
                DailyReportRepository.refreshAndSaveReport(this, selectedDate, useLatestInBody = true)
                showBanner("인바디 수치 저장 완료", UiDesignSystem.ACCENT_EMERALD)
                renderReportForCurrentDate()
            }
            .setNegativeButton("취소", null)
            .show()
    }

    private fun formatKoreanDate(iso: String): String {
        val parts = iso.split("-")
        return if (parts.size == 3) "${parts[0]}.${parts[1]}.${parts[2]}" else iso
    }

    private fun fmt1(v: Float): String = String.format(Locale.US, "%.1f", v)
    private fun fmtSigned(v: Float): String = if (v >= 0f) "+${fmt1(v)}" else fmt1(v)
}

package com.fitmate.mobile

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Typeface
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.Gravity
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import java.util.Locale

/**
 * 직전 운동 세트의 관절 오버레이 리플레이 + 세트별 AI 조언 확인 화면.
 * - 1.0x 정속 / 0.5x 슬로우모션, 관절 스켈레톤 ON/OFF, SeekBar 프레임 탐색, 위험구간 즉시 점프 지원
 */
class SetReplayActivity : AppCompatActivity() {

    private var replay: SetReplayRecorder.SavedSetReplay? = null
    private lateinit var frameImageView: ImageView
    private lateinit var skeletonOverlay: PoseOverlayView
    private lateinit var seekBar: SeekBar
    private lateinit var timeLabel: TextView
    private lateinit var playPauseBtn: TextView
    private lateinit var speedBtn: TextView
    private lateinit var skeletonTogglePill: TextView

    private val handler = Handler(Looper.getMainLooper())
    private var currentIndex = 0
    private var isPlaying = true
    private var isSlowMotion = false
    private var showSkeleton = true
    private var lastBitmap: Bitmap? = null

    private val playTick = object : Runnable {
        override fun run() {
            val r = replay ?: return
            if (!isPlaying || r.frames.isEmpty()) return
            renderFrame(currentIndex)
            val nextIndex = (currentIndex + 1) % r.frames.size
            val delayMs = if (nextIndex > currentIndex) {
                val rawGap = (r.frames[nextIndex].timeMs - r.frames[currentIndex].timeMs).coerceIn(60L, 250L)
                if (isSlowMotion) rawGap * 2L else rawGap
            } else {
                500L
            }
            currentIndex = nextIndex
            handler.postDelayed(this, delayMs)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = UiDesignSystem.BG_CANVAS
        window.navigationBarColor = UiDesignSystem.BG_CANVAS

        replay = SetReplayRecorder.loadSavedReplay(this)
        buildLayout()

        if (replay != null) {
            renderFrame(0)
            handler.postDelayed(playTick, 120L)
        }
    }

    private fun buildLayout() {
        val r = replay
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(UiDesignSystem.BG_CANVAS)
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT
            )
        }

        // 상단 헤더
        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(
                UiDesignSystem.dp(this@SetReplayActivity, 16),
                UiDesignSystem.dp(this@SetReplayActivity, 14),
                UiDesignSystem.dp(this@SetReplayActivity, 16),
                UiDesignSystem.dp(this@SetReplayActivity, 10)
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
                UiDesignSystem.dp(this@SetReplayActivity, 44),
                UiDesignSystem.dp(this@SetReplayActivity, 40)
            )
        }

        val titleCol = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginStart = UiDesignSystem.dp(this@SetReplayActivity, 12)
                marginEnd = UiDesignSystem.dp(this@SetReplayActivity, 8)
            }
            addView(TextView(this@SetReplayActivity).apply {
                text = if (r != null) "🎬 ${r.exerciseName} 리플레이" else "🎬 직전 세트 리플레이"
                setTextColor(UiDesignSystem.TEXT_PRIMARY)
                textSize = 15.5f
                typeface = Typeface.DEFAULT_BOLD
            })
            addView(TextView(this@SetReplayActivity).apply {
                text = if (r != null) {
                    "${fmtWeight(r.weightKg)}kg × ${r.completedReps}회 · ${r.recordedAt.takeLast(8)}"
                } else {
                    "카메라가 켜진 상태에서 세트를 완료하면 자동 저장됩니다"
                }
                setTextColor(UiDesignSystem.TEXT_MUTED)
                textSize = 11.5f
            })
        }

        skeletonTogglePill = UiDesignSystem.actionPillButton(
            context = this,
            label = "관절 ON",
            fillColor = Color.parseColor("#11263B"),
            textColor = UiDesignSystem.ACCENT_CYAN,
            strokeColor = UiDesignSystem.ACCENT_CYAN,
            textSizeSp = 11.5f,
            heightDp = 36
        ) {
            showSkeleton = !showSkeleton
            skeletonOverlay.showSkeleton = showSkeleton
            skeletonOverlay.postInvalidate()
            skeletonTogglePill.text = if (showSkeleton) "관절 ON" else "관절 OFF"
            skeletonTogglePill.setTextColor(if (showSkeleton) UiDesignSystem.ACCENT_CYAN else UiDesignSystem.TEXT_MUTED)
        }

        header.addView(backBtn)
        header.addView(titleCol)
        header.addView(skeletonTogglePill)
        root.addView(header)

        if (r == null) {
            val emptyBox = UiDesignSystem.cardContainer(this).apply {
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply {
                    marginStart = UiDesignSystem.dp(this@SetReplayActivity, 16)
                    marginEnd = UiDesignSystem.dp(this@SetReplayActivity, 16)
                    topMargin = UiDesignSystem.dp(this@SetReplayActivity, 24)
                }
            }
            emptyBox.addView(TextView(this).apply {
                text = "저장된 직전 세트 영상이 아직 없습니다.\n카메라를 켠 상태로 [▶ 세트 시작] → 운동 수행 → [■ 세트 종료]를 진행하면 관절 스켈레톤과 AI 조언이 함께 자동 기록됩니다."
                setTextColor(UiDesignSystem.TEXT_SECONDARY)
                textSize = 14f
                setLineSpacing(0f, 1.5f)
            })
            root.addView(emptyBox)
            setContentView(root)
            return
        }

        // 리플레이 영상 + 33관절 스켈레톤 오버레이 뷰어
        val playerFrame = FrameLayout(this).apply {
            setBackgroundColor(Color.BLACK)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1.15f)
        }
        frameImageView = ImageView(this).apply {
            scaleType = ImageView.ScaleType.FIT_CENTER
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
        }
        skeletonOverlay = PoseOverlayView(this).apply {
            useFitCenterMapping = true
            topHudOffsetDp = 12
            showFeedbackBanner = true
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
        }
        playerFrame.addView(frameImageView)
        playerFrame.addView(skeletonOverlay)
        root.addView(playerFrame)

        // 하단 컨트롤 + AI 조언 카드 영역
        val bottomScroll = ScrollView(this).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 0.85f)
            isVerticalScrollBarEnabled = false
        }
        val bottomCol = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(
                UiDesignSystem.dp(this@SetReplayActivity, 16),
                UiDesignSystem.dp(this@SetReplayActivity, 12),
                UiDesignSystem.dp(this@SetReplayActivity, 16),
                UiDesignSystem.dp(this@SetReplayActivity, 20)
            )
        }

        // 재생 컨트롤 카드
        val ctrlCard = UiDesignSystem.cardContainer(this, padH = 14, padV = 12)
        val seekRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, 0, 0, UiDesignSystem.dp(this@SetReplayActivity, 8))
        }
        seekBar = SeekBar(this).apply {
            max = (r.frames.size - 1).coerceAtLeast(1)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(sb: SeekBar?, progress: Int, fromUser: Boolean) {
                    if (fromUser) {
                        currentIndex = progress.coerceIn(0, r.frames.lastIndex)
                        renderFrame(currentIndex)
                    }
                }
                override fun onStartTrackingTouch(sb: SeekBar?) {
                    isPlaying = false
                    updatePlayButtonLabel()
                }
                override fun onStopTrackingTouch(sb: SeekBar?) {}
            })
        }
        timeLabel = TextView(this).apply {
            text = "0.0s / ${String.format(Locale.US, "%.1fs", r.frames.last().timeMs / 1000f)}"
            setTextColor(UiDesignSystem.TEXT_MUTED)
            textSize = 11.5f
            setPadding(UiDesignSystem.dp(this@SetReplayActivity, 8), 0, 0, 0)
        }
        seekRow.addView(seekBar)
        seekRow.addView(timeLabel)
        ctrlCard.addView(seekRow)

        val btnRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        playPauseBtn = UiDesignSystem.actionPillButton(
            context = this,
            label = "⏸ 일시정지",
            fillColor = UiDesignSystem.ACCENT_INDIGO,
            textColor = Color.WHITE,
            strokeColor = UiDesignSystem.ACCENT_VIOLET,
            textSizeSp = 12.5f,
            heightDp = 40
        ) {
            isPlaying = !isPlaying
            updatePlayButtonLabel()
            if (isPlaying) {
                handler.removeCallbacks(playTick)
                handler.post(playTick)
            }
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = UiDesignSystem.dp(this@SetReplayActivity, 6)
            }
        }

        speedBtn = UiDesignSystem.actionPillButton(
            context = this,
            label = "1.0x 정속",
            fillColor = UiDesignSystem.BG_CARD_INNER,
            textColor = UiDesignSystem.ACCENT_CYAN,
            strokeColor = UiDesignSystem.STROKE_SUBTLE,
            textSizeSp = 12.5f,
            heightDp = 40
        ) {
            isSlowMotion = !isSlowMotion
            speedBtn.text = if (isSlowMotion) "0.5x 슬로우" else "1.0x 정속"
            speedBtn.setTextColor(if (isSlowMotion) UiDesignSystem.ACCENT_AMBER else UiDesignSystem.ACCENT_CYAN)
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = UiDesignSystem.dp(this@SetReplayActivity, 6)
            }
        }

        val firstRiskIdx = r.frames.indexOfFirst { it.severity >= 1 }
        val jumpRiskBtn = UiDesignSystem.actionPillButton(
            context = this,
            label = if (firstRiskIdx >= 0) "⚠ 주의구간" else "✓ 안정 폼",
            fillColor = if (firstRiskIdx >= 0) Color.parseColor("#3B2B11") else Color.parseColor("#11342C"),
            textColor = if (firstRiskIdx >= 0) UiDesignSystem.ACCENT_AMBER else UiDesignSystem.ACCENT_EMERALD,
            strokeColor = null,
            textSizeSp = 12f,
            heightDp = 40
        ) {
            if (firstRiskIdx >= 0) {
                isPlaying = false
                updatePlayButtonLabel()
                currentIndex = firstRiskIdx
                renderFrame(currentIndex)
            }
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 0.9f)
        }

        btnRow.addView(playPauseBtn)
        btnRow.addView(speedBtn)
        btnRow.addView(jumpRiskBtn)
        ctrlCard.addView(btnRow)
        bottomCol.addView(ctrlCard)

        // 세트 AI 코칭 조언 카드
        val adviceCard = UiDesignSystem.cardContainer(
            context = this,
            fillColor = Color.parseColor("#131C33"),
            strokeColor = UiDesignSystem.STROKE_AI
        )
        val (badgeLabel, badgeBg, badgeFg) = when (r.stateClass) {
            "AUTONOMOUS_OVERLOAD" -> Triple("증량 추천", Color.parseColor("#11342C"), UiDesignSystem.ACCENT_EMERALD)
            "AUTONOMOUS_DELOAD" -> Triple("근피로 감량", Color.parseColor("#3B2B11"), UiDesignSystem.ACCENT_AMBER)
            "INJURY_STOP" -> Triple("부상 경고", Color.parseColor("#3B1520"), UiDesignSystem.ACCENT_CORAL)
            else -> Triple("안정 유지", Color.parseColor("#11263B"), UiDesignSystem.ACCENT_CYAN)
        }
        adviceCard.addView(
            UiDesignSystem.sectionHeaderRow(this, "✨ 이 세트 AI 자세 · 피로 조언", badgeLabel, badgeBg, badgeFg)
        )

        val metricRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply {
                bottomMargin = UiDesignSystem.dp(this@SetReplayActivity, 10)
            }
        }
        fun cell(label: String, v: String, c: Int): LinearLayout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            background = UiDesignSystem.roundedBg(UiDesignSystem.BG_CARD_INNER, 10, null, 0, this@SetReplayActivity)
            setPadding(8, 12, 8, 12)
            addView(TextView(this@SetReplayActivity).apply { text = label; setTextColor(UiDesignSystem.TEXT_MUTED); textSize = 10.5f })
            addView(TextView(this@SetReplayActivity).apply { text = v; setTextColor(c); textSize = 14f; typeface = Typeface.DEFAULT_BOLD })
        }
        val m1 = cell("VBT 저하", String.format(Locale.US, "%.1f%%", r.vbtDropPct), UiDesignSystem.ACCENT_CYAN)
        val m2 = cell("최대 근떨림", String.format(Locale.US, "%.2fx", r.peakTremorRatio), UiDesignSystem.ACCENT_AMBER)
        val m3 = cell("관절 이탈", String.format(Locale.US, "%.1f%%", r.valgusViolationPct), UiDesignSystem.ACCENT_EMERALD)
        listOf(m1, m2, m3).forEachIndexed { idx, v ->
            v.layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                if (idx < 2) marginEnd = UiDesignSystem.dp(this@SetReplayActivity, 6)
            }
            metricRow.addView(v)
        }
        adviceCard.addView(metricRow)

        adviceCard.addView(TextView(this).apply {
            text = r.coachingAdvice.ifBlank { "세트 분석 조언이 기록되었습니다." }
            setTextColor(UiDesignSystem.TEXT_PRIMARY)
            textSize = 13.5f
            setLineSpacing(0f, 1.48f)
            setPadding(0, 0, 0, UiDesignSystem.dp(this@SetReplayActivity, 10))
        })

        adviceCard.addView(TextView(this).apply {
            text = "▶ 차세트 처방: ${fmtWeight(r.nextWeightKg)}kg × ${r.nextReps}회 (권장 휴식 ${r.nextRestSec}초)"
            setTextColor(UiDesignSystem.ACCENT_CYAN)
            textSize = 12.5f
            typeface = Typeface.DEFAULT_BOLD
            background = UiDesignSystem.roundedBg(UiDesignSystem.BG_CARD_INNER, 10, null, 0, this@SetReplayActivity)
            setPadding(
                UiDesignSystem.dp(this@SetReplayActivity, 12),
                UiDesignSystem.dp(this@SetReplayActivity, 8),
                UiDesignSystem.dp(this@SetReplayActivity, 12),
                UiDesignSystem.dp(this@SetReplayActivity, 8)
            )
        })

        bottomCol.addView(adviceCard)
        bottomScroll.addView(bottomCol)
        root.addView(bottomScroll)
        setContentView(root)
    }

    private fun updatePlayButtonLabel() {
        playPauseBtn.text = if (isPlaying) "⏸ 일시정지" else "▶ 재생"
    }

    private fun renderFrame(index: Int) {
        val r = replay ?: return
        val frame = r.frames.getOrNull(index) ?: return
        val bmp = BitmapFactory.decodeFile(frame.imageFile.absolutePath)
        if (bmp != null) {
            frameImageView.setImageBitmap(bmp)
            lastBitmap?.recycle()
            lastBitmap = bmp
        }
        skeletonOverlay.showSkeleton = showSkeleton
        skeletonOverlay.updatePose(
            normalizedJoints = frame.joints,
            srcWidth = frame.srcWidth,
            srcHeight = frame.srcHeight,
            feedback = frame.feedback,
            detailAngles = frame.detail,
            severity = frame.severity
        )
        seekBar.progress = index
        val totalSec = r.frames.last().timeMs / 1000f
        val curSec = frame.timeMs / 1000f
        timeLabel.text = String.format(Locale.US, "%.1fs / %.1fs", curSec, totalSec)
    }

    private fun fmtWeight(w: Float): String {
        return if (w % 1.0f == 0.0f) w.toInt().toString() else String.format(Locale.US, "%.1f", w)
    }

    override fun onDestroy() {
        handler.removeCallbacks(playTick)
        lastBitmap?.recycle()
        lastBitmap = null
        super.onDestroy()
    }
}

package com.fitmate.mobile

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Typeface
import android.os.Bundle
import android.provider.Settings
import android.speech.tts.TextToSpeech
import android.text.InputType
import android.text.TextUtils
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.google.android.gms.wearable.MessageClient
import com.google.android.gms.wearable.MessageEvent
import com.google.android.gms.wearable.Wearable
import com.google.mediapipe.framework.image.BitmapExtractor
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarkerResult
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors

/**
 * Galaxy S24+ 100% 온디바이스 메인 코칭 액티비티:
 * - CameraX 30fps 프리뷰 + MediaPipe PoseLandmarker(assets/pose_landmarker_lite.task) 3D 관절 추론
 * - Galaxy Watch 7 Wearable MessageClient 50Hz IMU·심박수·손목 2회 털기 실시간 수신
 * - Fast/Slow Path 이원화 오케스트레이터 + 한국어 TTS + Watch 강제 햅틱 송신 + 폰 내부 영구 DB/SOAP 저장
 */
class MainActivity : AppCompatActivity(), MessageClient.OnMessageReceivedListener, TextToSpeech.OnInitListener {

    private lateinit var previewView: PreviewView
    private lateinit var poseOverlayView: PoseOverlayView
    private lateinit var cameraOffPlaceholder: LinearLayout
    private lateinit var exerciseBadge: TextView
    private lateinit var cameraPowerPill: TextView
    private lateinit var cameraFlipPill: TextView
    private lateinit var hudRepsValue: TextView
    private lateinit var hudValgusValue: TextView
    private lateinit var hudTremorValue: TextView
    private lateinit var hudHrValue: TextView
    private lateinit var statusText: TextView
    private lateinit var replayShortcutBtn: TextView
    private lateinit var weightInput: EditText
    private lateinit var repsInput: EditText
    private lateinit var primarySetBtn: TextView

    companion object {
        const val EXTRA_WATCH_CONTROL_EVENT = "extra_watch_control_event"
        const val EXTRA_WATCH_NODE_ID = "extra_watch_node_id"

        @Volatile
        var activeInstance: MainActivity? = null
            private set
    }

    private val cameraExecutor = Executors.newSingleThreadExecutor()
    private val engine = OnDeviceSignalAndPoseEngine()
    private var gemmaAgent: OnDeviceGemmaAgent? = null
    private var poseLandmarker: PoseLandmarker? = null
    private var activeCameraProvider: ProcessCameraProvider? = null
    private var tts: TextToSpeech? = null
    private var ttsReady = false
    @Volatile private var isCameraEnabled = true
    @Volatile private var isFrontCamera = true
    @Volatile private var setStartedAtMs = 0L

    @Volatile private var watchNodeId: String? = null
    @Volatile private var latestCompletedReps = 0
    @Volatile private var latestTremorRatio = 1.0f
    @Volatile private var latestWristBendDeg = 0.0f
    @Volatile private var latestHeartRateBpm = 0
    @Volatile private var latestWatchRiskClassId = 0
    @Volatile private var setActive = false
    @Volatile private var valgusViolationFrames = 0
    @Volatile private var totalPoseFrames = 0
    @Volatile private var peakTremorInSet = 1.0f
    @Volatile private var latestVbtDropRate = 0.0f
    @Volatile private var lastInjuryAlertMs = 0L
    @Volatile private var lastWatchControlEventKey = ""
    @Volatile private var lastWatchControlEventMs = 0L

    private lateinit var orchestrator: FastSlowPathOrchestrator

    private val cameraPermLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { granted ->
        if (granted[Manifest.permission.CAMERA] == true) {
            startCameraAndPose()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        val prefs = getSharedPreferences("fitmate_prefs", MODE_PRIVATE)
        tts = TextToSpeech(this, this)
        gemmaAgent = OnDeviceGemmaAgent(this)

        orchestrator = FastSlowPathOrchestrator(
            onFastPathHapticAlert = { durationMs, msg ->
                val now = System.currentTimeMillis()
                // 세트 중 반복 경고로 집중이 깨지지 않도록 12초 최소 간격 보장
                if (now - lastInjuryAlertMs >= 12_000L) {
                    lastInjuryAlertMs = now
                    sendWatchHaptic("HAPTIC_LONG_WARNING", durationMs)
                    speakKorean(msg)
                }
            },
            onRestTimerUpdate = { restSec, bpm ->
                runOnUiThread {
                    statusText.text = "휴식 타이머 ${restSec}s 가동 (추천 ${bpm} BPM)"
                }
            },
            onDeviceGemmaAgent = gemmaAgent
        )

        buildLayout(
            initWeight = prefs.getFloat("target_weight_kg", 80.0f),
            initReps = prefs.getInt("target_reps", 10)
        )

        initPoseLandmarker()
        discoverWatchNode()
        activeInstance = this
        Wearable.getMessageClient(this).addListener(this)
        handleIncomingWatchIntent(intent)

        // 기존 Fleek·FitMate 기록을 날짜별 영구 리포트 DB로 마이그레이션하고 다음날 아침 브리핑 에이전트를 예약
        MorningBriefingScheduler.scheduleNext(this)
        CoroutineScope(Dispatchers.IO).launch {
            DailyReportRepository.bootstrapMigration(this@MainActivity)
        }
        InBodyProfileRepository.syncFromHealthConnectAsync(this) { changed, snap ->
            if (changed && snap != null) {
                DailyReportRepository.refreshAndSaveReport(this, DailyReportRepository.todayDate(), useLatestInBody = true)
                runOnUiThread {
                    statusText.text = "Health Connect 인바디 자동 최신화: ${snap.shortSummary()}"
                }
            }
        }

        val requiredPerms = mutableListOf(Manifest.permission.CAMERA, Manifest.permission.BLUETOOTH_CONNECT)
        if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.TIRAMISU) {
            requiredPerms.add(Manifest.permission.POST_NOTIFICATIONS)
        }
        val missingPerms = requiredPerms.filter {
            ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED
        }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            previewView.post { startCameraAndPose() }
            if (missingPerms.isNotEmpty()) {
                cameraPermLauncher.launch(missingPerms.toTypedArray())
            }
        } else {
            cameraPermLauncher.launch(requiredPerms.toTypedArray())
        }
    }

    private fun buildLayout(initWeight: Float, initReps: Int) {
        window.statusBarColor = UiDesignSystem.BG_CANVAS
        window.navigationBarColor = UiDesignSystem.BG_CANVAS

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(UiDesignSystem.BG_CANVAS)
        }

        // 1. 풀블리드 카메라 + 실시간 33관절 스켈레톤 + 반투명 HUD 오버레이 (화면의 약 66%)
        val cameraContainer = FrameLayout(this).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f)
            setBackgroundColor(Color.BLACK)
        }
        previewView = PreviewView(this).apply {
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
        }
        poseOverlayView = PoseOverlayView(this).apply {
            topHudOffsetDp = 62
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
        }
        cameraOffPlaceholder = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            setBackgroundColor(Color.parseColor("#0C1222"))
            visibility = View.GONE
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
            addView(TextView(this@MainActivity).apply {
                text = "📷 카메라 꺼짐"
                setTextColor(UiDesignSystem.TEXT_PRIMARY)
                textSize = 18f
                typeface = Typeface.DEFAULT_BOLD
                gravity = Gravity.CENTER
            })
            addView(TextView(this@MainActivity).apply {
                text = "갤럭시 워치7 50Hz IMU 단독 코칭 모드 활성 중\n(배터리 절약 · 주변 프라이버시 보호)"
                setTextColor(UiDesignSystem.TEXT_MUTED)
                textSize = 12.5f
                gravity = Gravity.CENTER
                setLineSpacing(0f, 1.4f)
                setPadding(0, UiDesignSystem.dp(this@MainActivity, 8), 0, UiDesignSystem.dp(this@MainActivity, 18))
            })
            addView(
                UiDesignSystem.actionPillButton(
                    context = this@MainActivity,
                    label = "카메라 켜기",
                    fillColor = Color.parseColor("#11263B"),
                    textColor = UiDesignSystem.ACCENT_CYAN,
                    strokeColor = UiDesignSystem.ACCENT_CYAN,
                    textSizeSp = 13f,
                    heightDp = 40
                ) { setCameraEnabled(true) }.apply {
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                        ViewGroup.LayoutParams.WRAP_CONTENT
                    )
                }
            )
        }
        cameraContainer.addView(previewView)
        cameraContainer.addView(poseOverlayView)
        cameraContainer.addView(cameraOffPlaceholder)

        val currentEx = getSharedPreferences("fitmate_prefs", MODE_PRIVATE).getString("current_exercise", "squat") ?: "squat"

        // 상단 플로팅 HUD: 좌측 종목 배지(말줄임 처리) / 우측 카메라 ON·OFF · 전후면 · 코치 · 설정
        val topHud = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(
                UiDesignSystem.dp(this@MainActivity, 12),
                UiDesignSystem.dp(this@MainActivity, 12),
                UiDesignSystem.dp(this@MainActivity, 12),
                UiDesignSystem.dp(this@MainActivity, 8)
            )
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.TOP
            )
        }

        exerciseBadge = UiDesignSystem.pillText(
            context = this,
            label = "● $currentEx",
            bgColor = UiDesignSystem.BG_OVERLAY_HUD,
            textColor = UiDesignSystem.ACCENT_CYAN,
            textSizeSp = 12.5f,
            padH = 11,
            padV = 7
        ).apply {
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = UiDesignSystem.dp(this@MainActivity, 6)
            }
        }

        cameraPowerPill = UiDesignSystem.pillText(
            context = this,
            label = "📷 ON",
            bgColor = UiDesignSystem.BG_OVERLAY_HUD,
            textColor = UiDesignSystem.ACCENT_EMERALD,
            textSizeSp = 11.5f,
            padH = 10,
            padV = 7
        ).apply {
            isClickable = true
            setOnClickListener { setCameraEnabled(!isCameraEnabled) }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply {
                marginEnd = UiDesignSystem.dp(this@MainActivity, 5)
            }
        }

        cameraFlipPill = UiDesignSystem.pillText(
            context = this,
            label = "전면",
            bgColor = UiDesignSystem.BG_OVERLAY_HUD,
            textColor = UiDesignSystem.TEXT_PRIMARY,
            textSizeSp = 11.5f,
            padH = 10,
            padV = 7
        ).apply {
            isClickable = true
            setOnClickListener {
                isFrontCamera = !isFrontCamera
                text = if (isFrontCamera) "전면" else "후면"
                statusText.text = if (isFrontCamera) "전면 카메라로 전환했습니다" else "후면 카메라로 전환했습니다"
                if (isCameraEnabled) startCameraAndPose()
            }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply {
                marginEnd = UiDesignSystem.dp(this@MainActivity, 5)
            }
        }

        val coachPill = UiDesignSystem.pillText(
            context = this,
            label = "💬",
            bgColor = UiDesignSystem.BG_OVERLAY_HUD,
            textColor = UiDesignSystem.ACCENT_CYAN,
            textSizeSp = 12.5f,
            padH = 10,
            padV = 6
        ).apply {
            isClickable = true
            setOnClickListener {
                startActivity(Intent(this@MainActivity, CoachChatActivity::class.java))
            }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply {
                marginEnd = UiDesignSystem.dp(this@MainActivity, 5)
            }
        }

        val settingsPill = UiDesignSystem.pillText(
            context = this,
            label = "⚙",
            bgColor = UiDesignSystem.BG_OVERLAY_HUD,
            textColor = UiDesignSystem.TEXT_SECONDARY,
            textSizeSp = 13f,
            padH = 10,
            padV = 6
        ).apply {
            isClickable = true
            setOnClickListener { showQuickSettingsDialog() }
        }

        topHud.addView(exerciseBadge)
        topHud.addView(cameraPowerPill)
        topHud.addView(cameraFlipPill)
        topHud.addView(coachPill)
        topHud.addView(settingsPill)
        cameraContainer.addView(topHud)

        // 하단 반투명 4-KPI 생체신호 스트립 (가독성 높은 카드형 HUD)
        val bottomHud = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            background = UiDesignSystem.roundedBg(
                UiDesignSystem.BG_OVERLAY_HUD,
                16,
                Color.parseColor("#334155"),
                1,
                this@MainActivity
            )
            setPadding(
                UiDesignSystem.dp(this@MainActivity, 10),
                UiDesignSystem.dp(this@MainActivity, 10),
                UiDesignSystem.dp(this@MainActivity, 10),
                UiDesignSystem.dp(this@MainActivity, 10)
            )
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.BOTTOM
            ).apply {
                marginStart = UiDesignSystem.dp(this@MainActivity, 14)
                marginEnd = UiDesignSystem.dp(this@MainActivity, 14)
                bottomMargin = UiDesignSystem.dp(this@MainActivity, 12)
            }
        }

        fun makeHudCell(label: String, initVal: String, color: Int): Pair<LinearLayout, TextView> {
            val valTv = TextView(this).apply {
                text = initVal
                setTextColor(color)
                textSize = 15.5f
                typeface = Typeface.DEFAULT_BOLD
                gravity = Gravity.CENTER
            }
            val col = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER_HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                addView(TextView(this@MainActivity).apply {
                    text = label
                    setTextColor(UiDesignSystem.TEXT_MUTED)
                    textSize = 10.5f
                    gravity = Gravity.CENTER
                })
                addView(valTv)
            }
            return col to valTv
        }

        val (c1, v1) = makeHudCell("횟수", "0회", UiDesignSystem.TEXT_PRIMARY)
        val (c2, v2) = makeHudCell("관절이탈", "0.0°", UiDesignSystem.ACCENT_EMERALD)
        val (c3, v3) = makeHudCell("근떨림", "1.00x", UiDesignSystem.ACCENT_CYAN)
        val (c4, v4) = makeHudCell("심박수", "--", UiDesignSystem.ACCENT_CORAL)
        hudRepsValue = v1
        hudValgusValue = v2
        hudTremorValue = v3
        hudHrValue = v4
        bottomHud.addView(c1)
        bottomHud.addView(c2)
        bottomHud.addView(c3)
        bottomHud.addView(c4)
        cameraContainer.addView(bottomHud)

        // 2. 하단 깔끔한 컨트롤 데크 (상태 안내 + 중량/목표횟수 카드 + 핵심 2버튼)
        val controlDeck = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(UiDesignSystem.BG_CANVAS)
            setPadding(
                UiDesignSystem.dp(this@MainActivity, 16),
                UiDesignSystem.dp(this@MainActivity, 12),
                UiDesignSystem.dp(this@MainActivity, 16),
                UiDesignSystem.dp(this@MainActivity, 18)
            )
        }

        val statusRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(
                UiDesignSystem.dp(this@MainActivity, 2),
                0,
                UiDesignSystem.dp(this@MainActivity, 2),
                UiDesignSystem.dp(this@MainActivity, 10)
            )
        }
        statusText = TextView(this).apply {
            text = "손목 2회 털기 또는 아래 [세트 시작]으로 운동을 시작하세요"
            setTextColor(UiDesignSystem.TEXT_MUTED)
            textSize = 12f
            maxLines = 2
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = UiDesignSystem.dp(this@MainActivity, 6)
            }
        }
        replayShortcutBtn = UiDesignSystem.pillText(
            context = this,
            label = "🎬 직전 세트 복기",
            bgColor = Color.parseColor("#1D2A4A"),
            textColor = UiDesignSystem.ACCENT_CYAN,
            textSizeSp = 11.5f,
            padH = 10,
            padV = 6
        ).apply {
            isClickable = true
            visibility = if (SetReplayRecorder.hasSavedReplay(this@MainActivity)) View.VISIBLE else View.GONE
            setOnClickListener {
                startActivity(Intent(this@MainActivity, SetReplayActivity::class.java))
            }
        }
        statusRow.addView(statusText)
        statusRow.addView(replayShortcutBtn)

        val inputRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply {
                bottomMargin = UiDesignSystem.dp(this@MainActivity, 12)
            }
        }

        fun makeNumericCard(title: String, initValue: String, isDecimal: Boolean): Pair<LinearLayout, EditText> {
            val et = EditText(this).apply {
                setText(initValue)
                setTextColor(UiDesignSystem.TEXT_PRIMARY)
                textSize = 19f
                typeface = Typeface.DEFAULT_BOLD
                gravity = Gravity.CENTER
                background = null
                inputType = if (isDecimal) {
                    InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_FLAG_DECIMAL
                } else {
                    InputType.TYPE_CLASS_NUMBER
                }
                setPadding(0, UiDesignSystem.dp(this@MainActivity, 2), 0, 0)
            }
            val box = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER_HORIZONTAL
                background = UiDesignSystem.roundedBg(
                    UiDesignSystem.BG_CARD,
                    14,
                    UiDesignSystem.STROKE_SUBTLE,
                    1,
                    this@MainActivity
                )
                setPadding(
                    UiDesignSystem.dp(this@MainActivity, 12),
                    UiDesignSystem.dp(this@MainActivity, 10),
                    UiDesignSystem.dp(this@MainActivity, 12),
                    UiDesignSystem.dp(this@MainActivity, 10)
                )
                addView(TextView(this@MainActivity).apply {
                    text = title
                    setTextColor(UiDesignSystem.TEXT_MUTED)
                    textSize = 11f
                })
                addView(et)
            }
            return box to et
        }

        val (wCard, wEt) = makeNumericCard("중량 (kg)", fmtWeight(initWeight), true)
        val (rCard, rEt) = makeNumericCard("목표 횟수", initReps.toString(), false)
        weightInput = wEt
        repsInput = rEt
        wCard.layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
            marginEnd = UiDesignSystem.dp(this@MainActivity, 10)
        }
        rCard.layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        inputRow.addView(wCard)
        inputRow.addView(rCard)

        val primaryRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        primarySetBtn = UiDesignSystem.actionPillButton(
            context = this,
            label = "▶ 세트 시작",
            fillColor = Color.parseColor("#0891B2"),
            textColor = Color.WHITE,
            strokeColor = UiDesignSystem.ACCENT_CYAN,
            textSizeSp = 15f,
            heightDp = 52
        ) {
            if (!setActive) startSet() else finishSetAndRunSlowPath()
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1.35f).apply {
                marginEnd = UiDesignSystem.dp(this@MainActivity, 10)
            }
        }

        val reportBtn = UiDesignSystem.actionPillButton(
            context = this,
            label = "📊 리포트",
            fillColor = UiDesignSystem.BG_CARD,
            textColor = UiDesignSystem.TEXT_PRIMARY,
            strokeColor = UiDesignSystem.STROKE_AI,
            textSizeSp = 15f,
            heightDp = 52
        ) { openDailyReportScreen() }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }

        primaryRow.addView(primarySetBtn)
        primaryRow.addView(reportBtn)

        controlDeck.addView(statusRow)
        controlDeck.addView(inputRow)
        controlDeck.addView(primaryRow)

        root.addView(cameraContainer)
        root.addView(controlDeck)
        setContentView(root)
    }

    private fun fmtWeight(w: Float): String {
        return if (w % 1.0f == 0.0f) w.toInt().toString() else String.format(Locale.US, "%.1f", w)
    }

    private fun updateSetActiveVisualState() {
        val ex = getSharedPreferences("fitmate_prefs", MODE_PRIVATE).getString("current_exercise", "squat") ?: "squat"
        if (setActive) {
            exerciseBadge.text = "● 운동 중 · $ex"
            exerciseBadge.setTextColor(UiDesignSystem.ACCENT_CORAL)
            primarySetBtn.text = "■ 세트 종료"
            primarySetBtn.background = UiDesignSystem.roundedBg(
                Color.parseColor("#E11D48"),
                14,
                UiDesignSystem.ACCENT_CORAL,
                1,
                this
            )
        } else {
            exerciseBadge.text = "● $ex"
            exerciseBadge.setTextColor(UiDesignSystem.ACCENT_CYAN)
            primarySetBtn.text = "▶ 세트 시작"
            primarySetBtn.background = UiDesignSystem.roundedBg(
                Color.parseColor("#0891B2"),
                14,
                UiDesignSystem.ACCENT_CYAN,
                1,
                this
            )
        }
    }

    private fun initPoseLandmarker() {
        val baseOptions = BaseOptions.builder()
            .setModelAssetPath("pose_landmarker_lite.task")
            .build()
        val options = PoseLandmarker.PoseLandmarkerOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(RunningMode.LIVE_STREAM)
            .setResultListener(this::onPoseResult)
            .build()
        poseLandmarker = PoseLandmarker.createFromOptions(this, options)
    }

    private fun setCameraEnabled(enabled: Boolean) {
        isCameraEnabled = enabled
        cameraPowerPill.text = if (enabled) "📷 ON" else "📷 OFF"
        cameraPowerPill.setTextColor(if (enabled) UiDesignSystem.ACCENT_EMERALD else UiDesignSystem.ACCENT_CORAL)
        cameraFlipPill.visibility = if (enabled) View.VISIBLE else View.GONE

        if (enabled) {
            cameraOffPlaceholder.visibility = View.GONE
            previewView.visibility = View.VISIBLE
            poseOverlayView.visibility = View.VISIBLE
            statusText.text = "카메라 켜짐 · 실시간 33관절 자세 분석 활성"
            startCameraAndPose()
        } else {
            try {
                activeCameraProvider?.unbindAll()
            } catch (_: Exception) {
            }
            previewView.visibility = View.GONE
            poseOverlayView.visibility = View.GONE
            cameraOffPlaceholder.visibility = View.VISIBLE
            statusText.text = "카메라 꺼짐 · 워치7 단독 IMU 코칭 모드"
        }
    }

    private fun startCameraAndPose() {
        if (!isCameraEnabled) return
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            try {
                val provider = future.get()
                activeCameraProvider = provider
                if (!isCameraEnabled) {
                    provider.unbindAll()
                    return@addListener
                }
                val preview = Preview.Builder().build().also {
                    it.setSurfaceProvider(previewView.surfaceProvider)
                }
                val analysis = ImageAnalysis.Builder()
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()
                analysis.setAnalyzer(cameraExecutor) { imageProxy ->
                    processCameraFrame(imageProxy)
                }
                val selector = if (isFrontCamera) {
                    CameraSelector.DEFAULT_FRONT_CAMERA
                } else {
                    CameraSelector.DEFAULT_BACK_CAMERA
                }
                provider.unbindAll()
                provider.bindToLifecycle(this, selector, preview, analysis)
            } catch (e: Exception) {
                runOnUiThread {
                    statusText.text = "카메라 시작 실패: ${e.message}"
                }
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun processCameraFrame(imageProxy: ImageProxy) {
        try {
            // 기기·카메라별 rowStride 패딩 차이를 안전하게 정규화하기 위해 CameraX 내장 toBitmap() 사용
            val rawBitmap = imageProxy.toBitmap()
            val matrix = Matrix().apply {
                postRotate(imageProxy.imageInfo.rotationDegrees.toFloat())
                if (isFrontCamera) {
                    postScale(-1f, 1f)
                }
            }
            val upright = Bitmap.createBitmap(rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height, matrix, true)
            if (upright !== rawBitmap) {
                rawBitmap.recycle()
            }
            val mpImage = BitmapImageBuilder(upright).build()
            poseLandmarker?.detectAsync(mpImage, System.currentTimeMillis())
        } catch (_: Exception) {
            // 단일 프레임 디코딩 예외가 전체 카메라 파이프라인을 중단시키지 않도록 방어
        } finally {
            imageProxy.close()
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleIncomingWatchIntent(intent)
    }

    private fun handleIncomingWatchIntent(intent: Intent?) {
        val ev = intent?.getStringExtra(EXTRA_WATCH_CONTROL_EVENT) ?: return
        val nodeId = intent.getStringExtra(EXTRA_WATCH_NODE_ID).orEmpty()
        intent.removeExtra(EXTRA_WATCH_CONTROL_EVENT)
        handleWatchControlEvent(ev, nodeId)
    }

    /**
     * WearableListenerService와 Activity MessageClient 양쪽에서 동일 이벤트가 도착해도
     * 1.2초 중복 차단 가드로 정확히 1회만 세트 시작/종료를 실행한다.
     */
    fun handleWatchControlEvent(ev: String, sourceNodeId: String = "") {
        if (sourceNodeId.isNotBlank()) {
            watchNodeId = sourceNodeId
        }
        val now = System.currentTimeMillis()
        synchronized(this) {
            if (ev == lastWatchControlEventKey && now - lastWatchControlEventMs < 1200L) {
                return
            }
            lastWatchControlEventKey = ev
            lastWatchControlEventMs = now
        }
        android.util.Log.i("WatchSync", "Phone applying watch control event=$ev setActive=$setActive")
        runOnUiThread {
            when (ev) {
                "SET_START", "DOUBLE_SHAKE_START" -> {
                    if (!setActive) startSet(notifyWatch = false)
                }
                "SET_STOP" -> {
                    if (setActive) finishSetAndRunSlowPath(notifyWatch = false)
                }
                else -> {
                    if (!setActive) {
                        startSet(notifyWatch = false)
                    } else if (System.currentTimeMillis() - setStartedAtMs > 3000L) {
                        finishSetAndRunSlowPath(notifyWatch = false)
                    }
                }
            }
        }
    }

    override fun onResume() {
        super.onResume()
        activeInstance = this
        Wearable.getMessageClient(this).addListener(this)
        // Fleek에서 패시브로 읽어 온 현재 종목·중량·횟수를 FitMate UI에 자동 동기화
        if (!setActive) {
            val prefs = getSharedPreferences("fitmate_prefs", MODE_PRIVATE)
            val ex = prefs.getString("current_exercise", "squat") ?: "squat"
            val w = prefs.getFloat("target_weight_kg", 80.0f)
            val r = prefs.getInt("target_reps", 10)
            weightInput.setText(fmtWeight(w))
            repsInput.setText(r.toString())
            updateSetActiveVisualState()
            replayShortcutBtn.visibility = if (SetReplayRecorder.hasSavedReplay(this)) View.VISIBLE else View.GONE
            statusText.text = "플릭 연동: $ex (${fmtWeight(w)}kg × ${r}회)"
        }
        // 사용자가 InBody 앱/Samsung Health/필라이즈에서 새 데이터를 확인하고 돌아온 경우 자동 갱신 배너 표시
        InBodyProfileRepository.consumeLastSyncBanner(this)?.let { banner ->
            statusText.text = banner
        }
        DietProfileRepository.consumeLastSyncBanner(this)?.let { banner ->
            statusText.text = banner
        }
        DietProfileRepository.syncNutritionFromHealthConnectAsync(this, DailyReportRepository.todayDate()) { changed, diet ->
            if (changed && diet != null) {
                DailyReportRepository.refreshAndSaveReport(this, DailyReportRepository.todayDate(), useLatestInBody = true)
                runOnUiThread {
                    statusText.text = "식단 자동 동기화: ${diet.shortSummary()}"
                }
            }
        }
        RecoveryProfileRepository.consumeLastSyncBanner(this)?.let { banner ->
            statusText.text = banner
        }
        RecoveryProfileRepository.syncRecoveryFromHealthConnectAsync(this, DailyReportRepository.todayDate()) { changed, rec ->
            if (changed && rec != null) {
                runOnUiThread {
                    statusText.text = "수면·회복 자동 동기화: ${rec.shortSummary()}"
                }
            }
        }
        InBodyProfileRepository.syncFromHealthConnectAsync(this) { changed, snap ->
            if (changed && snap != null) {
                DailyReportRepository.refreshAndSaveReport(this, DailyReportRepository.todayDate(), useLatestInBody = true)
                runOnUiThread {
                    statusText.text = "인바디 자동 최신화: ${snap.shortSummary()}"
                }
            }
        }
        InBodyProfileRepository.autoScanDownloadsForInBodyCsvAsync(this) { res ->
            if (res != null && res.importedCount > 0) {
                DailyReportRepository.refreshAndSaveReport(this, DailyReportRepository.todayDate(), useLatestInBody = true)
                runOnUiThread {
                    statusText.text = "Download 인바디 CSV 자동 반영 (${res.importedCount}회 · 누적 ${res.totalHistoryCount}회)"
                }
            }
        }
    }

    private fun onPoseResult(result: PoseLandmarkerResult, input: com.google.mediapipe.framework.image.MPImage) {
        val worldLandmarks = result.worldLandmarks().firstOrNull() ?: return
        val normLandmarks = result.landmarks().firstOrNull()
        val pts = Array(33) { idx ->
            val lm = worldLandmarks[idx]
            floatArrayOf(lm.x(), lm.y(), lm.z())
        }

        val lowerBodyIndices = intArrayOf(
            OnDeviceSignalAndPoseEngine.LEFT_HIP,
            OnDeviceSignalAndPoseEngine.RIGHT_HIP,
            OnDeviceSignalAndPoseEngine.LEFT_KNEE,
            OnDeviceSignalAndPoseEngine.RIGHT_KNEE,
            OnDeviceSignalAndPoseEngine.LEFT_ANKLE,
            OnDeviceSignalAndPoseEngine.RIGHT_ANKLE
        )
        val upperBodyIndices = intArrayOf(
            OnDeviceSignalAndPoseEngine.LEFT_SHOULDER,
            OnDeviceSignalAndPoseEngine.RIGHT_SHOULDER,
            OnDeviceSignalAndPoseEngine.LEFT_ELBOW,
            OnDeviceSignalAndPoseEngine.RIGHT_ELBOW,
            OnDeviceSignalAndPoseEngine.LEFT_WRIST,
            OnDeviceSignalAndPoseEngine.RIGHT_WRIST
        )
        val lowerBodyVisible = normLandmarks != null && lowerBodyIndices.all { idx ->
            normLandmarks[idx].visibility().orElse(0.0f) >= 0.65f
        }
        val upperBodyVisible = normLandmarks != null && upperBodyIndices.all { idx ->
            normLandmarks[idx].visibility().orElse(0.0f) >= 0.55f
        }

        val metrics = engine.processPoseWorldLandmarks(pts, System.currentTimeMillis(), lowerBodyVisible, upperBodyVisible)
        latestVbtDropRate = metrics.latestVbtDropRate

        // 실시간 33관절 스켈레톤 오버레이 갱신
        if (normLandmarks != null) {
            val joints = normLandmarks.map { lm ->
                PoseOverlayView.JointPoint(lm.x(), lm.y(), lm.visibility().orElse(0.0f))
            }
            val avgKnee = (metrics.leftKneeAngleDeg + metrics.rightKneeAngleDeg) * 0.5f
            val detailStr = String.format(
                Locale.US,
                "무릎 %.0f° | 팔꿈치 %.0f° | 어깨기울기 %.1f° | Valgus %.1f°",
                avgKnee,
                metrics.avgElbowAngleDeg,
                metrics.shoulderTiltDeg,
                metrics.maxValgusDeg
            )
            val severity = when {
                metrics.isValgusHazard -> 2
                metrics.isUpperBodyAsymmetry -> 1
                else -> 0
            }
            poseOverlayView.updatePose(
                normalizedJoints = joints,
                srcWidth = input.width,
                srcHeight = input.height,
                feedback = metrics.postureFeedback,
                detailAngles = detailStr,
                severity = severity
            )
            // 세트 진행 중이면 ~10fps로 프레임+33관절 스켈레톤 좌표를 비동기 기록해 직전 세트 복기 지원
            if (setActive && isCameraEnabled) {
                try {
                    val bmp = BitmapExtractor.extract(input)
                    SetReplayRecorder.captureFrameIfDue(this, bmp, joints, metrics.postureFeedback, detailStr, severity)
                } catch (_: Throwable) {
                }
            }
        }

        if (setActive) {
            totalPoseFrames++
            if (metrics.isValgusHazard) valgusViolationFrames++

            orchestrator.evaluateFastPath(
                FastSlowPathOrchestrator.FastPathTelemetry(
                    kneeValgusDeg = metrics.maxValgusDeg,
                    kneeValgusCm = metrics.maxValgusCm,
                    wristBendDeg = latestWristBendDeg,
                    tremorRatio = latestTremorRatio,
                    watchRiskClassId = latestWatchRiskClassId
                )
            )
        }

        latestCompletedReps = metrics.completedReps
        runOnUiThread {
            hudRepsValue.text = "${metrics.completedReps}회"
            hudValgusValue.text = String.format(Locale.US, "%.1f°", metrics.maxValgusDeg)
            hudValgusValue.setTextColor(
                when {
                    metrics.isValgusHazard || metrics.isUpperBodyAsymmetry -> UiDesignSystem.ACCENT_CORAL
                    metrics.maxValgusDeg >= 5f -> UiDesignSystem.ACCENT_AMBER
                    else -> UiDesignSystem.ACCENT_EMERALD
                }
            )
            hudTremorValue.text = String.format(Locale.US, "%.2fx", latestTremorRatio)
            hudTremorValue.setTextColor(
                when {
                    latestTremorRatio >= 2.0f || latestWatchRiskClassId == 2 -> UiDesignSystem.ACCENT_CORAL
                    latestTremorRatio >= 1.5f || latestWatchRiskClassId == 1 -> UiDesignSystem.ACCENT_AMBER
                    else -> UiDesignSystem.ACCENT_CYAN
                }
            )
            hudHrValue.text = if (latestHeartRateBpm > 0) "$latestHeartRateBpm" else "--"
        }
    }

    private fun startSet(notifyWatch: Boolean = true) {
        engine.resetSetTracking()
        orchestrator.resetFastPathState()
        latestCompletedReps = 0
        latestWristBendDeg = 0.0f
        latestWatchRiskClassId = 0
        valgusViolationFrames = 0
        totalPoseFrames = 0
        peakTremorInSet = 1.0f
        setStartedAtMs = System.currentTimeMillis()
        setActive = true
        if (isCameraEnabled) {
            val ex = getSharedPreferences("fitmate_prefs", MODE_PRIVATE).getString("current_exercise", "squat") ?: "squat"
            val w = weightInput.text.toString().toFloatOrNull() ?: 80.0f
            val r = repsInput.text.toString().toIntOrNull() ?: 10
            SetReplayRecorder.startSetRecording(this, ex, w, r)
        }
        runOnUiThread {
            updateSetActiveVisualState()
            statusText.text = if (isCameraEnabled) "세트 진행 중 · 관절 분석 및 리플레이 녹화 중" else "세트 진행 중 · 워치 단독 IMU 감시 중"
        }
        if (notifyWatch) {
            sendWatchHaptic("REMOTE_SET_START", 0L)
        }
        speakKorean("세트를 시작합니다.")
    }

    private fun finishSetAndRunSlowPath(notifyWatch: Boolean = true) {
        setActive = false
        runOnUiThread { updateSetActiveVisualState() }
        if (notifyWatch) {
            sendWatchHaptic("REMOTE_SET_STOP", 0L)
        }
        val weight = weightInput.text.toString().toFloatOrNull() ?: 80.0f
        val plannedReps = repsInput.text.toString().toIntOrNull() ?: 10
        val completedReps = if (latestCompletedReps > 0) latestCompletedReps else plannedReps
        val violationRate = if (totalPoseFrames > 0) valgusViolationFrames.toFloat() / totalPoseFrames else 0f

        val summary = FastSlowPathOrchestrator.SetSummary(
            setId = "set_${System.currentTimeMillis()}",
            exerciseName = getSharedPreferences("fitmate_prefs", MODE_PRIVATE).getString("current_exercise", "squat") ?: "squat",
            completedReps = completedReps,
            plannedReps = plannedReps,
            currentWeightKg = weight,
            vbtDropRate = latestVbtDropRate,
            peakTremorRatio = peakTremorInSet,
            valgusViolationRate = violationRate,
            rmssdMs = 30.0f,
            recentHistorySummary = buildRecentHistorySummary(maxCount = 4),
            inBodyBrief = InBodyProfileRepository.getLatest(this)?.promptBrief().orEmpty()
        )

        orchestrator.runSlowPathAsync(summary) { decisionJson ->
            val obj = JSONObject(decisionJson)
            val stateClass = obj.optString("state_class")
            val nextWeight = obj.optDouble("next_target_weight_kg", weight.toDouble()).toFloat()
            val nextReps = obj.optInt("next_target_reps", plannedReps)
            val llmReasoning = obj.optString("reasoning", "")

            when (stateClass) {
                "AUTONOMOUS_DELOAD" -> {
                    sendWatchHaptic("HAPTIC_SET_DELOAD", 200L)
                    speakKorean(llmReasoning.ifBlank { "근피로가 감지되어 다음 세트를 ${nextWeight}킬로그램 ${nextReps}회로 자동 감량합니다." })
                }
                "AUTONOMOUS_OVERLOAD" -> {
                    sendWatchHaptic("HAPTIC_BONUS_OVERLOAD", 200L)
                    speakKorean(llmReasoning.ifBlank { "수축 속도가 우수합니다. 다음 세트를 ${nextWeight}킬로그램 ${nextReps}회로 증량했습니다." })
                }
                "INJURY_STOP" -> {
                    speakKorean(llmReasoning.ifBlank { "부상 위험이 누적되어 당일 잔여 세트를 종료합니다." })
                }
            }

            saveSetAndSoapOnDevice(summary, decisionJson)
            SetReplayRecorder.stopAndFinalizeWithAdvice(this, summary, obj)
            val fleekObj = obj.optJSONObject("fleek_mcp_result")
            val healTag = when {
                fleekObj?.optString("fleek_mode") == "FLUTTER_SINGLE_SET_ROW" -> {
                    " | Fleek ${fleekObj.optInt("checked_set_number")}세트 완료"
                }
                fleekObj?.optBoolean("self_healing_triggered") == true -> {
                    if (fleekObj.optBoolean("self_healing_recovered")) " | OCR 자가복구 성공" else " | OCR 자가복구 시도"
                }
                else -> ""
            }
            runOnUiThread {
                weightInput.setText(fmtWeight(nextWeight))
                repsInput.setText(nextReps.toString())
                replayShortcutBtn.visibility = if (isCameraEnabled) View.VISIBLE else replayShortcutBtn.visibility
                statusText.text = "차세트 처방: ${fmtWeight(nextWeight)}kg × ${nextReps}회$healTag"
            }
        }
    }

    /**
     * 전체화면 카드형 종합 리포트(DailyReportActivity)로 이동한다.
     */
    private fun openDailyReportScreen(date: String = DailyReportRepository.todayDate()) {
        val intent = Intent(this, DailyReportActivity::class.java).apply {
            putExtra(DailyReportActivity.EXTRA_DATE, date)
        }
        startActivity(intent)
    }

    /**
     * 메인 화면의 기술적 버튼 노이즈를 제거하기 위해 접근성·온디바이스 Gemma GPU·인바디 연동을
     * 우측 상단 [⚙ 설정] 시트로 통합 제공한다.
     */
    private fun showQuickSettingsDialog() {
        val agent = gemmaAgent
        val gemmaLoaded = agent?.isModelLoaded == true
        val accBound = FleekAccessibilityService.instance != null
        val inbodyLatest = InBodyProfileRepository.getLatest(this)

        val allFilesGranted = InBodyProfileRepository.hasAllFilesAccess(this)
        val briefingCfg = MorningBriefingScheduler.getConfig(this)
        val items = arrayOf(
            "Fleek · InBody · 필라이즈 접근성 (${if (accBound) "활성됨" else "꺼짐 — 설정 열기"})",
            "⏰ 다음날 아침 자동 브리핑 (${if (briefingCfg.enabled) "매일 ${briefingCfg.formattedTime()} ON" else "OFF"} · 즉시 테스트)",
            "Download 인바디 CSV 자동 감시 (${if (allFilesGranted) "활성됨 · 즉시 스캔" else "꺼짐 — 1회 권한 켜기"})",
            "🥗 필라이즈 식단 앱 열기 (열람 시 자동 수집)",
            "온디바이스 Gemma-2B GPU (${if (gemmaLoaded) "ON → 해제(메모리 절약)" else "OFF → GPU 로드"})",
            "Health Connect (인바디·식단) 권한 설정"
        )

        AlertDialog.Builder(this)
            .setTitle("FitMate 연동 및 AI 설정")
            .setItems(items) { _, which ->
                when (which) {
                    0 -> startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
                    1 -> {
                        statusText.text = "아침 브리핑 에이전트 테스트 실행 중..."
                        MorningBriefingScheduler.runAutonomousBriefingAsync(
                            context = this,
                            targetDate = DailyReportRepository.todayDate(),
                            isManualDemo = true
                        ) { _, msg ->
                            runOnUiThread { statusText.text = msg }
                        }
                    }
                    2 -> {
                        if (allFilesGranted) {
                            InBodyProfileRepository.autoScanDownloadsForInBodyCsvAsync(this, forceRescan = true) { res ->
                                runOnUiThread {
                                    statusText.text = if (res != null && res.importedCount > 0) {
                                        DailyReportRepository.refreshAndSaveReport(this, DailyReportRepository.todayDate(), useLatestInBody = true)
                                        "인바디 CSV 자동 스캔 완료 (${res.importedCount}회 반영)"
                                    } else {
                                        "Download 폴더에서 새 InBody-*.csv를 찾지 못했습니다"
                                    }
                                }
                            }
                        } else {
                            startActivity(InBodyProfileRepository.buildAllFilesAccessIntent(this))
                        }
                    }
                    3 -> {
                        val launch = packageManager.getLaunchIntentForPackage("com.pillyze.health")
                        if (launch != null) {
                            launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_REORDER_TO_FRONT)
                            startActivity(launch)
                        } else {
                            statusText.text = "필라이즈 앱을 찾지 못했습니다."
                        }
                    }
                    4 -> {
                        if (agent == null) return@setItems
                        if (agent.isModelLoaded) {
                            agent.unloadModel {
                                runOnUiThread { statusText.text = "경량 모드 전환 완료 (Fleek 메모리 보호)" }
                            }
                        } else {
                            statusText.text = "Exynos GPU에 Gemma-2B(2.6GB) 로드 중..."
                            agent.loadModelAsync { st ->
                                runOnUiThread { statusText.text = "온디바이스 Gemma 상태: $st" }
                            }
                        }
                    }
                    5 -> {
                        try {
                            startActivity(InBodyProfileRepository.buildHealthConnectPermissionIntent(this))
                        } catch (_: Exception) {
                            statusText.text = "Health Connect 설정을 열 수 없습니다."
                        }
                    }
                }
            }
            .setNegativeButton("닫기", null)
            .show()
    }

    /**
     * workout_history_db.json에서 최근 N개 세트 추세를 요약해 Gemma-2B 멀티세트 문맥 프롬프트에 공급한다.
     */
    private fun buildRecentHistorySummary(maxCount: Int = 4): String {
        return try {
            val dbFile = File(filesDir, "workout_history_db.json")
            if (!dbFile.exists()) return ""
            val sessions = JSONObject(dbFile.readText()).optJSONArray("sessions") ?: return ""
            val total = sessions.length()
            if (total == 0) return ""
            val startIdx = (total - maxCount).coerceAtLeast(0)
            val parts = mutableListOf<String>()
            for (i in startIdx until total) {
                val s = sessions.getJSONObject(i)
                val dec = s.optJSONObject("decision")
                parts.add(
                    "Set#${i - startIdx + 1}(${s.optString("exercise_name")}, ${s.optDouble("current_weight_kg")}kg x ${s.optInt("completed_reps")}reps, " +
                        "VBT=-${String.format(Locale.US, "%.0f%%", s.optDouble("vbt_drop_rate") * 100.0)}, " +
                        "TR=${String.format(Locale.US, "%.2fx", s.optDouble("peak_tremor_ratio"))}, " +
                        "decision=${dec?.optString("state_class") ?: "N/A"})"
                )
            }
            parts.joinToString(" -> ")
        } catch (_: Exception) {
            ""
        }
    }

    /**
     * PC 서버 없이 스마트폰 내부 저장소(filesDir)에 운동 이력 JSON DB와 정형외과 SOAP 리포트를 영구 저장한다.
     */
    private fun saveSetAndSoapOnDevice(summary: FastSlowPathOrchestrator.SetSummary, decisionJson: String) {
        CoroutineScope(Dispatchers.IO).launch {
            try {
                val decisionObj = JSONObject(decisionJson)
                val nowStr = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.KOREA).format(Date())

                val dbFile = File(filesDir, "workout_history_db.json")
                val dbObj = if (dbFile.exists()) JSONObject(dbFile.readText()) else JSONObject().put("sessions", JSONArray())
                val sessions = dbObj.optJSONArray("sessions") ?: JSONArray()
                sessions.put(
                    JSONObject().apply {
                        put("recorded_at", nowStr)
                        put("set_id", summary.setId)
                        put("exercise_name", summary.exerciseName)
                        put("completed_reps", summary.completedReps)
                        put("current_weight_kg", summary.currentWeightKg)
                        put("vbt_drop_rate", summary.vbtDropRate)
                        put("peak_tremor_ratio", summary.peakTremorRatio)
                        put("valgus_violation_rate", summary.valgusViolationRate)
                        put("decision", decisionObj)
                    }
                )
                dbObj.put("sessions", sessions)
                dbFile.writeText(dbObj.toString(2))

                val soapMd = buildString {
                    appendLine("# [FitMate 온디바이스 SOAP 리포트] ${summary.setId} (${summary.exerciseName})")
                    appendLine("- 기록 시각: $nowStr")
                    appendLine("- 추론 엔진: ${decisionObj.optString("inference_engine")}")
                    appendLine("- 에이전트 판정: ${decisionObj.optString("state_class")}")
                    appendLine("## O (Objective)")
                    appendLine("- 수행: ${summary.currentWeightKg}kg x ${summary.completedReps}회")
                    appendLine("- VBT 저하율: ${String.format(Locale.US, "%.1f%%", summary.vbtDropRate * 100f)}")
                    appendLine("- 8~12Hz 떨림(TR): ${String.format(Locale.US, "%.2fx", summary.peakTremorRatio)}")
                    appendLine("## A (Assessment — 멀티세트 문맥 분석)")
                    appendLine("- ${decisionObj.optString("clinical_assessment", decisionObj.optString("reasoning"))}")
                    appendLine("## P (Plan)")
                    appendLine("- 차세트 목표: ${decisionObj.optDouble("next_target_weight_kg")}kg x ${decisionObj.optInt("next_target_reps")}회 (휴식 ${decisionObj.optInt("next_rest_sec")}s)")
                }
                File(filesDir, "latest_soap_report.md").writeText(soapMd)
                DailyReportRepository.refreshAndSaveReport(
                    this@MainActivity,
                    DailyReportRepository.todayDate(),
                    useLatestInBody = true
                )
            } catch (_: Exception) {
                // 저장 실패 시에도 실시간 운동 코칭 루프는 유지
            }
        }
    }

    override fun onMessageReceived(event: MessageEvent) {
        if (event.sourceNodeId.isNotBlank()) {
            watchNodeId = event.sourceNodeId
        }
        when (event.path) {
            "/fitmate/imu_50hz" -> {
                // 단일(36~40B) 및 배치(40B × N, 10Hz 전송 = 50Hz 해상도 유지) 패킷 모두 호환 디코딩
                val data = event.data
                val stride = if (data.size >= 40 && data.size % 40 == 0) 40 else if (data.size >= 36) data.size else 0
                if (stride > 0) {
                    val buf = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
                    val sampleCount = (data.size / stride).coerceAtLeast(1)
                    for (i in 0 until sampleCount) {
                        buf.long // timestamp
                        val ax = buf.float; val ay = buf.float; val az = buf.float
                        val gx = buf.float; val gy = buf.float; val gz = buf.float
                        val hr = buf.int
                        if (stride >= 40) {
                            latestWatchRiskClassId = buf.int
                        }
                        if (hr > 0) latestHeartRateBpm = hr
                        val gyroNorm = kotlin.math.sqrt((gx * gx + gy * gy + gz * gz).toDouble()).toFloat()
                        latestWristBendDeg = engine.estimateWristBendDeg(ax, ay, az, gyroNorm, setActive)
                        val tr = engine.pushAccelAndComputeTremorRatio(ax, ay, az, gyroNorm).toFloat()
                        latestTremorRatio = tr
                        if (setActive && tr > peakTremorInSet) peakTremorInSet = tr
                    }
                }
            }
            "/fitmate/dataset_csv" -> {
                // 워치에서 직접 녹화한 실측 50Hz IMU CSV를 스마트폰 내부(filesDir/watch_imu_logs/)에 백업 저장
                try {
                    val obj = JSONObject(String(event.data, Charsets.UTF_8))
                    val fileName = obj.optString("filename", "watch_imu_${System.currentTimeMillis()}.csv")
                    val csvBody = obj.optString("csv", "")
                    if (csvBody.isNotBlank()) {
                        val outDir = File(filesDir, "watch_imu_logs").apply { mkdirs() }
                        File(outDir, fileName).writeText(csvBody)
                        val rows = csvBody.lines().size - 1
                        runOnUiThread {
                            statusText.text = "워치 실데이터 수신 저장: $fileName (${rows}샘플)"
                        }
                    }
                } catch (_: Exception) {
                    // 손상된 수집 패킷 무시
                }
            }
            "/fitmate/gesture_double_shake" -> {
                val msg = String(event.data, Charsets.UTF_8)
                val ev = try {
                    JSONObject(msg).optString("event", "TOGGLE")
                } catch (_: Exception) {
                    "TOGGLE"
                }
                handleWatchControlEvent(ev, event.sourceNodeId)
            }
            "/fitmate/offline_sync" -> {
                val msg = String(event.data, Charsets.UTF_8)
                runOnUiThread { statusText.text = "워치 오프라인 기록 동기화 수신 완료: ${msg.take(48)}..." }
            }
        }
    }

    private fun discoverWatchNode() {
        Wearable.getNodeClient(this).connectedNodes.addOnSuccessListener { nodes ->
            watchNodeId = nodes.firstOrNull { it.isNearby }?.id ?: nodes.firstOrNull()?.id
        }
    }

    private fun sendWatchHaptic(command: String, durationMs: Long) {
        val payload = JSONObject().put("command", command).put("duration_ms", durationMs).toString().toByteArray(Charsets.UTF_8)
        val nodeId = watchNodeId
        if (nodeId != null) {
            Wearable.getMessageClient(this).sendMessage(nodeId, "/fitmate/haptic_cmd", payload)
            return
        }
        // 워치 노드 캐시가 비어 있는 경우에도 즉시 연결된 워치를 조회해 명령 전달
        Wearable.getNodeClient(this).connectedNodes.addOnSuccessListener { nodes ->
            val primary = nodes.firstOrNull { it.isNearby }?.id ?: nodes.firstOrNull()?.id
            if (primary != null) {
                watchNodeId = primary
                Wearable.getMessageClient(this).sendMessage(primary, "/fitmate/haptic_cmd", payload)
            }
        }
    }

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            tts?.language = Locale.KOREAN
            ttsReady = true
        }
    }

    private fun speakKorean(text: String) {
        if (ttsReady) {
            tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, "fitmate_tts")
        }
    }

    override fun onDestroy() {
        if (activeInstance === this) activeInstance = null
        Wearable.getMessageClient(this).removeListener(this)
        poseLandmarker?.close()
        gemmaAgent?.close()
        tts?.shutdown()
        cameraExecutor.shutdown()
        super.onDestroy()
    }
}

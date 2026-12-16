package com.fitmate.wear

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Color
import android.os.Bundle
import android.view.Gravity
import android.view.WindowManager
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.ContextCompat
import com.google.android.gms.wearable.Wearable

/**
 * Galaxy Watch 7 (Wear OS 5) 실사용 메인 액티비티.
 * - 50Hz IMU 스트리밍 & 1Hz 심박수 수집
 * - 카메라 Off 환경 단독 카운팅, 손목 2회 털기 세트 개시, 스마트폰 재연결 일괄 동기화 지원
 */
class WearMainActivity : ComponentActivity() {

    private lateinit var statusView: TextView
    private lateinit var metricsView: TextView
    private lateinit var toggleBtn: Button
    private lateinit var shakeToggleBtn: Button
    private lateinit var syncBtn: Button
    private lateinit var labelBtn: Button
    private lateinit var riskBtn: Button
    private lateinit var recordBtn: Button

    @Volatile
    private var connectedPhoneNodeId: String? = null
    private lateinit var streamer: ImuSensorStreamer

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { granted ->
        if (granted.values.all { it }) {
            streamer.startStreaming()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        val root = ScrollView(this).apply { setBackgroundColor(Color.parseColor("#0B0F19")) }
        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            setPadding(24, 32, 24, 32)
        }

        val title = TextView(this).apply {
            text = "FitMate Watch"
            textSize = 16f
            setTextColor(Color.parseColor("#22D3EE"))
        }
        statusView = TextView(this).apply {
            text = "센서 대기 중..."
            textSize = 12f
            setTextColor(Color.LTGRAY)
            gravity = Gravity.CENTER
            setPadding(0, 8, 0, 8)
        }
        metricsView = TextView(this).apply {
            text = "0 Reps | -- BPM"
            textSize = 18f
            setTextColor(Color.WHITE)
            gravity = Gravity.CENTER
            setPadding(0, 4, 0, 12)
        }
        toggleBtn = Button(this).apply {
            text = "단독 세트 시작/종료"
            setOnClickListener { streamer.toggleSetActiveManual() }
        }
        shakeToggleBtn = Button(this).apply {
            text = "털기 제스처: ON"
            setOnClickListener { streamer.toggleShakeGestureEnabled() }
        }
        syncBtn = Button(this).apply {
            text = "폰 동기화 (0)"
            setOnClickListener {
                discoverPhoneNode()
                streamer.flushOfflineQueueIfConnected()
            }
        }
        labelBtn = Button(this).apply {
            text = "수집종목: 일상(0)"
            setOnClickListener { streamer.cycleRecordExerciseLabel() }
        }
        riskBtn = Button(this).apply {
            text = "수집상태: 정상(0)"
            setOnClickListener { streamer.cycleRecordRiskLabel() }
        }
        recordBtn = Button(this).apply {
            text = "실데이터 녹화 시작"
            setOnClickListener { streamer.toggleDatasetRecording() }
        }

        container.addView(title)
        container.addView(statusView)
        container.addView(metricsView)
        container.addView(toggleBtn)
        container.addView(shakeToggleBtn)
        container.addView(syncBtn)
        container.addView(labelBtn)
        container.addView(riskBtn)
        container.addView(recordBtn)
        root.addView(container)
        setContentView(root)

        streamer = ImuSensorStreamer(
            context = this,
            phoneNodeIdProvider = { connectedPhoneNodeId },
            onUiUpdate = { state ->
                runOnUiThread {
                    statusView.text = state.lastEventMessage
                    val confPct = (state.exerciseConfidence * 100).toInt()
                    metricsView.text = "${state.predictedExercise} (${confPct}%) | ${state.predictedRisk}\n${state.standaloneReps} Reps | ${if (state.heartRateBpm > 0) state.heartRateBpm else "--"} BPM"
                    toggleBtn.text = if (state.setActive) "세트 종료 및 저장" else "단독 세트 시작"
                    shakeToggleBtn.text = if (state.shakeGestureEnabled) "털기 제스처: ON" else "털기 제스처: OFF"
                    syncBtn.text = "폰 동기화 (${state.offlineQueueCount})"
                    labelBtn.text = "수집종목: ${state.recordExerciseLabel}"
                    riskBtn.text = "수집상태: ${state.recordRiskLabel}"
                    recordBtn.text = if (state.isRecordingDataset) {
                        "녹화 중지 (${state.recordedSamples})"
                    } else {
                        "실데이터 녹화 시작"
                    }
                }
            }
        )

        discoverPhoneNode()
        ensurePermissionsAndStart()
    }

    private fun discoverPhoneNode() {
        Wearable.getNodeClient(this).connectedNodes.addOnSuccessListener { nodes ->
            connectedPhoneNodeId = nodes.firstOrNull { it.isNearby }?.id ?: nodes.firstOrNull()?.id
            streamer.flushOfflineQueueIfConnected()
        }
    }

    private fun ensurePermissionsAndStart() {
        val perms = arrayOf(Manifest.permission.BODY_SENSORS)
        val allGranted = perms.all {
            ContextCompat.checkSelfPermission(this, it) == PackageManager.PERMISSION_GRANTED
        }
        if (allGranted) {
            streamer.startStreaming()
        } else {
            permissionLauncher.launch(perms)
        }
    }

    override fun onDestroy() {
        streamer.stopStreaming()
        super.onDestroy()
    }
}

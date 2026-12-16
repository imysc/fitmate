package com.fitmate.wear

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import com.google.android.gms.wearable.MessageClient
import com.google.android.gms.wearable.MessageEvent
import com.google.android.gms.wearable.Wearable
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Galaxy Watch 7 (Wear OS 5) 실사용 50Hz IMU + 1Hz 심박수 수집기,
 * 온디바이스 INT8 1D-CNN 분류기 + 3차 버터워스(0.2~4.0Hz) 단독 카운터,
 * 손목 2회 털기 FSM, 햅틱 수신 및 오프라인 동기화 큐.
 *
 * 왜 워치 내부에 1D-CNN, 3차 버터워스 SOS 필터 및 오프라인 동기화 큐를 직접 탑재하는가?
 * - 공용 헬스장 등에서 카메라 Off(모드 2)로 운동하거나 스마트폰과 BLE 연결이 일시 끊기더라도,
 *   워치 단독으로 단순 손 흔들기(Class 0)를 배제한 유효 운동 판별과 반복 횟수(Rep)·심박수 로깅을 수행하고
 *   재연결 시 스마트폰 Fleek MCP로 일괄 동기화할 수 있어야 실제 필드 사용이 가능하기 때문.
 */
class ImuSensorStreamer(
    private val context: Context,
    private val phoneNodeIdProvider: () -> String?,
    private val onUiUpdate: (WearTelemetryUiState) -> Unit = {}
) : SensorEventListener, MessageClient.OnMessageReceivedListener {

    data class WearTelemetryUiState(
        val heartRateBpm: Int = 0,
        val standaloneReps: Int = 0,
        val predictedExercise: String = "대기 중",
        val exerciseConfidence: Float = 0.0f,
        val predictedRisk: String = "정상",
        val setActive: Boolean = false,
        val shakeGestureEnabled: Boolean = true,
        val offlineQueueCount: Int = 0,
        val isRecordingDataset: Boolean = false,
        val recordExerciseLabel: String = "일상(0)",
        val recordRiskLabel: String = "정상(0)",
        val recordedSamples: Int = 0,
        val lastEventMessage: String = "손목을 2회 털어 세트를 시작하세요"
    )

    companion object {
        private const val SAMPLING_PERIOD_US = 20_000 // 50Hz (20ms)
        private const val PATH_IMU_FRAME = "/fitmate/imu_50hz"
        private const val PATH_GESTURE_START = "/fitmate/gesture_double_shake"
        private const val PATH_HAPTIC_CMD = "/fitmate/haptic_cmd"
        private const val PATH_OFFLINE_SYNC = "/fitmate/offline_sync"
        private const val PATH_DATASET_CSV = "/fitmate/dataset_csv"
        private const val RAD_TO_DEG = 57.2957795f

        private val RECORD_EXERCISE_NAMES = arrayOf("일상(0)", "스쿼트(1)", "벤치(2)", "데드(3)", "컬(4)")
        private val RECORD_RISK_NAMES = arrayOf("정상(0)", "피로(1)", "위험(2)")

        // 의도하지 않은 일상 동작·원판 탈착 오인식을 원천 차단하고, 기획서 규격(약 380~400°/s) 급속 손목 비틀기 2회만 검출
        private const val SHAKE_THRESHOLD_DPS = 380.0f
        private const val VALLEY_THRESHOLD_DPS = 130.0f
        private const val MIN_GAP_SAMPLES = 4     // 80ms 최소 분리 간격
        private const val MAX_GAP_SAMPLES = 28    // 560ms 이내 연속 2회 털기만 인정
        private const val MAX_PULSE_SAMPLES = 12  // 240ms 초과 지속 회전은 일반 운동·팔 움직임으로 기각
        private const val COOLDOWN_SAMPLES = 100  // 2.0초 재발동 차단
        private const val MIN_SET_DURATION_FOR_SHAKE_STOP_MS = 8000L

        // scipy.signal.butter(3, [0.2/25.0, 4.0/25.0], btype='band', output='sos') 정확 계수
        private val BUTTER_SOS = arrayOf(
            doubleArrayOf(0.008903136788805797, 0.017806273577611595, 0.008903136788805797, 1.0, -1.446321461076362, 0.6413366390087415),
            doubleArrayOf(1.0, 0.0, -1.0, 1.0, -1.5981410205210123, 0.6084877386807577),
            doubleArrayOf(1.0, -2.0, 1.0, 1.0, -1.9758933526758309, 0.9765448816808244)
        )
    }

    private enum class FsmState { IDLE, FIRST_PULSE_ACTIVE, WAIT_SECOND_PULSE, COOLDOWN }

    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val messageClient = Wearable.getMessageClient(context)

    private var latestAccel = FloatArray(3)
    private var latestGyro = FloatArray(3)
    private var latestHeartRateBpm = 0
    // Galaxy Watch 7 하드웨어가 100Hz(10ms)로 콜백하더라도 1D-CNN/FFT/FSM 시간축을 정확히 50Hz(20ms)로 고정
    private var lastGyroProcessedNs = 0L
    private var lastAccelProcessedNs = 0L

    // 온디바이스 INT8 1D-CNN 분류기 및 6x128 슬라이딩 윈도우 링버퍼
    private val cnnClassifier: OnDevice1DCnnClassifier? = try {
        OnDevice1DCnnClassifier(context)
    } catch (_: Exception) {
        null
    }
    private val cnnExecutor = Executors.newSingleThreadExecutor()
    private val imuRing = Array(6) { FloatArray(128) }
    private var imuWriteCount = 0
    @Volatile private var predictedExercise = "대기 중"
    @Volatile private var exerciseConfidence = 0.0f
    @Volatile private var predictedRiskClassId = 0
    @Volatile private var predictedRiskLabel = "정상"
    @Volatile private var isValidExerciseWindow = true
    // 단발 1D-CNN 위험 오탐을 차단하기 위해 고신뢰(>= 0.78) 위험 윈도우가 3회 연속(~1.9초) 지속될 때만 위험 발동
    @Volatile private var consecutiveHighRiskWindows = 0

    // 본인 워치 실측 50Hz IMU 학습 데이터 수집기 상태
    private val recordLock = Any()
    @Volatile private var isRecordingDataset = false
    @Volatile private var recordExerciseId = 0
    @Volatile private var recordRiskId = 0
    private val recordedRows = mutableListOf<String>()

    // FSM 상태
    private var fsmState = FsmState.IDLE
    private var pulseLen = 0
    private var gapLen = 0
    private var cooldownLeft = 0

    // 3차 버터워스 실시간 Biquad 상태 (3 sections x 2 delay elements)
    private val sosZ1 = DoubleArray(3)
    private val sosZ2 = DoubleArray(3)
    private var prevFilteredSvm = 0.0
    private var prevPrevFilteredSvm = 0.0
    private var samplesSinceLastPeak = 30
    private var standaloneReps = 0
    private var setActive = false
    private var setStartTimeMs = 0L
    @Volatile private var shakeGestureEnabled = true

    // 스마트폰 재연결 시 일괄 동기화할 오프라인 세트 저장소
    private val offlineSets = mutableListOf<JSONObject>()
    private var lastEventMsg = "손목을 2회 털어 세트를 시작하세요"
    @Volatile private var cachedPhoneNodeId: String? = null
    @Volatile private var lastNodeLookupMs: Long = 0L

    // BLE MessageClient 50Hz 포화(제어 패킷 유실)를 막기 위해 세트 중 5샘플 배치(10Hz RPC), 대기 중 2Hz로 전송
    private val imuBatchBuffer = ByteBuffer.allocate(40 * 5).order(ByteOrder.LITTLE_ENDIAN)
    private var imuBatchCount = 0
    private var idleSendDivider = 0

    fun startStreaming() {
        val accel = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
        val gyro = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
        val hr = sensorManager.getDefaultSensor(Sensor.TYPE_HEART_RATE)

        accel?.let { sensorManager.registerListener(this, it, SAMPLING_PERIOD_US) }
        gyro?.let { sensorManager.registerListener(this, it, SAMPLING_PERIOD_US) }
        hr?.let { sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_NORMAL) }
        messageClient.addListener(this)
        emitUi()
    }

    fun stopStreaming() {
        sensorManager.unregisterListener(this)
        messageClient.removeListener(this)
    }

    fun toggleSetActiveManual() {
        if (!setActive) {
            beginSet(notifyPhone = true)
        } else {
            finishSetAndQueueOffline(notifyPhone = true)
        }
    }

    fun toggleShakeGestureEnabled() {
        shakeGestureEnabled = !shakeGestureEnabled
        fsmState = FsmState.IDLE
        lastEventMsg = if (shakeGestureEnabled) "손목 털기 제스처 켜짐" else "손목 털기 제스처 꺼짐 (버튼 전용)"
        emitUi()
    }

    fun cycleRecordExerciseLabel() {
        recordExerciseId = (recordExerciseId + 1) % RECORD_EXERCISE_NAMES.size
        if (recordExerciseId == 0) {
            recordRiskId = 0
        }
        lastEventMsg = "수집 종목: ${RECORD_EXERCISE_NAMES[recordExerciseId]}"
        emitUi()
    }

    fun cycleRecordRiskLabel() {
        recordRiskId = (recordRiskId + 1) % RECORD_RISK_NAMES.size
        lastEventMsg = "수집 상태: ${RECORD_RISK_NAMES[recordRiskId]}"
        emitUi()
    }

    /**
     * 실측 50Hz IMU 학습 데이터 녹화를 시작/종료하고,
     * 워치 로컬 CSV 저장과 동시에 스마트폰(/fitmate/dataset_csv)으로 전송해 PC 재학습에 즉시 활용한다.
     */
    fun toggleDatasetRecording() {
        if (!isRecordingDataset) {
            synchronized(recordLock) {
                recordedRows.clear()
                recordedRows.add("timestamp_ms,ax,ay,az,gx,gy,gz,exercise_label,risk_label")
            }
            isRecordingDataset = true
            triggerShortConfirmHaptic()
            lastEventMsg = "실데이터 녹화 중: ${RECORD_EXERCISE_NAMES[recordExerciseId]}/${RECORD_RISK_NAMES[recordRiskId]}"
            emitUi()
            return
        }

        isRecordingDataset = false
        val csvContent: String
        val sampleCount: Int
        synchronized(recordLock) {
            sampleCount = (recordedRows.size - 1).coerceAtLeast(0)
            csvContent = recordedRows.joinToString("\n")
            recordedRows.clear()
        }

        if (sampleCount < 32) {
            lastEventMsg = "녹화 샘플 부족(${sampleCount}개) - 최소 3초 녹화 권장"
            emitUi()
            return
        }

        val fileName = "watch_imu_ex${recordExerciseId}_r${recordRiskId}_${System.currentTimeMillis()}.csv"
        try {
            val outDir = File(context.filesDir, "watch_imu_logs").apply { mkdirs() }
            File(outDir, fileName).writeText(csvContent)
            val payload = JSONObject()
                .put("filename", fileName)
                .put("csv", csvContent)
                .toString()
                .toByteArray(Charsets.UTF_8)
            sendControlSignal(PATH_DATASET_CSV, payload)
            triggerShortConfirmHaptic()
            lastEventMsg = "실데이터 저장 완료 (${sampleCount}샘플)"
        } catch (e: Exception) {
            lastEventMsg = "CSV 저장 오류: ${e.message}"
        }
        emitUi()
    }

    private fun beginSet(notifyPhone: Boolean = true) {
        setActive = true
        standaloneReps = 0
        consecutiveHighRiskWindows = 0
        predictedRiskClassId = 0
        predictedRiskLabel = "정상"
        imuBatchBuffer.clear()
        imuBatchCount = 0
        setStartTimeMs = System.currentTimeMillis()
        lastEventMsg = "세트 진행 중 (단독 카운팅 활성)"
        triggerShortConfirmHaptic()
        if (notifyPhone) {
            val payload = JSONObject().put("event", "SET_START").toString().toByteArray(Charsets.UTF_8)
            sendControlSignal(PATH_GESTURE_START, payload)
        }
        emitUi()
    }

    fun finishSetAndQueueOffline(notifyPhone: Boolean = true) {
        if (!setActive) return
        setActive = false
        val record = JSONObject().apply {
            put("timestamp_ms", System.currentTimeMillis())
            put("duration_sec", ((System.currentTimeMillis() - setStartTimeMs) / 1000L).coerceAtLeast(1L))
            put("exercise_name", predictedExercise)
            put("counted_reps", standaloneReps)
            put("avg_hr_bpm", latestHeartRateBpm)
        }
        offlineSets.add(record)
        lastEventMsg = "세트 종료 (${standaloneReps}회 저장됨)"
        triggerShortConfirmHaptic()
        if (notifyPhone) {
            val stopPayload = JSONObject()
                .put("event", "SET_STOP")
                .put("standalone_reps", standaloneReps)
                .toString()
                .toByteArray(Charsets.UTF_8)
            sendControlSignal(PATH_GESTURE_START, stopPayload)
        }
        flushOfflineQueueIfConnected()
        emitUi()
    }

    fun flushOfflineQueueIfConnected() {
        val nodeId = resolvePhoneNodeId() ?: return
        if (offlineSets.isEmpty()) return
        val payload = JSONObject().apply {
            put("sets", JSONArray(offlineSets))
        }.toString().toByteArray(Charsets.UTF_8)
        messageClient.sendMessage(nodeId, PATH_OFFLINE_SYNC, payload).addOnSuccessListener {
            offlineSets.clear()
            lastEventMsg = "스마트폰 Fleek 동기화 완료"
            emitUi()
        }
    }

    override fun onSensorChanged(event: SensorEvent) {
        when (event.sensor.type) {
            Sensor.TYPE_ACCELEROMETER -> {
                System.arraycopy(event.values, 0, latestAccel, 0, 3)
                if (setActive && (event.timestamp - lastAccelProcessedNs) >= 18_000_000L) {
                    lastAccelProcessedNs = event.timestamp
                    detectStandaloneRepPeak(latestAccel)
                }
            }
            Sensor.TYPE_GYROSCOPE -> {
                if ((event.timestamp - lastGyroProcessedNs) < 18_000_000L) {
                    return
                }
                lastGyroProcessedNs = event.timestamp
                latestGyro[0] = event.values[0] * RAD_TO_DEG
                latestGyro[1] = event.values[1] * RAD_TO_DEG
                latestGyro[2] = event.values[2] * RAD_TO_DEG

                pushImuSampleAndClassifyIfReady(latestAccel, latestGyro)

                if (isRecordingDataset) {
                    val row = String.format(
                        Locale.US,
                        "%d,%.5f,%.5f,%.5f,%.4f,%.4f,%.4f,%d,%d",
                        System.currentTimeMillis(),
                        latestAccel[0], latestAccel[1], latestAccel[2],
                        latestGyro[0], latestGyro[1], latestGyro[2],
                        recordExerciseId,
                        recordRiskId
                    )
                    var countNow = 0
                    synchronized(recordLock) {
                        recordedRows.add(row)
                        countNow = recordedRows.size - 1
                    }
                    if (countNow % 25 == 0) emitUi()
                }

                // 선형 가속도 충격 증폭을 제거하고 순수 손목 비틀기 자이로 각속도(>= 380°/s)만 FSM 입력으로 사용
                val gyroNormDps = sqrt(
                    (latestGyro[0] * latestGyro[0] +
                        latestGyro[1] * latestGyro[1] +
                        latestGyro[2] * latestGyro[2]).toDouble()
                ).toFloat()

                if (shakeGestureEnabled && !isRecordingDataset && stepDoubleShakeFsm(gyroNormDps)) {
                    if (!setActive) {
                        beginSet(notifyPhone = true)
                        lastEventMsg = "손목 2회 털기 감지! 세트 시작"
                        emitUi()
                    } else if (System.currentTimeMillis() - setStartTimeMs > MIN_SET_DURATION_FOR_SHAKE_STOP_MS) {
                        finishSetAndQueueOffline(notifyPhone = true)
                        lastEventMsg = "손목 2회 털기 감지! 세트 종료"
                        emitUi()
                    }
                }
                sendImuPacket(event.timestamp / 1_000_000L)
            }
            Sensor.TYPE_HEART_RATE -> {
                val bpm = event.values.firstOrNull()?.toInt() ?: 0
                if (bpm > 0) {
                    latestHeartRateBpm = bpm
                    emitUi()
                }
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    /**
     * 스마트폰 Fast/Slow Path로부터 전달된 햅틱·원격 제어 명령을 실시간으로 구동한다.
     */
    override fun onMessageReceived(messageEvent: MessageEvent) {
        if (messageEvent.sourceNodeId.isNotBlank()) {
            cachedPhoneNodeId = messageEvent.sourceNodeId
        }
        if (messageEvent.path != PATH_HAPTIC_CMD) return
        val jsonStr = String(messageEvent.data, Charsets.UTF_8)
        try {
            val obj = JSONObject(jsonStr)
            when (obj.optString("command")) {
                "REMOTE_SET_START" -> {
                    if (!setActive) {
                        beginSet(notifyPhone = false)
                        lastEventMsg = "폰 연동: 세트 시작됨"
                    }
                }
                "REMOTE_SET_STOP" -> {
                    if (setActive) {
                        finishSetAndQueueOffline(notifyPhone = false)
                        lastEventMsg = "폰 연동: 세트 종료됨"
                    }
                }
                "HAPTIC_LONG_WARNING" -> {
                    val dur = obj.optLong("duration_ms", 450L)
                    triggerInjuryWarningHaptic(dur)
                    // 세트 중 경고 시 강제로 카운팅/세트를 끊지 않고 사용자 주의 환기만 수행
                    lastEventMsg = "자세 흔들림 주의! 무리하지 마세요"
                }
                "HAPTIC_BONUS_OVERLOAD" -> {
                    triggerShortConfirmHaptic()
                    lastEventMsg = "컨디션 최상! 보너스 2회 진행"
                }
                "HAPTIC_SET_DELOAD" -> {
                    triggerShortConfirmHaptic()
                    lastEventMsg = "근피로 감지: 다음 세트 자동 감량"
                }
            }
            emitUi()
        } catch (_: Exception) {
            // 손상된 패킷 무시
        }
    }

    private fun detectStandaloneRepPeak(accel: FloatArray) {
        val svm = sqrt((accel[0] * accel[0] + accel[1] * accel[1] + accel[2] * accel[2]).toDouble())
        var x = svm
        for (s in BUTTER_SOS.indices) {
            val c = BUTTER_SOS[s]
            val y = c[0] * x + sosZ1[s]
            sosZ1[s] = c[1] * x - c[4] * y + sosZ2[s]
            sosZ2[s] = c[2] * x - c[5] * y
            x = y
        }

        samplesSinceLastPeak++
        // 0.2~4.0Hz 정제 SVM 피크가 발생해도 1D-CNN이 비운동 손 흔들기로 판정하면 카운팅을 차단함
        if (isValidExerciseWindow &&
            samplesSinceLastPeak >= 24 &&
            prevFilteredSvm > 1.2 &&
            prevFilteredSvm > prevPrevFilteredSvm &&
            prevFilteredSvm > x
        ) {
            standaloneReps++
            samplesSinceLastPeak = 0
            emitUi()
        }
        prevPrevFilteredSvm = prevFilteredSvm
        prevFilteredSvm = x
    }

    private fun pushImuSampleAndClassifyIfReady(accel: FloatArray, gyro: FloatArray) {
        val pos = imuWriteCount % 128
        for (i in 0 until 3) {
            imuRing[i][pos] = accel[i]
            imuRing[3 + i][pos] = gyro[i]
        }
        imuWriteCount++

        val classifier = cnnClassifier ?: return
        if (imuWriteCount >= 128 && imuWriteCount % 32 == 0) {
            val start = imuWriteCount % 128
            val snapshot = Array(6) { c ->
                FloatArray(128) { t -> imuRing[c][(start + t) % 128] }
            }
            cnnExecutor.submit {
                val pred = classifier.classifyWindow(snapshot)
                predictedExercise = pred.predictedLabel
                exerciseConfidence = pred.confidence
                isValidExerciseWindow = pred.isValidExercise

                if (!setActive) {
                    consecutiveHighRiskWindows = 0
                    predictedRiskClassId = 0
                } else {
                    // 고신뢰(>= 78%) 위험 예측이 3연속 윈도우(약 1.9초) 지속될 때만 위험(2) 확정,
                    // 덤벨 컬 등 정상 동작 중 1회성 스파이크에 의한 과민 진동을 원천 차단
                    if (pred.riskClassId == 2 && pred.riskConfidence >= 0.78f) {
                        consecutiveHighRiskWindows++
                    } else {
                        consecutiveHighRiskWindows = 0
                    }

                    predictedRiskClassId = when {
                        consecutiveHighRiskWindows >= 3 -> 2
                        pred.riskClassId == 1 && pred.riskConfidence >= 0.65f -> 1
                        else -> 0
                    }
                }
                predictedRiskLabel = when (predictedRiskClassId) {
                    2 -> "위험"
                    1 -> "피로"
                    else -> "정상"
                }
                emitUi()
            }
        }
    }

    private fun stepDoubleShakeFsm(omegaZDps: Float): Boolean {
        val mag = abs(omegaZDps)
        var triggered = false

        when (fsmState) {
            FsmState.IDLE -> if (mag >= SHAKE_THRESHOLD_DPS) {
                fsmState = FsmState.FIRST_PULSE_ACTIVE
                pulseLen = 1
            }
            FsmState.FIRST_PULSE_ACTIVE -> {
                if (mag < VALLEY_THRESHOLD_DPS) {
                    fsmState = FsmState.WAIT_SECOND_PULSE
                    gapLen = 1
                } else {
                    pulseLen++
                    if (pulseLen > MAX_PULSE_SAMPLES) {
                        fsmState = FsmState.IDLE
                        pulseLen = 0
                    }
                }
            }
            FsmState.WAIT_SECOND_PULSE -> {
                if (mag >= SHAKE_THRESHOLD_DPS) {
                    if (gapLen >= MIN_GAP_SAMPLES) {
                        triggered = true
                        fsmState = FsmState.COOLDOWN
                        cooldownLeft = COOLDOWN_SAMPLES
                    } else {
                        fsmState = FsmState.IDLE
                    }
                } else {
                    gapLen++
                    if (gapLen > MAX_GAP_SAMPLES) {
                        fsmState = FsmState.IDLE
                        gapLen = 0
                    }
                }
            }
            FsmState.COOLDOWN -> {
                cooldownLeft--
                if (cooldownLeft <= 0 && mag < VALLEY_THRESHOLD_DPS) {
                    fsmState = FsmState.IDLE
                }
            }
        }
        return triggered
    }

    private fun resolvePhoneNodeId(): String? {
        phoneNodeIdProvider()?.let {
            cachedPhoneNodeId = it
            return it
        }
        val cached = cachedPhoneNodeId
        if (cached != null) return cached

        val now = System.currentTimeMillis()
        if (now - lastNodeLookupMs >= 3000L) {
            lastNodeLookupMs = now
            // 외부 nodeProvider가 비어 있어도 50Hz 스트리밍 루프에서 주기적으로 연결 스마트폰 노드를 자동 복구 탐색
            Wearable.getNodeClient(context).connectedNodes.addOnSuccessListener { nodes ->
                val nodeId = nodes.firstOrNull { it.isNearby }?.id ?: nodes.firstOrNull()?.id
                if (nodeId != null) {
                    cachedPhoneNodeId = nodeId
                    flushOfflineQueueIfConnected()
                }
            }
        }
        return null
    }

    private fun sendImuPacket(timestampMs: Long) {
        val nodeId = resolvePhoneNodeId() ?: return
        if (!setActive) {
            // 대기 중에는 2Hz(500ms마다 1회)만 전송해 BLE 제어 채널(SET_START)을 완전히 비워둠
            idleSendDivider++
            if (idleSendDivider < 25) return
            idleSendDivider = 0
            val single = ByteBuffer.allocate(40).order(ByteOrder.LITTLE_ENDIAN)
            single.putLong(timestampMs)
            latestAccel.forEach { single.putFloat(it) }
            latestGyro.forEach { single.putFloat(it) }
            single.putInt(latestHeartRateBpm)
            single.putInt(predictedRiskClassId)
            messageClient.sendMessage(nodeId, PATH_IMU_FRAME, single.array())
            return
        }

        // 세트 진행 중: 5샘플(100ms)씩 묶어 10Hz RPC로 전송 (50Hz FFT 해상도는 그대로 유지, BLE 부하 80% 절감)
        imuBatchBuffer.putLong(timestampMs)
        latestAccel.forEach { imuBatchBuffer.putFloat(it) }
        latestGyro.forEach { imuBatchBuffer.putFloat(it) }
        imuBatchBuffer.putInt(latestHeartRateBpm)
        imuBatchBuffer.putInt(predictedRiskClassId)
        imuBatchCount++

        if (imuBatchCount >= 5) {
            val bytes = ByteArray(imuBatchBuffer.position())
            imuBatchBuffer.flip()
            imuBatchBuffer.get(bytes)
            imuBatchBuffer.clear()
            imuBatchCount = 0
            messageClient.sendMessage(nodeId, PATH_IMU_FRAME, bytes)
        }
    }

    private fun sendControlSignal(path: String, payload: ByteArray) {
        // 제어 신호(SET_START/SET_STOP)는 캐시 노드 Stale 문제를 막기 위해 연결된 모든 스마트폰 노드로 확실히 전달
        Wearable.getNodeClient(context).connectedNodes.addOnSuccessListener { nodes ->
            val targets = linkedSetOf<String>()
            val primary = nodes.firstOrNull { it.isNearby }?.id ?: nodes.firstOrNull()?.id
            if (primary != null) cachedPhoneNodeId = primary
            for (n in nodes) targets.add(n.id)
            if (targets.isEmpty()) {
                resolvePhoneNodeId()?.let { targets.add(it) }
            }
            for (nodeId in targets) {
                messageClient.sendMessage(nodeId, path, payload)
                    .addOnSuccessListener {
                        android.util.Log.i("WatchSync", "Control sent ok path=$path node=$nodeId")
                    }
                    .addOnFailureListener { err ->
                        android.util.Log.w("WatchSync", "Control send failed path=$path node=$nodeId err=${err.message}")
                    }
            }
        }.addOnFailureListener {
            resolvePhoneNodeId()?.let { nodeId ->
                messageClient.sendMessage(nodeId, path, payload)
            }
        }
    }

    fun triggerInjuryWarningHaptic(durationMs: Long = 800L) {
        val vibrator = getVibrator()
        vibrator.vibrate(VibrationEffect.createOneShot(durationMs, VibrationEffect.DEFAULT_AMPLITUDE))
    }

    private fun triggerShortConfirmHaptic() {
        val vibrator = getVibrator()
        vibrator.vibrate(VibrationEffect.createWaveform(longArrayOf(0, 70, 60, 70), -1))
    }

    private fun getVibrator(): Vibrator {
        val vm = context.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as VibratorManager
        return vm.defaultVibrator
    }

    private fun emitUi() {
        val recCount = synchronized(recordLock) { (recordedRows.size - 1).coerceAtLeast(0) }
        onUiUpdate(
            WearTelemetryUiState(
                heartRateBpm = latestHeartRateBpm,
                standaloneReps = standaloneReps,
                predictedExercise = predictedExercise,
                exerciseConfidence = exerciseConfidence,
                predictedRisk = predictedRiskLabel,
                setActive = setActive,
                shakeGestureEnabled = shakeGestureEnabled,
                offlineQueueCount = offlineSets.size,
                isRecordingDataset = isRecordingDataset,
                recordExerciseLabel = RECORD_EXERCISE_NAMES[recordExerciseId],
                recordRiskLabel = RECORD_RISK_NAMES[recordRiskId],
                recordedSamples = recCount,
                lastEventMessage = lastEventMsg
            )
        )
    }
}

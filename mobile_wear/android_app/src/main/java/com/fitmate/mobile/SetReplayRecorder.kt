package com.fitmate.mobile

import android.content.Context
import android.graphics.Bitmap
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/**
 * 세트 수행 중 카메라 프레임(경량 JPEG, ~10fps)과 MediaPipe 33관절 스켈레톤 좌표를 동기화 저장해
 * 직전 세트 종료 즉시 '관절 오버레이 리플레이 + 세트 AI 조언'을 제공하는 녹화기.
 *
 * 왜 MP4 인코더 대신 프레임 JPEG + 관절 좌표 JSON 분리 방식을 채택했는가?
 * - MediaCodec 하드웨어 인코더는 카메라 파이프라인과 경합하거나 기기별 컬러 포맷 오류를 일으킬 수 있는 반면,
 *   경량 프레임 + 관절 좌표 분리는 메모리(<4MB)·CPU 부하가 극히 낮고 0.5x 슬로우모션·관절 ON/OFF·위험구간 점프까지
 *   선명하게 구현할 수 있기 위함.
 */
object SetReplayRecorder {

    private const val REPLAY_DIR = "last_set_replay"
    private const val META_FILE = "replay_meta.json"
    private const val MIN_FRAME_INTERVAL_MS = 100L // 10 FPS
    private const val MAX_FRAMES_PER_SET = 360     // 최대 36초 세트 녹화

    private val writeExecutor = Executors.newSingleThreadExecutor()
    private val stateLock = Any()

    @Volatile private var recording = false
    @Volatile private var startMs = 0L
    @Volatile private var lastCapturedMs = 0L
    @Volatile private var frameCounter = 0

    private var activeExerciseName = "workout"
    private var activeWeightKg = 0f
    private var activePlannedReps = 10
    private val recordedFramesMeta = mutableListOf<JSONObject>()

    data class ReplayFrame(
        val imageFile: File,
        val timeMs: Long,
        val srcWidth: Int,
        val srcHeight: Int,
        val feedback: String,
        val detail: String,
        val severity: Int,
        val joints: List<PoseOverlayView.JointPoint>
    )

    data class SavedSetReplay(
        val exerciseName: String,
        val recordedAt: String,
        val weightKg: Float,
        val completedReps: Int,
        val plannedReps: Int,
        val stateClass: String,
        val nextWeightKg: Float,
        val nextReps: Int,
        val nextRestSec: Int,
        val vbtDropPct: Float,
        val peakTremorRatio: Float,
        val valgusViolationPct: Float,
        val coachingAdvice: String,
        val frames: List<ReplayFrame>
    )

    fun hasSavedReplay(context: Context): Boolean {
        val dir = File(context.filesDir, REPLAY_DIR)
        val meta = File(dir, META_FILE)
        return meta.exists() && meta.length() > 50L
    }

    fun startSetRecording(context: Context, exerciseName: String, weightKg: Float, plannedReps: Int) {
        val dir = File(context.filesDir, REPLAY_DIR)
        synchronized(stateLock) {
            recording = true
            startMs = System.currentTimeMillis()
            lastCapturedMs = 0L
            frameCounter = 0
            activeExerciseName = exerciseName
            activeWeightKg = weightKg
            activePlannedReps = plannedReps
            recordedFramesMeta.clear()
        }
        writeExecutor.execute {
            try {
                if (dir.exists()) {
                    dir.listFiles()?.forEach { it.delete() }
                } else {
                    dir.mkdirs()
                }
            } catch (_: Exception) {
            }
        }
    }

    /**
     * 세트 진행 중 카메라 분석 스레드에서 호출되어 ~10fps로 축소 JPEG와 33관절 좌표를 비동기 기록한다.
     * 원본 Bitmap은 소유권을 유지하지 않고 즉시 축소 복사본만 백그라운드 스레드로 넘겨 안전성을 보장한다.
     */
    fun captureFrameIfDue(
        context: Context,
        uprightBitmap: Bitmap,
        joints: List<PoseOverlayView.JointPoint>,
        feedback: String,
        detailAngles: String,
        severity: Int
    ) {
        if (!recording) return
        val now = System.currentTimeMillis()
        val idx: Int
        val elapsedMs: Long
        synchronized(stateLock) {
            if (!recording || frameCounter >= MAX_FRAMES_PER_SET) return
            if (now - lastCapturedMs < MIN_FRAME_INTERVAL_MS) return
            lastCapturedMs = now
            idx = frameCounter++
            elapsedMs = (now - startMs).coerceAtLeast(0L)
        }

        val targetW = 360
        val srcW = uprightBitmap.width.coerceAtLeast(1)
        val srcH = uprightBitmap.height.coerceAtLeast(1)
        val targetH = ((srcH.toFloat() / srcW.toFloat()) * targetW).toInt().coerceIn(160, 720)
        val scaled = try {
            Bitmap.createScaledBitmap(uprightBitmap, targetW, targetH, true)
        } catch (_: Throwable) {
            return
        }

        val jointsArr = JSONArray()
        for (p in joints) {
            jointsArr.put(p.x.toDouble())
            jointsArr.put(p.y.toDouble())
            jointsArr.put(p.visibility.toDouble())
        }

        val dir = File(context.filesDir, REPLAY_DIR)
        val fileName = String.format(Locale.US, "frame_%03d.jpg", idx)

        writeExecutor.execute {
            try {
                if (!dir.exists()) dir.mkdirs()
                val outFile = File(dir, fileName)
                FileOutputStream(outFile).use { fos ->
                    scaled.compress(Bitmap.CompressFormat.JPEG, 68, fos)
                }
                val meta = JSONObject().apply {
                    put("file", fileName)
                    put("t_ms", elapsedMs)
                    put("src_w", targetW)
                    put("src_h", targetH)
                    put("feedback", feedback)
                    put("detail", detailAngles)
                    put("severity", severity)
                    put("joints", jointsArr)
                }
                synchronized(stateLock) {
                    recordedFramesMeta.add(meta)
                }
            } catch (_: Exception) {
            } finally {
                scaled.recycle()
            }
        }
    }

    /**
     * 세트 종료 직후 녹화를 중단하고 Slow Path AI 코칭 조언과 함께 리플레이 메타데이터를 영구 저장한다.
     */
    fun stopAndFinalizeWithAdvice(
        context: Context,
        summary: FastSlowPathOrchestrator.SetSummary,
        decisionObj: JSONObject
    ) {
        synchronized(stateLock) {
            recording = false
        }

        val dir = File(context.filesDir, REPLAY_DIR)
        writeExecutor.execute {
            try {
                val framesSnapshot = synchronized(stateLock) {
                    recordedFramesMeta.sortedBy { it.optLong("t_ms", 0L) }
                }
                if (framesSnapshot.isEmpty()) return@execute

                val hazardCount = framesSnapshot.count { it.optInt("severity", 0) >= 2 }
                val cautionCount = framesSnapshot.count { it.optInt("severity", 0) == 1 }
                val stateClass = decisionObj.optString("state_class", "NORMAL_MAINTAIN")
                val baseReasoning = decisionObj.optString("clinical_assessment", decisionObj.optString("reasoning", "")).trim()
                val formNote = when {
                    hazardCount >= 3 -> "영상 후반부 무릎 내전/관절 위험 구간(${hazardCount}프레임)이 포착되었습니다. 위험구간 점프 버튼으로 해당 지점을 확인하고 중량을 낮춰 정렬을 교정하세요."
                    cautionCount >= 5 -> "좌우 어깨 비대칭 구간(${cautionCount}프레임)이 반복되었습니다. 거울이나 리플레이를 보며 양쪽 견갑 높이를 맞춰 보세요."
                    else -> "전체 가동범위에서 관절 정렬이 매우 안정적으로 유지되었습니다."
                }
                val fullAdvice = if (baseReasoning.isNotBlank()) "$baseReasoning\n$formNote" else formNote

                val framesArr = JSONArray()
                for (f in framesSnapshot) framesArr.put(f)

                val root = JSONObject().apply {
                    put("exercise_name", summary.exerciseName.ifBlank { activeExerciseName })
                    put("recorded_at", SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.KOREA).format(Date()))
                    put("weight_kg", summary.currentWeightKg.toDouble())
                    put("completed_reps", summary.completedReps)
                    put("planned_reps", summary.plannedReps)
                    put("state_class", stateClass)
                    put("next_target_weight_kg", decisionObj.optDouble("next_target_weight_kg", summary.currentWeightKg.toDouble()))
                    put("next_target_reps", decisionObj.optInt("next_target_reps", summary.plannedReps))
                    put("next_rest_sec", decisionObj.optInt("next_rest_sec", 60))
                    put("vbt_drop_pct", (summary.vbtDropRate * 100f).toDouble())
                    put("peak_tremor_ratio", summary.peakTremorRatio.toDouble())
                    put("valgus_violation_pct", (summary.valgusViolationRate * 100f).toDouble())
                    put("coaching_advice", fullAdvice)
                    put("frames", framesArr)
                }
                if (!dir.exists()) dir.mkdirs()
                File(dir, META_FILE).writeText(root.toString())
            } catch (_: Exception) {
            }
        }
    }

    fun loadSavedReplay(context: Context): SavedSetReplay? {
        val dir = File(context.filesDir, REPLAY_DIR)
        val metaFile = File(dir, META_FILE)
        if (!metaFile.exists()) return null
        return try {
            val root = JSONObject(metaFile.readText())
            val framesArr = root.optJSONArray("frames") ?: return null
            val frames = mutableListOf<ReplayFrame>()
            for (i in 0 until framesArr.length()) {
                val f = framesArr.getJSONObject(i)
                val imgFile = File(dir, f.optString("file"))
                if (!imgFile.exists()) continue
                val jArr = f.optJSONArray("joints")
                val joints = mutableListOf<PoseOverlayView.JointPoint>()
                if (jArr != null) {
                    var k = 0
                    while (k + 2 < jArr.length()) {
                        joints.add(
                            PoseOverlayView.JointPoint(
                                x = jArr.optDouble(k).toFloat(),
                                y = jArr.optDouble(k + 1).toFloat(),
                                visibility = jArr.optDouble(k + 2).toFloat()
                            )
                        )
                        k += 3
                    }
                }
                frames.add(
                    ReplayFrame(
                        imageFile = imgFile,
                        timeMs = f.optLong("t_ms", i * 100L),
                        srcWidth = f.optInt("src_w", 360),
                        srcHeight = f.optInt("src_h", 640),
                        feedback = f.optString("feedback", ""),
                        detail = f.optString("detail", ""),
                        severity = f.optInt("severity", 0),
                        joints = joints
                    )
                )
            }
            if (frames.isEmpty()) return null
            SavedSetReplay(
                exerciseName = root.optString("exercise_name", "운동"),
                recordedAt = root.optString("recorded_at", ""),
                weightKg = root.optDouble("weight_kg", 0.0).toFloat(),
                completedReps = root.optInt("completed_reps", 0),
                plannedReps = root.optInt("planned_reps", 0),
                stateClass = root.optString("state_class", "NORMAL_MAINTAIN"),
                nextWeightKg = root.optDouble("next_target_weight_kg", 0.0).toFloat(),
                nextReps = root.optInt("next_target_reps", 0),
                nextRestSec = root.optInt("next_rest_sec", 60),
                vbtDropPct = root.optDouble("vbt_drop_pct", 0.0).toFloat(),
                peakTremorRatio = root.optDouble("peak_tremor_ratio", 1.0).toFloat(),
                valgusViolationPct = root.optDouble("valgus_violation_pct", 0.0).toFloat(),
                coachingAdvice = root.optString("coaching_advice", ""),
                frames = frames
            )
        } catch (_: Exception) {
            null
        }
    }
}

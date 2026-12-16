package com.fitmate.mobile

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.view.View
import kotlin.math.max

/**
 * CameraX PreviewView 위에 MediaPipe 33개 관절 스켈레톤(뼈대 선/점)과
 * 실시간 전신 자세 피드백 HUD를 덧그리는 투명 오버레이 뷰.
 *
 * 왜 별도 스켈레톤 오버레이 뷰가 필요한가?
 * - 백그라운드에서 3D 관절각·Valgus·어깨 균형을 계산하더라도 카메라 화면 위에 시각적으로
 *   표시되지 않으면 사용자가 자세 교정 상태를 즉각 인지할 수 없기 때문.
 */
class PoseOverlayView(context: Context) : View(context) {

    data class JointPoint(val x: Float, val y: Float, val visibility: Float)

    companion object {
        // 상체·몸통·하체 핵심 골격 연결 쌍
        private val POSE_CONNECTIONS = arrayOf(
            11 to 12, // 좌-우 어깨
            11 to 13, 13 to 15, // 왼팔
            12 to 14, 14 to 16, // 오른팔
            11 to 23, 12 to 24, // 몸통 좌/우
            23 to 24, // 좌-우 골반
            23 to 25, 25 to 27, // 왼다리
            24 to 26, 26 to 28  // 오른다리
        )
    }

    @Volatile private var joints: List<JointPoint> = emptyList()
    @Volatile private var imageWidth: Int = 480
    @Volatile private var imageHeight: Int = 640
    @Volatile private var feedbackText: String = ""
    @Volatile private var detailAnglesText: String = ""
    @Volatile private var severityLevel: Int = 0 // 0=정상, 1=주의(어깨 기울기), 2=위험(무릎 내전)
    @Volatile var topHudOffsetDp: Int = 66
    @Volatile var showFeedbackBanner: Boolean = true
    @Volatile var useFitCenterMapping: Boolean = false
    @Volatile var showSkeleton: Boolean = true

    private val bonePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        strokeWidth = 7f
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }
    private val jointPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val hudBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(175, 11, 15, 25)
        style = Paint.Style.FILL
    }
    private val hudTitlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 36f
        isFakeBoldText = true
    }
    private val hudDetailPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#CBD5E1")
        textSize = 28f
    }

    fun updatePose(
        normalizedJoints: List<JointPoint>,
        srcWidth: Int,
        srcHeight: Int,
        feedback: String,
        detailAngles: String,
        severity: Int
    ) {
        joints = normalizedJoints
        if (srcWidth > 0 && srcHeight > 0) {
            imageWidth = srcWidth
            imageHeight = srcHeight
        }
        feedbackText = feedback
        detailAnglesText = detailAngles
        severityLevel = severity
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return

        val accentColor = when (severityLevel) {
            2 -> Color.parseColor("#EF4444") // 급성 위험: 빨강
            1 -> Color.parseColor("#FBBF24") // 주의: 노랑
            else -> Color.parseColor("#22D3EE") // 정상: 시안
        }

        // PreviewView(FILL_CENTER) 또는 리플레이 ImageView(FIT_CENTER) 비율에 맞춰 정규화 좌표를 픽셀로 변환
        val pts = joints
        if (showSkeleton && pts.size >= 29) {
            val scale = if (useFitCenterMapping) {
                kotlin.math.min(w / imageWidth.toFloat(), h / imageHeight.toFloat())
            } else {
                max(w / imageWidth.toFloat(), h / imageHeight.toFloat())
            }
            val scaledW = imageWidth * scale
            val scaledH = imageHeight * scale
            val offsetX = (w - scaledW) * 0.5f
            val offsetY = (h - scaledH) * 0.5f

            fun mapX(nx: Float): Float = offsetX + nx * scaledW
            fun mapY(ny: Float): Float = offsetY + ny * scaledH

            bonePaint.color = accentColor
            for ((a, b) in POSE_CONNECTIONS) {
                val pa = pts[a]
                val pb = pts[b]
                if (pa.visibility >= 0.45f && pb.visibility >= 0.45f) {
                    canvas.drawLine(mapX(pa.x), mapY(pa.y), mapX(pb.x), mapY(pb.y), bonePaint)
                }
            }

            jointPaint.color = Color.WHITE
            val keyIndices = intArrayOf(11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
            for (idx in keyIndices) {
                val p = pts[idx]
                if (p.visibility >= 0.45f) {
                    val cx = mapX(p.x)
                    val cy = mapY(p.y)
                    canvas.drawCircle(cx, cy, 11f, jointPaint)
                    jointPaint.color = accentColor
                    canvas.drawCircle(cx, cy, 7f, jointPaint)
                    jointPaint.color = Color.WHITE
                }
            }
        }

        // 상단 플로팅 HUD 버튼(종목 배지·카메라·코치·설정)과 겹치지 않도록 아래쪽 안전 오프셋에 컴팩트 배지 표시
        if (showFeedbackBanner && feedbackText.isNotBlank()) {
            val d = resources.displayMetrics.density
            val topY = topHudOffsetDp * d
            val padX = 14f * d
            val bannerH = if (detailAnglesText.isNotBlank()) 56f * d else 36f * d
            val hudRect = RectF(padX, topY, w - padX, topY + bannerH)
            canvas.drawRoundRect(hudRect, 14f * d, 14f * d, hudBgPaint)

            hudTitlePaint.textSize = 13.5f * d
            hudTitlePaint.color = accentColor
            canvas.drawText(feedbackText, padX + 12f * d, topY + 22f * d, hudTitlePaint)
            if (detailAnglesText.isNotBlank()) {
                hudDetailPaint.textSize = 11.5f * d
                canvas.drawText(detailAnglesText, padX + 12f * d, topY + 44f * d, hudDetailPaint)
            }
        }
    }
}

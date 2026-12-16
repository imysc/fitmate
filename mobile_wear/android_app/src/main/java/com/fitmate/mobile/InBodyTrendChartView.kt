package com.fitmate.mobile

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.view.View
import java.util.Locale

/**
 * 인바디 다회 측정 이력(골격근량 vs 체지방률)을 시각화하는 경량 네이티브 듀얼 라인 차트.
 *
 * 왜 외부 차트 라이브러리 대신 Canvas 기반 커스텀 뷰를 구현하는가?
 * - APK 크기와 빌드 의존성 증가 없이 다크 피트니스 디자인 시스템과 100% 일관된
 *   골격근(시안) · 체지방률(앰버) 장기 추세 그래프를 60fps로 즉시 렌더링하기 위함.
 */
class InBodyTrendChartView(context: Context) : View(context) {

    private var points: List<InBodyProfileRepository.InBodySnapshot> = emptyList()

    private val gridPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#243352")
        strokeWidth = 1.5f
    }
    private val muscleLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = UiDesignSystem.ACCENT_CYAN
        strokeWidth = 5f
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }
    private val fatLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = UiDesignSystem.ACCENT_AMBER
        strokeWidth = 5f
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }
    private val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = UiDesignSystem.TEXT_MUTED
        textSize = 26f
    }
    private val valuePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 25f
        isFakeBoldText = true
    }

    fun setHistory(history: List<InBodyProfileRepository.InBodySnapshot>) {
        // 최근 최대 12회 측정만 시간순 표시해 가독성 유지
        points = history.filter { it.skeletalMuscleKg != null || it.bodyFatPercent != null }.takeLast(12)
        invalidate()
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val desiredH = UiDesignSystem.dp(context, 152)
        val w = MeasureSpec.getSize(widthMeasureSpec)
        setMeasuredDimension(w, resolveSize(desiredH, heightMeasureSpec))
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (points.size < 2) return

        val padL = UiDesignSystem.dp(context, 14).toFloat()
        val padR = UiDesignSystem.dp(context, 14).toFloat()
        val padT = UiDesignSystem.dp(context, 28).toFloat()
        val padB = UiDesignSystem.dp(context, 28).toFloat()
        val chartW = (width - padL - padR).coerceAtLeast(10f)
        val chartH = (height - padT - padB).coerceAtLeast(10f)

        // 상단 범례
        valuePaint.color = UiDesignSystem.ACCENT_CYAN
        canvas.drawText("● 골격근량(kg)", padL, UiDesignSystem.dp(context, 16).toFloat(), valuePaint)
        valuePaint.color = UiDesignSystem.ACCENT_AMBER
        canvas.drawText("● 체지방률(%)", padL + UiDesignSystem.dp(context, 126), UiDesignSystem.dp(context, 16).toFloat(), valuePaint)

        // 수평 가이드라인 3선
        for (i in 0..2) {
            val y = padT + chartH * (i / 2f)
            canvas.drawLine(padL, y, width - padR, y, gridPaint)
        }

        val muscles = points.mapNotNull { it.skeletalMuscleKg }
        val fats = points.mapNotNull { it.bodyFatPercent }

        val mMin = (muscles.minOrNull() ?: 30f) - 1.0f
        val mMax = (muscles.maxOrNull() ?: 40f) + 1.0f
        val mSpan = (mMax - mMin).coerceAtLeast(2f)

        val fMin = (fats.minOrNull() ?: 10f) - 1.5f
        val fMax = (fats.maxOrNull() ?: 22f) + 1.5f
        val fSpan = (fMax - fMin).coerceAtLeast(3f)

        val stepX = chartW / (points.size - 1).coerceAtLeast(1)

        // 골격근량 라인 (Cyan)
        val mPath = Path()
        var mStarted = false
        var lastMX = 0f
        var lastMY = 0f
        var lastMVal: Float? = null
        points.forEachIndexed { idx, p ->
            val m = p.skeletalMuscleKg ?: return@forEachIndexed
            val x = padL + stepX * idx
            val y = padT + chartH * (1f - ((m - mMin) / mSpan))
            if (!mStarted) {
                mPath.moveTo(x, y)
                mStarted = true
            } else {
                mPath.lineTo(x, y)
            }
            lastMX = x
            lastMY = y
            lastMVal = m
        }
        if (mStarted) {
            canvas.drawPath(mPath, muscleLinePaint)
            dotPaint.color = UiDesignSystem.ACCENT_CYAN
            points.forEachIndexed { idx, p ->
                val m = p.skeletalMuscleKg ?: return@forEachIndexed
                val x = padL + stepX * idx
                val y = padT + chartH * (1f - ((m - mMin) / mSpan))
                canvas.drawCircle(x, y, 6.5f, dotPaint)
            }
            lastMVal?.let {
                valuePaint.color = UiDesignSystem.ACCENT_CYAN
                val txt = String.format(Locale.US, "%.1f", it)
                canvas.drawText(txt, (lastMX - 46f).coerceAtLeast(padL), (lastMY - 12f).coerceAtLeast(padT + 14f), valuePaint)
            }
        }

        // 체지방률 라인 (Amber)
        val fPath = Path()
        var fStarted = false
        var lastFX = 0f
        var lastFY = 0f
        var lastFVal: Float? = null
        points.forEachIndexed { idx, p ->
            val f = p.bodyFatPercent ?: return@forEachIndexed
            val x = padL + stepX * idx
            val y = padT + chartH * (1f - ((f - fMin) / fSpan))
            if (!fStarted) {
                fPath.moveTo(x, y)
                fStarted = true
            } else {
                fPath.lineTo(x, y)
            }
            lastFX = x
            lastFY = y
            lastFVal = f
        }
        if (fStarted) {
            canvas.drawPath(fPath, fatLinePaint)
            dotPaint.color = UiDesignSystem.ACCENT_AMBER
            points.forEachIndexed { idx, p ->
                val f = p.bodyFatPercent ?: return@forEachIndexed
                val x = padL + stepX * idx
                val y = padT + chartH * (1f - ((f - fMin) / fSpan))
                canvas.drawCircle(x, y, 6.5f, dotPaint)
            }
            lastFVal?.let {
                valuePaint.color = UiDesignSystem.ACCENT_AMBER
                val txt = String.format(Locale.US, "%.1f%%", it)
                canvas.drawText(txt, (lastFX - 62f).coerceAtLeast(padL), (lastFY + 26f).coerceAtMost(height - padB + 4f), valuePaint)
            }
        }

        // 하단 시작/중간/최근 날짜 라벨
        val bottomY = height - UiDesignSystem.dp(context, 6).toFloat()
        val firstDate = shortMonthDay(points.first().measuredAt)
        val midDate = shortMonthDay(points[points.size / 2].measuredAt)
        val lastDate = shortMonthDay(points.last().measuredAt)
        canvas.drawText(firstDate, padL, bottomY, labelPaint)
        canvas.drawText(midDate, padL + chartW * 0.45f, bottomY, labelPaint)
        canvas.drawText(lastDate, (width - padR - labelPaint.measureText(lastDate)), bottomY, labelPaint)
    }

    private fun shortMonthDay(iso: String): String {
        val parts = iso.split("-")
        return if (parts.size == 3) "${parts[0].takeLast(2)}.${parts[1]}.${parts[2]}" else iso
    }
}

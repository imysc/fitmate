package com.fitmate.mobile

import android.content.Context
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.view.Gravity
import android.view.ViewGroup
import android.widget.LinearLayout
import android.widget.TextView

/**
 * FitMate 다크 피트니스 디자인 시스템.
 *
 * 왜 별도 UI 스타일 모듈로 분리하는가?
 * - 메인 코칭 HUD와 전체화면 종합 리포트가 동일한 색상 토큰·카드 라운딩·타이포그래피 위계를
 *   공유해 개발자 디버그 화면이 아닌 상용 피트니스 코칭 앱 수준의 가독성을 확보하기 위함.
 */
object UiDesignSystem {

    // 핵심 컬러 토큰 (고대비 다크 피트니스 테마)
    val BG_CANVAS = Color.parseColor("#090D16")
    val BG_CARD = Color.parseColor("#131B2E")
    val BG_CARD_INNER = Color.parseColor("#1B263F")
    val BG_OVERLAY_HUD = Color.parseColor("#B80B1120")
    val STROKE_SUBTLE = Color.parseColor("#233252")
    val STROKE_AI = Color.parseColor("#4F46E5")

    val ACCENT_CYAN = Color.parseColor("#22D3EE")
    val ACCENT_EMERALD = Color.parseColor("#10B981")
    val ACCENT_INDIGO = Color.parseColor("#6366F1")
    val ACCENT_VIOLET = Color.parseColor("#A78BFA")
    val ACCENT_AMBER = Color.parseColor("#F59E0B")
    val ACCENT_CORAL = Color.parseColor("#F43F5E")

    val TEXT_PRIMARY = Color.parseColor("#F8FAFC")
    val TEXT_SECONDARY = Color.parseColor("#CBD5E1")
    val TEXT_MUTED = Color.parseColor("#94A3B8")

    fun dp(context: Context, value: Int): Int {
        return (value * context.resources.displayMetrics.density).toInt()
    }

    fun roundedBg(
        fillColor: Int,
        cornerDp: Int = 16,
        strokeColor: Int? = null,
        strokeWidthDp: Int = 1,
        context: Context
    ): GradientDrawable {
        return GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            setColor(fillColor)
            cornerRadius = dp(context, cornerDp).toFloat()
            if (strokeColor != null) {
                setStroke(dp(context, strokeWidthDp), strokeColor)
            }
        }
    }

    fun cardContainer(
        context: Context,
        fillColor: Int = BG_CARD,
        strokeColor: Int = STROKE_SUBTLE,
        cornerDp: Int = 18,
        padH: Int = 18,
        padV: Int = 16
    ): LinearLayout {
        return LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            background = roundedBg(fillColor, cornerDp, strokeColor, 1, context)
            setPadding(dp(context, padH), dp(context, padV), dp(context, padH), dp(context, padV))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply {
                bottomMargin = dp(context, 14)
            }
        }
    }

    fun pillText(
        context: Context,
        label: String,
        bgColor: Int,
        textColor: Int,
        textSizeSp: Float = 11.5f,
        padH: Int = 10,
        padV: Int = 5
    ): TextView {
        return TextView(context).apply {
            text = label
            setTextColor(textColor)
            textSize = textSizeSp
            typeface = Typeface.DEFAULT_BOLD
            background = roundedBg(bgColor, 50, null, 0, context)
            setPadding(dp(context, padH), dp(context, padV), dp(context, padH), dp(context, padV))
        }
    }

    fun actionPillButton(
        context: Context,
        label: String,
        fillColor: Int,
        textColor: Int = TEXT_PRIMARY,
        strokeColor: Int? = null,
        textSizeSp: Float = 13.5f,
        heightDp: Int = 46,
        onClick: () -> Unit
    ): TextView {
        return TextView(context).apply {
            text = label
            setTextColor(textColor)
            textSize = textSizeSp
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            background = roundedBg(fillColor, 14, strokeColor, 1, context)
            minHeight = dp(context, heightDp)
            setPadding(dp(context, 14), dp(context, 10), dp(context, 14), dp(context, 10))
            isClickable = true
            isFocusable = true
            setOnClickListener { onClick() }
        }
    }

    fun kpiTile(
        context: Context,
        label: String,
        value: String,
        subLabel: String = "",
        accentColor: Int = TEXT_PRIMARY
    ): LinearLayout {
        return LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            background = roundedBg(BG_CARD_INNER, 14, STROKE_SUBTLE, 1, context)
            setPadding(dp(context, 10), dp(context, 12), dp(context, 10), dp(context, 12))

            addView(TextView(context).apply {
                text = label
                setTextColor(TEXT_MUTED)
                textSize = 11f
                gravity = Gravity.CENTER
            })
            addView(TextView(context).apply {
                text = value
                setTextColor(accentColor)
                textSize = 18f
                typeface = Typeface.DEFAULT_BOLD
                gravity = Gravity.CENTER
                setPadding(0, dp(context, 4), 0, dp(context, 2))
            })
            if (subLabel.isNotBlank()) {
                addView(TextView(context).apply {
                    text = subLabel
                    setTextColor(TEXT_SECONDARY)
                    textSize = 10.5f
                    gravity = Gravity.CENTER
                    maxLines = 2
                })
            }
        }
    }

    fun sectionHeaderRow(
        context: Context,
        title: String,
        badgeText: String? = null,
        badgeBg: Int = Color.parseColor("#1E293B"),
        badgeTextColor: Int = ACCENT_CYAN
    ): LinearLayout {
        return LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, 0, 0, dp(context, 12))

            addView(TextView(context).apply {
                text = title
                setTextColor(TEXT_PRIMARY)
                textSize = 15.5f
                typeface = Typeface.DEFAULT_BOLD
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            })
            if (!badgeText.isNullOrBlank()) {
                addView(pillText(context, badgeText, badgeBg, badgeTextColor, 11f, 9, 4))
            }
        }
    }

    fun divider(context: Context): android.view.View {
        return android.view.View(context).apply {
            setBackgroundColor(STROKE_SUBTLE)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                dp(context, 1)
            ).apply {
                topMargin = dp(context, 10)
                bottomMargin = dp(context, 10)
            }
        }
    }
}

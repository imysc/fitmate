package com.fitmate.mobile

import android.graphics.Color
import android.graphics.Typeface
import android.os.Bundle
import android.view.Gravity
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.EditText
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch

/**
 * 내 인바디·운동·식단·수면 실데이터 기반 대화형 헬스케어 AI 코치 화면.
 */
class CoachChatActivity : AppCompatActivity() {

    companion object {
        const val EXTRA_FOCUS_DATE = "extra_focus_date"
    }

    private var focusDate: String = DailyReportRepository.todayDate()
    private lateinit var messagesColumn: LinearLayout
    private lateinit var chatScroll: ScrollView
    private lateinit var inputEt: EditText
    private lateinit var sendBtn: TextView
    private var isSending = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        focusDate = intent.getStringExtra(EXTRA_FOCUS_DATE)?.takeIf { it.isNotBlank() }
            ?: DailyReportRepository.todayDate()

        window.statusBarColor = UiDesignSystem.BG_CANVAS
        window.navigationBarColor = UiDesignSystem.BG_CANVAS
        window.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE)

        buildLayout()
        renderConversation()
    }

    private fun buildLayout() {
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
                UiDesignSystem.dp(this@CoachChatActivity, 16),
                UiDesignSystem.dp(this@CoachChatActivity, 14),
                UiDesignSystem.dp(this@CoachChatActivity, 16),
                UiDesignSystem.dp(this@CoachChatActivity, 10)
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
                UiDesignSystem.dp(this@CoachChatActivity, 44),
                UiDesignSystem.dp(this@CoachChatActivity, 40)
            )
        }

        val titleCol = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginStart = UiDesignSystem.dp(this@CoachChatActivity, 12)
                marginEnd = UiDesignSystem.dp(this@CoachChatActivity, 8)
            }
            addView(TextView(this@CoachChatActivity).apply {
                text = "💬 FitMate 헬스케어 코치"
                setTextColor(UiDesignSystem.TEXT_PRIMARY)
                textSize = 16f
                typeface = Typeface.DEFAULT_BOLD
            })
            addView(TextView(this@CoachChatActivity).apply {
                text = buildLiveContextSubtitle()
                setTextColor(UiDesignSystem.ACCENT_CYAN)
                textSize = 11f
            })
        }

        val clearBtn = UiDesignSystem.actionPillButton(
            context = this,
            label = "새 대화",
            fillColor = UiDesignSystem.BG_CARD,
            textColor = UiDesignSystem.TEXT_MUTED,
            strokeColor = UiDesignSystem.STROKE_SUBTLE,
            textSizeSp = 11.5f,
            heightDp = 36
        ) {
            FitMateChatEngine.clearHistory(this)
            renderConversation()
        }

        header.addView(backBtn)
        header.addView(titleCol)
        header.addView(clearBtn)
        root.addView(header)

        // 대화 메시지 영역
        messagesColumn = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(
                UiDesignSystem.dp(this@CoachChatActivity, 16),
                UiDesignSystem.dp(this@CoachChatActivity, 8),
                UiDesignSystem.dp(this@CoachChatActivity, 16),
                UiDesignSystem.dp(this@CoachChatActivity, 16)
            )
        }
        chatScroll = ScrollView(this).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f)
            isVerticalScrollBarEnabled = false
            addView(messagesColumn)
        }
        root.addView(chatScroll)

        // 하단 입력 바
        val inputBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setBackgroundColor(UiDesignSystem.BG_CARD)
            setPadding(
                UiDesignSystem.dp(this@CoachChatActivity, 12),
                UiDesignSystem.dp(this@CoachChatActivity, 10),
                UiDesignSystem.dp(this@CoachChatActivity, 12),
                UiDesignSystem.dp(this@CoachChatActivity, 12)
            )
        }

        inputEt = EditText(this).apply {
            hint = "내 기록 기반으로 무엇이든 물어보세요..."
            setHintTextColor(UiDesignSystem.TEXT_MUTED)
            setTextColor(UiDesignSystem.TEXT_PRIMARY)
            textSize = 14f
            maxLines = 3
            background = UiDesignSystem.roundedBg(
                UiDesignSystem.BG_CARD_INNER,
                14,
                UiDesignSystem.STROKE_SUBTLE,
                1,
                this@CoachChatActivity
            )
            setPadding(
                UiDesignSystem.dp(this@CoachChatActivity, 14),
                UiDesignSystem.dp(this@CoachChatActivity, 10),
                UiDesignSystem.dp(this@CoachChatActivity, 14),
                UiDesignSystem.dp(this@CoachChatActivity, 10)
            )
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = UiDesignSystem.dp(this@CoachChatActivity, 8)
            }
        }

        sendBtn = UiDesignSystem.actionPillButton(
            context = this,
            label = "전송",
            fillColor = UiDesignSystem.ACCENT_INDIGO,
            textColor = Color.WHITE,
            strokeColor = UiDesignSystem.ACCENT_VIOLET,
            textSizeSp = 13.5f,
            heightDp = 42
        ) {
            val q = inputEt.text.toString().trim()
            if (q.isNotEmpty()) {
                inputEt.setText("")
                sendQuestion(q)
            }
        }

        inputBar.addView(inputEt)
        inputBar.addView(sendBtn)
        root.addView(inputBar)
        setContentView(root)
    }

    private fun buildLiveContextSubtitle(): String {
        val data = DailyReportRepository.getStructuredReportViewData(this, focusDate)
        val tags = mutableListOf<String>()
        if (data.inbodyHistory.isNotEmpty()) tags.add("인바디 ${data.inbodyHistory.size}회")
        if (data.exercises.isNotEmpty()) tags.add("운동 ${data.exercises.size}종목")
        if (data.diet != null) tags.add("식단 ${data.diet.totalKcal}kcal")
        tags.add("회복 ${data.readiness.score}점")
        return "연동 문맥: ${tags.joinToString(" · ")}"
    }

    private fun renderConversation(showTypingBubble: Boolean = false) {
        messagesColumn.removeAllViews()
        val history = FitMateChatEngine.loadHistory(this)

        if (history.isEmpty() && !showTypingBubble) {
            messagesColumn.addView(buildWelcomeCard())
        } else {
            for (msg in history) {
                messagesColumn.addView(buildMessageBubble(msg))
            }
        }

        if (showTypingBubble) {
            val typing = UiDesignSystem.cardContainer(
                context = this,
                fillColor = UiDesignSystem.BG_CARD,
                strokeColor = UiDesignSystem.STROKE_AI,
                cornerDp = 16,
                padH = 14,
                padV = 12
            )
            typing.addView(TextView(this).apply {
                text = "✨ 내 인바디 · 운동 · 식단 · 회복 기록을 분석해 답변 작성 중..."
                setTextColor(UiDesignSystem.ACCENT_VIOLET)
                textSize = 13f
            })
            messagesColumn.addView(typing)
        }

        chatScroll.post { chatScroll.fullScroll(ScrollView.FOCUS_DOWN) }
    }

    private fun buildWelcomeCard(): LinearLayout {
        val card = UiDesignSystem.cardContainer(
            context = this,
            fillColor = Color.parseColor("#131C33"),
            strokeColor = UiDesignSystem.STROKE_AI
        )
        card.addView(TextView(this).apply {
            text = "내 건강 데이터를 모두 알고 있는 전담 코치"
            setTextColor(Color.WHITE)
            textSize = 16.5f
            typeface = Typeface.DEFAULT_BOLD
            setPadding(0, 0, 0, UiDesignSystem.dp(this@CoachChatActivity, 6))
        })
        card.addView(TextView(this).apply {
            text = "수치를 일일이 적지 않아도 인바디 장기 추세·플릭 운동 기록·필라이즈 식단·회복 점수를 자동 참조해 답해드립니다."
            setTextColor(UiDesignSystem.TEXT_SECONDARY)
            textSize = 13f
            setLineSpacing(0f, 1.45f)
            setPadding(0, 0, 0, UiDesignSystem.dp(this@CoachChatActivity, 14))
        })

        val starters = listOf(
            "오늘 식단 보고 단백질 채우고 나트륨 줄일 저녁 추천해줘",
            "내 인바디 11회 변화 추세 보고 앞으로 감량/증량 전략 짜줘",
            "오늘 회복 점수와 어제 운동량 기준으로 다음 루틴 추천해줘",
            "상·하체 불균형 개선할 하체 루틴과 목표 중량 짜줘"
        )
        for (q in starters) {
            val chip = TextView(this).apply {
                text = "▸ $q"
                setTextColor(UiDesignSystem.ACCENT_CYAN)
                textSize = 13f
                background = UiDesignSystem.roundedBg(
                    UiDesignSystem.BG_CARD_INNER,
                    12,
                    Color.parseColor("#1E4B63"),
                    1,
                    this@CoachChatActivity
                )
                setPadding(
                    UiDesignSystem.dp(this@CoachChatActivity, 12),
                    UiDesignSystem.dp(this@CoachChatActivity, 10),
                    UiDesignSystem.dp(this@CoachChatActivity, 12),
                    UiDesignSystem.dp(this@CoachChatActivity, 10)
                )
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply {
                    bottomMargin = UiDesignSystem.dp(this@CoachChatActivity, 8)
                }
                setOnClickListener { sendQuestion(q) }
            }
            card.addView(chip)
        }
        return card
    }

    private fun buildMessageBubble(msg: FitMateChatEngine.ChatMessage): LinearLayout {
        val isUser = (msg.role == "user")
        val wrapper = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = if (isUser) Gravity.END else Gravity.START
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply {
                bottomMargin = UiDesignSystem.dp(this@CoachChatActivity, 12)
            }
        }

        val bubble = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = UiDesignSystem.roundedBg(
                fillColor = if (isUser) Color.parseColor("#1D4ED8") else UiDesignSystem.BG_CARD,
                cornerDp = 16,
                strokeColor = if (isUser) null else UiDesignSystem.STROKE_SUBTLE,
                strokeWidthDp = 1,
                context = this@CoachChatActivity
            )
            setPadding(
                UiDesignSystem.dp(this@CoachChatActivity, 14),
                UiDesignSystem.dp(this@CoachChatActivity, 11),
                UiDesignSystem.dp(this@CoachChatActivity, 14),
                UiDesignSystem.dp(this@CoachChatActivity, 11)
            )
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply {
                if (isUser) marginStart = UiDesignSystem.dp(this@CoachChatActivity, 44)
                else marginEnd = UiDesignSystem.dp(this@CoachChatActivity, 20)
            }
        }

        bubble.addView(TextView(this).apply {
            text = msg.text
            setTextColor(Color.WHITE)
            textSize = 13.8f
            setLineSpacing(0f, 1.48f)
        })

        // 코치 답변이 인용한 실데이터 근거 칩 표시
        if (!isUser && msg.referencedMetrics.isNotEmpty()) {
            val chipRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
            msg.referencedMetrics.forEachIndexed { idx, ref ->
                chipRow.addView(
                    UiDesignSystem.pillText(
                        this,
                        ref,
                        Color.parseColor("#11263B"),
                        UiDesignSystem.ACCENT_CYAN,
                        10.5f,
                        8,
                        4
                    ).apply {
                        layoutParams = LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                            ViewGroup.LayoutParams.WRAP_CONTENT
                        ).apply {
                            if (idx < msg.referencedMetrics.lastIndex) marginEnd = UiDesignSystem.dp(this@CoachChatActivity, 5)
                        }
                    }
                )
            }
            val hScroll = HorizontalScrollView(this).apply {
                isHorizontalScrollBarEnabled = false
                setPadding(0, UiDesignSystem.dp(this@CoachChatActivity, 9), 0, 0)
                addView(chipRow)
            }
            bubble.addView(hScroll)
        }

        wrapper.addView(bubble)

        // 클릭 가능한 추천 후속 질문 칩
        if (!isUser && msg.suggestedFollowups.isNotEmpty()) {
            val followRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
            msg.suggestedFollowups.forEachIndexed { idx, fq ->
                followRow.addView(
                    UiDesignSystem.pillText(
                        this,
                        "💬 $fq",
                        UiDesignSystem.BG_CARD_INNER,
                        UiDesignSystem.TEXT_SECONDARY,
                        11.5f,
                        10,
                        6
                    ).apply {
                        isClickable = true
                        setOnClickListener { sendQuestion(fq) }
                        layoutParams = LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                            ViewGroup.LayoutParams.WRAP_CONTENT
                        ).apply {
                            if (idx < msg.suggestedFollowups.lastIndex) marginEnd = UiDesignSystem.dp(this@CoachChatActivity, 6)
                        }
                    }
                )
            }
            val fScroll = HorizontalScrollView(this).apply {
                isHorizontalScrollBarEnabled = false
                setPadding(0, UiDesignSystem.dp(this@CoachChatActivity, 6), 0, 0)
                addView(followRow)
            }
            wrapper.addView(fScroll)
        }

        return wrapper
    }

    private fun sendQuestion(question: String) {
        if (isSending) return
        isSending = true
        sendBtn.alpha = 0.5f
        CoroutineScope(Dispatchers.IO).launch {
            runOnUiThread { renderConversation(showTypingBubble = true) }
            FitMateChatEngine.askCoachSync(this@CoachChatActivity, question, focusDate)
            runOnUiThread {
                isSending = false
                sendBtn.alpha = 1.0f
                renderConversation(showTypingBubble = false)
            }
        }
    }
}

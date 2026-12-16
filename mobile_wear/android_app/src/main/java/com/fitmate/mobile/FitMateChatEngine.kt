package com.fitmate.mobile

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * 사용자의 실데이터(인바디 11회 시계열·최근 7일 Fleek 운동·FitMate 자세/피로·필라이즈 식단·수면 회복 점수)를
 * 실시간 문맥으로 자동 주입해 상담하는 대화형 헬스케어 AI 코치 엔진.
 *
 * 왜 일반 범용 챗봇과 달리 전체 건강 JSON 스냅샷과 구조화 응답(JSON)을 강제하는가?
 * - 사용자가 수치들을 일일이 타이핑하지 않아도 "오늘 저녁 뭐 먹을까?" 같은 자연어 질문에
 *   실제 단백질·나트륨·운동 볼륨·인바디 추세를 근거로 구체적 숫자가 담긴 답변과 근거 배지를 제공하기 위함.
 */
object FitMateChatEngine {

    private const val HISTORY_FILE = "coach_chat_history.json"
    private val MODEL_CANDIDATES = listOf("gemini-3.5-flash-lite", "gemini-flash-latest")
    private val lock = Any()

    data class ChatMessage(
        val role: String, // "user" or "assistant"
        val text: String,
        val timeLabel: String,
        val referencedMetrics: List<String> = emptyList(),
        val suggestedFollowups: List<String> = emptyList()
    ) {
        fun toJson(): JSONObject = JSONObject().apply {
            put("role", role)
            put("text", text)
            put("time_label", timeLabel)
            put("referenced_metrics", JSONArray(referencedMetrics))
            put("suggested_followups", JSONArray(suggestedFollowups))
        }
    }

    fun loadHistory(context: Context): List<ChatMessage> = synchronized(lock) {
        val file = File(context.filesDir, HISTORY_FILE)
        if (!file.exists()) return emptyList()
        return try {
            val arr = JSONObject(file.readText()).optJSONArray("messages") ?: return emptyList()
            val out = mutableListOf<ChatMessage>()
            for (i in 0 until arr.length()) {
                val o = arr.getJSONObject(i)
                out.add(
                    ChatMessage(
                        role = o.optString("role", "assistant"),
                        text = o.optString("text", ""),
                        timeLabel = o.optString("time_label", ""),
                        referencedMetrics = jsonArrayToList(o.optJSONArray("referenced_metrics")),
                        suggestedFollowups = jsonArrayToList(o.optJSONArray("suggested_followups"))
                    )
                )
            }
            out
        } catch (_: Exception) {
            emptyList()
        }
    }

    fun appendMessage(context: Context, msg: ChatMessage) = synchronized(lock) {
        val list = loadHistory(context).toMutableList()
        list.add(msg)
        val trimmed = list.takeLast(24)
        val arr = JSONArray()
        for (m in trimmed) arr.put(m.toJson())
        File(context.filesDir, HISTORY_FILE).writeText(JSONObject().put("messages", arr).toString(2))
    }

    fun clearHistory(context: Context) = synchronized(lock) {
        File(context.filesDir, HISTORY_FILE).delete()
    }

    /**
     * 사용자 질문을 저장하고, 최신 통합 건강 JSON 문맥 + 최근 대화 이력을 함께 Gemini API에 전송해
     * 실데이터 근거 기반 한국어 코칭 응답을 생성·저장한다.
     */
    fun askCoachSync(context: Context, userQuestion: String, focusDate: String): ChatMessage {
        val nowTime = SimpleDateFormat("HH:mm", Locale.KOREA).format(Date())
        val userMsg = ChatMessage(role = "user", text = userQuestion.trim(), timeLabel = nowTime)
        appendMessage(context, userMsg)

        val apiKey = BuildConfig.GEMINI_API_KEY.trim()
        val healthContextJson = DailyReportRepository.buildGeminiPayloadForDate(context, focusDate)

        if (apiKey.isEmpty()) {
            val fallback = buildOfflineFallbackReply(context, focusDate, nowTime)
            appendMessage(context, fallback)
            return fallback
        }

        val recentHistory = loadHistory(context).takeLast(7) // 방금 추가한 user 메시지 포함 최근 7건
        val systemPrompt = """
            당신은 사용자의 운동·식단·수면·인바디 전체 기록을 꿰뚫고 있는 전담 퍼스널 헬스케어 AI 코치 'FitMate'입니다.
            아래 제공되는 사용자의 실제 건강 데이터 JSON(비식별)을 반드시 근거로 삼아 질문에 실용적이고 친절하게 한국어로 답변하세요.

            규칙:
            1) 답변은 모바일에서 읽기 쉽게 3~5문장 또는 짧은 항목으로 간결하게 작성하고, 반드시 사용자의 실제 수치(예: 체중, 골격근, 체지방률, 나트륨, 단백질, 운동 볼륨, 회복 점수 등)를 구체적으로 인용하세요.
            2) 마크다운 기호(**, ##)를 쓰지 말고 깔끔한 일반 문장과 줄바꿈만 사용하세요.
            3) 반드시 아래 JSON 스키마만 출력하세요:
            {
              "reply": "사용자에게 전하는 실제 코칭 답변 본문",
              "referenced_metrics": ["근거 지표 칩 1 (예: 단백질 164g)", "근거 지표 칩 2 (예: 나트륨 4,300mg)", "근거 지표 칩 3"],
              "suggested_followups": ["이어서 물어볼 만한 추천 질문 1 (20자 내외)", "추천 질문 2 (20자 내외)"]
            }

            [사용자 최신 통합 건강 데이터 JSON]
            $healthContextJson
        """.trimIndent()

        var lastErr = ""
        for (model in MODEL_CANDIDATES) {
            val reply = callGeminiChat(model, apiKey, systemPrompt, recentHistory, nowTime)
            if (reply != null) {
                appendMessage(context, reply)
                return reply
            }
            lastErr = model
        }

        val fallback = buildOfflineFallbackReply(context, focusDate, nowTime, "네트워크/API 일시 오류($lastErr)")
        appendMessage(context, fallback)
        return fallback
    }

    private fun callGeminiChat(
        model: String,
        apiKey: String,
        systemPrompt: String,
        history: List<ChatMessage>,
        nowTime: String
    ): ChatMessage? {
        var conn: HttpURLConnection? = null
        return try {
            val url = URL("https://generativelanguage.googleapis.com/v1beta/models/$model:generateContent?key=$apiKey")
            conn = (url.openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 10_000
                readTimeout = 28_000
                doOutput = true
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
            }

            val contentsArr = JSONArray()
            for (m in history) {
                val apiRole = if (m.role == "user") "user" else "model"
                contentsArr.put(
                    JSONObject()
                        .put("role", apiRole)
                        .put("parts", JSONArray().put(JSONObject().put("text", m.text)))
                )
            }

            val reqBody = JSONObject().apply {
                put("systemInstruction", JSONObject().put("parts", JSONArray().put(JSONObject().put("text", systemPrompt))))
                put("contents", contentsArr)
                put(
                    "generationConfig",
                    JSONObject()
                        .put("temperature", 0.45)
                        .put("maxOutputTokens", 1200)
                        .put("responseMimeType", "application/json")
                )
            }

            conn.outputStream.use { it.write(reqBody.toString().toByteArray(Charsets.UTF_8)) }
            if (conn.responseCode !in 200..299) return null

            val bodyStr = conn.inputStream.bufferedReader(Charsets.UTF_8).use { it.readText() }
            val text = JSONObject(bodyStr)
                .optJSONArray("candidates")
                ?.optJSONObject(0)
                ?.optJSONObject("content")
                ?.optJSONArray("parts")
                ?.optJSONObject(0)
                ?.optString("text")
                .orEmpty()
                .trim()
            if (text.isBlank()) return null

            val cleaned = text.removePrefix("```json").removePrefix("```").removeSuffix("```").trim()
            val s = cleaned.indexOf('{')
            val e = cleaned.lastIndexOf('}')
            if (s < 0 || e <= s) return null
            val obj = JSONObject(cleaned.substring(s, e + 1))

            val replyText = obj.optString("reply").trim()
            if (replyText.isBlank()) return null

            ChatMessage(
                role = "assistant",
                text = replyText,
                timeLabel = nowTime,
                referencedMetrics = jsonArrayToList(obj.optJSONArray("referenced_metrics")).take(4),
                suggestedFollowups = jsonArrayToList(obj.optJSONArray("suggested_followups")).take(3)
            )
        } catch (_: Exception) {
            null
        } finally {
            conn?.disconnect()
        }
    }

    private fun buildOfflineFallbackReply(
        context: Context,
        focusDate: String,
        nowTime: String,
        reason: String? = null
    ): ChatMessage {
        val data = DailyReportRepository.getStructuredReportViewData(context, focusDate)
        val sb = StringBuilder()
        if (reason != null) sb.appendLine("현재 오프라인 기본 모드로 요약해 드립니다. ($reason)")
        sb.appendLine("• 오늘 회복 점수: ${data.readiness.score}점 (${data.readiness.gradeLabel})")
        sb.appendLine("• 권장 강도: ${data.readiness.intensityGuidance}")
        data.inbody?.let { sb.appendLine("• 최신 인바디: ${it.shortSummary()}") }
        data.diet?.let { sb.appendLine("• 식단 기록: ${it.shortSummary()}") }
        return ChatMessage(
            role = "assistant",
            text = sb.toString().trim(),
            timeLabel = nowTime,
            referencedMetrics = listOf("회복 ${data.readiness.score}점", data.goalModeTitle),
            suggestedFollowups = listOf("오늘 저녁 단백질 식단 추천해줘", "내일 추천 운동 루틴 알려줘")
        )
    }

    private fun jsonArrayToList(arr: JSONArray?): List<String> {
        if (arr == null) return emptyList()
        val out = mutableListOf<String>()
        for (i in 0 until arr.length()) {
            val s = arr.optString(i).trim()
            if (s.isNotBlank()) out.add(s)
        }
        return out
    }
}

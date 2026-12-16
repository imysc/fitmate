package com.fitmate.mobile

import org.json.JSONArray
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL

/**
 * Tier 3 Deep Coaching Report 전용 Gemini API 클라이언트 (지연 허용 2~5초 구간).
 *
 * 왜 실시간 운동 제어는 온디바이스로 두고 리포트 합성만 Gemini API로 분리하는가?
 * - 실시간 부상 차단(<=90ms)과 카메라 원본 영상은 온디바이스에 남겨 지연·프라이버시를 보장하고,
 *   지연 허용성이 높은 일일·주간 종합 리포트에는 비식별 수치 JSON만 전송해
 *   S24+ RAM(LMK) 부담 없이 최상급 스포츠과학 한국어 분석 품질을 확보하기 위함.
 */
object GeminiReportClient {

    private val MODEL_CANDIDATES = listOf(
        "gemini-3.5-flash-lite",
        "gemini-flash-latest",
        "gemini-3.1-flash-lite"
    )

    data class GeminiReportResult(
        val success: Boolean,
        val modelUsed: String,
        val formattedSection: String,
        val rawJson: String? = null,
        val errorMessage: String? = null
    )

    /**
     * 비식별화된 당일 운동·FitMate 피로·인바디·최근 7일 추세 JSON을 Gemini API로 전송하고
     * 엄격한 JSON 스키마로 구조화된 맞춤형 한국어 리포트를 생성한다.
     */
    fun generateStructuredDailyReport(apiKey: String, payloadJson: JSONObject): GeminiReportResult {
        val cleanKey = apiKey.trim()
        if (cleanKey.isEmpty()) {
            return GeminiReportResult(
                success = false,
                modelUsed = "NONE",
                formattedSection = "",
                errorMessage = "Gemini API 키가 입력되지 않았습니다."
            )
        }

        val systemInstruction = """
            당신은 스포츠의학·NSCA CSCS 자격 수준의 퍼스널 트레이닝 AI 코치 'FitMate'입니다.
            입력된 비식별 운동·자세·인바디·최근 7일 추세 JSON 데이터를 교차 분석해
            사용자가 바로 실천할 수 있는 한국어 종합 운동 리포트를 작성하세요.

            반드시 아래 JSON 스키마만 출력하세요 (마크다운 코드블록·불필요한 서론 금지):
            {
              "headline": "운동·식단·수면회복·체성분 핵심을 짚는 한 줄 타이틀 (25자 이내)",
              "overall_evaluation": "플릭 운동 볼륨·FitMate 자세/피로 점수와 today_sleep_recovery/daily_readiness(수면·회복 점수)를 종합한 총평 (3문장)",
              "inbody_workout_synergy": "최신 인바디 수치와 inbody_history_trend 장기 시계열 변화(골격근 증감 vs 체지방·내장지방·복부지방률 변화, 상·하체 및 좌·우 신체 균형)를 운동 볼륨과 교차 분석 (3문장)",
              "diet_workout_balance": "필라이즈 식단(today_pillyze_diet의 섭취 칼로리·탄/단/지·당류·포화지방·나트륨·활동소모)이 인바디 기초대사량과 운동 볼륨 대비 과잉/적정/부족했는지 정량 평가 (2~3문장)",
              "trend_7day_insight": "최근 7일 누적 운동·식단 기록의 빈도·볼륨 추세·부위 편중·과훈련 리스크 평가 (2문장)",
              "next_session_prescription": [
                "daily_readiness(회복 점수)를 반영한 다음 세션 구체적 처방 1 (종목명, 목표 중량/횟수 또는 강도 조절 포함)",
                "다음 세션 구체적 처방 2",
                "다음 세션 구체적 처방 3"
              ],
              "nutrition_recovery_plan": "기초대사량·체중·오늘 운동량 기반 일일 단백질(g)·열량·수면·회복 전략 (2~3문장)"
            }
        """.trimIndent()

        var lastError = "알 수 없는 API 오류"
        for (model in MODEL_CANDIDATES) {
            val attempt = callGeminiEndpoint(model, cleanKey, systemInstruction, payloadJson)
            if (attempt.success) return attempt
            lastError = attempt.errorMessage ?: lastError
            // 인증/권한 오류(400/401/403)는 다른 모델로 재시도해도 동일하므로 즉시 종료
            if (lastError.contains("HTTP 400") || lastError.contains("HTTP 401") || lastError.contains("HTTP 403")) {
                break
            }
        }

        return GeminiReportResult(
            success = false,
            modelUsed = "FALLBACK",
            formattedSection = "",
            errorMessage = lastError
        )
    }

    private fun callGeminiEndpoint(
        model: String,
        apiKey: String,
        systemPrompt: String,
        payloadJson: JSONObject
    ): GeminiReportResult {
        var conn: HttpURLConnection? = null
        return try {
            val url = URL("https://generativelanguage.googleapis.com/v1beta/models/$model:generateContent?key=$apiKey")
            conn = (url.openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 10_000
                readTimeout = 30_000
                doOutput = true
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
            }

            val userContent = "다음은 오늘 및 최근 7일간의 비식별 운동·인바디 JSON 데이터입니다:\n${payloadJson.toString()}"
            val reqBody = JSONObject().apply {
                put(
                    "systemInstruction",
                    JSONObject().put(
                        "parts",
                        JSONArray().put(JSONObject().put("text", systemPrompt))
                    )
                )
                put(
                    "contents",
                    JSONArray().put(
                        JSONObject()
                            .put("role", "user")
                            .put("parts", JSONArray().put(JSONObject().put("text", userContent)))
                    )
                )
                put(
                    "generationConfig",
                    JSONObject()
                        .put("temperature", 0.35)
                        .put("maxOutputTokens", 1800)
                        .put("responseMimeType", "application/json")
                )
            }

            conn.outputStream.use { os ->
                os.write(reqBody.toString().toByteArray(Charsets.UTF_8))
            }

            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val bodyStr = stream?.bufferedReader(Charsets.UTF_8)?.use { it.readText() }.orEmpty()

            if (code !in 200..299) {
                val apiMsg = try {
                    JSONObject(bodyStr).optJSONObject("error")?.optString("message").orEmpty()
                } catch (_: Exception) {
                    bodyStr.take(120)
                }
                val friendly = when (code) {
                    400, 401, 403 -> "HTTP $code: API 키가 유효하지 않거나 권한이 없습니다 ($apiMsg)"
                    429 -> "HTTP 429: 무료 할당량 초과 — 잠시 후 다시 시도하세요"
                    else -> "HTTP $code ($model): $apiMsg"
                }
                return GeminiReportResult(false, model, "", errorMessage = friendly)
            }

            val respObj = JSONObject(bodyStr)
            val candidates = respObj.optJSONArray("candidates")
            val text = candidates
                ?.optJSONObject(0)
                ?.optJSONObject("content")
                ?.optJSONArray("parts")
                ?.optJSONObject(0)
                ?.optString("text")
                .orEmpty()
                .trim()

            if (text.isBlank()) {
                return GeminiReportResult(false, model, "", errorMessage = "$model 응답 본문이 비어 있습니다.")
            }

            val parsedObj = extractJsonObject(text)
                ?: return GeminiReportResult(false, model, "", errorMessage = "$model JSON 파싱 실패")

            val formatted = formatStructuredReport(model, parsedObj)
            GeminiReportResult(
                success = true,
                modelUsed = model,
                formattedSection = formatted,
                rawJson = parsedObj.toString()
            )
        } catch (e: Exception) {
            GeminiReportResult(
                success = false,
                modelUsed = model,
                formattedSection = "",
                errorMessage = "네트워크/호출 오류($model): ${e.message ?: e.javaClass.simpleName}"
            )
        } finally {
            conn?.disconnect()
        }
    }

    private fun extractJsonObject(raw: String): JSONObject? {
        val cleaned = raw
            .removePrefix("```json")
            .removePrefix("```")
            .removeSuffix("```")
            .trim()
        val start = cleaned.indexOf('{')
        val end = cleaned.lastIndexOf('}')
        if (start < 0 || end <= start) return null
        return try {
            JSONObject(cleaned.substring(start, end + 1))
        } catch (_: Exception) {
            null
        }
    }

    private fun formatStructuredReport(model: String, obj: JSONObject): String {
        val sb = StringBuilder()
        val headline = obj.optString("headline").trim()
        val overall = obj.optString("overall_evaluation").trim()
        val synergy = obj.optString("inbody_workout_synergy").trim()
        val dietBalance = obj.optString("diet_workout_balance").trim()
        val trend = obj.optString("trend_7day_insight").trim()
        val nutrition = obj.optString("nutrition_recovery_plan").trim()
        val rxArr = obj.optJSONArray("next_session_prescription")

        sb.appendLine("✨ [Gemini Cloud 심층 코칭 · $model]")
        if (headline.isNotBlank()) {
            sb.appendLine("▶ $headline")
            sb.appendLine()
        }
        if (overall.isNotBlank()) {
            sb.appendLine("• 종합 평가:")
            sb.appendLine("  $overall")
        }
        if (synergy.isNotBlank()) {
            sb.appendLine("• 인바디 × 운동 적합도:")
            sb.appendLine("  $synergy")
        }
        if (dietBalance.isNotBlank()) {
            sb.appendLine("• 식단 × 운동 밸런스:")
            sb.appendLine("  $dietBalance")
        }
        if (trend.isNotBlank()) {
            sb.appendLine("• 최근 7일 누적 추세:")
            sb.appendLine("  $trend")
        }
        if (rxArr != null && rxArr.length() > 0) {
            sb.appendLine("• 다음 세션 처방:")
            for (i in 0 until rxArr.length()) {
                val item = rxArr.optString(i).trim()
                if (item.isNotBlank()) {
                    sb.appendLine("  ${i + 1}) $item")
                }
            }
        }
        if (nutrition.isNotBlank()) {
            sb.appendLine("• 영양·회복 전략:")
            sb.appendLine("  $nutrition")
        }
        return sb.toString().trimEnd()
    }
}

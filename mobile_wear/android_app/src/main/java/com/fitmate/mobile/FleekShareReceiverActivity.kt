package com.fitmate.mobile

import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.util.Base64
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.korean.KoreanTextRecognizerOptions
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.util.Locale

/**
 * [방안 B] Fleek 앱에서 '공유하기(ACTION_SEND)'로 전달된 루틴/기록 스크린샷을
 * 별도 PC 서버 없이 휴대폰 자체에서 파싱해 현재 운동 루틴에 반영하는 액티비티.
 *
 * 1순위: 사용자가 Gemini API 키를 설정한 경우 휴대폰에서 직접 Gemini 1.5 Flash 멀티모달 API 호출
 * 2순위(기본값): API 키/인터넷 없이 Google ML Kit 온디바이스 한국어 OCR + 정규식 파서 실행
 */
class FleekShareReceiverActivity : AppCompatActivity() {

    private data class ParsedRoutine(
        val exerciseName: String,
        val weightKg: Float,
        val reps: Int,
        val sourceMode: String
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        if (intent?.action == Intent.ACTION_SEND && intent.type?.startsWith("image/") == true) {
            val imageUri: Uri? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
            } else {
                @Suppress("DEPRECATION")
                intent.getParcelableExtra(Intent.EXTRA_STREAM)
            }

            if (imageUri != null) {
                parseSharedImageAndApply(imageUri)
                return
            }
        }
        finish()
    }

    private fun parseSharedImageAndApply(imageUri: Uri) {
        val prefs = getSharedPreferences("fitmate_prefs", MODE_PRIVATE)
        val geminiKey = BuildConfig.GEMINI_API_KEY.trim()

        CoroutineScope(Dispatchers.IO).launch {
            var message = "Fleek 이미지에서 루틴을 추출하지 못했습니다."
            try {
                var result: ParsedRoutine? = null

                // 1순위: 선택 사항인 Gemini API 키가 설정된 경우 직접 멀티모달 VLM 호출
                if (geminiKey.isNotEmpty()) {
                    result = tryDirectGeminiVision(imageUri, geminiKey)
                }

                // 2순위(기본값): 인터넷·서버 없이 휴대폰 온디바이스 ML Kit 한국어 OCR로 즉시 파싱
                if (result == null) {
                    val image = InputImage.fromFilePath(this@FleekShareReceiverActivity, imageUri)
                    val recognizer = TextRecognition.getClient(KoreanTextRecognizerOptions.Builder().build())
                    val visionText = Tasks.await(recognizer.process(image))
                    recognizer.close()
                    result = parseFleekTextOnDevice(visionText.text)
                }

                if (result != null) {
                    prefs.edit()
                        .putString("current_exercise", result.exerciseName)
                        .putFloat("target_weight_kg", result.weightKg)
                        .putInt("target_reps", result.reps)
                        .apply()
                    message = "[${result.sourceMode}] ${result.exerciseName} ${result.weightKg}kg x ${result.reps}회 반영 완료"
                }
            } catch (e: Exception) {
                message = "Fleek 이미지 온디바이스 파싱 오류: ${e.message}"
            }

            withContext(Dispatchers.Main) {
                Toast.makeText(this@FleekShareReceiverActivity, message, Toast.LENGTH_LONG).show()
                startActivity(Intent(this@FleekShareReceiverActivity, MainActivity::class.java))
                finish()
            }
        }
    }

    private fun tryDirectGeminiVision(imageUri: Uri, apiKey: String): ParsedRoutine? {
        return try {
            val bytes = contentResolver.openInputStream(imageUri)?.use { it.readBytes() } ?: return null
            val b64 = Base64.encodeToString(bytes, Base64.NO_WRAP)
            val url = URL("https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent?key=$apiKey")
            val conn = (url.openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 5000
                readTimeout = 8000
                doOutput = true
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
            }

            val prompt = "Extract the primary workout exercise from this Fleek screenshot as JSON: " +
                "{\"exercise_name\":\"squat|bench_press|deadlift|bicep_curl\",\"weight_kg\":number,\"reps\":integer}."
            val body = JSONObject().apply {
                put(
                    "contents",
                    org.json.JSONArray().put(
                        JSONObject().put(
                            "parts",
                            org.json.JSONArray()
                                .put(JSONObject().put("text", prompt))
                                .put(
                                    JSONObject().put(
                                        "inline_data",
                                        JSONObject().put("mime_type", "image/jpeg").put("data", b64)
                                    )
                                )
                        )
                    )
                )
                put("generationConfig", JSONObject().put("responseMimeType", "application/json"))
            }.toString()

            conn.outputStream.use { it.write(body.toByteArray(Charsets.UTF_8)) }
            if (conn.responseCode !in 200..299) return null

            val respJson = JSONObject(conn.inputStream.bufferedReader().readText())
            val text = respJson.getJSONArray("candidates")
                .getJSONObject(0)
                .getJSONObject("content")
                .getJSONArray("parts")
                .getJSONObject(0)
                .getString("text")
            val parsed = JSONObject(text)
            ParsedRoutine(
                exerciseName = parsed.optString("exercise_name", "squat"),
                weightKg = parsed.optDouble("weight_kg", 80.0).toFloat(),
                reps = parsed.optInt("reps", 10),
                sourceMode = "Gemini 3.5 Flash-Lite"
            )
        } catch (_: Exception) {
            null
        }
    }

    private fun parseFleekTextOnDevice(ocrText: String): ParsedRoutine? {
        if (ocrText.isBlank()) return null
        val setRegex = Regex(
            """(\d+(?:\.\d+)?)\s*kg\s*(?:(?:x|×|\*|@|\|)\s*(\d+)\s*(?:회|reps?)?|\s+(\d+)\s*(?:회|reps?))""",
            RegexOption.IGNORE_CASE
        )

        var exercise = "squat"
        var weightKg = 80.0f
        var reps = 10
        var foundSet = false

        for (rawLine in ocrText.lines()) {
            val line = rawLine.trim().lowercase(Locale.ROOT)
            if (line.isEmpty() || line.contains("총 볼륨") || line.contains("총볼륨") || line.contains("total volume")) {
                continue
            }
            when {
                line.contains("스쿼트") || line.contains("squat") -> exercise = "squat"
                line.contains("벤치") || line.contains("bench") -> exercise = "bench_press"
                line.contains("데드리프트") || line.contains("deadlift") -> exercise = "deadlift"
                line.contains("컬") || line.contains("curl") -> exercise = "bicep_curl"
            }

            if (!foundSet) {
                val match = setRegex.find(line)
                if (match != null) {
                    weightKg = match.groupValues[1].toFloatOrNull() ?: 80.0f
                    val repStr = match.groupValues[2].ifEmpty { match.groupValues[3] }
                    reps = repStr.toIntOrNull() ?: 10
                    foundSet = true
                }
            }
        }
        return if (foundSet) ParsedRoutine(exercise, weightKg, reps, "온디바이스 ML Kit OCR") else null
    }
}

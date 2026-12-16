package com.fitmate.mobile

import android.app.AlarmManager
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import java.text.SimpleDateFormat
import java.time.LocalDate
import java.util.Calendar
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors

/**
 * 다음날 아침 자율 브리핑 에이전트 스케줄러 및 실행 오케스트레이터.
 *
 * 왜 '다음날 아침'에 자동 실행하도록 설계했는가?
 * - 운동 당일 저녁 식사·단백질 보충과 필라이즈 식단 기록까지 모두 마무리된 뒤,
 *   다음날 아침(기본 08:00) 사용자의 명령 없이도 FitMate가 스스로 깨어나
 *   전날의 운동(Fleek/FitMate) + 식단(Pillyze) + 인바디 추세를 종합 리포트로 완성하고
 *   푸시 알림으로 오늘의 전략을 먼저 브리핑하기 위함.
 */
object MorningBriefingScheduler {

    const val ACTION_RUN_MORNING_BRIEFING = "com.fitmate.mobile.ACTION_RUN_MORNING_BRIEFING"
    private const val PREF_NAME = "fitmate_prefs"
    private const val KEY_ENABLED = "morning_briefing_enabled"
    private const val KEY_HOUR = "morning_briefing_hour"
    private const val KEY_MINUTE = "morning_briefing_minute"
    private const val KEY_LAST_REPORT_DATE = "morning_briefing_last_sent_date"

    private const val CHANNEL_ID = "fitmate_morning_briefing"
    private const val NOTIFICATION_ID = 7001
    private const val ALARM_REQ_CODE = 7002

    private val worker = Executors.newSingleThreadExecutor()

    data class BriefingConfig(
        val enabled: Boolean,
        val hour: Int,
        val minute: Int
    ) {
        fun formattedTime(): String = String.format(Locale.US, "%02d:%02d", hour, minute)
    }

    fun getConfig(context: Context): BriefingConfig {
        val prefs = context.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
        return BriefingConfig(
            enabled = prefs.getBoolean(KEY_ENABLED, true),
            hour = prefs.getInt(KEY_HOUR, 8),
            minute = prefs.getInt(KEY_MINUTE, 0)
        )
    }

    fun updateConfig(context: Context, enabled: Boolean, hour: Int, minute: Int) {
        context.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE).edit()
            .putBoolean(KEY_ENABLED, enabled)
            .putInt(KEY_HOUR, hour.coerceIn(0, 23))
            .putInt(KEY_MINUTE, minute.coerceIn(0, 59))
            .apply()
        if (enabled) {
            scheduleNext(context)
        } else {
            cancelSchedule(context)
        }
    }

    fun scheduleNext(context: Context) {
        val cfg = getConfig(context)
        if (!cfg.enabled) return

        val alarmManager = context.getSystemService(Context.ALARM_SERVICE) as? AlarmManager ?: return
        val pi = buildAlarmPendingIntent(context)

        val cal = Calendar.getInstance().apply {
            set(Calendar.HOUR_OF_DAY, cfg.hour)
            set(Calendar.MINUTE, cfg.minute)
            set(Calendar.SECOND, 0)
            set(Calendar.MILLISECOND, 0)
            if (timeInMillis <= System.currentTimeMillis() + 5_000L) {
                add(Calendar.DAY_OF_YEAR, 1)
            }
        }

        // Doze 모드에서도 별도 제한 권한 없이 안정적으로 깨어나도록 setAndAllowWhileIdle 사용
        alarmManager.setAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, cal.timeInMillis, pi)
    }

    fun cancelSchedule(context: Context) {
        val alarmManager = context.getSystemService(Context.ALARM_SERVICE) as? AlarmManager ?: return
        alarmManager.cancel(buildAlarmPendingIntent(context))
    }

    private fun buildAlarmPendingIntent(context: Context): PendingIntent {
        val intent = Intent(context, MorningBriefingReceiver::class.java).apply {
            action = ACTION_RUN_MORNING_BRIEFING
        }
        return PendingIntent.getBroadcast(
            context,
            ALARM_REQ_CODE,
            intent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
    }

    fun yesterdayDate(): String = LocalDate.now().minusDays(1).toString()

    /**
     * 지정 날짜(기본: 어제)의 운동(Fleek/FitMate)·식단(Pillyze)·인바디를 백그라운드에서 자율 종합해
     * Gemini 심층 리포트를 영구 저장하고 아침 브리핑 푸시 알림을 발송한다.
     */
    fun runAutonomousBriefingAsync(
        context: Context,
        targetDate: String = yesterdayDate(),
        isManualDemo: Boolean = false,
        onComplete: (Boolean, String) -> Unit = { _, _ -> }
    ) {
        val appCtx = context.applicationContext
        worker.execute {
            try {
                // 1. 백그라운드 무개입 동기화 (Download 인바디 CSV + Health Connect 영양·수면/안정심박)
                InBodyProfileRepository.autoScanDownloadsForInBodyCsvAsync(appCtx) {}
                DietProfileRepository.syncNutritionFromHealthConnectAsync(appCtx, targetDate) { _, _ -> }
                RecoveryProfileRepository.syncRecoveryFromHealthConnectAsync(appCtx, DailyReportRepository.todayDate()) { _, _ -> }
                // 짧은 동기화 대기 (최대 600ms)
                try { Thread.sleep(600L) } catch (_: InterruptedException) {}

                val payload = DailyReportRepository.buildGeminiPayloadForDate(appCtx, targetDate)
                val apiKey = BuildConfig.GEMINI_API_KEY.trim()
                var headline = "어제 운동·식단 종합 리포트가 준비되었습니다"
                var engineUsed = "NEURO_SYMBOLIC"

                if (apiKey.isNotEmpty()) {
                    val res = GeminiReportClient.generateStructuredDailyReport(apiKey, payload)
                    if (res.success && res.formattedSection.isNotBlank()) {
                        engineUsed = res.modelUsed
                        DailyReportRepository.refreshAndSaveReport(
                            context = appCtx,
                            date = targetDate,
                            gemmaNarrative = res.formattedSection,
                            aiEngineTag = "GEMINI_CLOUD:${res.modelUsed}",
                            aiStructuredJson = res.rawJson,
                            useLatestInBody = true
                        )
                        try {
                            val parsed = org.json.JSONObject(res.rawJson ?: "{}")
                            val h = parsed.optString("headline").trim()
                            if (h.isNotBlank()) headline = h
                        } catch (_: Exception) {
                        }
                    } else {
                        DailyReportRepository.refreshAndSaveReport(appCtx, targetDate, useLatestInBody = true)
                    }
                } else {
                    DailyReportRepository.refreshAndSaveReport(appCtx, targetDate, useLatestInBody = true)
                }

                val viewData = DailyReportRepository.getStructuredReportViewData(appCtx, targetDate)
                val summaryLine = buildNotificationBody(viewData, headline)
                postMorningNotification(appCtx, targetDate, headline, summaryLine)

                if (!isManualDemo) {
                    appCtx.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE).edit()
                        .putString(KEY_LAST_REPORT_DATE, SimpleDateFormat("yyyy-MM-dd", Locale.KOREA).format(Date()))
                        .apply()
                }
                onComplete(true, "아침 브리핑 발송 완료 ($targetDate · $engineUsed)")
            } catch (e: Exception) {
                onComplete(false, "아침 브리핑 실행 오류: ${e.message}")
            }
        }
    }

    private fun buildNotificationBody(data: DailyReportRepository.DailyReportViewData, headline: String): String {
        val parts = mutableListOf<String>()
        parts.add("회복 ${data.readiness.score}점")
        data.recovery?.let { r -> parts.add("수면 ${r.formattedDuration()}") }
        if (data.totalVolumeKg > 0.0) {
            parts.add("운동 ${String.format(Locale.US, "%,d", data.totalVolumeKg.toInt())}kg")
        }
        data.diet?.let { d ->
            val pTxt = d.proteinG?.let { " · 단 ${it.toInt()}g" } ?: ""
            parts.add("식단 ${String.format(Locale.US, "%,d", d.totalKcal)}kcal$pTxt")
        }
        val metricsStr = parts.joinToString(" | ")
        val nextStep = data.aiCoaching?.prescriptions?.firstOrNull()?.let { "\n▶ 오늘 추천: $it" } ?: ""
        return "$headline\n$metricsStr$nextStep"
    }

    private fun postMorningNotification(context: Context, targetDate: String, headline: String, body: String) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            val granted = ContextCompat.checkSelfPermission(
                context,
                android.Manifest.permission.POST_NOTIFICATIONS
            ) == PackageManager.PERMISSION_GRANTED
            if (!granted) return
        }

        val nm = context.getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager ?: return
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val ch = NotificationChannel(
                CHANNEL_ID,
                "FitMate 아침 종합 브리핑",
                NotificationManager.IMPORTANCE_HIGH
            ).apply {
                description = "매일 아침 전날의 운동·식단·인바디 종합 리포트를 자동으로 브리핑합니다."
            }
            nm.createNotificationChannel(ch)
        }

        val openIntent = Intent(context, DailyReportActivity::class.java).apply {
            putExtra(DailyReportActivity.EXTRA_DATE, targetDate)
            flags = Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val pi = PendingIntent.getActivity(
            context,
            NOTIFICATION_ID,
            openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val shortDate = if (targetDate.length == 10) targetDate.substring(5).replace("-", ".") else targetDate
        val notif = NotificationCompat.Builder(context, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_dialog_info)
            .setContentTitle("☀️ FitMate 아침 리포트 ($shortDate 기록 종합)")
            .setContentText(headline)
            .setStyle(NotificationCompat.BigTextStyle().bigText(body))
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setAutoCancel(true)
            .setContentIntent(pi)
            .build()

        nm.notify(NOTIFICATION_ID, notif)
    }
}

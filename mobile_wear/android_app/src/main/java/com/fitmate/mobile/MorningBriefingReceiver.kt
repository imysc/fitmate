package com.fitmate.mobile

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent

/**
 * 예약된 아침 시각(기본 08:00) 또는 기기 재부팅 시 동작하는 자율 브리핑 리시버.
 *
 * 왜 goAsync()로 백그라운드 실행 수명을 확보하는가?
 * - BroadcastReceiver는 onReceive() 반환 즉시 프로세스가 회수될 수 있으므로,
 *   전날 운동·식단·인바디 집계 및 Gemini API 리포트 합성이 끝날 때까지 안전하게 대기하기 위함.
 */
class MorningBriefingReceiver : BroadcastReceiver() {

    override fun onReceive(context: Context, intent: Intent?) {
        when (intent?.action) {
            Intent.ACTION_BOOT_COMPLETED -> {
                MorningBriefingScheduler.scheduleNext(context)
            }
            MorningBriefingScheduler.ACTION_RUN_MORNING_BRIEFING -> {
                // 다음 날 아침 알람을 먼저 재예약해 하루도 누락되지 않도록 보장
                MorningBriefingScheduler.scheduleNext(context)
                val pendingResult = goAsync()
                MorningBriefingScheduler.runAutonomousBriefingAsync(
                    context = context,
                    targetDate = MorningBriefingScheduler.yesterdayDate(),
                    isManualDemo = false
                ) { _, _ ->
                    pendingResult.finish()
                }
            }
        }
    }
}

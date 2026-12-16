package com.fitmate.mobile

import android.content.Intent
import android.util.Log
import com.google.android.gms.wearable.MessageEvent
import com.google.android.gms.wearable.WearableListenerService
import org.json.JSONObject
import java.io.File

/**
 * 스마트폰 FitMate가 백그라운드(예: Fleek 화면)에 있거나 액티비티 전환 중일 때도
 * Galaxy Watch 7의 세트 시작/종료(SET_START/SET_STOP) 및 실데이터 CSV 전송을 놓치지 않고
 * 즉시 수신·전달하기 위한 상시 WearableListenerService.
 */
class FitMateWearableListenerService : WearableListenerService() {

    override fun onMessageReceived(messageEvent: MessageEvent) {
        super.onMessageReceived(messageEvent)
        val path = messageEvent.path
        Log.i("WatchSync", "WearableListenerService received path=$path bytes=${messageEvent.data.size}")

        when (path) {
            "/fitmate/gesture_double_shake" -> {
                val msg = String(messageEvent.data, Charsets.UTF_8)
                val ev = try {
                    JSONObject(msg).optString("event", "TOGGLE")
                } catch (_: Exception) {
                    "TOGGLE"
                }
                val active = MainActivity.activeInstance
                if (active != null) {
                    active.handleWatchControlEvent(ev, messageEvent.sourceNodeId)
                } else {
                    // FitMate가 백그라운드/종료 상태면 전면 복귀시키며 워치 제어 이벤트를 전달
                    val launch = Intent(this, MainActivity::class.java).apply {
                        putExtra(MainActivity.EXTRA_WATCH_CONTROL_EVENT, ev)
                        putExtra(MainActivity.EXTRA_WATCH_NODE_ID, messageEvent.sourceNodeId)
                        addFlags(
                            Intent.FLAG_ACTIVITY_NEW_TASK or
                                Intent.FLAG_ACTIVITY_REORDER_TO_FRONT or
                                Intent.FLAG_ACTIVITY_SINGLE_TOP
                        )
                    }
                    startActivity(launch)
                }
            }
            "/fitmate/dataset_csv" -> {
                // MainActivity가 떠 있으면 자체 리스너가 처리하고, 백그라운드면 서비스가 직접 백업 저장
                if (MainActivity.activeInstance == null) {
                    try {
                        val obj = JSONObject(String(messageEvent.data, Charsets.UTF_8))
                        val fileName = obj.optString("filename", "watch_imu_${System.currentTimeMillis()}.csv")
                        val csvBody = obj.optString("csv", "")
                        if (csvBody.isNotBlank()) {
                            val outDir = File(filesDir, "watch_imu_logs").apply { mkdirs() }
                            File(outDir, fileName).writeText(csvBody)
                        }
                    } catch (_: Exception) {
                    }
                }
            }
        }
    }
}

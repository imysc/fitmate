package com.fitmate.mobile

import kotlin.math.PI
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Galaxy S24+ 온디바이스 실시간 신호처리(128-pt Radix-2 FFT) & 3D 관절 역학/VBT/Rep 카운터.
 *
 * 왜 서버 왕복 없이 Android 단말 내에서 직접 128-pt FFT와 3D 벡터 내적을 계산하는가?
 * - Fast Path 부상 차단은 네트워크 지연과 무관하게 90ms 이내에 동작해야 하므로,
 *   외부 서버 연결이 없더라도 스마트폰 NPU/CPU만으로 즉시 부상 경고와 Rep/VBT 추적을 완결하기 위함.
 */
class OnDeviceSignalAndPoseEngine {

    companion object {
        private const val N_FFT = 128
        private const val FS_HZ = 50.0
        private const val TREMOR_LOW_HZ = 8.0
        private const val TREMOR_HIGH_HZ = 12.0
        // 정지 노이즈 대비 과증폭을 막기 위한 생리적 8~12Hz 근피로 진전 최소 절대 파워 하한
        private const val MIN_TREMOR_PSD = 0.025
        // 빠른 손목 회전 시 광대역 충격 에너지를 근육 떨림으로 오인하지 않기 위한 자이로 가드
        private const val ROTATION_IMPULSE_GUARD_DPS = 120.0f

        // MediaPipe Pose 33 관절 표준 인덱스 (상체 + 하체 전신)
        const val LEFT_SHOULDER = 11
        const val RIGHT_SHOULDER = 12
        const val LEFT_ELBOW = 13
        const val RIGHT_ELBOW = 14
        const val LEFT_WRIST = 15
        const val RIGHT_WRIST = 16
        const val LEFT_HIP = 23
        const val RIGHT_HIP = 24
        const val LEFT_KNEE = 25
        const val RIGHT_KNEE = 26
        const val LEFT_ANKLE = 27
        const val RIGHT_ANKLE = 28
    }

    data class PoseFrameMetrics(
        val leftKneeAngleDeg: Float,
        val rightKneeAngleDeg: Float,
        val avgElbowAngleDeg: Float,
        val shoulderTiltDeg: Float,
        val maxValgusDeg: Float,
        val maxValgusCm: Float,
        val isValgusHazard: Boolean,
        val isUpperBodyAsymmetry: Boolean,
        val postureFeedback: String,
        val completedReps: Int,
        val latestVbtDropRate: Float
    )

    private val svmRing = DoubleArray(N_FFT)
    private var svmWriteCount = 0
    private var baselineTremorPsd: Double? = null
    private var smoothedTremorRatio: Double = 1.0

    // 손목 기준 자세 캘리브레이션 상태 (팔을 자연스럽게 내린 정적 중력 기울기를 부상으로 오탐하지 않기 위함)
    private var baselineWristPitchDeg: Float? = null
    private var wristCalibSumDeg: Double = 0.0
    private var wristCalibCount: Int = 0

    // Rep 및 VBT 상태 추적기 (단축성 수축 상승 구간)
    private var inBottomPhase = false
    private var ascentStartTimeMs = 0L
    private var ascentStartPelvisY = 0.0f
    private var completedReps = 0
    private var baselineConcentricVelMps: Float? = null
    private var latestVbtDropRate = 0.0f

    fun resetSetTracking() {
        inBottomPhase = false
        completedReps = 0
        baselineConcentricVelMps = null
        latestVbtDropRate = 0.0f
        baselineTremorPsd = null
        smoothedTremorRatio = 1.0
        svmWriteCount = 0
        baselineWristPitchDeg = null
        wristCalibSumDeg = 0.0
        wristCalibCount = 0
    }

    /**
     * 50Hz 가속도 샘플을 누적해 128-Point RFFT 기반 8~12Hz 떨림 비율({{ tremor_ratio }})을 계산한다.
     *
     * 왜 최소 절대 파워 하한(MIN_TREMOR_PSD), 자이로 회전 가드, EMA 평활화를 함께 적용하는가?
     * - 정지 상태의 극저 노이즈를 기준선으로 삼거나 손목 회전 임펄스를 그대로 나누면
     *   손목을 살짝만 돌려도 일시적으로 5~20배가 튀어 근피로 오탐이 발생하므로,
     *   실제 근피로에 해당하는 지속적 8~12Hz 진전만 안정적으로 반영하기 위함.
     */
    fun pushAccelAndComputeTremorRatio(
        ax: Float,
        ay: Float,
        az: Float,
        gyroNormDps: Float = 0.0f
    ): Double {
        val svm = sqrt((ax * ax + ay * ay + az * az).toDouble())
        svmRing[svmWriteCount % N_FFT] = svm
        svmWriteCount++

        if (svmWriteCount < N_FFT) return 1.0
        if (gyroNormDps > ROTATION_IMPULSE_GUARD_DPS) {
            return smoothedTremorRatio
        }

        val ordered = DoubleArray(N_FFT)
        val start = svmWriteCount % N_FFT
        for (i in 0 until N_FFT) {
            ordered[i] = svmRing[(start + i) % N_FFT]
        }

        val psd = computeBandPsd8To12Hz(ordered)
        if (baselineTremorPsd == null) {
            baselineTremorPsd = max(psd, MIN_TREMOR_PSD)
            smoothedTremorRatio = 1.0
            return 1.0
        }

        val effectiveBase = max(baselineTremorPsd!!, MIN_TREMOR_PSD)
        val rawRatio = if (psd < MIN_TREMOR_PSD) {
            1.0
        } else {
            (psd / effectiveBase).coerceIn(1.0, 10.0)
        }
        // 단발 스파이크를 억제하고 약 1~1.5초 이상 지속되는 생리적 떨림만 2.0x를 넘도록 지수 이동 평균 적용
        smoothedTremorRatio = smoothedTremorRatio * 0.94 + rawRatio * 0.06
        return smoothedTremorRatio
    }

    /**
     * 단일 손목 IMU의 한계를 고려해 정상적인 운동 궤적(덤벨 컬·프레스·로우의 전완 회내/회외 및 100~140° 스윙)은
     * 오탐하지 않고, 실제 급성 손목 꺾임/충격(고속 각속도 >= 420°/s + 중력 대비 급가속 충격 동반)만 선별 추정한다.
     *
     * 왜 기존 45° 상대 기울기 판정을 폐기했는가?
     * - 덤벨 컬 등 팔꿈치 굴곡 운동은 정상 동작만으로도 전완 피치각이 매 반복 100° 이상 변하므로,
     *   전완 기울기를 손목 꺾임으로 취급하면 세트당 6회 이상 거짓 경고가 발생해 운동 집중을 방해함.
     */
    fun estimateWristBendDeg(
        ax: Float,
        ay: Float,
        az: Float,
        gyroNormDps: Float = 0f,
        isSetActive: Boolean = false
    ): Float {
        if (!isSetActive) return 0.0f
        val denom = sqrt((ay * ay + az * az).toDouble()).coerceAtLeast(1e-4)
        val rawPitchDeg = (atan2(ax.toDouble(), denom) * (180.0 / PI)).toFloat()
        val accelMag = sqrt((ax * ax + ay * ay + az * az).toDouble()).toFloat()

        // 세트 개시 직후 0.2초(10샘플) 동안 현재 종목의 중립 전완 기울기를 자동 캘리브레이션
        if (baselineWristPitchDeg == null) {
            wristCalibSumDeg += rawPitchDeg.toDouble()
            wristCalibCount++
            if (wristCalibCount >= 10) {
                baselineWristPitchDeg = (wristCalibSumDeg / wristCalibCount).toFloat()
            }
            return 0.0f
        }

        // 정상적인 반복 운동 중 전완 기울기 변화는 느리게 추종하고, 극단적 비정상 충격/꺾임만 위험 각도로 노출
        val relativeDeltaDeg = kotlin.math.abs(rawPitchDeg - baselineWristPitchDeg!!)
        val isExtremeSnapShock = gyroNormDps >= 420.0f && kotlin.math.abs(accelMag - 9.81f) >= 14.0f
        if (!isExtremeSnapShock) {
            baselineWristPitchDeg = baselineWristPitchDeg!! * 0.90f + rawPitchDeg * 0.10f
            return 0.0f
        }
        return relativeDeltaDeg
    }

    /**
     * MediaPipe 33개 3D 월드 좌표(단위: 미터)로 무릎 굴곡각, 정면 내전 이탈, 자동 Rep/VBT를 계산한다.
     * lowerBodyVisible이 false(카메라 프레임 밖/저신뢰도)이거나 직립 대기 중에는 Valgus 오탐을 차단한다.
     */
    fun processPoseWorldLandmarks(
        landmarks33x3: Array<FloatArray>,
        timestampMs: Long,
        lowerBodyVisible: Boolean = true,
        upperBodyVisible: Boolean = true
    ): PoseFrameMetrics {
        val lShoulder = landmarks33x3[LEFT_SHOULDER]
        val rShoulder = landmarks33x3[RIGHT_SHOULDER]
        val lElbow = landmarks33x3[LEFT_ELBOW]
        val rElbow = landmarks33x3[RIGHT_ELBOW]
        val lWrist = landmarks33x3[LEFT_WRIST]
        val rWrist = landmarks33x3[RIGHT_WRIST]

        val lHip = landmarks33x3[LEFT_HIP]
        val lKnee = landmarks33x3[LEFT_KNEE]
        val lAnkle = landmarks33x3[LEFT_ANKLE]

        val rHip = landmarks33x3[RIGHT_HIP]
        val rKnee = landmarks33x3[RIGHT_KNEE]
        val rAnkle = landmarks33x3[RIGHT_ANKLE]

        val lAngle = computeJointAngle3d(lHip, lKnee, lAnkle)
        val rAngle = computeJointAngle3d(rHip, rKnee, rAnkle)
        val avgAngle = (lAngle + rAngle) * 0.5f

        // 상체 운동(벤치프레스·어깨·컬) 자세 분석을 위해 팔꿈치 굴곡각과 좌우 어깨 수평 기울기(°)를 함께 계산
        val avgElbowAngle = if (upperBodyVisible) {
            (computeJointAngle3d(lShoulder, lElbow, lWrist) + computeJointAngle3d(rShoulder, rElbow, rWrist)) * 0.5f
        } else {
            180.0f
        }
        val shoulderTiltDeg = if (upperBodyVisible) {
            val dx = kotlin.math.abs(rShoulder[0] - lShoulder[0]).toDouble().coerceAtLeast(1e-4)
            val dy = kotlin.math.abs(rShoulder[1] - lShoulder[1]).toDouble()
            (atan2(dy, dx) * (180.0 / PI)).toFloat()
        } else {
            0.0f
        }
        val isUpperAsym = upperBodyVisible && shoulderTiltDeg >= 12.0f

        val (maxCm, maxDeg) = if (lowerBodyVisible && avgAngle < 150.0f) {
            val (lValCm, lValDeg) = evaluateFrontalValgus(lHip, lKnee, lAnkle, isLeft = true)
            val (rValCm, rValDeg) = evaluateFrontalValgus(rHip, rKnee, rAnkle, isLeft = false)
            max(lValCm, rValCm) to max(lValDeg, rValDeg)
        } else {
            0.0f to 0.0f
        }

        // MediaPipe World 좌표계에서 Y는 아래쪽이 양수(-)이므로 수직 높이는 -Y로 변환
        val pelvisHeightM = -((lHip[1] + rHip[1]) * 0.5f)
        if (lowerBodyVisible && !inBottomPhase && avgAngle < 118f) {
            inBottomPhase = true
            ascentStartTimeMs = timestampMs
            ascentStartPelvisY = pelvisHeightM
        } else if (lowerBodyVisible && inBottomPhase && avgAngle > 152f) {
            inBottomPhase = false
            completedReps++
            val dtSec = ((timestampMs - ascentStartTimeMs) / 1000.0f).coerceAtLeast(0.15f)
            val upwardDispM = max(0.05f, pelvisHeightM - ascentStartPelvisY)
            val velMps = upwardDispM / dtSec

            if (baselineConcentricVelMps == null) {
                baselineConcentricVelMps = velMps
                latestVbtDropRate = 0.0f
            } else {
                val baseVel = max(baselineConcentricVelMps!!, 1e-4f)
                latestVbtDropRate = max(0.0f, (baseVel - velMps) / baseVel)
            }
        }

        val isHazard = lowerBodyVisible && avgAngle < 150.0f && (maxCm >= 8.0f || maxDeg >= 8.0f)
        val feedback = when {
            isHazard -> "위험: 무릎 안쪽 꺾임 (${String.format(java.util.Locale.US, "%.1f", maxDeg)}°)"
            isUpperAsym -> "주의: 좌우 어깨 기울어짐 (${String.format(java.util.Locale.US, "%.1f", shoulderTiltDeg)}°)"
            lowerBodyVisible && avgAngle < 120f -> "하체 가동범위 양호 (깊이 안정)"
            upperBodyVisible && avgElbowAngle < 110f -> "상체 수축 구간 안정 (균형 ${String.format(java.util.Locale.US, "%.1f", shoulderTiltDeg)}°)"
            else -> "자세 안정 유지 중"
        }

        return PoseFrameMetrics(
            leftKneeAngleDeg = lAngle,
            rightKneeAngleDeg = rAngle,
            avgElbowAngleDeg = avgElbowAngle,
            shoulderTiltDeg = shoulderTiltDeg,
            maxValgusDeg = maxDeg,
            maxValgusCm = maxCm,
            isValgusHazard = isHazard,
            isUpperBodyAsymmetry = isUpperAsym,
            postureFeedback = feedback,
            completedReps = completedReps,
            latestVbtDropRate = latestVbtDropRate
        )
    }

    private fun computeJointAngle3d(p1: FloatArray, joint: FloatArray, p2: FloatArray): Float {
        val v1x = p1[0] - joint[0]
        val v1y = p1[1] - joint[1]
        val v1z = p1[2] - joint[2]
        val v2x = p2[0] - joint[0]
        val v2y = p2[1] - joint[1]
        val v2z = p2[2] - joint[2]

        val norm = sqrt((v1x * v1x + v1y * v1y + v1z * v1z).toDouble()) *
            sqrt((v2x * v2x + v2y * v2y + v2z * v2z).toDouble())
        if (norm < 1e-6) return 180f

        val dot = (v1x * v2x + v1y * v2y + v1z * v2z) / norm
        return (acos(min(1.0, max(-1.0, dot))) * (180.0 / PI)).toFloat()
    }

    private fun evaluateFrontalValgus(
        hip: FloatArray,
        knee: FloatArray,
        ankle: FloatArray,
        isLeft: Boolean
    ): Pair<Float, Float> {
        val vHaX = (ankle[0] - hip[0]).toDouble()
        val vHaY = (ankle[1] - hip[1]).toDouble()
        val vHkX = (knee[0] - hip[0]).toDouble()
        val vHkY = (knee[1] - hip[1]).toDouble()

        val haLen = sqrt(vHaX * vHaX + vHaY * vHaY)
        val hkLen = sqrt(vHkX * vHkX + vHkY * vHkY)
        if (haLen < 1e-5 || hkLen < 1e-5) return 0f to 0f

        val midX = hip[0] + vHaX * ((knee[1] - hip[1]) / (if (kotlin.math.abs(vHaY) > 1e-5) vHaY else 1.0))
        val inwardDx = if (isLeft) knee[0] - midX else midX - knee[0]
        if (inwardDx <= 0.0) return 0f to 0f

        val crossZ = vHaX * vHkY - vHaY * vHkX
        val valgusCm = (kotlin.math.abs(crossZ) / haLen * 100.0).toFloat()
        val cosAlpha = min(1.0, max(-1.0, (vHaX * vHkX + vHaY * vHkY) / (haLen * hkLen)))
        val valgusDeg = (acos(cosAlpha) * (180.0 / PI)).toFloat()
        return valgusCm to valgusDeg
    }

    /** 128-Point Radix-2 Cooley-Tukey FFT로 8~12Hz PSD 통합 에너지를 계산한다. */
    private fun computeBandPsd8To12Hz(samples: DoubleArray): Double {
        val mean = samples.average()
        val real = DoubleArray(N_FFT)
        val imag = DoubleArray(N_FFT)
        var winEnergy = 0.0

        for (n in 0 until N_FFT) {
            val w = 0.5 * (1.0 - cos(2.0 * PI * n / (N_FFT - 1)))
            winEnergy += w * w
            real[n] = (samples[n] - mean) * w
        }

        // Bit-reversal permutation
        var j = 0
        for (i in 1 until N_FFT) {
            var bit = N_FFT shr 1
            while (j and bit != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j xor bit
            if (i < j) {
                val tr = real[i]; real[i] = real[j]; real[j] = tr
                val ti = imag[i]; imag[i] = imag[j]; imag[j] = ti
            }
        }

        // Butterfly stages
        var len = 2
        while (len <= N_FFT) {
            val ang = -2.0 * PI / len
            val wLenR = cos(ang)
            val wLenI = sin(ang)
            var i = 0
            while (i < N_FFT) {
                var wR = 1.0
                var wI = 0.0
                for (k in 0 until len / 2) {
                    val uR = real[i + k]
                    val uI = imag[i + k]
                    val vR = real[i + k + len / 2] * wR - imag[i + k + len / 2] * wI
                    val vI = real[i + k + len / 2] * wI + imag[i + k + len / 2] * wR
                    real[i + k] = uR + vR
                    imag[i + k] = uI + vI
                    real[i + k + len / 2] = uR - vR
                    imag[i + k + len / 2] = uI - vI
                    val nextWR = wR * wLenR - wI * wLenI
                    wI = wR * wLenI + wI * wLenR
                    wR = nextWR
                }
                i += len
            }
            len = len shl 1
        }

        val df = FS_HZ / N_FFT
        var bandPower = 0.0
        for (k in 0..N_FFT / 2) {
            val freq = k * df
            if (freq in TREMOR_LOW_HZ..TREMOR_HIGH_HZ) {
                val magSq = real[k] * real[k] + imag[k] * imag[k]
                val scale = if (k == 0 || k == N_FFT / 2) 1.0 else 2.0
                val psd = (magSq * scale) / (FS_HZ * winEnergy)
                bandPower += psd * df
            }
        }
        return bandPower
    }
}

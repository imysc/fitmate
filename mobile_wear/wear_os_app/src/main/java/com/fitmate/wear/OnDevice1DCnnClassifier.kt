package com.fitmate.wear

import android.content.Context
import org.json.JSONObject
import kotlin.math.exp
import kotlin.math.max

/**
 * Galaxy Watch 7 (Wear OS 5) 온디바이스 초경량 Multi-Task INT8 1D-CNN 추론기.
 *
 * 왜 단일 백본에서 운동 종목(5클래스)과 피로/자세 위험(3클래스)을 동시 추론하는가?
 * - 공유 Conv1d(6->24->48->64) 특징맵에서 Linear 헤드 1개(195 params)만 추가하면
 *   추가 연산량 1% 미만으로 단순 손 흔들기 배제와 근피로·자세 붕괴 위험 감지를 동시에 달성할 수 있기 때문.
 */
class OnDevice1DCnnClassifier(context: Context, assetName: String = "fitmate_1d_cnn_int8.json") {

    data class CnnPrediction(
        val predictedClassId: Int,
        val predictedLabel: String,
        val confidence: Float,
        val validExerciseProb: Float,
        val isValidExercise: Boolean,
        val riskClassId: Int = 0,
        val riskLabel: String = "normal",
        val riskConfidence: Float = 1.0f
    )

    private class ConvLayer(
        val inC: Int,
        val outC: Int,
        val kSize: Int,
        val pad: Int,
        val weights: Array<Array<FloatArray>>,
        val bias: FloatArray
    )

    private val labels: Array<String>
    private val riskLabels: Array<String>
    private val mean: FloatArray
    private val std: FloatArray
    private val conv1: ConvLayer
    private val conv2: ConvLayer
    private val conv3: ConvLayer
    private val fcWeights: Array<FloatArray>
    private val fcBias: FloatArray
    private val fcRiskWeights: Array<FloatArray>?
    private val fcRiskBias: FloatArray?

    init {
        val rawJson = context.assets.open(assetName).bufferedReader().use { it.readText() }
        val root = JSONObject(rawJson)

        val lblArr = root.getJSONArray("labels")
        labels = Array(lblArr.length()) { i -> lblArr.getString(i) }

        riskLabels = if (root.has("risk_labels")) {
            val rArr = root.getJSONArray("risk_labels")
            Array(rArr.length()) { i -> rArr.getString(i) }
        } else {
            arrayOf("normal", "fatigue_tremor", "form_breakdown_risk")
        }

        val scalerObj = root.getJSONObject("scaler")
        val meanArr = scalerObj.getJSONArray("mean")
        val stdArr = scalerObj.getJSONArray("std")
        mean = FloatArray(meanArr.length()) { i -> meanArr.getDouble(i).toFloat() }
        std = FloatArray(stdArr.length()) { i -> stdArr.getDouble(i).toFloat() }

        val layers = root.getJSONObject("layers")
        conv1 = parseConvLayer(layers.getJSONObject("conv1"))
        conv2 = parseConvLayer(layers.getJSONObject("conv2"))
        conv3 = parseConvLayer(layers.getJSONObject("conv3"))

        val (exW, exB) = parseLinearLayer(layers.getJSONObject("fc"))
        fcWeights = exW
        fcBias = exB

        if (layers.has("fc_risk")) {
            val (rW, rB) = parseLinearLayer(layers.getJSONObject("fc_risk"))
            fcRiskWeights = rW
            fcRiskBias = rB
        } else {
            fcRiskWeights = null
            fcRiskBias = null
        }
    }

    private fun parseLinearLayer(fcObj: JSONObject): Pair<Array<FloatArray>, FloatArray> {
        val inF = fcObj.getInt("in_features")
        val outF = fcObj.getInt("out_features")
        val fcWArr = fcObj.getJSONArray("w_int8")
        val fcScaleArr = fcObj.getJSONArray("scale")
        val fcBiasArr = fcObj.getJSONArray("bias")

        val bias = FloatArray(outF) { i -> fcBiasArr.getDouble(i).toFloat() }
        val weights = Array(outF) { o ->
            val s = fcScaleArr.getDouble(o).toFloat()
            val row = fcWArr.getJSONArray(o)
            FloatArray(inF) { i -> row.getInt(i).toFloat() * s }
        }
        return weights to bias
    }

    private fun parseConvLayer(obj: JSONObject): ConvLayer {
        val inC = obj.getInt("in_channels")
        val outC = obj.getInt("out_channels")
        val kSize = obj.getInt("kernel_size")
        val pad = obj.getInt("padding")
        val wArr = obj.getJSONArray("w_int8")
        val sArr = obj.getJSONArray("scale")
        val bArr = obj.getJSONArray("bias")

        val bias = FloatArray(outC) { o -> bArr.getDouble(o).toFloat() }
        val weights = Array(outC) { o ->
            val scale = sArr.getDouble(o).toFloat()
            val ocArr = wArr.getJSONArray(o)
            Array(inC) { ic ->
                val icArr = ocArr.getJSONArray(ic)
                FloatArray(kSize) { k -> icArr.getInt(k).toFloat() * scale }
            }
        }
        return ConvLayer(inC, outC, kSize, pad, weights, bias)
    }

    /**
     * (6, 128) 6축 IMU 윈도우를 입력받아 운동 종목을 판별하고 단순 손 흔들기 여부를 필터링한다.
     */
    fun classifyWindow(window6x128: Array<FloatArray>): CnnPrediction {
        val norm = Array(6) { c ->
            val m = mean[c]
            val s = if (std[c] < 1e-6f) 1.0f else std[c]
            FloatArray(128) { t -> (window6x128[c][t] - m) / s }
        }

        val c1 = maxPool1dK2(conv1dRelu(norm, conv1))
        val c2 = maxPool1dK2(conv1dRelu(c1, conv2))
        val c3 = conv1dRelu(c2, conv3)

        // AdaptiveAvgPool1d(1)
        val outLen = c3[0].size
        val gap = FloatArray(conv3.outC) { ch ->
            var sum = 0.0f
            val row = c3[ch]
            for (t in 0 until outLen) sum += row[t]
            sum / outLen.toFloat()
        }

        // Head 1: 운동 종목 분류 (5-Class Linear + Softmax)
        val logits = FloatArray(labels.size) { o ->
            var acc = fcBias[o]
            val wRow = fcWeights[o]
            for (i in gap.indices) acc += wRow[i] * gap[i]
            acc
        }
        val probs = softmax(logits)

        var bestId = 0
        for (i in 1 until probs.size) {
            if (probs[i] > probs[bestId]) bestId = i
        }
        val validProb = (1.0f - probs[0]).coerceIn(0.0f, 1.0f)
        val isValid = (bestId != 0) && (validProb >= 0.50f)

        // Head 2: 피로/자세 붕괴 위험 분류 (3-Class Multi-Task Head)
        var bestRiskId = 0
        var riskConf = 1.0f
        val rW = fcRiskWeights
        val rB = fcRiskBias
        if (rW != null && rB != null && isValid) {
            val riskLogits = FloatArray(riskLabels.size) { o ->
                var acc = rB[o]
                val wRow = rW[o]
                for (i in gap.indices) acc += wRow[i] * gap[i]
                acc
            }
            val riskProbs = softmax(riskLogits)
            for (i in 1 until riskProbs.size) {
                if (riskProbs[i] > riskProbs[bestRiskId]) bestRiskId = i
            }
            riskConf = riskProbs[bestRiskId]
        }

        return CnnPrediction(
            predictedClassId = bestId,
            predictedLabel = labels[bestId],
            confidence = probs[bestId],
            validExerciseProb = validProb,
            isValidExercise = isValid,
            riskClassId = bestRiskId,
            riskLabel = riskLabels[bestRiskId],
            riskConfidence = riskConf
        )
    }

    private fun conv1dRelu(input: Array<FloatArray>, layer: ConvLayer): Array<FloatArray> {
        val len = input[0].size
        val out = Array(layer.outC) { FloatArray(len) }
        for (oc in 0 until layer.outC) {
            val b = layer.bias[oc]
            val wOc = layer.weights[oc]
            val outRow = out[oc]
            for (t in 0 until len) {
                var acc = b
                for (ic in 0 until layer.inC) {
                    val inRow = input[ic]
                    val wIc = wOc[ic]
                    for (k in 0 until layer.kSize) {
                        val srcT = t + k - layer.pad
                        if (srcT in 0 until len) {
                            acc += inRow[srcT] * wIc[k]
                        }
                    }
                }
                outRow[t] = if (acc > 0.0f) acc else 0.0f
            }
        }
        return out
    }

    private fun maxPool1dK2(input: Array<FloatArray>): Array<FloatArray> {
        val outLen = input[0].size / 2
        return Array(input.size) { c ->
            val inRow = input[c]
            FloatArray(outLen) { i -> max(inRow[2 * i], inRow[2 * i + 1]) }
        }
    }

    private fun softmax(logits: FloatArray): FloatArray {
        val maxVal = logits.maxOrNull() ?: 0.0f
        val exps = FloatArray(logits.size)
        var sum = 0.0f
        for (i in logits.indices) {
            val e = exp((logits[i] - maxVal).toDouble()).toFloat()
            exps[i] = e
            sum += e
        }
        val denom = if (sum > 0f) sum else 1.0f
        for (i in exps.indices) exps[i] /= denom
        return exps
    }
}

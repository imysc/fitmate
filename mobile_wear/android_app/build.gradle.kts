import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

// local.properties(Git 비추적) 또는 환경변수에서 Gemini API 키를 안전하게 읽어 APK BuildConfig에 기본 탑재
val localProps = Properties().apply {
    val f = rootProject.file("local.properties")
    if (f.exists()) f.inputStream().use { load(it) }
}
val embeddedGeminiApiKey = (localProps.getProperty("GEMINI_API_KEY") ?: System.getenv("GEMINI_API_KEY") ?: "")
    .trim()
    .replace("\"", "\\\"")

android {
    namespace = "com.fitmate.mobile"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.fitmate.mobile"
        minSdk = 26
        targetSdk = 34
        versionCode = 1
        versionName = "1.0.0"

        buildConfigField("String", "GEMINI_API_KEY", "\"$embeddedGeminiApiKey\"")
    }

    buildFeatures {
        buildConfig = true
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")

    // CameraX 30fps 실시간 프레임 분석
    val cameraxVersion = "1.3.4"
    implementation("androidx.camera:camera-core:$cameraxVersion")
    implementation("androidx.camera:camera-camera2:$cameraxVersion")
    implementation("androidx.camera:camera-lifecycle:$cameraxVersion")
    implementation("androidx.camera:camera-view:$cameraxVersion")

    // MediaPipe Tasks Vision (assets/pose_landmarker_lite.task 탑재)
    implementation("com.google.mediapipe:tasks-vision:0.10.14")
    // MediaPipe Tasks GenAI (온디바이스 Gemma-2-2B-IT GPU/CPU 추론 — Exynos 2400 호환 버전)
    implementation("com.google.mediapipe:tasks-genai:0.10.22")
    // 온디바이스 한국어/영문 OCR ([방안 B] Fleek 공유 이미지 오프라인 파싱)
    implementation("com.google.mlkit:text-recognition-korean:16.0.1")

    // Galaxy Watch 7 Wearable Data Layer (BLE < 10ms 동기화)
    implementation("com.google.android.gms:play-services-wearable:18.2.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")
}

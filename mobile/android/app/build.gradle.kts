import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    // Hindi streaming speech (sherpa-onnx); the AAR is in app/libs, not in git (docs/REVIEW_indic_lekhan_asr.md).
    sourceSets["main"].java.srcDir("src/sherpa/java")
    // 32-bit x86 only: sherpa-onnx ships its own libonnxruntime.so there, clashing with onnxruntime-android's.
    // No phone we target is 32-bit x86 (OPPO arm64, emulator x86_64).
    packaging { jniLibs {
        excludes += "lib/x86/**"
        // -PnoOnnx: a build without ONNX Runtime and sherpa-onnx's native code (the x86 emulator's arm
        // translation crashes loading them). The app then uses the model's ear and keyword search.
        if (project.hasProperty("noOnnx")) excludes += listOf("**/libonnxruntime.so", "**/libonnxruntime4j_jni.so", "**/libsherpa-onnx-jni.so")
    } }
    namespace = "ai.anulm.mobile"
    compileSdk = 36
    defaultConfig {
        applicationId = "ai.anulm.mobile"
        minSdk = 26
        targetSdk = 36
        versionCode = 3
        versionName = "0.3.0"
        ndk { abiFilters += listOf("arm64-v8a") }
    }
    // Release signing: put storeFile/storePassword/keyAlias/keyPassword in android/keystore.properties
    // (git-ignored, never committed). Without it the release build is signed with the debug key and
    // is fit for testing only, not for a store.
    val ks = rootProject.file("keystore.properties").takeIf { it.exists() }?.let { f -> Properties().apply { f.inputStream().use { load(it) } } }
    signingConfigs {
        if (ks != null) create("release") {
            storeFile = rootProject.file(ks.getProperty("storeFile"))
            storePassword = ks.getProperty("storePassword")
            keyAlias = ks.getProperty("keyAlias")
            keyPassword = ks.getProperty("keyPassword")
        }
    }
    buildTypes {
        release {
            // R8 shrinks the code and unused resources. ExecuTorch, fbjni, ONNX Runtime, sherpa-onnx and the
            // SDK's SQLite find Java classes from native code by name: proguard-rules.pro keeps them, and
            // drops Log.v/d/i lines (they can print what the child asked). Keep mapping.txt per shipped build.
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            signingConfig = if (ks != null) signingConfigs.getByName("release") else signingConfigs.getByName("debug")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    androidResources { noCompress += listOf("json") }
    assetPacks += listOf(":model_pack")
    buildFeatures { compose = true; buildConfig = true }
}

dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")  // meaning search (EmbeddingGemma)
    implementation(files("libs/sherpa-onnx-static-link-onnxruntime-2.0.4.aar"))  // Hindi speech: ONNX Runtime linked inside
    implementation(project(":anulm-sdk"))       // runtime, gated tools, model downloader
    // Page scan and copy check: printed and handwritten text in a photo, on the phone (ML Kit, bundled model, offline).
    implementation("com.google.mlkit:text-recognition-devanagari:16.0.1")
    implementation("com.facebook.soloader:soloader:0.10.5")
    implementation("com.facebook.fbjni:fbjni:0.7.0")

    implementation(platform("androidx.compose:compose-bom:2025.10.01"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")
    implementation("androidx.activity:activity-compose:1.11.0")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.9.4")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.4")

    // JVM unit tests (AgentTest): the real org.json, since Android's is a stub off the phone.
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")
}

// AgentTest reads the golden plans straight from src/main/assets: rerun it when they change.
tasks.withType<Test>().configureEach { inputs.dir("src/main/assets") }

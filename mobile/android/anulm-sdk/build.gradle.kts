// The AnuLM SDK: the on-device runtime (ExecuTorch), tools gated by Allow / Ask / Never in code, an
// on-demand model downloader (resume, SHA-256 check, free-space check), on-device retrieval over a study
// pack (SQLite FTS5 + sqlite-vec in libanulm_sqlite.so, src/main/cpp) and a small graph workflow engine.
// The app is its first user.
plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "ai.anulm.sdk"
    compileSdk = 36
    ndkVersion = "27.1.12297006"
    defaultConfig {
        minSdk = 26
        ndk { abiFilters += listOf("arm64-v8a") }
        consumerProguardFiles("consumer-rules.pro")
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    androidResources { noCompress += listOf("json") }
    // SQLite 3.55.0 (FTS5) + sqlite-vec v0.1.9 + JNI: src/main/cpp/VENDORED.txt
    externalNativeBuild { cmake { path = file("src/main/cpp/CMakeLists.txt"); version = "3.22.1" } }
}

dependencies {
    api("org.pytorch:executorch-android:1.5.1")
    implementation("com.facebook.soloader:soloader:0.10.5")
    implementation("com.facebook.fbjni:fbjni:0.7.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.8.1")

    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")
    testImplementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.8.1")
    // PackStoreJdbcTest: the store's SQL on the PC (FTS5 built in; sqlite-vec loaded from the PyPI wheel's vec0.dll).
    testImplementation("org.xerial:sqlite-jdbc:3.55.0.0")
}

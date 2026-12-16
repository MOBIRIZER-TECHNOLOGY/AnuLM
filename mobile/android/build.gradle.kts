plugins {
    id("com.android.application") version "8.10.1" apply false
    id("com.android.library") version "8.10.1" apply false
    id("org.jetbrains.kotlin.android") version "2.2.21" apply false
    id("org.jetbrains.kotlin.plugin.compose") version "2.2.21" apply false
    id("com.android.asset-pack") version "8.10.1" apply false
}

// Copies the exported model into the asset pack before a store bundle is built:
//   gradlew copyModel :app:bundleRelease        (-PanulmModel=<path to .pte>, default mobile/out/anulm_omni_mm.pte)
tasks.register<Copy>("copyModel") {
    val pte = file(project.findProperty("anulmModel") ?: "../out/anulm_omni_mm.pte")
    val meta = File(pte.parentFile, pte.nameWithoutExtension + ".json")
    doFirst { require(pte.exists() && meta.exists()) { "Model not found: $pte (and its .json); export it first" } }
    from(pte) { rename { "anulm.pte" } }
    from(meta) { rename { "anulm.json" } }
    into("model_pack/src/main/assets/model")
}
// Gradle must know copyModel writes what the asset-pack tasks read, when both are on one command line.
subprojects {
    tasks.configureEach {
        if (name.contains("assetPack", ignoreCase = true)) mustRunAfter(rootProject.tasks.named("copyModel"))
    }
}

// Installs the release bundle on the phone over adb the way Play would split it (base + model pack):
//   gradlew copyModel installBundle
val bundletool: Configuration by configurations.creating
dependencies {
    bundletool("com.android.tools.build:bundletool:1.17.1")
    bundletool("org.jetbrains.kotlin:kotlin-stdlib:2.2.21")      // its device code needs it at run time
}
tasks.register<JavaExec>("installBundle") {
    dependsOn(":app:bundleRelease")
    val sdk = (project.findProperty("sdk.dir") ?: java.util.Properties().apply {
        file("local.properties").takeIf { it.exists() }?.inputStream()?.use { load(it) } }.getProperty("sdk.dir")) as String
    val adb = File(sdk, "platform-tools/adb" + if (System.getProperty("os.name").startsWith("Windows")) ".exe" else "")
    val apks = layout.buildDirectory.file("anulm.apks").get().asFile
    classpath = bundletool
    mainClass.set("com.android.tools.build.bundletool.BundleToolMain")
    val aapt2 = File(sdk, "build-tools/36.0.0/aapt2" + if (System.getProperty("os.name").startsWith("Windows")) ".exe" else "")
    args("build-apks", "--overwrite", "--connected-device", "--adb=$adb", "--aapt2=$aapt2",
         "--bundle=${file("app/build/outputs/bundle/release/app-release.aab")}", "--output=$apks")
    doLast {
        project.javaexec {
            classpath = bundletool
            mainClass.set("com.android.tools.build.bundletool.BundleToolMain")
            args("install-apks", "--adb=$adb", "--apks=$apks")
        }
    }
}

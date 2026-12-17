# R8 rules for the release build (minify + resource shrinking). Library AARs bring their own rules too
# (ExecuTorch, ML Kit, ONNX Runtime telemetry); the keeps below are the ones they miss or that our own
# code needs. docs/PRODUCTION_READINESS.md has the sizes before and after.

# Line numbers in crash stack traces (CrashLog writes them to the app's private files); retrace with
# app/build/outputs/mapping/release/mapping.txt, which must be kept for every build that is shipped.
-keepattributes SourceFile,LineNumberTable
-renamesourcefileattribute SourceFile

# --- Native code that finds Java classes, fields and methods by name ---------------------------------
# ExecuTorch + fbjni (HybridData, DoNotStrip, exceptions made from C++).
-keep class org.pytorch.executorch.** { *; }
-keep class com.facebook.jni.** { *; }
-keep class com.facebook.soloader.** { *; }
-keep @com.facebook.jni.annotations.DoNotStrip class * { *; }
-keepclassmembers class * { @com.facebook.jni.annotations.DoNotStrip *; }

# ONNX Runtime (meaning search): its JNI builds OnnxTensor, OrtSession.Result etc. by name, and
# Embedder.kt calls it by reflection (Class.forName("ai.onnxruntime.OrtEnvironment"), getMethod("run")).
-keep class ai.onnxruntime.** { *; }

# sherpa-onnx (Hindi streaming speech): its JNI reads the Kotlin config classes' fields by name.
-keep class com.k2fsa.sherpa.onnx.** { *; }

# The SDK's own SQLite (libanulm_sqlite.so) throws ai.anulm.sdk.rag.SqlException from C (FindClass).
-keep class ai.anulm.sdk.rag.SqlException { *; }
-keep class ai.anulm.sdk.rag.NativeSqlite { *; }
-keep class ai.anulm.sdk.rag.NativeSqlite$* { *; }

# ML Kit text recognition (bundled, offline): its AARs ship rules for the proto fields and native
# methods; keep its public vision classes whole as well, they are small next to the OCR model.
-keep class com.google.mlkit.vision.text.** { *; }

# Any other native method keeps its name (the default rules do this too; stated for clarity).
-keepclasseswithmembernames,includedescriptorclasses class * { native <methods>; }

# org.json is part of Android itself (not in the APK), so it needs no rule.

# --- Logs --------------------------------------------------------------------------------------------
# A release build drops every Log.v/d/i call (and the string built for it): some info lines print what
# the child said or asked (e.g. ChatViewModel "LIVE timing ... heard=..."), and logcat is readable over
# adb. Warnings and errors stay; they carry exceptions, not the child's text.
-assumenosideeffects class android.util.Log {
    public static int v(...);
    public static int d(...);
    public static int i(...);
    public static boolean isLoggable(java.lang.String, int);
}

-dontwarn com.google.errorprone.annotations.**
-dontwarn javax.annotation.**

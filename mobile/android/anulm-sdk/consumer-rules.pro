# ExecuTorch and fbjni find their Java classes from native code by name.
-keep class org.pytorch.executorch.** { *; }
-keep class com.facebook.jni.** { *; }
-keep @com.facebook.jni.annotations.DoNotStrip class * { *; }
-keepclassmembers class * { @com.facebook.jni.annotations.DoNotStrip *; }
# libanulm_sqlite.so: JNI entry points on NativeSqlite, and it throws SqlException by class name (FindClass).
-keep class ai.anulm.sdk.rag.NativeSqlite { *; }
-keep class ai.anulm.sdk.rag.NativeSqlite$* { *; }
-keep class ai.anulm.sdk.rag.SqlException { *; }

# libanulm_sqlite.so: SQLite 3.55.0 (amalgamation, FTS5 on) with sqlite-vec v0.1.9 compiled in, and a
# thin JNI layer (anulm_sqlite_jni.c) for ai.anulm.sdk.rag.NativeSqlite. Android's system SQLite has no
# FTS5 and cannot load extensions, so the SDK carries its own. Sources and licences: VENDORED.txt.
cmake_minimum_required(VERSION 3.22.1)
project(anulm_sqlite C)

add_library(anulm_sqlite SHARED
    anulm_sqlite_jni.c
    sqlite/sqlite3.c
    sqlite-vec/sqlite-vec.c)

target_include_directories(anulm_sqlite PRIVATE sqlite sqlite-vec)

target_compile_definitions(anulm_sqlite PRIVATE
    SQLITE_CORE                     # sqlite-vec is linked in, not loaded
    SQLITE_VEC_STATIC
    SQLITE_VEC_OMIT_FS
    SQLITE_ENABLE_FTS5
    SQLITE_THREADSAFE=1
    SQLITE_TEMP_STORE=3             # temp tables in memory: Android has no writable /tmp
    SQLITE_DQS=0
    SQLITE_DEFAULT_MEMSTATUS=0
    SQLITE_DEFAULT_FOREIGN_KEYS=1
    SQLITE_OMIT_DEPRECATED
    SQLITE_OMIT_LOAD_EXTENSION      # nothing is loaded at run time
    SQLITE_OMIT_SHARED_CACHE
    SQLITE_LIKE_DOESNT_MATCH_BLOBS
    SQLITE_MAX_EXPR_DEPTH=0
    HAVE_USLEEP=1)

if(ANDROID_ABI STREQUAL "arm64-v8a")
    target_compile_definitions(anulm_sqlite PRIVATE SQLITE_VEC_ENABLE_NEON)
endif()

target_compile_options(anulm_sqlite PRIVATE -O2 -g0 -fvisibility=hidden -ffunction-sections -fdata-sections
    -Wno-unused-parameter -Wno-unused-function -Wno-unused-variable)

# 16 KB pages (Android 15+ devices), dead-code removal, no symbols (the app module may not strip: it has no NDK set).
target_link_options(anulm_sqlite PRIVATE -s -Wl,--gc-sections -Wl,-z,max-page-size=16384)

target_link_libraries(anulm_sqlite PRIVATE log m)

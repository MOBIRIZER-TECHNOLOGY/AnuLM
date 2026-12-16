// AnuLM SDK: a thin JNI layer over SQLite (FTS5) with sqlite-vec compiled in, for ai.anulm.sdk.rag.NativeSqlite.
// Strings cross as UTF-8 byte arrays (not JNI "modified UTF-8"). Errors throw ai.anulm.sdk.rag.SqlException.
// Copyright 2026 the AnuLM authors. Apache-2.0. SQLite is public domain; sqlite-vec is MIT / Apache-2.0
// (see VENDORED.txt).
#include <jni.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sqlite3.h"
#include "sqlite-vec.h"

#define FN(name) Java_ai_anulm_sdk_rag_NativeSqlite_##name

static void throwSql(JNIEnv *env, const char *what, const char *msg) {
    char buf[1024];
    snprintf(buf, sizeof buf, "%s: %s", what, msg ? msg : "unknown error");
    jclass c = (*env)->FindClass(env, "ai/anulm/sdk/rag/SqlException");
    if (c == NULL) return;                       // NoClassDefFoundError already pending
    (*env)->ThrowNew(env, c, buf);
}

// A NUL-terminated copy of a Java byte[] (UTF-8); free() it.
static char *cstr(JNIEnv *env, jbyteArray b) {
    if (b == NULL) return NULL;
    jsize n = (*env)->GetArrayLength(env, b);
    char *s = (char *) malloc((size_t) n + 1);
    if (s == NULL) return NULL;
    (*env)->GetByteArrayRegion(env, b, 0, n, (jbyte *) s);
    s[n] = 0;
    return s;
}

JNIEXPORT jlong JNICALL FN(nOpen)(JNIEnv *env, jclass cls, jbyteArray path, jboolean readOnly) {
    char *p = cstr(env, path);
    sqlite3 *db = NULL;
    int flags = (readOnly ? SQLITE_OPEN_READONLY : (SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE)) | SQLITE_OPEN_FULLMUTEX;
    int rc = sqlite3_open_v2(p, &db, flags, NULL);
    free(p);
    if (rc != SQLITE_OK) {
        throwSql(env, "open", db ? sqlite3_errmsg(db) : sqlite3_errstr(rc));
        if (db) sqlite3_close_v2(db);
        return 0;
    }
    sqlite3_extended_result_codes(db, 1);
    sqlite3_busy_timeout(db, 5000);
    char *err = NULL;
    if (sqlite3_vec_init(db, &err, NULL) != SQLITE_OK) {
        throwSql(env, "sqlite-vec init", err);
        sqlite3_free(err);
        sqlite3_close_v2(db);
        return 0;
    }
    return (jlong) (intptr_t) db;
}

JNIEXPORT void JNICALL FN(nClose)(JNIEnv *env, jclass cls, jlong db) {
    if (db) sqlite3_close_v2((sqlite3 *) (intptr_t) db);
}

JNIEXPORT void JNICALL FN(nExec)(JNIEnv *env, jclass cls, jlong db, jbyteArray sql) {
    char *s = cstr(env, sql);
    char *err = NULL;
    int rc = sqlite3_exec((sqlite3 *) (intptr_t) db, s, NULL, NULL, &err);
    free(s);
    if (rc != SQLITE_OK) throwSql(env, "exec", err ? err : sqlite3_errmsg((sqlite3 *) (intptr_t) db));
    sqlite3_free(err);
}

JNIEXPORT jlong JNICALL FN(nPrepare)(JNIEnv *env, jclass cls, jlong db, jbyteArray sql) {
    char *s = cstr(env, sql);
    sqlite3_stmt *st = NULL;
    int rc = sqlite3_prepare_v2((sqlite3 *) (intptr_t) db, s, -1, &st, NULL);
    free(s);
    if (rc != SQLITE_OK) { throwSql(env, "prepare", sqlite3_errmsg((sqlite3 *) (intptr_t) db)); return 0; }
    return (jlong) (intptr_t) st;
}

#define STMT ((sqlite3_stmt *) (intptr_t) st)

static void checkBind(JNIEnv *env, sqlite3_stmt *st, int rc) {
    if (rc != SQLITE_OK) throwSql(env, "bind", sqlite3_errmsg(sqlite3_db_handle(st)));
}

JNIEXPORT void JNICALL FN(nBindNull)(JNIEnv *env, jclass cls, jlong st, jint i) {
    checkBind(env, STMT, sqlite3_bind_null(STMT, i));
}
JNIEXPORT void JNICALL FN(nBindLong)(JNIEnv *env, jclass cls, jlong st, jint i, jlong v) {
    checkBind(env, STMT, sqlite3_bind_int64(STMT, i, v));
}
JNIEXPORT void JNICALL FN(nBindDouble)(JNIEnv *env, jclass cls, jlong st, jint i, jdouble v) {
    checkBind(env, STMT, sqlite3_bind_double(STMT, i, v));
}
JNIEXPORT void JNICALL FN(nBindText)(JNIEnv *env, jclass cls, jlong st, jint i, jbyteArray b) {
    jsize n = (*env)->GetArrayLength(env, b);
    char *s = (char *) malloc((size_t) n + 1);
    (*env)->GetByteArrayRegion(env, b, 0, n, (jbyte *) s);
    checkBind(env, STMT, sqlite3_bind_text(STMT, i, s, n, free));
}
JNIEXPORT void JNICALL FN(nBindBlob)(JNIEnv *env, jclass cls, jlong st, jint i, jbyteArray b) {
    jsize n = (*env)->GetArrayLength(env, b);
    void *s = malloc((size_t) n + 1);
    (*env)->GetByteArrayRegion(env, b, 0, n, (jbyte *) s);
    checkBind(env, STMT, sqlite3_bind_blob(STMT, i, s, n, free));
}

// SQLITE_ROW (100) or SQLITE_DONE (101); anything else throws.
JNIEXPORT jint JNICALL FN(nStep)(JNIEnv *env, jclass cls, jlong st) {
    int rc = sqlite3_step(STMT);
    if (rc != SQLITE_ROW && rc != SQLITE_DONE) throwSql(env, "step", sqlite3_errmsg(sqlite3_db_handle(STMT)));
    return rc;
}

JNIEXPORT jint JNICALL FN(nColumnCount)(JNIEnv *env, jclass cls, jlong st) { return sqlite3_column_count(STMT); }
JNIEXPORT jint JNICALL FN(nColumnType)(JNIEnv *env, jclass cls, jlong st, jint i) { return sqlite3_column_type(STMT, i); }
JNIEXPORT jlong JNICALL FN(nColumnLong)(JNIEnv *env, jclass cls, jlong st, jint i) { return sqlite3_column_int64(STMT, i); }
JNIEXPORT jdouble JNICALL FN(nColumnDouble)(JNIEnv *env, jclass cls, jlong st, jint i) { return sqlite3_column_double(STMT, i); }

// Text (UTF-8) or blob bytes; null for SQL NULL.
JNIEXPORT jbyteArray JNICALL FN(nColumnBytes)(JNIEnv *env, jclass cls, jlong st, jint i) {
    int t = sqlite3_column_type(STMT, i);
    if (t == SQLITE_NULL) return NULL;
    const void *p = (t == SQLITE_BLOB) ? sqlite3_column_blob(STMT, i) : (const void *) sqlite3_column_text(STMT, i);
    int n = sqlite3_column_bytes(STMT, i);
    jbyteArray out = (*env)->NewByteArray(env, n);
    if (out != NULL && n > 0) (*env)->SetByteArrayRegion(env, out, 0, n, (const jbyte *) p);
    return out;
}

JNIEXPORT void JNICALL FN(nReset)(JNIEnv *env, jclass cls, jlong st) {
    sqlite3_reset(STMT);
    sqlite3_clear_bindings(STMT);
}
JNIEXPORT void JNICALL FN(nFinalize)(JNIEnv *env, jclass cls, jlong st) { if (st) sqlite3_finalize(STMT); }

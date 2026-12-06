package com.kazumaproject.sumire.glide

/**
 * Single-JNI-call bridge to the zero-dependency C++20/NEON Sumire Lite glide engine.
 *
 * Entire pipeline (12ms resampling -> 12-dim kinematics -> 1D-TCN + 2D-DCT Spectral Head ->
 * Romaji-to-Kana synchronized CTC beam search with .slm 4-gram LM & Reading Mini-Trie)
 * executes natively in ~3-8 ms with zero external ML runtime dependencies.
 */
data class GlideKanaCandidate(
    val hiragana: String,
    val totalScore: Float,
    val ctcScore: Float,
)

data class GlideKeyCenter(
    val keyChar: Char,
    val normX: Float, // [0, 1] relative to QWERTY letter bounding box
    val normY: Float, // [0, 1] relative to QWERTY letter bounding box
)

class NativeGlideEngine(
    sgmBytes: ByteArray,
    slmBytes: ByteArray?,
) : AutoCloseable {

    private var nativeHandle: Long = nativeCreate(sgmBytes, slmBytes)

    init {
        require(nativeHandle != 0L) { "Failed to initialize NativeGlideEngine from .sgm/.slm bytes" }
    }

    /**
     * Call whenever the QWERTY layout changes (orientation, height resize, one-handed mode).
     * Recomputes and caches the 2D-DCT spatial basis in C++ (< 0.05 ms).
     */
    fun updateLayout(keys: List<GlideKeyCenter>) {
        check(nativeHandle != 0L) { "NativeGlideEngine is closed" }
        val coords = FloatArray(NUM_KEYS * 2)
        val mask = ByteArray(NUM_KEYS)
        for (k in keys) {
            val idx = charToKeyIndex(k.keyChar)
            if (idx >= 0) {
                coords[idx * 2] = k.normX
                coords[idx * 2 + 1] = k.normY
                mask[idx] = 1
            }
        }
        nativeSetLayout(nativeHandle, coords, mask)
    }

    /**
     * Decode a completed swipe trajectory into Top-K Hiragana reading candidates.
     *
     * @param packedPoints Flat array [x0, y0, dt0_ms, x1, y1, dt1_ms, ...] with normalized x,y in [0, 1].
     * @param topK Maximum number of ranked Hiragana candidates to return (typically 6-8).
     */
    fun decodeSwipe(packedPoints: FloatArray, topK: Int = 8): List<GlideKanaCandidate> {
        if (nativeHandle == 0L || packedPoints.size < 6) return emptyList()
        val raw = nativeDecodeSwipe(nativeHandle, packedPoints, topK)
        return raw.mapNotNull { row ->
            val parts = row.split('\t')
            if (parts.size < 3) null
            else GlideKanaCandidate(
                hiragana = parts[0],
                totalScore = parts[1].toFloatOrNull() ?: -1e9f,
                ctcScore = parts[2].toFloatOrNull() ?: -1e9f,
            )
        }
    }

    override fun close() {
        if (nativeHandle != 0L) {
            nativeDestroy(nativeHandle)
            nativeHandle = 0L
        }
    }

    private external fun nativeCreate(sgmBytes: ByteArray, slmBytes: ByteArray?): Long
    private external fun nativeDestroy(handle: Long)
    private external fun nativeSetLayout(handle: Long, coords: FloatArray, mask: ByteArray)
    private external fun nativeDecodeSwipe(handle: Long, packedPoints: FloatArray, topK: Int): Array<String>

    companion object {
        private const val NUM_KEYS = 27 // 'a'..'z' (0..25), '-' (26)

        init {
            System.loadLibrary("sumire_glide")
        }

        fun charToKeyIndex(ch: Char): Int {
            val lc = ch.lowercaseChar()
            return when {
                lc in 'a'..'z' -> lc - 'a'
                lc == '-' -> 26
                else -> -1
            }
        }
    }
}

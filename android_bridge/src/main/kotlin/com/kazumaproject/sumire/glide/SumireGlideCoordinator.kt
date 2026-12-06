package com.kazumaproject.sumire.glide

import android.content.res.AssetManager
import android.os.SystemClock

/**
 * User-configurable iOS-aligned settings for Sumire Lite Japanese Romaji glide typing.
 */
data class GlideSettings(
    val enabled: Boolean = true,
    val deleteSlideToTypeByWord: Boolean = true,
    val showTrail: Boolean = true,
    /** Trail ribbon fadeout duration in milliseconds (user-configurable from Settings, e.g. 100..800 ms). */
    val trailFadeDurationMs: Long = 280L,
    /** Trail ribbon head stroke width in dp (user-configurable from Settings, e.g. 3.0..14.0 dp). */
    val trailWidthDp: Float = 7.5f,
    val topKReadings: Int = 6,
)

/**
 * Callbacks bridging SumireGlideCoordinator to Sumire's InputMethodService without
 * tight coupling to Sumire or kotlin-kana-kanji-converter internals.
 */
interface SumireGlideCallbacks {
    fun onFallbackTapKey(keyChar: Char)
    fun onComposingUpdated(composingHiragana: String, candidates: List<MergedConversionCandidate>)
    fun onTrailUpdated(points: List<TrailPoint>, isGliding: Boolean)
}

/**
 * Top-level facade connecting:
 *   MotionEvent -> GlideGestureDetector -> NativeGlideEngine (C++20/NEON, ~5-10 ms)
 *   -> GlideComposingController (Renbunsetsu multi-segment rescoring) -> Sumire UI & KKC.
 */
class SumireGlideCoordinator(
    private val engine: NativeGlideEngine,
    private val detector: GlideGestureDetector,
    private val converterAdapter: KanaKanjiConverterAdapter,
    private val callbacks: SumireGlideCallbacks,
    initialSettings: GlideSettings = GlideSettings(),
) : AutoCloseable {

    val composing = GlideComposingController(
        deleteSlideToTypeByWord = initialSettings.deleteSlideToTypeByWord,
    )

    var settings: GlideSettings = initialSettings
        set(value) {
            field = value
            composing.deleteSlideToTypeByWord = value.deleteSlideToTypeByWord
        }

    fun onLayoutChanged(keys: List<GlideKeyCenter>) {
        engine.updateLayout(keys)
    }

    fun onPointerDown(pointerId: Int, keyChar: Char?, xPx: Float, yPx: Float, timeMs: Long = SystemClock.uptimeMillis()): Boolean {
        if (!settings.enabled) return false
        val res = detector.onPointerDown(pointerId, keyChar, xPx, yPx, timeMs)
        if (res is GlideTouchResult.FallbackTap) {
            callbacks.onFallbackTapKey(res.startKey)
        }
        return true
    }

    fun onPointerMove(pointerId: Int, xPx: Float, yPx: Float, timeMs: Long = SystemClock.uptimeMillis()): Boolean {
        if (!settings.enabled) return false
        detector.onPointerMove(pointerId, xPx, yPx, timeMs)
        if (settings.showTrail && detector.isGliding) {
            callbacks.onTrailUpdated(
                detector.activeTrailPoints(timeMs, fadeDurationMs = settings.trailFadeDurationMs),
                isGliding = true,
            )
        }
        return detector.isGliding
    }

    fun onPointerUp(pointerId: Int, xPx: Float, yPx: Float, timeMs: Long = SystemClock.uptimeMillis()): Boolean {
        if (!settings.enabled) return false
        val wasGliding = detector.isGliding
        val res = detector.onPointerUp(pointerId, xPx, yPx, timeMs)
        if (settings.showTrail && wasGliding) {
            callbacks.onTrailUpdated(
                detector.activeTrailPoints(timeMs, fadeDurationMs = settings.trailFadeDurationMs),
                isGliding = false,
            )
        }

        when (res) {
            is GlideTouchResult.FallbackTap -> {
                callbacks.onFallbackTapKey(res.startKey)
                return false
            }
            is GlideTouchResult.CompletedGlide -> {
                val kanaCands = engine.decodeSwipe(res.packedNormPoints, topK = settings.topKReadings)
                if (kanaCands.isNotEmpty()) {
                    val newComposing = composing.appendGlide(kanaCands) ?: return true
                    val merged = composing.buildMergedCandidates(converterAdapter)
                    callbacks.onComposingUpdated(newComposing, merged)
                }
                return true
            }
            GlideTouchResult.Consumed -> return wasGliding
        }
    }

    fun onTapKanaCommitted(kana: String) {
        composing.appendTap(kana)
    }

    fun onBackspace(): String {
        val updated = composing.backspace()
        val merged = if (updated.isNotEmpty()) composing.buildMergedCandidates(converterAdapter) else emptyList()
        callbacks.onComposingUpdated(updated, merged)
        return updated
    }

    fun onCommittedOrCleared() {
        composing.clear()
        detector.onCancel()
        if (settings.showTrail) {
            callbacks.onTrailUpdated(emptyList(), isGliding = false)
        }
    }

    override fun close() {
        engine.close()
    }

    companion object {
        fun loadFromAssets(
            assets: AssetManager,
            sgmAssetPath: String = "glide/sumire_glide_v1.sgm",
            slmAssetPath: String = "glide/sumire_kana_v1.slm",
            detector: GlideGestureDetector,
            converterAdapter: KanaKanjiConverterAdapter,
            callbacks: SumireGlideCallbacks,
            settings: GlideSettings = GlideSettings(),
        ): SumireGlideCoordinator {
            val sgmBytes = assets.open(sgmAssetPath).use { it.readBytes() }
            val slmBytes = assets.open(slmAssetPath).use { it.readBytes() }
            val engine = NativeGlideEngine(sgmBytes, slmBytes)
            return SumireGlideCoordinator(engine, detector, converterAdapter, callbacks, settings)
        }
    }
}

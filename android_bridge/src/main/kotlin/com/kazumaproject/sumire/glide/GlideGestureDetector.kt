package com.kazumaproject.sumire.glide

import kotlin.math.hypot

/**
 * iOS 18+ QuickPath-style Tap-vs-Glide state machine & tapering ribbon trail buffer.
 *
 * Key UX guarantees:
 * - Zero latency penalty for fast taps (short duration < 80 ms + short drift stays a tap).
 * - Multi-touch two-thumb rollover protection (2nd finger cancels short glide into normal tap).
 * - Only activates on QWERTY letter keys ('a'..'z', '-'), never colliding with Space/Backspace gestures.
 * - Produces smooth time-stamped trail points (280 ms fadeout) for Canvas ribbon rendering.
 */
data class TrailPoint(
    val px: Float,
    val py: Float,
    val timestampMs: Long,
)

sealed interface GlideTouchResult {
    data object Consumed : GlideTouchResult
    data class FallbackTap(val startKey: Char) : GlideTouchResult
    data class CompletedGlide(val packedNormPoints: FloatArray) : GlideTouchResult
}

class GlideGestureDetector(
    private val keyWidthPx: () -> Float,
    private val letterBoundsLeft: () -> Float,
    private val letterBoundsTop: () -> Float,
    private val letterBoundsWidth: () -> Float,
    private val letterBoundsHeight: () -> Float,
) {
    private enum class State { IDLE, TOUCH_DOWN, GLIDING }

    private var state: State = State.IDLE
    private var activePointerId: Int = -1
    private var startKey: Char = '\u0000'
    private var startX: Float = 0f
    private var startY: Float = 0f
    private var startTimeMs: Long = 0L
    private var lastX: Float = 0f
    private var lastY: Float = 0f
    private var lastTimeMs: Long = 0L
    private var cumulativeDistPx: Float = 0f

    private val rawPacked = ArrayList<Float>(192)
    private val trail = ArrayList<TrailPoint>(96)

    val isGliding: Boolean get() = state == State.GLIDING

    fun onPointerDown(pointerId: Int, keyChar: Char?, xPx: Float, yPx: Float, timeMs: Long): GlideTouchResult {
        // Multi-touch rollover guard: if a 2nd thumb taps before gliding is well established,
        // cancel glide cleanly so fast two-thumb typists never lose keystrokes.
        if (state == State.TOUCH_DOWN || (state == State.GLIDING && timeMs - startTimeMs < 110L)) {
            val prevKey = startKey
            reset()
            return if (prevKey != '\u0000') GlideTouchResult.FallbackTap(prevKey) else GlideTouchResult.Consumed
        }

        if (keyChar == null || NativeGlideEngine.charToKeyIndex(keyChar) < 0) {
            return GlideTouchResult.Consumed
        }

        state = State.TOUCH_DOWN
        activePointerId = pointerId
        startKey = keyChar
        startX = xPx
        startY = yPx
        lastX = xPx
        lastY = yPx
        startTimeMs = timeMs
        lastTimeMs = timeMs
        cumulativeDistPx = 0f
        rawPacked.clear()
        trail.clear()
        appendPoint(xPx, yPx, timeMs, 0f)
        return GlideTouchResult.Consumed
    }

    fun onPointerMove(pointerId: Int, xPx: Float, yPx: Float, timeMs: Long): GlideTouchResult {
        if (pointerId != activePointerId || state == State.IDLE) return GlideTouchResult.Consumed

        val stepPx = hypot(xPx - lastX, yPx - lastY)
        if (stepPx < 1.5f) return GlideTouchResult.Consumed

        cumulativeDistPx += stepPx
        val dtMs = (timeMs - lastTimeMs).coerceIn(0L, 500L).toFloat()
        appendPoint(xPx, yPx, timeMs, dtMs)
        lastX = xPx
        lastY = yPx
        lastTimeMs = timeMs

        if (state == State.TOUCH_DOWN) {
            val dispFromStart = hypot(xPx - startX, yPx - startY)
            val threshold = keyWidthPx() * GLIDE_START_KEY_FRACTION
            val elapsed = timeMs - startTimeMs
            // Hysteresis: fast sloppy taps (< 75 ms) require slightly larger movement to enter GLIDING
            val effectiveThresh = if (elapsed < 75L) threshold * 1.15f else threshold
            if (dispFromStart >= effectiveThresh || cumulativeDistPx >= effectiveThresh * 1.25f) {
                state = State.GLIDING
            }
        }
        return GlideTouchResult.Consumed
    }

    fun onPointerUp(pointerId: Int, xPx: Float, yPx: Float, timeMs: Long): GlideTouchResult {
        if (pointerId != activePointerId || state == State.IDLE) return GlideTouchResult.Consumed

        val dtMs = (timeMs - lastTimeMs).coerceIn(0L, 500L).toFloat()
        if (hypot(xPx - lastX, yPx - lastY) >= 1.0f) {
            appendPoint(xPx, yPx, timeMs, dtMs)
        }

        val result = if (state == State.GLIDING && rawPacked.size >= 12) {
            GlideTouchResult.CompletedGlide(rawPacked.toFloatArray())
        } else {
            GlideTouchResult.FallbackTap(startKey)
        }
        reset()
        return result
    }

    fun onCancel() {
        reset()
    }

    /** Returns live trail points within the 280 ms fade window for Canvas ribbon rendering. */
    fun activeTrailPoints(nowMs: Long, fadeDurationMs: Long = 280L): List<TrailPoint> {
        val cutoff = nowMs - fadeDurationMs
        return trail.filter { it.timestampMs >= cutoff }
    }

    private fun appendPoint(xPx: Float, yPx: Float, timeMs: Long, dtMs: Float) {
        val w = letterBoundsWidth().coerceAtLeast(1f)
        val h = letterBoundsHeight().coerceAtLeast(1f)
        val nx = (xPx - letterBoundsLeft()) / w
        val ny = (yPx - letterBoundsTop()) / h
        rawPacked.add(nx)
        rawPacked.add(ny)
        rawPacked.add(dtMs)
        trail.add(TrailPoint(xPx, yPx, timeMs))
    }

    private fun reset() {
        state = State.IDLE
        activePointerId = -1
        startKey = '\u0000'
        rawPacked.clear()
    }

    companion object {
        private const val GLIDE_START_KEY_FRACTION = 0.65f
    }
}

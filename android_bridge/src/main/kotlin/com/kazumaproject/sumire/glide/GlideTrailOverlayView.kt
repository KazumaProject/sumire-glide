package com.kazumaproject.sumire.glide

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.os.SystemClock
import android.util.AttributeSet
import android.view.View
import kotlin.math.hypot

/**
 * iOS 18+ QuickPath-style tapering ribbon overlay View for Sumire QWERTY keyboard.
 *
 * - Non-intercepting overlay (pass-through touches).
 * - Smooth Catmull-Rom midpoint smoothing with linear width tapering (head ~7.5dp -> tail ~1dp).
 * - Automatic 280 ms fadeout animation that stops invalidating once empty (0% idle CPU/battery).
 */
class GlideTrailOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0,
) : View(context, attrs, defStyleAttr) {

    var trailColorRgb: Int = 0x4A90E2
        set(value) {
            field = value and 0x00FFFFFF
            invalidate()
        }

    var maxAlpha: Float = 0.55f
    var fadeDurationMs: Long = 280L
        set(value) {
            field = value.coerceIn(80L, 1500L)
            invalidate()
        }

    /** Head stroke width in dp (user-configurable from Settings, clamped to 2.0..20.0 dp). */
    var trailWidthDp: Float = 7.5f
        set(value) {
            field = value.coerceIn(2.0f, 20.0f)
            updateStrokeWidths()
            invalidate()
        }

    private var headWidthPx: Float = 7.5f * resources.displayMetrics.density
    private var tailWidthPx: Float = 1.2f * resources.displayMetrics.density

    private fun updateStrokeWidths() {
        val density = resources.displayMetrics.density
        headWidthPx = trailWidthDp * density
        tailWidthPx = (trailWidthDp * 0.16f).coerceAtLeast(0.8f) * density
    }

    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    private val headGlowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val segPath = Path()
    private var trailPoints: List<TrailPoint> = emptyList()
    private var isActiveGlide: Boolean = false

    init {
        isClickable = false
        isFocusable = false
    }

    fun updateTrail(points: List<TrailPoint>, active: Boolean) {
        trailPoints = points
        isActiveGlide = active
        if (points.isNotEmpty() || active) {
            postInvalidateOnAnimation()
        }
    }

    fun clearTrail() {
        trailPoints = emptyList()
        isActiveGlide = false
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val pts = trailPoints
        if (pts.size < 2) return

        val now = SystemClock.uptimeMillis()
        var anyAlive = false

        // Draw segmented smooth quadratic curves with tapering width & alpha (iOS QuickPath look)
        for (i in 1 until pts.size) {
            val p0 = pts[i - 1]
            val p1 = pts[i]
            val ageMs = (now - p1.timestampMs).coerceAtLeast(0L)
            if (ageMs >= fadeDurationMs) continue
            anyAlive = true

            val life = 1f - (ageMs.toFloat() / fadeDurationMs.toFloat())
            // Combine temporal fade with positional taper along active stroke
            val posFrac = i.toFloat() / (pts.size - 1).toFloat()
            val taper = (life * (0.35f + 0.65f * posFrac)).coerceIn(0f, 1f)

            val alphaInt = (taper * maxAlpha * 255f).toInt().coerceIn(0, 255)
            if (alphaInt < 4) continue

            strokePaint.color = (alphaInt shl 24) or trailColorRgb
            strokePaint.strokeWidth = tailWidthPx + (headWidthPx - tailWidthPx) * taper

            segPath.reset()
            if (i == 1) {
                segPath.moveTo(p0.px, p0.py)
                segPath.lineTo(p1.px, p1.py)
            } else {
                val pPrev = pts[i - 2]
                val mid0x = (pPrev.px + p0.px) * 0.5f
                val mid0y = (pPrev.py + p0.py) * 0.5f
                val mid1x = (p0.px + p1.px) * 0.5f
                val mid1y = (p0.py + p1.py) * 0.5f
                segPath.moveTo(mid0x, mid0y)
                segPath.quadTo(p0.px, p0.py, mid1x, mid1y)
            }
            canvas.drawPath(segPath, strokePaint)
        }

        // Subtle fingertip anchor dot while finger is down
        if (isActiveGlide && pts.isNotEmpty()) {
            val tip = pts.last()
            val alphaInt = (maxAlpha * 0.75f * 255f).toInt().coerceIn(0, 255)
            headGlowPaint.color = (alphaInt shl 24) or trailColorRgb
            canvas.drawCircle(tip.px, tip.py, headWidthPx * 0.55f, headGlowPaint)
        }

        if (anyAlive || isActiveGlide) {
            postInvalidateOnAnimation()
        } else {
            trailPoints = emptyList()
        }
    }
}

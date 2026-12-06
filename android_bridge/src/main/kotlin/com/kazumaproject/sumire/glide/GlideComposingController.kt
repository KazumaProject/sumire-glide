package com.kazumaproject.sumire.glide

/**
 * iOS 18+ Japanese Romaji QuickPath composing-text manager & KKC-untouched adapter.
 *
 * Behaviors:
 * - Space-less continuous Japanese gliding: each swipe appends a GlideSegment to Composing.
 * - Seamless mixing with normal single-character taps (TapSegment).
 * - "Delete Slide-to-Type by Word" (enabled by default, toggleable): a single Backspace
 *   deletes the entire trailing GlideSegment when just swiped; falls back to 1-char delete
 *   for TapSegments or when disabled.
 * - Keeps `kotlin-kana-kanji-converter` 100% unmodified via a clean functional converter adapter
 *   that merges Top-K Hiragana spatial scores with KKC conversion candidates!
 */
sealed interface InputSegment {
    val text: String

    data class TapSegment(override val text: String) : InputSegment
    data class GlideSegment(
        val selectedYomi: String,
        val candidates: List<GlideKanaCandidate>,
    ) : InputSegment {
        override val text: String get() = selectedYomi
    }
}

data class MergedConversionCandidate(
    val surface: String,
    val yomi: String,
    val combinedScore: Float,
    val spatialScore: Float,
)

fun interface KanaKanjiConverterAdapter {
    /** Calls unmodified kotlin-kana-kanji-converter and returns ranked (surface, kkcRankCost) pairs. */
    fun convert(hiragana: String, maxCandidates: Int): List<Pair<String, Float>>
}

class GlideComposingController(
    var deleteSlideToTypeByWord: Boolean = true,
) {
    private val segments = ArrayList<InputSegment>()

    val composingHiragana: String
        get() = segments.joinToString(separator = "") { it.text }

    fun appendTap(kana: String) {
        if (kana.isNotEmpty()) {
            segments.add(InputSegment.TapSegment(kana))
        }
    }

    fun appendGlide(candidates: List<GlideKanaCandidate>): String? {
        val best = candidates.firstOrNull() ?: return null
        segments.add(InputSegment.GlideSegment(selectedYomi = best.hiragana, candidates = candidates))
        return composingHiragana
    }

    /**
     * Handles Backspace key:
     * - If last segment is a GlideSegment and `deleteSlideToTypeByWord` is enabled, removes the whole segment.
     * - Otherwise deletes the last character.
     */
    fun backspace(): String {
        if (segments.isEmpty()) return ""
        val last = segments.removeAt(segments.lastIndex)
        if (last is InputSegment.GlideSegment && deleteSlideToTypeByWord) {
            return composingHiragana
        }
        val trimmed = last.text.dropLast(1)
        if (trimmed.isNotEmpty()) {
            segments.add(InputSegment.TapSegment(trimmed))
        }
        return composingHiragana
    }

    fun clear() {
        segments.clear()
    }

    /**
     * Multi-segment Renbunsetsu (連文節) rescoring without modifying `kotlin-kana-kanji-converter`:
     * Expands ambiguous GlideSegments (where Top-2/3 spatial score is close to Top-1) across
     * the recent composing buffer into at most `maxReadingCombinations` full-sentence readings,
     * queries KKC on each, and ranks by (sumSpatialScore - kkcCostWeight * kkcCost).
     *
     * Example: if Segment 1 tied ("こうは" vs "きょうは") and user continues swiping
     * "いい" + "てんきです", KKC's low Viterbi cost for "今日はいい天気です" automatically
     * rescues Segment 1!
     */
    fun buildMergedCandidates(
        converter: KanaKanjiConverterAdapter,
        maxReadingCombinations: Int = 6,
        candidatesPerReading: Int = 4,
        ambiguityMargin: Float = 2.5f,
        spatialWeight: Float = 1.0f,
        kkcCostWeight: Float = 0.25f,
    ): List<MergedConversionCandidate> {
        if (segments.isEmpty()) return emptyList()

        val hasAnyGlide = segments.any { it is InputSegment.GlideSegment }
        if (!hasAnyGlide) {
            val full = composingHiragana
            return converter.convert(full, candidatesPerReading * 2).map { (surf, cost) ->
                MergedConversionCandidate(surf, full, -kkcCostWeight * cost, 0f)
            }
        }

        // Beam-combine readings across segments, expanding only ambiguous GlideSegments
        // (and always expanding the most recent GlideSegment up to 3 readings)
        var partials = listOf("" to 0f) // (yomiPrefix, sumSpatialScore)
        val lastGlideIdx = segments.indexOfLast { it is InputSegment.GlideSegment }

        for ((idx, seg) in segments.withIndex()) {
            when (seg) {
                is InputSegment.TapSegment -> {
                    partials = partials.map { (p, sc) -> (p + seg.text) to sc }
                }
                is InputSegment.GlideSegment -> {
                    val bestScore = seg.candidates.firstOrNull()?.totalScore ?: 0f
                    val maxBranch = if (idx == lastGlideIdx) 4 else 2
                    val choices = seg.candidates
                        .filterIndexed { rank, c ->
                            rank == 0 || (rank < maxBranch && (bestScore - c.totalScore) <= ambiguityMargin)
                        }
                        .ifEmpty { listOf(GlideKanaCandidate(seg.selectedYomi, 0f, 0f)) }

                    val next = ArrayList<Pair<String, Float>>(partials.size * choices.size)
                    for ((p, sc) in partials) {
                        for (c in choices) {
                            next.add((p + c.hiragana) to (sc + c.totalScore))
                        }
                    }
                    partials = next
                        .sortedByDescending { it.second }
                        .take(maxReadingCombinations)
                }
            }
        }

        val bySurface = LinkedHashMap<String, MergedConversionCandidate>()
        for ((fullYomi, sumSpatial) in partials) {
            val converted = converter.convert(fullYomi, candidatesPerReading)
            for ((surf, kkcCost) in converted) {
                val score = spatialWeight * sumSpatial - kkcCostWeight * kkcCost
                val existing = bySurface[surf]
                if (existing == null || score > existing.combinedScore) {
                    bySurface[surf] = MergedConversionCandidate(
                        surface = surf,
                        yomi = fullYomi,
                        combinedScore = score,
                        spatialScore = sumSpatial,
                    )
                }
            }
            val hiraScore = spatialWeight * sumSpatial - 1.2f
            val exHira = bySurface[fullYomi]
            if (exHira == null || hiraScore > exHira.combinedScore) {
                bySurface[fullYomi] = MergedConversionCandidate(fullYomi, fullYomi, hiraScore, sumSpatial)
            }
        }

        return bySurface.values.sortedByDescending { it.combinedScore }
    }
}

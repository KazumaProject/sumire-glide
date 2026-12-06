# Sumire Lite 組み込みガイド（`kotlin-kana-kanji-converter` 完全無改修）

本フォルダ（`android_bridge/`）と `cpp_runtime/` を Sumire の新モジュール（例: `:glide`）として組み込むことで、**`kotlin-kana-kanji-converter` を 1 行も変更せずに** iOS 18+ 相当の日本語ローマ字 QWERTY グライド入力を **Sumire Lite（F-Droid / Play 両対応）** へ標準搭載できます。

---

## 1. 配置するアセットとサイズ目安

| ファイル | 配置先 (`app/src/main/assets/`) | 非圧縮サイズ | APK 圧縮後目安 |
| :--- | :--- | :--- | :--- |
| `sumire_glide_v1.sgm` | `assets/glide/sumire_glide_v1.sgm` | 456 KB (445 KiB) | ~431 KB |
| `sumire_kana_v1.slm` | `assets/glide/sumire_kana_v1.slm` | 2.85 MB (10万語 Trie + 12万 4-gram) | ~1.10 MB |
| `libsumire_glide.so` | NDK 自動ビルド (`arm64-v8a`, `armeabi-v7a`) | ~110 KB / ABI | ~55 KB |
| **合計 APK 増分** | — | — | **約 1.54 MB** |

*(※さらに小さくしたい場合は `build_kana_lm --max-trie-words 50000 --max-ngrams 90000` にすると圧縮後 ~0.9 MB まで削減可能)*

---

## 2. Gradle / NDK 設定（外部 ML 依存ゼロ・F-Droid 再現ビルド対応）

`:glide` モジュールの `build.gradle.kts` に `cpp_runtime/CMakeLists.txt` を指定するだけです（ONNX Runtime / LiteRT 等の依存追加は不要）：

```kotlin
android {
    defaultConfig {
        ndk {
            abiFilters += listOf("arm64-v8a", "armeabi-v7a")
        }
        externalNativeBuild {
            cmake {
                cppFlags += listOf("-std=c++17", "-O3")
            }
        }
    }
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }
}
```

---

## 3. `kotlin-kana-kanji-converter` 無改修 Adapter の接続例

Sumire 側の既存変換呼び出しを `KanaKanjiConverterAdapter` で 5 行ラップするだけで、連文節の複数セグメント横断リスコアリングが動作します：

```kotlin
val kkcAdapter = KanaKanjiConverterAdapter { hiragana, maxCandidates ->
    // 既存の kotlin-kana-kanji-converter 変換メソッドをそのまま呼ぶだけ！
    val results = kanaKanjiEngine.convert(hiragana, count = maxCandidates)
    results.mapIndexed { rank, cand ->
        // 変換コストが取れる場合は cand.cost.toFloat() / 1000f、順位のみなら rank.toFloat()
        cand.text to (rank * 0.8f)
    }
}
```

---

## 4. QWERTY ビューとの接続ポイント（iOS ライクな操作感）

1. **レイアウト更新時 (`onSizeChanged` / 片手モード切替 / 高さ調整)**
   * 文字キー（`a`〜`z`, あれば `-`）のキー中心座標を文字領域バウンディングボックス基準 `[0, 1]^2` に正規化して `coordinator.onLayoutChanged(keyCenters)` を呼ぶ（2D-DCT 基底が 0.05 ms 未満で再キャッシュされます）。
2. **`onTouchEvent(event: MotionEvent)`**
   * `ACTION_DOWN` → `coordinator.onPointerDown(pointerId, hitChar, x, y, event.eventTime)`
   * `ACTION_MOVE` → `coordinator.onPointerMove(pointerId, x, y, event.eventTime)`（戻り値が `true` の間は通常タップのキーポップアップを抑止）
   * `ACTION_UP` → `coordinator.onPointerUp(pointerId, x, y, event.eventTime)`（短ドラッグなら自動で `onFallbackTapKey` へフォールバック）
3. **軌跡トレイル表示（設定連動）**
   * QWERTY ビューの直上に `GlideTrailOverlayView` を重ね、`onTrailUpdated(points, isGliding)` から `overlayView.updateTrail(points, isGliding)` を呼ぶだけ。
   * ユーザ設定のフェードアウト時間（`GlideSettings.trailFadeDurationMs`、デフォルト `280 ms`、推奨 `100〜800 ms`）および線の太さ（`GlideSettings.trailWidthDp`、デフォルト `7.5 dp`、推奨 `3.0〜14.0 dp`）を `overlayView` と `coordinator.settings` へ反映する。
4. **Backspace と確定**
   * `Backspace` 押下時：未確定文字列がある場合は `coordinator.onBackspace()` を呼ぶ（直前が `GlideSegment` かつ設定 `deleteSlideToTypeByWord = true` なら 1 タップで直前なぞり語を一括削除）。
   * 候補タップ確定・クリア時：`coordinator.onCommittedOrCleared()`。

---

## 5. F-Droid / プライバシー適合チェックリスト
- [x] `INTERNET` 権限追加なし（100% オフライン完結）
- [x] 外部バイナリ ML ランタイム依存ゼロ（標準 NDK + C++17 ソースビルドのみ、決定論的ビルドフラグ適用）
- [x] 学習データライセンス：`futo-org/swipe.futo.org`（MIT）＋ `kotlin-kana-kanji-converter` 既存辞書（CC BY-SA 4.0 / Apache-2.0 / 各種 OSS — 詳細は `THIRD-PARTY-NOTICES.md` を参照）
- [x] `kotlin-kana-kanji-converter` ソース改変 0 行

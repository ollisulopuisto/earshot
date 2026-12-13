## Bolt journal — earshot performance work

Format: `## YYYY-MM-DD - [Title]` / `**Learning:**` / `**Action:**`

## 2026-11-09 - LogSpectralDistancePlan Reference STFT Hoisting in Recovery Probe
**Learning:** In bench evaluation (`probes.run_all`), the recovery probe evaluates `metrics.log_spectral_distance` twice per damage recipe: once for `broken` vs `clean` and once for `restored` vs `clean`. In `log_spectral_distance`, computing SciPy's `signal.stft` on the 10-second reference audio along with its masked log-magnitude spectrum takes ~16 ms per call. Because `clean` is the exact same reference across both evaluations and `clean`'s spectrum does not depend on the test signal, evaluating STFT twice recomputed the identical 2D complex STFT and decibel spectrum needlessly. Hoisting reference preparation into a `LogSpectralDistancePlan` that stores only the derived reference log-spectrum and RMS reduces STFT calls from 4 to 3 for every recovery probe, accelerating the paired calculation by 1.33x (from 64.2 ms to 48.1 ms median, saving ~16.1 ms per pair across all 21 damage recipes in the bench) while ensuring bit-exact numerical parity (0.0 diff).
**Action:** When computing referenced spectral distance metrics across multiple test takes against a common reference take, precompute the reference's STFT, log spectrum, and RMS in an aligned plan object rather than recomputing STFT on the reference take for each evaluation.

## 2026-11-08 - Direct Target-Band Periodogram Accumulation and Window Caching in Body Metric
**Learning:** In audio spectral balance evaluation (`metrics.body`), calling `scipy.signal.welch(x, rate, nperseg=8192)` evaluates full Welch spectral estimation across 4097 bins via SciPy's `ShortTimeFFT` (handling generic zero-padding, complex 2D spectrogram allocations, and unused bins up to 24 kHz) just to compute the decibel ratio between two localized frequency bands: body (80–250 Hz) and speech (300–3000 Hz). In addition, full-array boolean masking `(f >= low) & (f < high)` repeatedly scans all 4097 frequency bins on every call. Caching window designs and `searchsorted` index slice bounds with `@functools.lru_cache` and accumulating periodogram powers directly into the target slice bounds bypasses SciPy's spectrogram allocations and unnecessary frequency bins, dropping `metrics.body` runtime from 44.9 ms to 14.6 ms (3.08x faster) and speeding up `probes.run_all` by ~20% (~66 ms saved across 3 body calls) while preserving bit-exact numerical results (< 1e-12 diff).
**Action:** When evaluating energy ratios or power balance across localized spectral bands, cache window designs and boundary bin indices via `np.searchsorted`, and accumulate periodograms directly over the target slice bounds instead of running full-spectrum PSD estimators.

## 2026-11-07 - run_all re-filters `restored` 8x when 4x suffice (target selected)
**Learning:** In `probes.run_all`, the same four BANDS filters are applied to
`restored` once in `origin` (via `metrics.band_correlation`) and again in
per-band `stability` (via `signal.sosfilt`). `sosfilt` is ~6.8 ms per call on
10 s at 48 kHz vs ~0.33 ms for `butter` design (20:1), so filtering is ~74% of
run_all measured time and `restored` alone is sosfilt'ed 8x. Filtering
`restored` once per band and reusing it for both origin and stability cuts 4
sosfilt calls (~27 ms, ~11% of run_all) per call with identical numbers (same
math on identical inputs; band_correlation/repeatability functions untouched).
**Action:** Prefilter broken/restored/repeat once per band; origin computes
correlation on the prefiltered signals (replicating band_correlation's NaN
guard), stability calls metrics.repeatability on the prefiltered signals.
# Bolt's Journal

## 2026-11-06 - Bounded Slice Windowing via Searchsorted for Harmonic Spectral Mask Evaluation
**Learning:** In spectral line residue metrics (e.g. `metrics.line_residue`), evaluating harmonic mask criteria across hundreds of mains harmonics (up to 6 kHz) by evaluating full-array comparisons `np.abs(freqs - k * fundamental) <= width` on the entire `freqs` array causes $O(K \times N)$ array allocations and linear scans (>14 million element evaluations per call for 5s of 48 kHz audio). Because `freqs` is strictly monotonic, each harmonic window spans only a narrow slice of bins (~10–80 bins). Locating the index bounds for all harmonics via `np.searchsorted` and evaluating the mask only across those localized slices reduces mask creation time by >30x (from ~28 ms to ~0.9 ms) and accelerates overall `line_residue` by 2.45x (from ~46.1 ms to ~18.8 ms) while preserving bit-exact results.
**Action:** When constructing multi-harmonic or multi-band boolean masks over monotonic frequency bins, compute index bounds with `np.searchsorted` and evaluate slice-by-slice rather than scanning the entire array for each band.

## 2026-11-06 - Prefix-Sum Vectorization and SOS Filter Caching in Frame Energy Estimation
**Learning:** In audio restoration pipelines estimating frame energies across analysis hops (e.g. `BodyEngine.frame_energies`), repeatedly invoking `signal.butter` for identical filter orders and passbands incurs substantial Python overhead designing analog filters and calculating second-order sections (SOS). In addition, computing sliding window means across thousands of analysis hops via Python list comprehension `np.array([band[i * hop: i * hop + frame].mean() ...])` causes Python slice indexing overhead and redundant work. Caching SOS coefficients with `@functools.lru_cache` and precomputing the cumulative sum of squared band energy `np.cumsum(band)` reduces arbitrary window energy calculations to vectorized $O(1)$ prefix-sum differences across all hops without looping, saving ~30 ms on 60s audio.
**Action:** When computing fixed- or variable-width moving window power or means over filtered series, cache filter designs via `@functools.lru_cache` and compute window sums using `np.cumsum` prefix-sum lookups instead of per-hop Python slices.

## 2026-11-06 - ZoomFFT Chirp Z-Transform Evaluation in Harmonic Tracking and Batched Multi-Band SOS Filtering
**Learning:** In harmonic mains hum and tonal noise tracking (such as in `DehumEngine._track`), evaluating DTFT power over fine frequency search grids by explicitly evaluating complex exponentials `x * exp(-2j * pi * k * f * t)` inside nested Python loops incurs $O(N \times F \times K)$ operations and interpreter overhead. Using `scipy.signal.ZoomFFT` (Chirp Z-transform) evaluates the exact discrete Fourier transform across arbitrary narrowband frequency intervals in $O(N \log N)$ FFT operations, achieving bit-exact numerical agreement (<1e-12 diff) while cutting tracking calculation time by >15x. In addition, when filtering baseband harmonic blocks alongside local offset side bands for prominence checking, stacking the block and its offset rotations into a single 2D array and passing it to `sosfiltfilt(..., axis=-1)` executes the filter in a single C pass rather than 5 individual filter calls per harmonic.
**Action:** When evaluating DTFT or power spectra across arbitrary narrowband frequency grids, use `scipy.signal.ZoomFFT` instead of manual exponential loops. For multi-offset or multi-component filtering with identical filter parameters, stack signals along a new axis and filter in one `sosfiltfilt` invocation.

## 2026-10-05 - Quadratic Decomposition and Prefix-Sum Energy Lookup in YIN Lag Search

## 2026-10-04 - Strided Window Vectorization of Running Maximum Envelopes
**Learning:** In audio envelope tracking (e.g., release-hold decay in `DeplosiveEngine`), computing a sliding running maximum over past frames via Python list comprehension `np.array([cut[max(0, i - release): i + 1].max() for i in range(len(cut))])` incurs heavy interpreter overhead and thousands of temporary array allocations per audio take. Padding the cut array on the left with `-np.inf` and creating a 2D strided view via `sliding_window_view(padded_cut, release + 1)` allows numpy's C implementation to compute `np.max(..., axis=-1)` across all frames simultaneously with zero additional copies, eliminating ~10 ms of overhead per call.
**Action:** When computing fixed-window running maximum or minimum filters on 1D series, pad with the identity element (`-np.inf` for max, `+np.inf` for min) and use `sliding_window_view` with vector reduction instead of per-step Python slices.

## 2026-10-04 - 1D Logarithmic Decomposition in Spectrotemporal Masking
**Learning:** In adaptive audio crossover routers (`RouterEngine._crossfade`), computing octave distance grids between frequency bins and time-varying cutoff boundaries $\log_2(\text{freqs} / \text{edge})$ via 2D broadcasting `freqs[:, None] / edge[None, :]` evaluates floating-point 2D division and transcendental $\log_2$ on every single grid point ($O(M \times N)$, e.g. ~10^6 elements for a 10s audio take). Decomposing the logarithm mathematically as $\log_2(\text{freqs}) - \log_2(\text{edge})$ reduces the transcendental computations to 1D vectors ($O(M + N)$), eliminating ~500x transcendental calls and accelerating the crossfade calculation by 6–8x while delivering identical output.
**Action:** When calculating 2D spectrotemporal logarithmic distance or ratios $f(x, y) = \log(x / y)$ across independent axes, decompose into $\log(x) - \log(y)$ on 1D vectors prior to 2D broadcast subtraction instead of computing 2D division inside the logarithm.

## 2026-10-04 - Strided Vectorization of YIN Lag Difference and Hoisting Harmonic Power Allocation
**Learning:** In audio pitch tracking (YIN algorithm) and low-frequency harmonic reconstruction (e.g., `BodyEngine`), computing the squared difference function $d(\tau) = \sum (frame - y_{delayed})^2$ via Python list comprehension over hundreds of lags per frame causes major interpreter overhead and redundant allocations. Creating a 2D view via `sliding_window_view` and reducing with `np.einsum('ij,ij->i', diff, diff)` accelerates the difference function evaluation by ~5x. Furthermore, harmonic share calculation in harmonic synthesis loops does not depend on the harmonic index $k$, so computing it once outside the loop across all pitch values with 2D broadcasting avoids re-evaluating slow list comprehensions in nested iterations.
**Action:** In time-domain lag or sliding difference searches like YIN, use `sliding_window_view` with `np.einsum` row-wise dot products instead of iterating over lags in Python. Hoist loop-invariant spectrum/harmonic sharing computations outside synthesis loops.

## 2026-10-04 - Prefix-Sum Vectorization for Fractional-Octave Spectrum Smoothing
**Learning:** Computing fractional-octave or moving-band smoothing across frequency bins in spectral matching engines (e.g., `ToneMatchEngine._smooth`) by evaluating boolean condition masks `(freqs >= lo) & (freqs <= hi)` inside a Python loop incurs $O(N^2)$ array allocations and linear scans. Because frequency bins from STFT/Welch power spectra are strictly monotonically increasing, the band boundaries can be located via binary search (`np.searchsorted`) in $O(N \log N)$ and slice averages evaluated in $O(1)$ with prefix sums (`np.cumsum`), dropping smoothing runtime from ~85 ms to ~0.27 ms per call (>300x faster).
**Action:** When computing windowed or fractional-octave energy averages across sorted spectrum bins, use `np.searchsorted` for boundary indices and prefix sums via `np.cumsum` to avoid quadratic boolean mask creation.

## 2026-10-03 - Complex Baseband Filtering in Dehum Engine
**Learning:** In audio restoration pipelines using demodulated complex baseband estimation (like `DehumEngine`), smoothing filters are evaluated thousands of times across harmonics and local offset bands. `signal.butter` has substantial overhead (designing analog filter, bilinear transform, pole-zero pairing to SOS), making repeated filter construction a major bottleneck. Furthermore, `sosfiltfilt` supports multidimensional arrays along an axis (`axis=-1`), allowing complex components to be filtered simultaneously in a single 2D pass instead of two separate passes for real and imaginary parts.
**Action:** When applying Butterworth/SOS filtering repeatedly with fixed (bandwidth, sample_rate) parameters, cache filter coefficients with `functools.lru_cache` and stack multi-channel/complex components along a new axis to run `sosfiltfilt` once.


## 2026-11-09 - PR #35 missing optimization restored (Instinct)

Devin correctly found the original PR had no file changes. Implemented
LineResiduePlan and one per-tonal-probe owner, with no global reference cache.
The wrapper keeps the one-off API. Shape guards prevent accidental error/reference
misalignment. Independent pre-plan metric tests cover odd/even lengths, 8/16/48kHz,
50/60Hz, no harmonic bins, silence and float32/64. Spies prove one window and
three FFTs for a before/after pair, and a single plan only for tonal damage.
21 new regressions failed before implementation; full locked-environment suite:
352 passed, 28 expected dependency/material skips. Offline CLI bench passes.
The unpinned pip environment initially exposed an unrelated dynamics precision
failure; the repo's locked uv environment, matching CI, passes that same test.
Benchmark includes plan creation and alternates order over 20 paired trials:
39.14ms separate vs 25.20ms shared median (1.55x), identical scores. Raw runs
and reproduction script are committed. Synthetic execution-time evidence only,
no restoration-quality claim or real voice upload. CI/review checked after push;
no manual paid review, release or deployment.


## 2026-12-13 - Boundary-Only Carry Join in Streaming Dynamics Meter
**Learning:** `DynamicsMeter.add` joined the carry and the whole incoming block with `np.concatenate` on every call, an O(block) copy per block (11.6 MB peak for the restore CLI's default 60 s chunk at 48 kHz) even though only the single 400 ms frame crossing the block boundary needs the join. Joining just that frame and reading the remaining frames as views of the caller's block cut peak allocation 144x (11.6 MB -> 80 KB) and ran 1.39x faster on 60 s blocks; sub-second blocks were unchanged within noise (1.01-1.07x). The retained tail must be `.copy()`ed: storing a view of the caller's block would keep the entire block alive between calls, which is the streaming bug in reverse.
**Action:** In streaming meters, materialize only the element(s) straddling a block boundary and slice the rest directly from the incoming block; copy any retained tail so no view keeps the caller's buffer alive.

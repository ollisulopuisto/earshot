# earshot

**Measure first, then restore.** A bench for speech restoration, aimed at one
job: making podcast voices sound like people again.

Restoration models are chosen by demo, and demos are chosen to flatter. This
repo exists because a plug-in that rescues a phone call spectacularly may also,
on a recording that needed almost nothing, quietly replace a speaker's voice
with its idea of a voice — and no listening test on a demo file will tell you
that. A correlation per band will, in one number.

## The goal, stated narrowly

Podcast production. Human speech, two source classes:

- **Local microphones.** Decent gear, a real room. There is little to restore;
  the wins are a lower noise floor and whatever "character" means, and the risk
  is an engine doing damage in the name of help.
- **Remote guests.** VoIP: band-limited, codec-mangled, clipped, auto-gained,
  dropping packets. Here there is a great deal to restore, and it is the case
  every restoration model advertises.

Not music. Not field recordings. Not general audio. The narrowness is the
point — it lets the bench use degradations that actually happen to podcasts
and metrics that mean something for voices.

## How it works

Real damaged recordings have no clean counterpart, so there is nothing to
measure recovery against. The bench takes material that is already good,
**breaks it in known ways**, restores it, and measures the distance back to
where it started.

```
clean speech ──▶ degrade ──▶ engine ──▶ metrics ──▶ table
     │                                     ▲
     └─────────────── reference ───────────┘
```

Six probes, each of which has changed a decision at least once:

| probe | question |
|---|---|
| `recovery` | Did it get the missing band back? (needs the clean reference) |
| `origin` | Per band: is the output still the input, or something new? |
| `cleanup` | Did the noise floor drop *without* the speech dropping with it? |
| `preservation` | What happens to sound that is not a voice? |
| `stability` | Same input twice, how close — per band? |
| `throughput` | How much faster than realtime, on how many cores? |

`origin` is the one that does not exist elsewhere. A spectral mask leaves the
waveform's phase intact and correlates near 1. A vocoder that resynthesises a
band correlates near 0 even when it sounds superb. Neither is wrong — but an
engine scoring 0.1 in a band that was undamaged has replaced something you did
not ask it to replace.

It answers only where there is a band to ask about. Cut speech at 14 kHz and
the 14–20 kHz filter still delivers the skirt of what lies below, 7–14 per
cent of it from inside the band against 65–81 per cent on untouched speech
(eight EARS excerpts, `results/2026-12-20-origin-band-guard.json`). When
neither the engine's input nor its output holds a band, `origin` prints a
dash instead of the +1.00 it used to.

## Quickstart

```bash
uv pip install -e ".[dev]"

# On an Apple Mac: the hum search and the noise check on the GPU, about a quarter of the
# processor work. Another 177 MB; EARSHOT_DEVICE=cpu does without it.
uv pip install -e ".[mlx]"

# Works with nothing installed: synthetic material, the passthrough control
earshot bench

# Your own voice, your own damage, and audio you can listen to
earshot bench --input take.wav --start 300 --seconds 30 \
              --damage narrowband-voip \
              --engine passthrough \
              --engine 'vst3:/Library/Audio/Plug-Ins/VST3/Thing.vst3?mix=100' \
              --out out/ --write

earshot damages     # what the recipes are
earshot scoreboard  # one table across everything measured so far
```

Point `--input` at a **directory** and it samples excerpts across it,
avoiding silence, spreading them over the recordings, and reporting the
spread as well as the mean. One excerpt of one voice is an anecdote:

```bash
earshot bench --input material/local --seconds 10 --excerpts 8 --out out/
```

`--out DIR` writes `report.md` and `results.json` side by side; `--json`
prints the machine-readable form to stdout. Results record the earshot
version and the machine, because `throughput` means nothing without the
latter and a probe changing its definition is the obvious way for two
numbers to stop being comparable without anyone noticing.

`passthrough` is always worth including. A metric that scores "do nothing" as
an improvement is measuring itself.

## Adding an engine

One method, three rules:

```python
from earshot.engines import Loaded, register

class MyEngine:
    name = "mine"
    def process(self, audio, rate):   # mono float32 in, mono float32 out
        return restore(audio, rate)

@register("mine")
def _load(argument):
    return Loaded(MyEngine())
```

1. **Same number of samples out as in.** The bench compares sample against
   sample; an engine that trims its own latency reports as damage everything
   it shifted.
2. **Aligned to the input.** If it has latency, it compensates it. Processing
   here is offline — there is no excuse.
3. **One channel in, one channel out.** Restoration is per microphone.

Violations raise `EngineError` and are reported, never swallowed.

And one line in your test, which checks all three plus the cases that have
actually broken engines — silence, lengths that are not a whole number of
frames, a DC offset, and state leaking from one call into the next:

```python
from earshot.testing import assert_engine_contract

def test_my_engine_keeps_the_contract():
    assert_engine_contract(MyEngine())
```

It passes a real stochastic commercial plug-in, so being non-deterministic is
not a failure. Carrying the previous file's tail into this one is.

## Reference numbers

The probes are calibrated against a commercial plug-in on real podcast
material — see [`docs/dxrevive.md`](docs/dxrevive.md) for the full
characterisation, including what its architecture turns out to be and where
its limits are. In short, on a good local microphone it buys about **6 dB of
noise floor** with the speech level untouched, recovers **1.5 dB of
log-spectral distance** in a band removed at 4 kHz, preserves phase below
12 kHz while inventing everything above 14 kHz, and **deletes non-speech
entirely** (−57 to −67 dB). Those are the numbers an open replacement has to
beat. Deleting non-speech was first counted against it; for podcast
production it is what the owner wants (2026-10-03), and the `preservation`
probe now scores removal as better.

The bench also found something no review reports: **its bandwidth extension is
stochastic.** Below 1 kHz it repeats to +74 dB; in the bands it invents, two
runs of the same input differ by *more than the signal itself*. Deterministic
where it filters, a dice roll where it generates.

## Read the metrics before trusting them

They disagree with each other, on purpose. Measured on real podcast
material — six excerpts, two speakers, dxRevive at `mix=100`:

| damage | `recovery/gained` | PESQ | STOI |
|---|---|---|---|
| clean | −3.45 dB | −1.89 | −0.07 |
| hiss | **+8.65 dB** | **+0.75** | −0.04 |
| narrowband-voip | **+2.84 dB** | **−0.83** | +0.03 |

On noise everything agrees. On band-limiting **PESQ says the opposite of
everything else** — because the engine invents the missing band, and PESQ
scores invention as distortion. Every candidate model's paper leads with
PESQ, so selecting by it picks the least generative model, which for a
remote guest on a telephone codec is exactly the wrong one.

[`docs/metrics.md`](docs/metrics.md) has the argument and the numbers.

**And `recovery/gained` has the same problem one level down.** It is a
log-spectral distance, and the 2026 survey of audio super-resolution
([arXiv:2605.16681](https://arxiv.org/abs/2605.16681)) states the weakness
plainly: LSD "often fails to account for the quality of reconstructed signals
that are perceptually authentic but not mathematically identical to the
reference spectra", and for bandwidth extension in particular, sample-level
agreement between generated high frequencies and the reference is not
required for perceptual fidelity.

So the headline column of this bench is biased against precisely the class of
engine it exists to evaluate. A generative model that invents a plausible top
end is charged for every decibel by which its invention differs from the
original, whether or not anyone could hear the difference. That is not a
reason to drop the number — it is the only reference-based recovery measure
here — but it is a reason never to read it alone, and it is why `origin` sits
beside it. The survey's own recommendation is to pair LSD with a listening
score, which is what `out/kuuntelu/` is for and why nothing here claims a
quality result on numbers alone.

Two things that survey does *not* cover are worth knowing, because they are
where this bench is on its own. It does not discuss generative models
altering speaker identity while scoring well — which is what `origin` was
built to catch — and it evaluates on inputs "typically obtained by applying a
low-pass filter", not on real degradation. Measured here, real remote podcast
audio is 8 to 58 per cent exact digital silence and lossily encoded before it
ever reaches a bandwidth extender. A model selected on lowpass-only
benchmarks has not been tested on what actually arrives.

## Candidates being evaluated

| engine | approach | licence | status |
|---|---|---|---|
| [LavaSR](https://github.com/ysharma3501/LavaSR) | Vocos, bandwidth extension + denoise, 56 MB | Apache-2.0 | **measured** — see below |
| [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) | denoise only, native 48 kHz | MIT/Apache-2.0 | **measured** |
| [DPDFNet](https://github.com/ceva-ip/DPDFNet) | denoise only, native 48 kHz, ONNX | Apache-2.0 | **measured** on EARS (`dpdfnet`, `dpdfnet-small`); `route` detects noise with it |
| `voicetone` | broad tone correction towards an average voice | Apache-2.0 (this repo); target from VCTK 0.92, CC BY 4.0 | **measured** on held-out VCTK speakers; preferred by ear after `dpdfnet`, with `deresonate` |
| `deresonate` | narrow resonances turned down while they stick out | Apache-2.0 (this repo) | **measured** on EARS with added peaks; preferred by ear after `dpdfnet` |
| `keepvoice` | wraps an engine and puts back short sounds it left out, if the recording had them; `route:keep=all` puts back noises too, `keep=none` nothing | Apache-2.0 (this repo) | **measured** on a 56-minute call: with `sidon:cpp` in `route`, lost sounds 6 -> 1, nothing made up added |
| [RE-USE](https://huggingface.co/nvidia/RE-USE) | one model for noise, rooms, clipping and dropouts that corrects the recording instead of speaking it again, 9.6M parameters | weights OpenMDW-1.1 (NemotronLabs release; the first one is non-commercial); run by [audio.cpp](https://github.com/0xShug0/audio.cpp), Apache-2.0 | **measured** on EARS (`reuse`, `reuse:laughter`), `results/2026-12-24-reuse-ears.json`; `route` uses `reuse:laughter` on Apple Macs, by the owner's blind picks. About 2.5 times faster than real time on an M1 Max. `reuse` can delete laughter, `reuse:laughter` keeps most of it |
| [Sidon](https://arxiv.org/html/2509.17052v1) | w2v-BERT + HiFi-GAN resynthesis, 250M params | CC BY 4.0 paper; MIT code and weights | **wired** (`sidon`; `sidon:cpp` runs the same weights through audio.cpp, no torch); `route` uses it for a missing band |
| [Resemble Enhance](https://github.com/resemble-ai/resemble-enhance) | denoiser + enhancer | MIT | queued |
| `fillgaps:hidden`, `declip:hidden` | the same two repairs for damage an MP3 has blurred, no model | Apache-2.0 (this repo) | **measured** on EARS, `results/2026-12-23-hidden-damage-ears.json`; not heard |
| `fillgaps:long` | losses of 80 to 250 ms, by the same prediction | Apache-2.0 (this repo) | **measured** on EARS and 16 private tracks, `results/2026-12-23-long-gaps-ears.json`; not heard |
| `desaturate` | soft analog overdrive (preamp, tube), by finding the curve that bent the wave and turning it around, no model | Apache-2.0 (this repo) | **measured** on EARS and 16 private tracks, `results/2026-12-23-overdrive-ears.json`; not heard |
| `dehum`, `deplosive`, `declip`, `fillgaps`, `declick`, `late`, `keepzero` | deterministic repairs, no model | Apache-2.0 (this repo) | **measured** on EARS; see *Repairs that need no model* |
| [ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio) | speech super-resolution to 48 kHz, numpy in/out | Apache-2.0 | queued, with a caveat |
| [UniPASE](https://github.com/xiaobin-rong/unipase) | WavLM-based resynthesis: denoise, bandwidth extension and packet loss concealment in one model, through 48 kHz | MIT code, Apache-2.0 weights | **wired** (`unipase`, `unipase:noplc`), inference vendored; in the `bwe` listening set, not yet benched. Speaks digital silence at −32.8 dBFS, so `keepzero:unipase` for gated audio |
| [UniverSR](https://github.com/woongzip1/UniverSR) | flow matching in the complex STFT domain, no vocoder; 8/12/16/24 → 48 kHz, speech-only checkpoint | MIT code, CC BY 4.0 weights | **wired** (`universr`, or `universr:16` for a fixed band); in the `bwe` listening set, not yet benched. About 12 min per 8 s on an M1 Max CPU |
| [NovaSR](https://github.com/ysharma3501/NovaSR) | 52 KB upsampler, 16 kHz in only | Apache-2.0 | **wired** (`novasr`); in the `bwe` listening set, not yet benched. Its author calls it superseded by LavaSR |
| [AudioSR](https://github.com/haoheliu/versatile_audio_super_resolution) | latent diffusion, any → 48 kHz, 6.2 GB speech checkpoint | MIT code; speech weights' licence unstated | **wired** (`audiosr`), in its own Python; in the `bwe-ears` set via Colab, not yet benched |
| [SAM-Audio](https://github.com/facebookresearch/sam-audio) | prompted source separation (text, time span, video); generates and reranks candidates | SAM License (custom); weights gated on Hugging Face | parked: separation, not repair; needs CUDA and a bleed/crosstalk degradation to measure against |

ClearerVoice-Studio is the closest fit on paper — Apache-2.0, outputs 48 kHz,
and takes and returns a numpy array, which is the interface an engine here
needs. The caveat is measured rather than theoretical: it states an input
requirement of **at least 16 kHz effective sampling rate**, and the one
genuine call in this project's material has an effective ceiling of 7.5 kHz.
The material that most needs bandwidth extension may be below what the model
accepts. Worth wiring up and measuring; not worth assuming.

## First head-to-head

Four excerpts, two speakers, real podcast material. `gained` is recovery
against the untouched original; `origin` is how much of the output is still
the input in that band.

| | dxRevive | LavaSR | what it means |
|---|---|---|---|
| VoIP recovery | **+3.82 dB** | +3.09 dB | dxRevive still ahead, but not by much |
| speech band 1–4 kHz | +0.66 | **+1.00** | LavaSR leaves the speaker's own waveform alone; dxRevive rewrites it |
| clean material | **−3.36 dB** | −5.87 dB | LavaSR does more harm when nothing needed fixing |
| denoising (hiss) | **+9.71 dB** | +6.93 dB | LavaSR is not a denoiser, and does not claim to be |
| non-speech, 0.5–2 kHz | +56.85 dB | **−0.01 dB** | dxRevive deletes it; LavaSR leaves it |
| speed | 7× realtime | **77×** | *superseded — see Corrections* |

The `speed` row is the only one here measured with a probe since found to be
wrong; every other number in this table came from `narrowband-voip`, whose
recipe has not changed. See *Corrections*.

Two findings worth stating plainly. **LavaSR preserves the speech band
completely** — its `origin` of +1.00 through 1–4 kHz is not an approximation,
it is the untouched input, because the model's output is crossfaded in above
4 kHz and below that your waveform survives. And **it does not destroy
non-speech**: a sweep loses 0.01 dB where dxRevive removes 57. For a
recording with a room in it, that is a different tool, not a slightly
different score.

Its `denoise` option is currently harmful on this material — floor −36.9 dB
and *speech* −5.1 dB, recovering nothing. Left off by default and not
recommended until someone works out why.

The shape this suggests is a chain: denoise with something built for it, then
extend the band with LavaSR. That is [issue #5](https://github.com/ollisulopuisto/earshot/issues/5).

## Invent where there is nothing: the router

The awkward fork in this project was that a telephone-band guest has nothing
left to filter, so only invention helps — while a good local microphone has
everything, so invention means replacing a voice that was fine. `router:`
refuses to choose. It finds the frequency above which the input holds nothing
and crossfades to the engine there, so the same setting does both and the
material decides.

Four excerpts of real podcast, two speakers:

| | clean | narrowband VoIP | Opus 16k | non-speech |
|---|---|---|---|---|
| dxRevive | −3.78 dB | **+2.58 dB** | −0.94 dB | +11.19 dB |
| lavasr, always on | −5.27 dB | +2.01 dB | −1.42 dB | +1.38 dB |
| **router(lavasr)** | **−0.23 dB** | +0.73 dB | **+0.00 dB** | **+0.00 dB** |

It trades **1.3 dB of recovery for 5 dB less harm**, and on material that
needs nothing it does nothing at all — `origin` stays at +1.00 through every
band it can measure. Whether that trade is right depends on how much of your
material is already good, which is a question about your archive rather than
about the engine.

Its threshold is measured, not chosen. On real microphones, relative to the
300–3000 Hz band, clean material sits at −16 dB at 6 kHz while the same
material through a telephone codec sits at −49 — a 33 dB gap, and the
threshold sits inside it. The first value tried was 60 dB, on the theory that
a codec leaves a cliff. It does not: clipping generates harmonics that refill
the top, and real Opus measures −34 dB at 6 kHz where an ideal brickwall
would be at −114.

That same measurement validates the bench: our synthetic `narrowband-voip`
lands at −34.1 dB at 6 kHz against real Opus at −34.4.

## The denoiser, and why it needs a leash

> **The `room` column below is superseded.** Every number in it was measured
> with a `reverb()` that also applied −28.1 dB of level, so the engine was
> working on a signal twenty times quieter and its own output floor looked
> enormous beside it. The recipe is fixed and the column has been
> re-measured; the new numbers follow the table. The `hiss`, `clean` and
> `narrowband VoIP` columns are unaffected. See *Corrections*.

DeepFilterNet is the best denoiser the bench has measured — and unbounded it
is disqualifying.

| | hiss | room | narrowband VoIP | clean |
|---|---|---|---|---|
| DFN, unbounded | **+13.88 dB**, PESQ **+1.96** | speech **−60.5 dB** | PESQ −1.00 | −2.23 dB |
| DFN @ 20 dB | +12.88 dB | speech −19.9 dB | PESQ −0.04 | −1.88 dB |
| **DFN @ 12 dB** | +8.75 dB | speech −12.0 dB, `origin` **+1.00** | PESQ **+0.16** | **−1.46 dB** |

On noise it beats the commercial plug-in at the commercial plug-in's own job:
PESQ +1.96 against dxRevive's +1.01, while preserving the speech band far
better — `origin` +0.97 against +0.80. A dedicated denoiser doing less damage
than a general restorer.

On *reverberant* speech it appeared to decide the signal is noise and remove
it: 60 dB of speech gone, which is what `deepfilternet:12` exists to prevent.
That measurement is no longer trustworthy — see the note above — and the
leash may be calibrated against an artefact rather than against the engine.

**Re-measured with the corrected recipe: the 60 dB was the artefact.** Six
10 s excerpts of three EARS studio speakers (not podcast material;
`docs/handover.md` says where it came from),
`results/2026-09-22-room-remeasure-ears.json`:

| `room`, corrected | gained | speech | floor | `origin` mid |
|---|---|---|---|---|
| DFN, unbounded | +0.27 ±0.90 dB | −5.00 dB | −18.91 dB | +0.74 |
| **DFN @ 20 dB** | **+0.81 ±0.31 dB** | −4.45 dB | −11.51 dB | +0.85 |
| DFN @ 12 dB | +0.71 ±0.21 dB | −3.63 dB | −7.35 dB | +0.93 |
| LavaSR | +0.02 dB | +0.01 dB | −0.02 dB | +0.99 |

Unbounded, it takes 5 dB of the voice with the tail rather than sixty, and
it is also the only setting that made one speaker worse (p002, −0.82 dB). The
leash is still worth having, but for a milder reason than the one it was
introduced for: the bound moves what DFN removes from the voice by about a
decibel and what it removes from the tail by eleven. On this material the
20 dB bound recovers the most. Nothing here does real dereverberation: the
best result is under a decibel of LSD.

On `clean` the same run puts the leash's cost at −0.73 dB (12), −0.97 (20)
and −1.17 (unbounded), and on `hiss` the unbounded engine recovers +9.42 dB
with PESQ +1.70, the 20 dB bound +9.34 dB. So on hiss the 20 dB bound gives up
next to nothing against the unbounded engine and costs less on clean
material.

## What the material actually is

Every recipe here was a guess about what remote podcast audio suffers from,
and none of it had been checked against a real recording. Sixteen files were
measured — three provenances, 224 minutes — and most of the guesses were
wrong.

Three classes came out of it, not the two anyone expected:

| | ceiling | stopband | what it is |
|---|---|---|---|
| studio tracks | 24 kHz | none | genuinely full-band, the only usable ground truth |
| platform uploads | 14.0–15.6 kHz | flat, 0.3–4.0 dB ripple | **lossily encoded**, not raw microphone |
| one real call | 7.5 kHz | flat, 1.8 dB ripple | a genuine codec-limited stream |

**A `.wav` extension is not proof of PCM provenance.** A remote-recording
platform's "local upload" arrives as a WAV container holding audio that was
already encoded in the browser: measured cutoffs of 14.85 and 14.95 kHz, with
a stopband ripple of 0.3 dB that no microphone or room produces. On one
session the MP3 *backup* cut higher, at 15.60 kHz, than the WAV it was a
backup for.

**The defining defect is not added noise. It is that the silence is exact
digital zero.** Studio tracks hold no run of eight zero samples in 224
minutes. Every platform file is 8.0 to 57.8 per cent exact zero — one holds
482,449 separate runs in twelve minutes — and the genuine call is 57.8 per
cent zero with single gaps reaching 21 seconds. Every VoIP recipe here *added*
noise; the platform *removes* the room tone, taking the floor to −240 dB.
That matters because a denoiser estimates its noise from the pauses, and a
gate leaves none to estimate from.

Two other guesses measured wrong. Packet loss inside speech is 0.0 to 0.3 per
cent, including in the real call — these are endpoint recordings, not captured
lossy streams — against `dropout` scattering holes uniformly at 20 a minute.
(Found 2026-12-23: `dropout` never made holes, only a 2 ms dip at each end of
one, so `narrowband-voip` has no packet loss in it. It is unchanged, to keep
its stored results comparable; `packet-loss` is a recipe that loses packets.)
And clipping is single-digit parts per million against `narrowband-voip`
clipping at −8 dB of headroom.

`platform-upload` is the recipe built from those measurements: the gate, the
15 kHz ceiling, and nothing else. It found something on its first run —
**LavaSR adds 34.54 dB to the noise floor on it**, worse than a live room,
because the gate leaves hard edges into digital silence and a generative
engine invents into them. `hiss` is now the only damage where LavaSR wins.

## Two things that did not work

**Chaining two restorers made things worse.** `dxRevive → lavasr` scored
−6.12 dB on clean against dxRevive's −3.78, and lost on every other damage
too. dxRevive already outputs full band, so LavaSR finds nothing missing and
replaces the top regardless — `origin` in 6–12 kHz falls to −0.02. Two
generative stages stacked means the second overwrites the first with its own
guess. Routing the second stage fixes it: `chain:dxRevive+router:lavasr`
scores identically to dxRevive alone, because the router correctly declines
to act on a signal that is already full-band.

**Nothing helps real Opus at 16 kbit/s.** Both engines score negative there.
Opus at that rate is wideband, so there is no missing band to restore — only
quantisation noise — and both engines rewrite a top that was already present.
Bandwidth extension is the answer to band limiting, not to codecs in general,
and the recipe name was misleading us.

## Repairs that need no model

(2026-12-23: the `dehum:50` rows below are the first version, now
`dehum:50@1`. `dehum` has since been rebuilt and removes 19.7 dB where that one
removes 2.8, over ten kinds of added hum on EARS; see `results/2026-12-23-dehum-locked-ears.json`.)

A planning spec for this project asked for deterministic repairs of hum,
plosives and sparse clipping before any generative model. They are here as
engines, each with a recipe to test it. None of those damages has been found
in this project's own archive yet, so the recipes are textbook models rather
than measured ones, and every number below is from EARS studio speech
(`results/2026-09-22-repairs-ears.json`, six 10 s excerpts, three speakers):

| `gained`, dB | clean | hum | buzz | plosive | clipped |
|---|---|---|---|---|---|
| `dehum:50` | **±0.00** | +0.01 | ±0.00 | ±0.00 | ±0.00 |
| `deplosive` | −0.10 | ±0.00 | −0.01 | **+0.16** | −0.01 |
| `highpass:80` | −0.80 | −0.48 | −0.50 | −0.52 | −0.48 |
| `declip` | **±0.00** | ±0.00 | ±0.00 | ±0.00 | **+0.63** |
| `deepfilternet:12` | −0.73 | −0.06 | **+1.09** | −0.54 | −0.18 |

- **Nothing leaves clean material entirely alone except `dehum` and
  `declip`**, which return it bit for bit because they find nothing to do.
  `deplosive` costs a tenth of a decibel, the global high-pass eight times
  that. For a podcast whose microphones are mostly good, that row is the
  one that decides.
- **`deplosive` beats the high-pass it was built to beat**, +0.16 against
  −0.52, and the high-pass loses on every recipe, including the one it is
  usually prescribed for.
- **`declip` recovers +0.63 dB** on 6 dB of hard clipping, touching only the
  plateaus.
- **The hum column says almost nothing, and that is the metric's fault.**
  Hum lives in a few narrow bins, which a log-spectral distance averaged over
  the whole band barely sees. So there is now a `tonal` probe, run only on
  recipes that add hum: the error left at the mains harmonics, relative to
  the speech (`results/2026-09-22-hum-tonal-ears.json`):

  | `tonal/removed`, dB | hum | buzz |
  |---|---|---|
  | `dehum:50` | +6.57 ±1.43 | +1.78 ±0.18 |
  | `dehum:50@2` | +6.80 ±0.99 | +1.83 ±0.05 |
  | `deepfilternet:12` | +3.10 ±1.69 | +1.79 ±1.10 |
  | `chain:dehum:50+deepfilternet:12` | **+7.19 ±1.53** | **+3.08 ±1.45** |

  On hum, the subtraction removes twice what the denoiser does and costs
  the speech nothing (−0.01 dB against DFN's −0.64). Only one to three of
  the recipe's six harmonics clear the detector on a voice; loosening the
  threshold was swept and found only voice harmonics, removing *less*.
- **On buzz, the model wins the LSD column and ties on the lines.**
  DeepFilterNet at a 12 dB bound recovers +1.09 dB of LSD and the same
  1.8 dB of line residue as `dehum`, whose detector sees few buzz harmonics
  under a voice. Chained, the two take out 3.08 dB. The spec's guess that
  stable interference needs no network holds for hum and not, on this
  evidence, for buzz.

**`declip` was rebuilt on 2026-12-23**, so the row above is the first version,
now `declip:cubic`. The new one finds the sparsest spectrogram that agrees
with the unclipped samples and keeps the clipped ones beyond the rail, then
solves the gaps again with a linear predictor and averages the two. Eight EARS
excerpts, four speakers, five seconds each; improvement over the damaged input
(`results/2026-12-23-declip-sparse-ears.json`, `scripts/measure_declip.py`):

| damage | error at clipped samples, dB | LSD, dB | wideband PESQ |
|---|---|---|---|
| | cubic → new | cubic → new | cubic → new |
| 3 dB over | +10.6 → **+18.2** | +0.30 → **+0.47** | +0.21 → **+0.29** |
| 6 dB over | +7.4 → **+13.1** | +0.53 → **+0.85** | +0.38 → **+0.73** |
| 12 dB over | +4.0 → **+9.1** | +1.17 → **+1.61** | +0.78 → **+1.53** |
| 18 dB over | +0.7 → **+7.0** | +2.08 → **+2.50** | +0.57 → **+1.62** |
| 12 dB over on one side, 9 on the other | +0.9 → **+11.0** | +0.52 → **+2.19** | +0.13 → **+1.41** |
| hiss, then 12 dB over | +1.3 → **+7.3** | +0.35 → **+0.43** | -0.37 → **+0.91** |
| room, then 12 dB over | +4.1 → **+10.7** | +1.01 → **+1.50** | +0.47 → **+1.34** |

It beat the cubic in 215 of 216 comparisons (one excerpt at 6 dB lost 1.2 dB
of sample error) and neither engine changed an unclipped sample. On a synthetic
tone with one smooth spike a period the cubic is as good or better past 6 dB,
so the gain is specific to speech. Settings were
chosen on three of the speakers; the fourth, held out, agrees:
at 12 dB, PESQ +1.20 →
+1.77 and sample error +4.2 → +10.7 dB. Speaker similarity and DNSMOS were not
measured, and nobody has listened to it yet. PESQ and LSD against the
original are not a listener.

**`fillgaps` fills lost packets.** A run of exact zeros with speech on both
sides, up to 80 ms, is solved so that a linear predictor fitted to the 60 ms
either side is surprised as little as possible. Eight EARS excerpts, one gap
about every third of a second, so far denser than a real call
(`results/2026-12-23-fillgaps-ears.json`, `scripts/measure_fillgaps.py`):

| gap | error in the gap against leaving zeros, dB | LSD around it, dB | wideband PESQ |
|---|---|---|---|
| 5 ms | 8.3 lower | 3.14 → **1.28** | 2.84 → **4.41** |
| 10 ms | 6.8 lower | 3.75 → **1.78** | 2.60 → **4.19** |
| 20 ms | 4.1 lower | 5.26 → **2.35** | 2.04 → **3.61** |
| 40 ms | 2.1 lower | 6.72 → **3.30** | 1.36 → **2.58** |
| 60 ms | 1.5 lower | 7.41 → **4.03** | 1.22 → **1.94** |
| 80 ms | 0.9 lower | 7.88 → **4.53** | 1.17 → **1.62** |

Gated pauses are not filled, and undamaged files come back bit for bit. A
voice that happens to cross zero at the edge of a gap is sometimes read as a
fade, and 2 ms of intact sound beside it is then replaced too. Past 40 ms
this is a graceful fade rather than speech: a lost syllable stays lost.

**`platform-upload` measures nothing on EARS.** Its gate sits 18 dB under
the speech, calibrated on podcast studio tracks whose room tone is about
22 dB down; EARS pauses sit about 18 dB down, so on EARS freeform speech the
gate closed 0.0 per cent of the time and the recipe was a plain 15 kHz
low-pass. A bench run on it was discarded. For the listening set the gate
was set to −14 dB on a read passage (29.7 per cent silenced), where the
energy left in the gaps is: LavaSR −74.8 dBFS, `keepzero:lavasr` −96.1,
DeepFilterNet@12 −90.2, `router:lavasr` −117.2. The router already passes
silence through whole; `keepzero` is only for an engine used alone.

## Listening

```bash
uv run python scripts/listening_set.py material/local/ears out/kuuntelu
earshot listen out/kuuntelu        # rebuild the page for any folder set
earshot listen out/kuuntelu --scores   # place the takes beside each other, and mark what is wrong
```

One folder per comparison, the untouched original first; the page plays
every take in sync so a switch lands mid-syllable, matches every take's
speech level to the original, and has a blind mode that shuffles and hides
the names. It exists because every table above has a column that a
listener could overrule.

## Restoring a real file

```bash
earshot restore take.wav --engine router:lavasr
earshot restore ./episode-audio -o ./restored --engine lavasr
```

Same engines as the bench, pointed at material you actually want fixed. It
never writes over its input and keeps the length and sample rate — the same
contract the bench enforces, because an engine that shifts a file is useless
to an editor however it scores.

A batch runs only as many audio.cpp calls at once as the computer's memory holds;
`EARSHOT_AUDIOCPP_CALLS` sets another number.

A program that runs earshot for its user adds `--progress`: percentages while it works, and
one line of JSON per file with the model chosen, the reason, and what was repaired.
`earshot check --engine route` says beforehand whether the engine can run on this computer
and how much it would download.

On Apple Macs `--engine route` puts back short sounds that a model left out of a call, if
they have at least a hint of a voice. `route:keep=all` puts back every sound the recording
had, knocks included, and `route:keep=none` nothing.

`earshot verify take.wav 'take [route].wav'` compares a restored file with its recording:
which short sounds of a voice went missing and when, and how much sound is new where the
recording was silent. It exits 1 when that is over `--voices-lost` (0) or `--made-up` (1 s).
`--transcriber COMMAND` adds the words a speech recogniser hears differently, and
`--same-voice 0.8` a limit on how much the speaker may change.

`earshot rank recording.wav a.wav b.wav c.wav` puts versions of one recording in order and
marks those too close to call, which are for your ears (needs `earshot[speaker]`).

Restoring a **directory** continues past a file that cannot be read or
processed: the rest of the batch still runs, the failures are named at the
end, and the command exits 1. Two inputs that would write the same output
name (two session folders each holding a `host.wav`) are refused before
anything is processed, not after half the batch has run. And a restore
output — `take [lavasr].wav` beside `take.wav` — is not picked up as input,
so a directory can be restored twice without compounding.

Long recordings are processed in overlapping chunks, because the engine's
workspace scales with the length of a single `process()` call and not with
the file. Measured with LavaSR in a fresh process: 0.30 GB for 5 s of audio,
1.41 GB for 160 s, which puts a 56 minute episode somewhere between 10 and
25 GB. Chunked, that episode restores in 187.8 s at 18× realtime with a
3.41 GB peak. `--chunk 0` processes the whole file at once if you have the
memory and want it.

The recording itself is streamed too — read a chunk at a time, written as it
is processed — so the episode and its result are no longer held whole on top
of the engine's workspace. That 3.41 GB peak predates streaming and includes
about 1.3 GB of whole-file arrays that no longer scale with length; on a
four minute file with a trivial engine, peak allocation over the interpreter
dropped from 102 MB to 23 MB. The audio is unchanged: the streamed path runs
the same chunker with the same fades, and the tests hold it sample-for-sample
against the array version.

Chunks of one file can also go through the engine side by side, with
`--parallel N`. The default is what the machine can hold - the CPU budget,
less where a chunk's workspace would not fit in memory, and one on a machine
under 12 GB. The files of a folder share it. The chunks are independent: each is read from its own place in
the file and faded at both ends, and the crossfade adds the same two faded
values in the same order however they were made, so the file is the same one
made a chunk at a time. `route`, and any engine that splits `prepare` from
`finish`, keeps one chunk at a time: it already overlaps its own halves, and
its workspaces are the ones that would not fit twice.

`dehum:share` follows one mains track through a whole file instead of searching
for it on every chunk: the track is found once, on the file's first minute, and
the chunks follow it, trying a few hundredths of a hertz either side before
giving up. On five minutes of hummed material that took 23.0 s down to 5.8 s,
with the same bytes however many chunks run at once. The strengths are still
measured per chunk, but the track is the first minute's, so the result is not
the same file: it differs by -30.5 dB relative to the signal. Off by default,
and not used by `route`.

Chunking a *generative* engine does not reproduce its whole-file output, and
cannot. LavaSR is bit-deterministic but neither linear nor local: halving its
input moves its output −18.4 dB from half the original, and the same twenty
seconds preceded by a hundred hops of silence comes out −27.2 dB different.
Chunked against whole-file measures −22.0 dB, and that is not the crossfade —
two halves butted together with no overlap at all measure −26.1 dB. Chunked
restoration is a different processing, not an approximation of the same one.
Which sounds better is a listening question that no probe here can answer.

A practical consequence worth knowing on its own: **gain staging before
LavaSR changes what LavaSR does.**

## Results

Measured results are committed under `results/` and summarised by
`earshot scoreboard`, so a new engine's numbers land next to every earlier
one rather than in a comment nobody can find again. Each file records the
earshot version and the machine, because `throughput` means nothing without
the latter and a probe changing its definition is the obvious way for two
numbers to stop being comparable without anyone noticing.

## Corrections

Numbers here are kept honest by saying when they stopped being true, rather
than by quietly restating them. Each of these was found by measuring output
that the code claimed was fine.

**`wideband-voip` refilled the band it emptied.** The recipe added broadband
noise *after* the band limit, so the 8 kHz ceiling `band_limit` had just
created — 14 kHz at −147 dB relative to the speech band — came back to −24 dB.
The router then declined to engage, correctly, because the signal really did
reach 24 kHz, and LavaSR scored +7.92 dB for removing noise no telephone band
would have carried. With the noise moved ahead of the band limit, which is
also the order a real call applies them in, LavaSR scores −1.32 dB. Every
`wideband-voip` number measured before that change is about a different
signal.

**`room` was a fader as well as a room.** `reverb()` normalised its impulse
response by absolute sum, which spread the gain across 28,800 samples of tail
and cost 28.1 dB. Every `room` measurement was of a speaker moved twenty
times further from the microphone *and* put in a live room, and no probe
could say which of the two an engine had failed at. Corrected, LavaSR on
`room` moves from −6.12 dB to +0.13 dB and the floor it was said to add from
+19.67 dB to +1.56. DeepFilterNet's reverberant-speech result rests on the
same recipe and has not been re-measured.

**`throughput` timed a cold call.** With no warm-up the probe charged the
first engine measured for allocation and graph optimisation. On one fixed
10 s buffer, cold calls ran 6.9× to 15× realtime and warmed ones 23× to 50×,
which is why the same engine on one machine read 6–13×, 10–23× and 26–46×
across three runs. Thread count was not the cause — the spread stayed between
1.5× and 2.7× at one, two, four and automatic ONNX threads — and neither was
contention, since wall and CPU time tracked each other exactly at 1.64×
against 1.65×. The cause was the bench loop interleaving engines, so no
engine was ever in a sustained burst. Speed now has its own pass: repeats
back to back, median reported, spread beside it. Measured that way on an
M1 Max under load, LavaSR is 43.6× at 1.1× spread. No `realtime` figure taken
the old way is comparable to one taken the new way.

**`router:<engine>@<margin>` was ignored.** The loader parsed the margin,
stored it and wrote it into the result notes, while the edge detector read
the module constant — so every margin behaved as 40 dB and a number reached
the record that never reached the decision. The engine name did not carry the
margin either, so a run at three thresholds filed 111 rows under one name and
the means merged three engines. `results/2026-08-25-router-cliff60.json`
holds two behaviours under a single name and its threshold cannot now be
read from anything.

**Results did not record which machine they came from.**
`platform.processor()` is `arm` on every Apple Silicon Mac, so an M1 Max and
an M2 were indistinguishable in `results/` and in the scoreboard while
`as_json`'s own docstring said the machine is recorded because throughput is
meaningless without it. Results now carry the CPU model; older ones keep
their `arm` label rather than dropping out of the summary.

## Where this is going

A [bridge plugin](https://github.com/ollisulopuisto/earshot/issues/8) — a thin
VST3/AU/AAX or ARA2 integration that hands the host's selection to earshot and
takes the result back, the way RX Connect does (see `plugin/earshot_bridge` and
[`docs/plugins.md`](docs/plugins.md)). Not a real-time plugin: everything here
is offline by construction, which is the contract the bench rests on, and a plugin
that sees 512 samples at a time cannot keep it.

## State

Early. The bench runs, the probes are tested, and the only engines wired up are
the passthrough control and any VST3/AU plug-in. Open models come next — which
is the whole point of building the measuring stick first.

Apache-2.0. Contributions and agents both welcome; see
[`CONTRIBUTING.md`](CONTRIBUTING.md) and [`AGENTS.md`](AGENTS.md).

**Picking this up mid-flight?** [`docs/handover.md`](docs/handover.md) has the
state: what is known, what is not, what has already been tried and reverted,
and how to run it on a second machine.

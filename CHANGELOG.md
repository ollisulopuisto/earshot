# Changelog

What each version contains, for whoever runs the bench or restores a file
with it. Versions are CalVer (`vYY.MM.DD.N`). Entries up to v26.10.02.1 were
written afterwards from `git log`; the commit messages carry the numbers.

## [Unreleased]

- **The chunks of one file can run side by side.** `earshot restore --parallel N` sends up to
  N chunks through the engine at once. The default is what this machine can hold: the CPU
  budget that leaves the desktop a core, less where a chunk's model workspace would not fit
  in memory, and 1 on a machine under 12 GB. `route`, and any engine that splits `prepare`
  from `finish`, keeps one chunk at a time: it already overlaps its own halves and its
  workspaces are the heavy ones. The chunks are independent, so the file is the same one made
  a chunk at a time - identical bytes on `dehum`, on `chain:dehum+deplosive`, and with
  `--progress`. On an M1 Max with four at once, one run each: `dehum` on five minutes took
  5.9 s instead of 7.8, `deresonate` 2.1 instead of 3.4. The files of a folder share the
  limit. Kuulas and automix use `route`, so nothing changes there.
- **One mains track for a whole file, if you ask for it** (`--engine dehum:share`). A recording's
  mains does not change mid-file, but `dehum` searched for it again on every chunk: eleven
  candidate frequencies, a lock refinement, then the strengths. With `:share` the track is found
  once, on the file's first minute, before any chunk is processed - so the result does not depend
  on `--parallel` - and every chunk follows it, trying a few hundredths of a hertz either side
  before giving up on it, and still measuring its own strengths. Five minutes of hummed material,
  one core, chunk 60: 23.0 s became 5.8 s, the same bytes at `--parallel 1` and 2. The result is
  not the same file as a per-chunk search: it differs by -30.5 dB relative to the signal (rms
  2.0e-3, peak 9.5e-3). Off by default, and **not** part of `route`: whether that difference is
  audible is the owner's call, and the flag is how he tries it on his own recordings.

- `mossformer2` gives the same samples however many files or chunks run at once. Two could
  disturb each other's random seed before; nobody has reported it.

## [v26.12.31.1] - 2026-12-31

- **For whoever promotes this:** ten minutes of a real Kuulas export went through automix in
  21 min 38 s instead of 39 min 5 s, with no sound lost (one run each, M1 Max, with other
  work beside it). In four blind clips of one microphone the owner placed this version at
  68 of 100 on average, the released one at 60 and dxRevive 50 % at 56. **Known fault:** speech
  can gurgle on calls, as in the version before. **Not tried:** a whole episode through automix.
- **`route` looks for hum only where there can be some.** A steady hum is there in the
  quietest moment too, so where each half minute has a moment 70 dB under the speech, and
  listening found no audible hum in the speech either, the search is skipped. That is 45 of
  the 57 one-minute pieces of a real call. Five of those took 4.7 processor seconds
  instead of 53.7; no sample changed by more than -81 dBFS. In one near-silent minute the old search also took out something that was not hum.
- **On Apple Macs the hum search and the noise check can use the GPU**, with
  `pip install earshot[mlx]` (Apple's MLX, 177 MB). Choosing for a 56-minute call took 50
  processor seconds instead of 208 and 68 to 80 s instead of 113, with up to 1.9 GB of
  memory instead of 0.6. `EARSHOT_DEVICE=cpu` turns it off, and if the GPU fails the
  processor takes over. Without the extra nothing changes.
- **A mixing program can say when the owner of a microphone speaks**: `earshot restore
  guest.wav --engine route --speech times.json`, with `{"speech": [[12.4, 19.0], ...]}` in
  seconds. `route` then judges the track by the owner only and the models restore only the
  owner's turns, each as loud as it was. The rest stays as recorded, turned down as far as
  the model took the background down in the turns. A sound nearly as loud as the owner is
  restored even where nobody told of it. `earshot check --json` lists it under `takes`.
- **Closed stretches cost nothing.** Where a gate or an editor made a track digitally silent
  for three seconds or more, `route` no longer sends that to the models; before, only whole
  silent minutes were skipped. Three excerpts silenced where the owner did not speak: the
  models got 45, 60 and 23 seconds instead of 120, 60 and 60. In such a track each
  stretch also stays within 3 dB of its recorded level. Shorter silences still go to the
  models, as they may be lost packets, and other recordings come out as before.
- **`earshot check` knows `route` again.** Since `route` works at 24 kHz the check called it
  unusable, so a mixing program would not have started it. In no released version.
- **Macs with 8 GB go slower for less memory.** Below 12 GB, Sidon gets at most 15 seconds
  at a time, cut in the pauses: 2.8 GB of the GPU's memory instead of 4.5, with the same
  voice and quality scores on two 45 s excerpts. The noise check
  on the GPU takes one stretch at a time. `EARSHOT_SMALL_MEMORY=1` asks for this on any
  machine and `0` refuses it. Not yet tried on a real 8 GB Mac.
- **The call models start once for two minutes instead of for each.** Same samples, no more
  memory. The progress bar moves two minutes at a time.
- **New command `earshot verify RECORDING RESTORED`** says what a restored file lost and
  what it made up, with the times to listen to, and fails when that is too much. It takes
  about 10 seconds for a 56-minute call. On one real call v26.12.26.1 lost 8 sounds of a
  voice, and the version before the fixes of December 22. Made-up sound only shows where
  the recording is silent, so it also says how much of the file that was. With
  `--transcriber COMMAND` it names the words that a speech recogniser of your own hears
  differently, and `--same-voice 0.8` fails when the speaker has changed that much.
- **Listening pages can ask where every take is beside the others**, the original too, not
  only for the best and the worst: `earshot listen DIR --scores`. What is wrong with a take
  is marked with a button, which also saves the moment it was heard at. `earshot votes` then
  gives each version's average place and how far it was behind the best.
- **`earshot rank recording.wav a.wav b.wav …`** puts restored versions in order and says
  which are too close to call, so only those need a listener. Its score agreed with the
  owner's blind picks in 91 % of the pairs that were not close, and 73 % of all.
- The two small models that rate quality and recognise a speaker keep to
  `EARSHOT_NUM_THREADS`. They used to take every core they could.
- **`route` keeps the GPU busier.** The next minute's repairs, hum removal above all, now
  run on the processor while the models work on this one, and RE-USE starts once for all
  the stretches of a minute instead of once for each. The repairs give the same samples as
  before. It did not reduce the GPU's work.
- **RE-USE needs about half the memory:** 2.4 GB of the GPU's instead of 4.4, on every Mac
  and with nothing to set. It now works in pieces of 4 seconds, not 8, which takes about 7 %
  more of its time. On two voices the sound differed by 0.4 dB.
- **Calls take 43 % less of the GPU's work** with `route` on Apple Macs, measured on the first
  five minutes of a real call: RE-USE, which did 90 % of it, now works at 24 kHz there.
  A call with nothing above 10 kHz loses nothing by it. Any use can ask for it with
  `reuse:laughter:24000`. On the same Mac dxRevive is still several times faster.
  It was in the four blind clips above.
- **A recording that needs no model is done in two thirds of the time.** A 56-minute call
  took 153 s instead of 227 on an M1 Max, 22 times real time; dxRevive took 189 s on the same
  Mac, on one core where this uses several. `route` learns the mains frequency while it
  listens and searches for that one only, and repairs two minutes at once.
- **Hum removal needs far less memory**: its largest step holds 0.13 GB for a minute at
  48 kHz, where it held 4.0, with the same sound. A call that needed no model now peaks at
  0.65 GB instead of 1.00 for ten minutes and 0.80 instead of 0.93 for all 56, in Activity
  Monitor's count.
- **Listening to noisy recordings takes less work.** `route` stops the voice isolator as
  soon as there is certainly too much noise: 37 % less of its work on 54 stretches of 11
  recordings, with the same answers. The report then says "at least" how much would be removed.
- `route` stops listening to a file when the rest can no longer change its choice. On a
  56-minute call that took 37 % less processor work and as long as before.
- **Several files at once no longer start more models than fit in memory.** The computer's
  memory now sets how many audio.cpp calls run at a time: one with 8 GB, two with 16, four
  with 32. On a 32 GB M1 Max four files took 28 s one at a time and 25 s four at a time.
  `EARSHOT_AUDIOCPP_CALLS` sets another number. Not tried on an 8 GB Mac.
- Putting sounds back after Sidon (`keepvoice`) measures each stretch once, with the same
  result, and no longer fails on a recording shorter than 20 ms.
- RE-USE no longer works on minutes where the microphone's own noise is all there is.

## [v26.12.27.2] - 2026-12-27

- **The sounds `route` puts back into calls on Apple Macs now sound like the speaker.** A
  short reply with near silence around it comes back as the recording had it, not as
  RE-USE changed it: the owner's blind pick in four of four. In the middle of other
  sound, such as a laugh, RE-USE's version still comes back.
- **Knocks and other noises are no longer put back**, only sounds with at least a hint of a
  voice. v26.12.27.1 put back three noises in a 56-minute call. New options:
  `route:keep=all` puts back every sound the recording had, `route:keep=none` nothing.
  Sounds that RE-USE made up stay out in all three. The options are refused where the
  route puts nothing back: on other computers.
- A chuckle or reply that Sidon half removed comes back whole, and what it left of a lone
  noise is silenced: a short sound on its own is the recording's or silence, never a trace.
- **Listening pages give each comparison an ID** such as `7QFK`, and each take a letter
  (`7QFK-A`). It follows the sound: the same on any page, another when the sound changes.
  Picks are saved with it. A comparison with a single take asks whether it is better or
  worse than the reference.

## [v26.12.27.1] - 2026-12-27

- **`route` keeps short replies that Sidon left out of calls on Apple Macs.** Where the
  recording and RE-USE both have a sound and Sidon returns next to nothing, RE-USE's
  version stays. Over a real 56-minute call, lost sounds went from 6 to 1 (the last one is
  0.08 s) with no more made-up sound than before. Nobody has listened to the result yet.
  The model is now reported as `chain:reuse:laughter+keepvoice:sidon:cpp`.
- New engine `keepvoice:<engine>` does the same for any engine that follows a denoiser.

## [v26.12.26.1] - 2026-12-26

- **Speech restored with `sidon` or `sidon:cpp` is no longer 2.4 ms early.** Nobody would
  hear it alone or against picture, but mixed with another microphone it could thin the
  sound. `route` uses Sidon for calls on Apple Macs. Now within 0.1 ms (median of ten real
  voices). Sidon's result still cannot be mixed with its own input.

## [v26.12.25.1] - 2026-12-25

Restoration with RE-USE and Sidon on Apple Macs, with the model chosen per file, and an
interface for other programs. A whole 56-minute call has been restored and measured, but
nobody has listened to the result yet.

- **Other programs can run `earshot restore`.** `--progress` prints `PROGRESS 40 …` lines
  and one line of JSON per file: the model chosen and why, the repairs made, whether
  anything changed, and whether the result can be mixed with the original (RE-USE can,
  Sidon cannot). Ending it with SIGTERM stops its child programs and leaves no output.
- **`earshot check --engine route`** says whether an engine can run on this computer, why
  not, and how much it would download first; `--json` for programs.
  `restore --no-download` fails instead of fetching.
- **`earshot restore --engine route` chooses one model for a whole file.** It used to
  choose again every minute, so a speaker's sound could change mid-episode. It now
  listens to up to 16 ten-second samples of the microphone's owner first (15 to 80
  seconds a track on an M1 Max), prints what it chose and why, and returns
  an unused microphone untouched. It expects one microphone per file: a file with
  several voices in it gets the one model most of it needs.
- Restoring several files at once could leave mains hum in one of them, or treat hum in
  one that had none: they shared one note of what had been found.
- **RE-USE no longer makes up sounds while someone is just listening, and `route` no longer
  loses their short replies.** In a minute with only a few words in it, near-silence was
  sent through the model, which could answer with sounds as loud as speech; Sidon, next in
  line, then dropped real "mm" replies. This concerned 83 of 160 minutes in five real
  tracks. Files restored with `reuse`, or with `route` where it chose RE-USE, are worth
  restoring again.
- **Restoring takes less time and memory.** Taking out room echo (`wpe`) needs 1 GB for a
  minute of sound where it took about 11 by calculation, in a fifth of the time; making sure that a
  recording has no hum takes a third of the time, and looking for replayed buffers a
  ninth. The results are the same.
- Restoring several files at once could also make `gate` send a clean file to the model
  and `deplosive` cut a harmless bump, because of the file beside it.
- `late`, `declick` and `passthrough` refuse an option they do not have instead of running
  as if it were not there, and the bench names the recordings it could not read.
- **A listening page can no longer be read by other websites.** A site open in the same
  browser could reach the recordings while they were being served. Open the page by
  address, by a short or `.local` name, or by the name given with `--host`; other names
  are refused.
- Model downloads no longer hang on a dead connection, are tried again when one breaks,
  and can run in two processes at once.
- AudioSR no longer receives the access tokens exported in your shell. Not yet run with
  AudioSR itself.
- One malformed pick can no longer break `earshot votes`, and odd characters in a label no
  longer stop the listening page.
- An interrupted first use of the background-noise recordings no longer spoils later
  measurements.
- Colab runs leave no packed copy of uploaded recordings on this computer, and Ctrl-C
  stops the VM.
- **`route` has new defaults on Apple Macs, from the owner's blind picks.** Calls go
  through `reuse:laughter` and then `sidon:cpp`, rooms through `wpe` and
  `reuse:laughter`, noise through `reuse:laughter`. In a 0.6 s room PESQ goes from 1.86
  to 3.75 near the microphone and from 1.62 to 3.57 far from it. Calls score slightly
  lower than before and were preferred by ear. The first use fetches about 1.1 GB.
  Elsewhere nothing changes, unless `EARSHOT_AUDIOCPP` names a build of audio.cpp.
- **`route` no longer stops at the first damage it finds.** It repairs clipping, lost
  packets and hum first, measures again, and then runs one model for what is left. A
  few exact zeros or a weak hum used to keep a recording's echo from being treated.
- New engine `reuse` (NVIDIA RE-USE): the best score so far in rooms, in noise, on
  120 ms dropouts and on heavy clipping, with the voice kept closer to the speaker
  than `sidon` keeps it. PESQ in a 0.6 s room goes from 1.69 to 3.75 near the
  microphone and from 1.42 to 3.46 far from it; cafeteria noise from 1.14 to 2.22.
  Two cautions: it makes calls with lost packets slightly worse, and it deleted a
  four-second laugh. An hour of one speaker's track takes about 20 minutes on an M1 Max:
  long silences are skipped, and silence always stays silent. Fetches 86 MB; Apple Macs only, unless
  `EARSHOT_AUDIOCPP` names your own build of audio.cpp.
- `reuse:laughter`: the same model trained to keep laughter, and the one to try first.
  It scores as `reuse` does, better on calls (PESQ 3.05 against 2.89). Of 18 loud
  moments in real podcast tracks that a denoiser deletes, it took under 3 dB from 14
  where `reuse` did so for 4. On wrapped-around digital overload it is clearly worse than `reuse`.
- Known problem: `mossformer2`, which `route` still uses for noise where audio.cpp is
  not offered, and `dpdfnet` can delete laughter and other loud sounds.
- Measured: the spectra of RE-USE and Sidon blended. Best on calls by the numbers, but
  plain Sidon was preferred by ear, so there is nothing to run.
- `sidon:cpp`: the same Sidon on the Mac's GPU, without PyTorch. Two minutes of audio
  took 33 s instead of 106 and the result is nearly the same. Fetches 984 MB. `sidon`
  itself is unchanged.
- **`earshot listen --serve` now opens the page to this machine only.** It used to
  serve the recordings to every network the machine was on, without a password. To
  listen from another device add `--host` with an address, such as this machine's
  Tailscale address.
- Podcast guests are labelled `guest-a`, `guest-b` and so on in results, docs and
  listening sets. The numbers are unchanged.
- The listening page takes picks only from itself, and answers malformed requests
  instead of holding them open.
- New denoisers `dpdfnet` and `dpdfnet-small`, which need no PyTorch. On real
  office, kitchen and cafeteria noise they score level with `mossformer2`, and
  better in rooms after `wpe`. `gate` and `route` now detect background noise
  with `dpdfnet`; `route` still repairs with `mossformer2`. The new detector
  fires on most real podcast recordings, 62 of 80 windows, so expect `route`
  to process more audio than before.
- dxRevive 1.2.2 measured beside them: behind on noise, ahead in rooms, and it
  changes the speaker's voice more.
- New engine `voicetone`: corrects a dull, thin or boxy microphone part of the way
  towards an average studio voice. `voicetone:moving` follows a speaker who leans
  away. On speakers it had not seen, with a known colour added, the error fell from
  3.0 to 2.1 dB; on an already neutral microphone it adds 1.5 dB. Not
  used by `route` yet.
- New engine `deresonate`: turns narrow resonances down while they stick out. It
  can also take 2 to 3 dB off a voice's own formants. After
  `dpdfnet` and `voicetone` it was preferred to dxRevive, blind, on three of five clean
  microphone clips.
- New listening set `tone` for both.
- `fillgaps:hidden` also fills gaps that an MP3 or faint noise has blurred, which
  `fillgaps` alone cannot see. 102 of 104 test gaps found; it fired once in 229
  minutes of real podcast tracks. Not in `route`.
- `declip:hidden` does the same for clipping that an MP3 has blurred. Heavy
  clipping goes from 1.73 to 3.04 PESQ, light from 3.81 to 4.18. It fired on none
  of 16 real tracks. Not in `route`, and not heard by anyone yet.
- The contract check now catches an engine that returns its audio late; one second
  late used to pass. All engines pass the new check.
- `preservation`: the four per-octave rows now say, as the overall row does, that
  removing non-speech is better. The numbers are unchanged.
- The repairs that need no model can run as one chain, which leaves clean files
  alone but for one inaudible false gap in four: `chain:desaturate+declip:hidden+fillgaps:long+fillgaps:hidden`. Keep
  `desaturate` first; last, it loses most of its effect on heavy overdrive.
- `fillgaps:long` also fills losses of 80 to 250 ms, by carrying the voice in from
  both sides; the lost syllable itself does not come back. 120 ms losses go from 2.93
  to 3.36 PESQ, 250 ms from 2.93 to 3.13. Not in `route`, and not heard by anyone yet.
- New engine `desaturate` undoes soft analog overdrive without a model. Heavy
  overdrive goes from 2.01 to 4.03 PESQ and the voice stays the speaker's own
  (similarity 0.86 to 0.98); mild from 3.37 to 4.29. After an MP3 the gain is about
  half or less. It found nothing to do in 229 minutes of real podcast tracks. Not
  in `route`, and not heard by anyone yet.
- Measured on synthetic dropouts, distortion and rooms (EARS, four speakers):
  `fillgaps` and `declip` beat every model on clean damage and do nothing once an
  MP3 has been made of it. No engine helps with dropouts over 80 ms. `wpe+late+dpdfnet`
  is the best stack for a near microphone, `wpe+sidon` for a far one.
- New listening set `dxrevive`: the plug-in against our engines, blind. It
  needs the plug-in and the private recordings.

## [v26.12.23.2] - 2026-12-23

Repairs for common recording and streaming faults, none of which needs a
model. Measured on EARS speech with the damage added, not yet on a real
damaged recording.

- `declip` is rebuilt: a sparse spectrogram and a linear predictor instead of
  a cubic through each plateau. Still no model, and every unclipped sample is
  still returned exactly. At 12 dB of overload on eight EARS excerpts, wideband
  PESQ rises by 1.53 instead of 0.78, and the error at the clipped samples
  falls by 9.1 dB instead of 4.1. It also handles plateaus over 3 ms and rails
  that differ between the two polarities. It costs more: about 0.6 s per
  second of heavily overloaded audio on one core, nothing on clean audio. The
  old engine is `declip:cubic`.
- New engine `fillgaps`: lost packets of up to 80 ms, left as zeros inside
  speech, are predicted from the voice on both sides. On eight EARS excerpts
  with 20 ms gaps wideband PESQ goes from 2.04 to 3.61. `route` uses it; it
  used to read 1 % of lost packets as gated silence and keep the holes.
- `dehum` fits all mains harmonics at once, up to 10 kHz, along one drifting
  frequency. Over ten kinds of hum and buzz on eight EARS excerpts it removes
  19.7 dB on average instead of 2.8; an ordinary buzz goes from wideband PESQ
  2.87 to 4.38, where the old engine left it at 2.87. Hum-free speech is still
  returned bit for bit. The weakest single result was 3.4 dB, where the
  fit lost the drift for part of the file. It costs 0.3 to 0.8 s per second of
  audio on one core. The old engine is `dehum:50@1`. `route` uses the same fit
  to notice buzz too quiet for its previous detector.
- `fillgaps`, and through it `route`, also replaces buffers that were played
  again: a stretch equal bit for bit to the one before it. New damage
  `stutter`. Eight EARS excerpts, one stutter a second: wideband PESQ 3.28 to
  3.88. No replay was found in the eight undamaged files. A stutter that has
  since been through a lossy codec is no longer exact and is not found.
- New engine `late`, for use as `chain:wpe+late`: turns down the reverberation
  WPE leaves. Close microphone in a 0.6 s room, PESQ 2.00, 2.90 after WPE,
  3.30 after both; laptop at arm's length 1.37, 1.49, 1.61. Synthetic rooms
  only, and it costs a dry recording 0.08 beyond WPE's 0.50, so `route` keeps
  what it had.
- New engine `declick` and damage `ticks`: digital ticks under about 0.4 ms
  are replaced by what the voice around them predicts. Five ticks a second:
  wideband PESQ 3.15 to 4.18. Crackle of up to 2 ms is barely helped (2.47 to
  2.72). It also takes out two or three natural mouth clicks in ten seconds of
  clean speech (PESQ 4.61 against 4.64), so `route` does not use it.
- New damage `packet-loss`. `narrowband-voip` never had any: `dropout` only
  dips for 2 ms at each end of a hole. That recipe is left alone so that its
  stored results stay comparable.
- `route` repairs clipping too light for its 0.3 % threshold when it finds
  no other damage; such files used to pass through as they were.

## [v26.12.23.1] - 2026-12-23

- torch is held under 2.16, which removed `torch.jit.load`; Sidon, and the
  part of `route` that uses it, cannot start without it.

- `restore` no longer clips what `declip` rebuilt. Output was always 24-bit
  PCM, which stops at full scale: a sine clipped at 0 dBFS was redrawn to a
  peak of 1.38 and written back at 1.00, with as many samples at the rail
  (70 800) as before. A file whose peaks exceed full scale is now written as
  32-bit float; everything else stays 24-bit. FLAC has no float format and
  gets a warning instead.
- Restored files have ordinary permissions; they were readable by their owner
  only (0600).
- `restore -o` writes the format the extension names. `.caf`, `.w64` and
  `.mp3` got WAV data under the wrong name, and `.ogg` failed. `.mp3` and
  other unknown extensions are now refused.
- Folders of tracks named `01-host.wav`, `02-guest.wav` are read; they were
  skipped as if the bench had written them.
- Restoring a folder of FLACs twice no longer processes its own output.
- `notch` could judge one file by another's spectrum when several ran in
  parallel: 1 of 30 outputs differed with three threads, 0 of 90 now.
- An unknown `--damage` prints an error instead of a traceback.

- `earshot scoreboard` works again. With no arguments it had been raising
  `AttributeError: 'list' object has no attribute 'get'` since three
  hand-made summaries of 2026-10-04 were stored in `results/` as bare lists.
  Files that hold no bench runs are now left out of the table and named
  under it: 8 of the 35 committed today.

- `origin` no longer reports a correlation for a band that neither the
  engine's input nor its output holds. On eight EARS excerpts a 14 kHz cut
  left the 14-20 kHz filter delivering 7-14 % in-band power (untouched:
  65-81 %), and an engine that changed nothing read +1.00 there. Six cells
  across the recipes now print a dash; older result files keep the numbers
  they were stored with. Reproduce with
  `uv run python scripts/measure_origin_band_guard.py DIR`; the record is
  `results/2026-12-20-origin-band-guard.json`.

- `declip` and `keepzero` find their runs in one pass. On eight EARS
  excerpts under three conditions (10 s each) the output was identical;
  `declip` took 36 ms instead of 41 and `keepzero`'s own work 1.0 ms
  instead of 2.0.

## [v26.11.25.1] - 2026-11-25

- Listening shortcuts now use one registry and only accept bare Space, arrows and digits. Modified keys stay with the browser/system; focused text, controls, dialogs and IME keep their keys.

- Add an on-demand macOS arm64 VST3/AUv2 build with bundle/architecture checks and draft-release ZIP delivery. Ad-hoc signature only; no notarization, AAX SDK or DAW validation.

- Reuse one reference FFT, Hann window and harmonic mask for the tonal probe's
  before/after scores. Synthetic 10-second 48kHz pair benchmark: median
  39.14ms to 25.20ms (1.55x), including plan setup; scores unchanged.
  Reproduce with `uv run python scripts/benchmark_line_residue_plan.py`;
  raw runs are in `results/2026-11-09-line-residue-plan.json`.

## [v26.10.04.1] - 2026-10-04

- `route`: measures each input and sends each kind of damage to the engine
  that measured best on it; clean audio passes through untouched. On ten
  kinds of damage it recovers more than UniPASE or Sidon alone and changes
  voices about a quarter as much.
- `gate:<engine>`: the same detection in front of any single engine.
- New engines: `sidon` (48 kHz restoration), `wpe` (dereverberation that
  keeps the voice), `mossformer2` (48 kHz voice isolation that keeps the
  speaker's own waveform).
- New damage: realistic rooms (`room-laptop`, `room-near`) and recorded
  backgrounds (`office`, `kitchen`, `cafeteria`, from DEMAND). The old
  `room` turned out to model a distant microphone in a hall.
- The `versus` listening set: UniPASE, Sidon and the route on the pp53
  voices.

## [v26.10.03.5] - 2026-10-03

- A `speaker` probe in the bench: does the restored voice still sound like
  its owner (speaker-embedding similarity to the original). Needs the
  `speaker` extra; left out without it.
- Listening pages: a Huonoin (worst) button beside Paras, and no buttons on
  the reference.
- UniPASE added to the room comparisons of the podcast set.

## [v26.10.03.4] - 2026-10-03

- Listening pages open in blind mode (Sokko) by default.
- A "Paras" button on every take: pick the best per comparison. Served
  with `earshot listen DIR --serve PORT`, picks are kept in
  `DIR/votes.jsonl` with the real take behind the blind label;
  `earshot votes DIR` lists them.
- UniverSR fixed: every earlier UniverSR take was stretched six-fold and
  is invalid.

## [v26.10.03.3] - 2026-10-03

- `body` engine: puts back the low end a telephone line removed, by
  rebuilding the voice's lowest harmonics from its pitch (after Pulakka et
  al.). Chain it after a restorer: `chain:unipase+body`. Leaves voices that
  still have their low end untouched. On phone-band damage it brings the
  low end from about 20 dB short to 5–8 dB short.
- A `body` probe in the bench: the low end's balance against the speech
  band, compared with the original.
- `scripts/listening_set.py --set body`: phone calls and the real call,
  with and without `body`.

## [v26.10.03.2] - 2026-10-03

- Believable call damage, after the synthetic calls were judged not
  believable: `voip-call` (Opus wideband at 12 kbit/s, 5 % of packets lost
  in bursts and concealed by the real decoder, not cut out), `landline`
  (G.711 telephone line) and `overload` (input gain 12 dB past full scale),
  plus `overload-call`. The Opus recipes need ffmpeg and libopus
  (`brew install opus-tools` brings libopus) and are skipped without them.
- Weight downloads that end early are fetched again instead of failing
  their checksum.

## [v26.10.03.1] - 2026-10-03

- `audiosr` engine (`audiosr:<DDIM steps>`, default 50): AudioSR's speech
  checkpoint, run in its own Python because its pinned dependencies cannot
  live beside earshot. Point `EARSHOT_AUDIOSR_PYTHON` at that interpreter;
  `scripts/colab.py --audiosr` builds it on the VM. Its 6.2 GB of weights
  are pinned like every other model's.
- `listening_set.py --one-at-a-time` loads and frees each engine per take,
  for GPUs too small to hold them all; the Colab default now uses it.
- The `bwe-ears` set includes AudioSR, alone and behind the router.

## [v26.10.02.4] - 2026-10-02

- `scripts/colab.py`: runs an earshot command on a Colab GPU and brings the
  result back (`--dry-run` shows every command first). By default it
  renders the new `bwe-ears` listening set on EARS voices fetched on the
  VM, so nothing private leaves the machine; your own audio goes up only
  when named with `--upload`. The VM runs the exact pushed commit.
- `EARSHOT_DEVICE` picks where the PyTorch engines run; unset, CUDA is used
  when present. The Apple GPU is used only when asked for.

## [v26.10.02.3] - 2026-10-02

- `unipase` engine (and `unipase:noplc`): denoising, bandwidth extension and
  packet loss concealment in one resynthesising model, inference vendored
  and pinned, 2.2 GB of weights fetched on first use. It turns digital
  silence into −32.8 dBFS of sound, so use `keepzero:unipase` on gated
  platform audio.
- UniPASE added to the `bwe` listening set.

## [v26.10.02.2] - 2026-10-02

- Two new engines, each behind its own extra: `universr` (flow-matching
  bandwidth extension to 48 kHz; reads the input's band itself and passes
  full-band audio through untouched) and `novasr` (a 53 KB upsampler).
  UniverSR is slow on a CPU: about 12 minutes per 8 seconds on an M1 Max.
- `scripts/listening_set.py --set bwe`: six bandwidth-extension comparisons
  on the pp53 voices and the one real 7.5 kHz call, each extender alone and
  behind the router.

## [v26.10.02.1] - 2026-10-02

- SAM-Audio (Meta, prompted source separation) added to the README's
  candidates as parked: it separates voices rather than repairing one, and
  needs CUDA and gated weights. Worth testing once there is a bleed or
  crosstalk degradation to measure it against.
- UniPASE, UniverSR and NovaSR queued as candidates.
- This changelog.

## [v26.09.23.1] - 2026-09-23

- Repairs measured on the real podcast voices: DeepFilterNet takes far more
  speech out of a reverberant room there than it did on EARS.
- `scripts/listening_set.py --set podcast` renders nine comparisons from the
  private pp53 tracks; `--set ears` is the previous set. A test checks that
  every plan names only recipes and engines that exist.

## [v26.09.22.1] - 2026-09-22

- Repairs that need no model: `dehum`, `deplosive`, `declip`, `keepzero`,
  with recipes (`hum`, `buzz`, `plosive`, `platform-upload`) to test them.
- A listening page that plays every take of a comparison in sync, with
  loudness matching and a blind mode.
- The `room` recipe corrected: DeepFilterNet removes about 5 dB of speech
  from reverberant input, not the 60 dB reported before.
- A hum probe, a cheaper `dehum`, and its prominence threshold swept rather
  than guessed.

## [v26.08.26.1] - 2026-08-26

- A `ground-loop` recipe and a classical `notch` engine, for the second use
  case (a good local microphone with mains hum), which had nothing. Built on
  the Studio and merged into the branch on 2026-09-23.

## [v26.08.25.1] - 2026-08-25

- `chain` and `router` engines. Chaining two generative engines is worse
  than either alone; the router invents only above the band the input
  actually has, at a 40 dB threshold calibrated on real material.
- DeepFilterNet as an engine: the best denoiser measured, and harmful
  unless its attenuation is limited.
- `earshot restore` for real files, including whole episodes without
  running out of memory.
- Recipes re-modelled on what real platform files contain (lossy encoding,
  gated digital silence), and two probes corrected that measured something
  other than what they named.
- Per-speaker tables, and a handover document for a second machine.

## [v26.08.24.1] - 2026-08-24

- The bench: damage recipes that keep the sample count, metrics including
  `origin` (filtering versus invention), six probes, PESQ/STOI as an extra,
  JSON results and a scoreboard.
- The engine contract (samples in, samples out, aligned), enforced at every
  call and by a test kit each engine must pass.
- Checksummed weight fetching, with `EARSHOT_NO_DOWNLOAD=1` for CI.
- LavaSR vendored, pinned and drift-checked, and measured against dxRevive.
- `docs/dxrevive.md`: what the commercial baseline does, by measurement.

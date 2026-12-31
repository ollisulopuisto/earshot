# Handover

Written 25 August 2026, at the end of the session that built this, and
corrected the same day by the session that picked it up on a second machine.
For whoever picks it up next — read `AGENTS.md` first for the rules, then
this for the state.

Corrections are marked inline rather than folded in, because which claims
turned out to be wrong is itself the most useful thing here. The pattern held
every time: valid, accepted, and silently wrong, found by measuring the
output rather than reading the code. The full list is in the README under
*Corrections*.

## Status, 5 October 2026 — start here

Everything below this section is the history it came from, dated; this is
the state.

**What exists.** `route` is the current answer: it measures each input and
sends each damage to the engine that measured best on it, and passes clean
audio through untouched. Defaults on Apple Macs since 24 December: see *What the owner
picked, 24 December*. Elsewhere (`earshot.engines.route.DEFAULT_ROUTE`):
missing band → `sidon`; room → `chain:wpe+mossformer2`; clipping → `declip`;
hiss and backgrounds → `mossformer2`; gated silence → `keepzero:unipase`.
Its detectors: band edge, clipping, exact zeros, DNSMOS SIG, quiet-frame
flatness, and what MossFormer2 would remove. Engines added since September:
`sidon`, `unipase`, `wpe`, `mossformer2`, `tonematch`, `gate`, `route`,
`body`, `audiosr` (own Python), `universr` (out of the route: recovers
nothing on calls, 0.05× realtime).

**What is measured.** On thirteen damages the route out-recovers UniPASE
and Sidon and moves voices about half as much (pp53: +2.13 dB, speaker
−0.049 vs UniPASE +1.26/−0.119 and Sidon +1.34/−0.104). Results in
`results/2026-10-04-*`; average result files with
`scripts/summarise_results.py` (each file holds one row per excerpt — an
ad-hoc summary once reported one excerpt as six).

**What the owner heard, blind** (picks in each set's `votes.jsonl`, read
with `earshot votes DIR`):
- Sidon wins most: calls 5/5 (where the route already uses it), and room
  and overload over the route's gentler choices; room again 4/4 on a second
  set. Tone-matched Sidon (`tonematch:sidon`) vs plain: 1–1 so far.
- UniPASE was preferred over the untouched original on a clean microphone:
  the owner wants room tone gone too ("only voices", AGENTS.md).
- **Sidon warbles** — the owner's word for its one flaw. Not envelope
  flutter, not a 50 Hz frame artefact; probably the vocoder's phase or
  pitch (its pitch wobble is 0.65–0.81 of the original's). Unknown whether
  upstream's GPU export warbles too: it will not run on a CPU.

**Better denoising, half done** (2026-12-23, PR 64). `dpdfnet` beat
MossFormer2 on the tuning set: six EARS excerpts (p001–p003), six ESC-50
noises at 5 and 20 dB, first ten seconds. PESQ / OVRL / speaker similarity:

| | 5 dB | 20 dB |
|---|---|---|
| input | 1.11 / 2.12 / .807 | 1.89 / 2.82 / .926 |
| `mossformer2` | 2.31 / 2.89 / .719 | 3.45 / 3.01 / .887 |
| DeepFilterNet3 | 2.00 / 2.95 / .648 | 3.00 / 2.97 / .869 |
| `dpdfnet-small` | 2.45 / 2.98 / .728 | 3.53 / 3.11 / .886 |
| `dpdfnet` | 2.57 / 2.96 / .754 | 3.62 / 3.10 / .906 |
| `dpdfnet`, `dpdfnet-small` and `mossformer2` averaged | 2.66 / 2.99 / .758 | 3.70 / 3.02 / .906 |

These came from scratch scripts, so there is no results file for them.

**It did not hold up on real backgrounds** (2026-12-23, Mac Studio M1 Max,
`results/2026-12-23-denoise-dxrevive-ears.json`: eight EARS excerpts, four
speakers, 88 cases an engine). PESQ / OVRL / speaker similarity:

| | noise (64) | room after WPE (16) | clean (8) |
|---|---|---|---|
| input | 1.90 / 2.58 / .890 | 1.80 / 2.68 / .947 | 4.64 / 3.06 / 1.000 |
| `mossformer2` | 3.20 / 3.06 / .853 | 1.90 / 2.80 / .946 | 4.55 / 3.12 / .999 |
| `dpdfnet` | 3.18 / 3.12 / .860 | 2.05 / 2.97 / .942 | 4.50 / 3.22 / .995 |
| `dpdfnet-small` | 3.18 / 3.13 / .859 | 2.10 / 3.01 / .942 | 4.48 / 3.22 / .995 |
| dxRevive 1.2.2, mix 100 | 2.44 / 3.12 / .693 | 2.46 / 3.17 / .762 | 3.45 / 3.21 / .891 |
| dxRevive 1.2.2, mix 50 | 2.42 / 2.94 / .839 | 2.56 / 3.07 / .902 | 4.07 / 3.14 / .969 |

- On noise `dpdfnet` and `mossformer2` are level: PESQ is higher on 29 of 64.
  In rooms `dpdfnet` is ahead on 13 of 16. The held-out speaker p004 agrees.
- `dpdfnet-small` scores the same as `dpdfnet` at about 0.4 of the cost.
- `dpdfnet` cleans 300 s in 29.8 s on all cores (10.1x realtime) and in 137.5 s
  on one (2.2x).
- **The detector is too eager on podcast audio.** Over 80 ten-second windows of
  16 local recordings, DPDFNet would remove more than the -33 dB limit in 62;
  the median is -27.9 dB. `route` would therefore denoise most real recordings,
  clean ones included. That may be what the owner wants ("only voices").

**What the owner picked, blind** (`out/kuuntelu-dxrevive`, one set, one listener):
real call Sidon twice, though dxRevive 50 was close on the first; own microphone
dxRevive 50; guest A DPDFNet; guest B dxRevive 50, with DPDFNet "ok"; office dxRevive
100; laptop in a room Sidon best, WPE → MossFormer2 worst. No pick for the cafe.
The owner heard Sidon change the speaker in the room. Measured: 2.5 dB of tone,
which `tonematch:sidon` takes to 0.3, and speaker similarity 0.81, which it does
not mend.

**Tone** (2026-12-23). On the owner's microphone dxRevive had moved the tone by up
to 10 dB and our engines by under 1. Two engines came of it, neither fitted to its
output: `voicetone` (broad, towards 108 VCTK speakers, `:moving` for a speaker who
leans away) and `deresonate` (narrow peaks, the owner's suggestion). Both are
unheard. The owner's tone moves 12 dB above 4.5 kHz within one take, and the clip
in the first set was from the darkest tenth of it, so it says little about the
microphone as a whole. Next: picks in `out/kuuntelu-savy`
(`listening_set.py --set tone`, port 8786).

**Synthetic damage** (2026-12-23, `scripts/measure_synthetic.py`,
`results/2026-12-23-synthetic-damage-ears.json`, wideband PESQ, four EARS speakers,
eight seconds each, untreated -> repaired):
- 20 ms gaps 2.92 -> 4.07 with `fillgaps`, 60 ms gaps 2.63 -> 3.32. The same 60 ms
  gaps after a 128 kbit/s MP3, or filled with faint noise: not found, no change;
  `unipase` 2.60 -> 2.96. Gaps of 120 and 250 ms: every engine is worse than nothing.
- Heavy clipping 1.75 -> 3.58 with `declip`; after an MP3 not found, `unipase` 1.73
  -> 3.02 at speaker similarity 0.81. Heavy soft overdrive 2.01, `unipase` 3.02;
  mild overdrive 3.37, dxRevive 50 3.64, nothing of ours helps.
- Rooms: near microphone `wpe+late+dpdfnet` (0.6 s, 6 dB: 1.69 -> 2.93, similarity
  0.96); far microphone `wpe+sidon` (0.6 s, 0 dB: 1.42 -> 2.79, similarity 0.85).
  Averaging the two waveforms is worse than either.

**Sidon as a guide** (`scripts/measure_guide.py`,
`results/2026-12-23-sidon-guide-ears.json`): its spectrum used as a gain, at most
20 dB down, on the `wpe+late` signal. 3.06 at 0.6 s / 6 dB and similarity 0.96, so
better than full Sidon there; 2.12 against 2.79 at 0 dB. With the clean original as
guide the same method reaches 2.21, so little is left in it. It costs a clean file
4.64 -> 4.0, so it needs an echo detector in front. DNSMOS puts it just under
`wpe+late+dpdfnet`. Not an engine yet: waits for picks in `out/kuuntelu-huone`
(port 8787, private). The rooms are decaying noise, not measured ones.

**RE-USE** (2026-12-24, `scripts/measure_reuse.py`,
`results/2026-12-24-reuse-ears.json`, same clips and cases as above). PESQ, untreated ->
best before -> `reuse`, similarity of `reuse` in brackets:
- Rooms 0.6 s: 6 dB 1.69 -> 2.94 -> 3.75 (.97), 0 dB 1.42 -> 2.79 -> 3.46 (.96).
  Best in all six rooms.
- Noise at 5 dB: office 2.05 -> 3.39 -> 3.53, cafeteria 1.14 -> 1.97 -> 2.22 (.82),
  white 1.08 -> 2.43 -> 2.52. Clean file 4.64 -> 4.43, where `mossformer2` keeps 4.52.
- 120 ms gaps 2.93 -> 3.36 -> 3.55; heavy clipping 1.75 -> 3.58 -> 3.88, after an MP3
  1.73 -> 3.04 -> 3.89. `fillgaps` (20 ms gaps), `desaturate` and light `declip` stay
  ahead on their own damage. Lost Opus packets: 2.04 -> 1.92, worse than nothing.
- **It takes laughter for noise.** What is probably a laugh, four seconds near full
  scale on the owner's own microphone, came back 50 dB down; `dpdfnet` removed it too.
  One clip, found by measurement and not confirmed by ear. Before `reuse` or any
  denoiser goes further into `route`, laughter needs a detector or a test set.
- NVIDIA's `laughter` weights keep it: `reuse:laughter`. They return the bass of real
  calls 0.4 to 0.8 ms late, which `turn_back` measures against the input and undoes
  with one fixed filter below 1.6 kHz; both calls then line up to the sample. On 28
  clips it scores as `reuse` does (3.22 / .918 against 3.19 / .916), calls 3.05 against
  2.89, but wrapped overload 2.30 against 3.41.
- **`route` may be deleting laughter today** (`results/2026-12-24-laughter.json`). In 8
  minutes of each of 5 private tracks there were 28 loud moments, 31 s, that
  `dpdfnet-small` took over 12 dB from. Of the 18 longest `mossformer2` took over 5 dB
  from 10, `dpdfnet` from 16, `reuse` from 13, `reuse:laughter` from 4. Nobody has yet
  said which of them are laughs. Next: the owner's ears on them, then `reuse:laughter`
  in place of `mossformer2` in `route`, if its speed is acceptable.
- Speed (M1 Max, nothing else running): 0.40 s per second of sound, whatever the length
  from 4 s up. An earlier 1.2 was measured on a busy machine. Pieces side by side gain
  under 15 %; the CPU takes 9.4. Pauses over 2 s are not sent, which leaves 44 to 90 %
  of eight real tracks, about 0.32 s per second by estimate.
- **It makes up sounds in silence:** -33 dBFS where a real track had -87. What it returns
  in stretches under -65 dBFS (or 45 dB under the loud parts) is therefore not used.
- No jump in the sound at the joins
  between eight-second pieces was seen in one 60 s recording.
- `sidon:cpp`: 120 s in 33 s against 106 s for `sidon`, waveforms correlated 0.957 to
  0.997 on eight EARS clips (silence added after the speech changes what Sidon says
  before it, so the two never match exactly). A possible replacement in `route`; that
  would also lift the cap on torch.
- Heard by nobody yet: private blind page `out/kuuntelu-ilta`, port 8790.

**RE-USE and Sidon combined** (2026-12-24, `results/2026-12-24-fusion-ears.json`: 28
clips, seven damages, 12 combinations; from scratch scripts in `out/bench`, not in the
repo). Means over the seven, PESQ / speaker similarity: `reuse` 3.19 / .916, Sidon 2.48 /
.819, dxRevive 50 2.45 / .828. Calls are the exception, and the only place where
combining helps:

| | `voip` PESQ / sim. | `opus loss` PESQ / sim. |
|---|---|---|
| untreated | 2.38 / .71 | 2.04 / .91 |
| `reuse` | 2.89 / .86 | 1.92 / .89 |
| Sidon | 2.57 / .74 | 2.09 / .88 |
| dxRevive 50 | 2.34 / .69 | 2.15 / .87 |
| `reuse` moved towards Sidon's levels, at most 6 dB | 3.00 / .86 | 2.19 / .88 |

- The last row: STFT 2048/512; Sidon runs on the output of `reuse`; its smoothed power
  sets a gain on the `reuse` spectrum, phase kept. It lost to plain `reuse` on 20 of 28
  clips, all but two of its wins being calls.
- Sidon's magnitudes with the phase of `reuse` beat plain Sidon on 27 of 28 clips in
  PESQ and 25 in similarity. Whether that also stops the warble is for the ear.
- Filling only the holes `reuse` leaves, with Sidon, and the median of four Sidon
  readings gained nothing over `reuse`.
- Prior art trains its fusion: arXiv 2601.19113 (URGENT 2026, third), 2505.24576.
- To hear: the last three comparisons in `out/kuuntelu-ilta`. An engine only if picked.
- Ideas after that: keep loud voiced sound that a model removes (laughter); a voice
  profile from the clean stretches of an episode; fine-tuning RE-USE on lost packets,
  laughter and Finnish, never on dxRevive's output.

**What the owner picked, 24 December** (`out/kuuntelu-ilta`, one listener, blind but where
noted): real calls RE-USE -> Sidon best (the second with names showing) and `reuse` alone
worst, twice; plain Sidon over every blend of the two spectra, so those are dropped. Own
microphone dxRevive 50; guest B `reuse` best and dxRevive 50 worst. Laptop in a room
WPE -> RE-USE, and `reuse` over Sidon (names showing). Laughter: `reuse:laughter` on the
owner's clip and on a moment from a guest's track; DPDFNet in cafeteria noise.
PESQ ranked calls the wrong way round, so no score should choose an engine there.

`route` with those picks, on nine damages (`results/2026-12-24-route-picks-ears.json`), PESQ
/ similarity, now -> with the picks: room 0.6 s 6 dB 1.86 / .957 -> 3.75 / .982, 0 dB 1.62 /
.938 -> 3.57 / .973; cafeteria 1.97 / .718 -> 2.28 / .817; office 3.39 / .928 -> 3.55 /
.953; `voip` 2.60 / .735 -> 2.48 / .811; `opus loss` 2.08 / .882 -> 1.94 / .868; clean, gaps
and clipping unchanged. The owner said yes to these as the default the same
evening: `route.PICKED_ROUTE`, where audio.cpp can run; `DEFAULT_ROUTE` stays for the rest.

**`route` used to answer the smallest problem and leave the largest** (fixed 24 December).
The first finding decided alone, so the owner's laptop-in-a-room clip, with 1.3 % exact
zeros and a weak hum, kept its echo. Now `declip`, `fillgaps` and `dehum` run first, the
detectors look again, and one model takes what is left; exact zeros decide only when
nothing else is wrong. The eight real clips of `out/kuuntelu-dxrevive` now all go to what
the owner picked, except the owner's own microphone, which is left alone and where dxRevive 50
was preferred. Left: `route` judges a file as a whole, and the detectors run twice when a
repair was made.

**Our chain beat dxRevive 50 on clean microphones** (`out/kuuntelu-savy`, blind, one listener,
25 December). `chain:dpdfnet+voicetone+deresonate` was best on both clips of the owner's own
microphone, where dxRevive 50 had won every earlier round, and on guest A;
`chain:dpdfnet+deresonate` on another guest; dxRevive 50 on a third, after some hesitation.
One clip has no pick. In both laptop rooms `tonematch:sidon` won, over dxRevive 50 and plain
Sidon; RE-USE was not in that set. Next: the same chains on `reuse:laughter`, and rooms
against `wpe+reuse:laughter` (`out/kuuntelu-aamu`, port 8791). Only then a default for clean
microphones, which `route` still leaves alone.

**Earshot in automixer, for Kuulas and Autoraffkat** (the owner's idea, 25 December). The
podcast repo would run `earshot restore --engine route` as a separate program where
`speechmix` runs dxRevive now, after its own bleed removal. Done here: one model per
track (`route.py`, `RouteEngine.settle`). On five real tracks it chose what most of their
minutes got before, where single minutes used to differ on every one. Hum, clipping and
gaps are still repaired where they are found. A voice isolator is three quarters of the
detectors' time, so it is asked only when no worse damage was found. Also done: progress lines and one JSON line per file (`hosts.py`), `earshot check`
(`ready.py`), `--no-download`, and SIGTERM that takes the child programs along.

Two runs give the same samples (one clip, three chains). A half-and-half mix with the
input, which dxRevive is used for at 25 to 50 %, loses 0.0 to 0.4 dB with RE-USE, alone or
after WPE, and 1.9 to 3.8 dB with Sidon, which says the words anew (four real 10 s clips,
80 Hz to 10 kHz, 25 December). So a strength dial can be a plain mix for rooms and noise and
not for calls; the report says which, for each file.

Left here:
1. Short replies. The owner heard eight blind clips of the whole call (27 December: the
   original, `route`, dxRevive 50) and preferred `route` in four, among them both of
   ordinary speech, and dxRevive 50 in two. Of the other two, dxRevive was worst in one
   and `route` in one: there Sidon left out a quiet reply after a long silence
   (-44 dBFS in, -97 out) that RE-USE had kept at -38. Done in
   v26.12.27.1: `keepvoice` keeps RE-USE's sound where the recording and
   RE-USE both have one and Sidon returns next to nothing
   (`results/2026-12-27-keepvoice.json`). Whole call: lost sounds 6 -> 1 (0.08 s), ten put
   back (5.5 s, that reply among them), made-up sound 0.90 s before and after. It refused
   44 that RE-USE had and Sidon did not: most were RE-USE's own, over -45 dBFS where the
   recording was under -70. A few had -46 to -55 in the recording and may be real. On six
   minutes each of four other recordings, where `route` does not use Sidon, forcing it
   lost 56 sounds and 36 with the guard; one of them alone still lost 31, so Sidon is no
   model for it. Many sounds put back there were near -50 dBFS, perhaps breaths or room.
   The owner then heard the ten sounds put back (27 December, blind). Three were noises,
   and RE-USE's version of the quiet replies was so-so at best. In a second blind round the
   recording's own sound won in four of four quiet replies, RE-USE's in a laugh, and a
   throat clearing was equal. Since v26.12.27.2: the recording's own sound where it
   is near silent on both sides, else RE-USE's; and `keep`. The owner: "by default let's
   err on the side of keeping stuff _in_ and let the user adjust a knob for that". So
   `route` puts back whatever has a hint of a pitch: that passes a chuckle and every voice
   of the ten, not the three noises, and none of 240 synthetic ones. Asked again, blind,
   the owner wanted none of the three in, and the trace Sidon left of one even less:
   silence or the original, so such traces are silenced; `route:keep=all` keeps noises. The
   rule was made from those ten sounds. Over the whole call
   (`results/2026-12-27-keepvoice-voices.json`) seven come back and three noises are
   silenced, with one sound the owner had not heard before: better in. Made-up sound 0.88 s
   with every setting. For the laugh the owner preferred RE-USE then Sidon to RE-USE
   alone, so laughs need not skip Sidon, though parts of it sound metallic.
   In the other lost clip nothing is missing; replies
   are 2 to 10 dB quieter than in the original. With v26.12.26.1 the 56 minutes took 56 (load average 3 to
   387) and 2.1 GB. Of 36 short replies said alone, 3 are still lost (17 before the
   silence fix).
   **Speed on a quiet M1 Max: 5.0 min of the call in 123 s, 2.4 times real time** (27
   December, 19:04 Helsinki, load 4; `route` with RE-USE and Sidon, a quarter of it speech).
   The same piece took 342 and 367 s at 18:20 to 18:31. For those minutes RE-USE ran at full
   speed after a rest (4 s of sound in 1.7 s) and at 3.7 to 5.2 s from the fourth run in a
   row; at 19:02 it held 1.65 s for 40 s twice. The cause is not known. A Time Machine backup
   overlapped part of the slow time but seems to have ended before the last slow run. A busy
   CPU alone did not do it.
2. v26.12.25.1 is the version pinned (podcast PR 380, off by default there). v26.12.27.2
   should replace it: the podcast session measured Sidon 2 to 3 ms early (25 December). On
   ten real voices, whole and cut to 300-3400 Hz, both builds were 117 samples early at
   48 kHz (median of three bands' envelopes); with 360 samples removed instead of 480,
   `sidon:cpp` is 3 late. UniPASE was level on four EARS voices. A half-and-half mix
   with the input still loses 2.5 dB (3.1 before), so the report's "cannot be mixed" stands.
   Run again with the new timing (`results/2026-12-27-sidon-retimed-ears.json`), the 92
   synthetic cases score as before: PESQ 2.71 -> 2.72, similarity 0.868 -> 0.870. The
   podcast excerpts of October have not been run again.
3. The podcast repo asks for the nightly GPU pause (00:00 to 07:00 Helsinki) to be
   enforced here. It is a rule of one computer, so the owner decides where it lives.

**Automatic checks, 28 December.** `earshot verify` counts lost and made-up sounds, and with
options names changed words and compares the voice; `earshot rank` orders candidates. Of
eight measures over 72 blind-tested clips only DNSMOS agreed with the owner: background
74 %, overall 70 %, speech 65 %. PESQ, STOI and spectral distance were near 50 %, and voice
similarity 38 %, so that is an alarm and never a ranking. The mean of the first two agreed
in 91 % of pairs at least 0.1 apart (`results/2026-12-28-measures-and-picks.json`), a limit
chosen on the same pairs: check it on the next listening round. Not done: a limit for
`--same-voice` from real files, and a recogniser's own unsteadiness for `--transcriber`.

**Speed, 28 December, in the owner's order.** Timed on the same M1 Max and minutes
(`results/2026-12-28-duel.json`): **dxRevive 13 to 19 times real time on one core, earshot
0.7 to 2.4 with the call models and 8 where `route` finds that no model is needed.** Under
load this Mac's GPU falls from 1296 to 388 MHz within seconds at 60 C, so one version took
131 and 396 s; count GPU cycles instead (`out/bench/calls.py`). Cause unknown (the power
manager lists a 50 W cap; a restart has not been tried).
1. Less work. **RE-USE was 90 % of the GPU's work, not Sidon**, as this file said before.
   Done: RE-USE at 24 kHz on calls (all that is sent there ends under 10 kHz), 43 % fewer
   GPU cycles for the first five minutes of the call; RE-USE in 4 s pieces, 2.4 GB of GPU
   memory instead of 4.4 at 48 kHz and about 1 at 24; Sidon's long pauses sent as one
   second was **taken back**: a sentence ended in a sizzle above 12 kHz (the owner, VKP4). The rest was
   heard on 28 December in VKP4, XKNV, VEFN and QC6Q (port 8798:
   released, new, dxRevive; one guest). **dxRevive 50 % was best in four of four.** Both
   earshots gurgle in XKNV: Sidon speaks faint sounds between the words, 5 to 12 dB louder
   than they were, where dxRevive turns them down by as much. In QX2P and 939P dxRevive was best
   too, over RE-USE alone and Sidon only in speech. Best and worst do not say by how much or
   why, so port 8800 asks for places beside each other and faults (4CVY, WJTF, HEWG, YEPE,
   M374); the owner: relative position matters more than an absolute score. Next: three of those five
   minutes went through RE-USE whole though someone spoke for 14 s in all, because the
   microphone's own noise passed for sound. Fixed, but only 5 % less for the whole call.
   16 kHz would take another third off. **On the whole call `route` picks no model** (the
   released version neither), so what counts there is the listening and the hum removal:
   227 -> 153 s for 56 minutes, dxRevive 189. Hum removal took most of the memory:
   it now works a second at a time (1265 -> 132 MB for its largest step). Ten minutes of the
   call came out the same to the sample; of the whole call 0.4 % of the samples differ, by at
   most -93.7 dBFS. The whole call peaks at 0.80 GB, 0.93 before.
   Count memory as Activity Monitor does (`out/bench/foot.py`): the resident size on a Mac
   includes what a program has let go, and said 3.2 GB where 1.0 was in use. The voice
   isolator was 60 to 80 % of the CPU work of listening; it now stops when its answer is
   certain (54 stretches: 695 -> 440 CPU s, no answer changed). Next: a clean recording still goes through it whole. **Not timed yet:** the Mac
   was too busy on 29 December (load 50 to 130). Hum removal's result
   varies by up to -85 dBFS from run to run, before this work too (rounding, by where its
   data lies in memory).
   In a batch, memory limits how many audio.cpp calls run at once (`memory.py`: one with 8 GB,
   four with 32), 4.5 GB each, measured on the 32 GB M1 Max. **Not tried on an 8 GB Mac.**
   The owner, 29 December: "low-memory macs can run slower, that's fine". Under 12 GB
   (`memory.is_small`) Sidon gets 15 s at a time, 2.8 GB instead of 4.5. macOS leaves that
   memory out of a process's own footprint (1.1 GB), so look at the GPU's in `ioreg`
   (`out/bench/sidon_mem3.py`). Sidon speaks at a loudness of its own: where the owner of
   the microphone talks, neighbouring 15 s pieces came out up to 7 dB apart. Each is now moved
   to the level of the recording, by 3 dB at most so that bleed stays down: 0.7 and 2.1 since.
   Dependabot's Python updates fail because DeepFilterNet's requirements conflict with the
   newer numpy, scipy and pytest; nothing is broken. `.github/dependabot.yml` could skip them.
   **30 December, a real Kuulas export with Auto-Silence** (two microphones, digitally silent
   for 57 and 58 % of 56 minutes). Ten minutes of it through automix, M1 Max with a slow GPU
   and other work beside it: released 2345 s, this branch 1298. No sound lost in either; speech
   moved +4.6 and +5.2 dB in the released one, 0.0 and +0.1 here. It also found that `earshot check`
   called `route` unusable here, fixed. **Not done: the whole episode.**
   The owner's places, blind, one microphone (port 8802), released / this branch / dxRevive 50 %:
   YMD2 58 / 85 / 54, Q7UD 59 / 61 / 53, XJHD 60 / 60 / 64, 3EHY 64 / 67 / 54. The first round
   not lost to dxRevive; four clips of one voice, so repeat it with others.
   **Paused on 31 December until the owner's weekly quota resets. Start here: XJHD.** Both earshots
   gurgle in running speech, noticed at 0:07 and perhaps from 0:04, so it is not the faint sounds
   between words. At 0:07 to 0:08 against the recording: 80 to 300 Hz +8 released, +5 here, +3
   dxRevive; 3.4 to 7 kHz -3, -4 and +1; and the difference wavers more in ours
   (`out/bench/export/at7.py`). First RE-USE and Sidon each alone on 0:04 to 0:17, to see which
   does it. Then try keeping the recording where it is sound and taking only what is over its
   7.2 kHz edge from Sidon, or holding Sidon's tone to the recording's. Then the whole episode through automix
   and a round with other microphones. Released on 31 December as v26.12.31.1, as it was: the owner
   asked for it. The podcast repo must name it before automix or Kuulas use it.
   Only the owner's turns against the whole track (port 8801): 87 beside an unplaced one in TNTJ, 93 to 70
   in 3FFN, 54 to 64 in 3PU6, "metallic" 1.8 s into a turn. Guess: the model needs more sound
   before a turn than 0.5 s. **Not so, on three turns** (`out/bench/leadin.py`): 2, 5 or 10 s
   more took 0.4 to 0.7 dB off 3.4 to 8 kHz there, moving the start by a quarter second 0.6,
   and the other two turns got brighter instead. From the start of the file it was 1.7 dB darker, as in
   the take the owner preferred, for two to fifteen times the work. In 3PU6 both takes are up to 6 to 8 dB
   brighter than the recording at 3.4 to 8 kHz some seconds later: look at Sidon's tone next.
   Next for speed: in those ten minutes one microphone had only sound near -50 dB, nearly
   20 dB under its own speech elsewhere, and got 8 minutes of model time. Quiet replies must
   not go with it.
   The owner, 30 December, on dxRevive's lead: "we have got to gradually close this gap.
   That's the only option." So dxRevive is in every blind round, to compare with only.
2. Orchestration. Done: the next minute's repairs run on the CPU while the GPU works, and
   RE-USE starts once for all stretches of a minute (`--batch-audio-dir`; the server answers
   in 16 bits and does not stop for SIGTERM). Neither changed the GPU's work. Not checked:
   that a batch gives the samples of single runs on the real model. audio.cpp waits up to
   half a second at each exit for a helper thread; `GGML_METAL_NO_RESIDENCY=1` removes it,
   but the model itself was not faster with it, so it is not set.
   29 December, eight wild ideas, the owner: "build em all". Built: the hum search is skipped
   where the pauses prove there is none to hear (`comb.at_most`, `SettledRoute._may_hum`), and
   two minutes share a start of each call model (`process_all`, `finish_all`). Tried and
   dropped: every harmonic in one matrix product (6 times less CPU for 60 harmonics, but only
   the fallback works that way, and in 36 real minutes it had one or two); the voice isolator
   through CoreML (Neural Engine 189 ms a frame, GPU 157, CPU 141 on a loaded Mac, and the
   answer was NaN), which also takes one frame of one recording at a time, so no batch;
   speech cut out as one dense tape for Sidon (58 % of what reaches it is speech, but
   shortened pauses are what made VKP4 sizzle). RE-USE on speech sped up 1.5 times
   (one 20 s clip: DNSMOS 2.85/3.85 against 2.71/3.92, not listened to) loses what is over
   8 kHz, so plain 16 kHz should save as much without the trick: that is the next one to hear.
   Later that day, the owner: "go MLX whenever possible on the mac port". Built behind the
   `mlx` extra: the hum search and the voice isolator. Choosing for the 56-minute call: 208 ->
   50 CPU s, 113 -> 68 to 80 s of wall time, peak memory 0.6 -> 1.3 to 1.9 GB. The GPU was
   not well: 1.5 TFLOPS at best in a matrix product, where 10 is expected, so time it again
   after a restart (`out/bench/gpu_health.py`, `where.py`). Learned: small jobs that wait for
   an answer lose (the hum's refinement loop stayed on the processor); one stretch leaves the
   GPU idle, so those that wait go in together (four: 23 -> 15 s); macOS ends a job that is
   too long, so layers along time go 256 steps at a time and a failure falls back to the
   processor. Kept off the GPU while a call model needs it. Not tried on an 8 GB Mac. Next
   for MLX: `wpe`, the heaviest repair on the processor. Not
   tried: one mains phase for several guests (no two tracks here hum), and Sidon on the
   Neural Engine (needs coremltools, not installed). The "hum" of this call repeats every
   960 samples to the sample, so it is probably a 20 ms digital clock and not mains.
3. One small model for what RE-USE and Sidon do together: the end goal. **Parked until 1 and
   2 are done** (the owner, 28 December). First fine-tune RE-USE on longer gaps and call
   damage, if its training code is public; then one model of about its size (9.6 M
   parameters). Targets: clean speech with damage added, not the output of dxRevive, and
   not only that of our own two, whose faults it would learn. The owner has about 240 hours
   of raw Finnish microphone tracks on a NAS and says they are cleared for training. Open:
   whether they may leave this Mac, whether the model may be published, disk space (about
   40 GB for the speech), and which series to hold out for testing. Nothing trains before
   the owner has said yes to a written plan.

**The owner's blind picks on port 8791, 27 December** (one listener, one pick a clip):
- Bleed turned down was better than the untouched microphone in three of three.
- Good microphones: dxRevive 50 in four of five; DPDFNet, tone, resonances in the fifth.
  RE-USE with resonances, with or without tone, in none. So there is no default of our own
  for these yet, and this is where dxRevive is still ahead.
- Laptop microphone in a room: WPE, RE-USE, tone, resonances in two of two, over WPE and
  RE-USE alone and Sidon. `route` uses WPE and RE-USE there; adding the last two is next.
- A badly overdriven microphone (port 8789): `desaturate` still sounds distorted. UniPASE
  was best on the mild one and on one of the two bad ones.
- Dropouts of 120 and 250 ms (port 8789): "tough, some of them had no good options". UniPASE
  in the gaps was best in one of three; a guess from the edges (`fillgaps`) worst in two.
  RE-USE was not in that set. On the same clips with it (port 8797) it was best in all
  three: RE-USE alone in one of 120 ms and in the one of 250 ms, RE-USE then Sidon in the
  other of 120 ms. UniPASE in the gaps was "pretty good as well" in one. So before training
  anything on dropouts, hear RE-USE on longer and denser ones.

`speechmix` already subtracts bleed with a fitted filter, so no separate tool is planned
here; the clips on port 8791 tell whether turning down the rest is worth adding there.

**The main use is automix in Kuulas** (the owner, 29 December); standalone comes second. Bleed
and gating belong in the mix, which has every track, and the gate goes after earshot. The idea
came first: automix knows who speaks when, so it could hand each track's own speaking times over, and
the call models would skip the rest. Built the same day, the owner: "yes please!"
(`restore --speech`, `speech.py`; the podcast repo's branch `claude/earshot-speech-times`).
By level alone the owner spoke 21 to 76 % of seven real tracks, where RE-USE now gets 45 to
100 % and Sidon whole minutes. Automix turns a closed microphone down by 9 dB only, so what is
skipped is turned down like the background in the turns, or hiss would come and go. Two minutes
with 45 s of the owner: Sidon 38 s instead of 88, nothing lost or made up, the same voice. RE-USE
had no gain there (it skips silence itself) and is most of the time, 153 to 328 s for the same
sound on a GPU that is not well. **To do:**
the owner's ears, a whole automix, a release, and the podcast repo naming that release.

**Digital silence is skipped** (`speech.sounding`, 29 December; the owner asked about Kuulas's
Auto-Silence and said yes). Kuulas exports closed stretches as zeros. Under -90 dB for 3 s or
more goes to no model, told or not, so one microphone alone and tracks repaired together gain
too. One real minute, open for 36 %: the models got 23 s instead of 60, 82 s instead of 105 on
the slow GPU (one run each), nothing lost, speech +0.1 instead of -3.6 dB, voice 0.892 and
0.886. Not tried on a real Kuulas export. **Automix put sound back there:** it takes bleed off
before earshot, and where a microphone was closed for part of the other's speech it
subtracted bleed that was not there (made-up noise: -42.6 dB in the silence). Fixed the same
day on the podcast branch `claude/earshot-speech-times`, which is not merged.

**Bleed between tracks** (the owner, 24 December: "yes they do"). Measured in 4 s windows
where one speaker is alone, five minutes a session, against the same windows with the
other track moved 47 s; scratch scripts `out/bench/bleed2.py` and `duck.py`, not in the
repo. Private recordings, so no result file.
- Two microphones on one interface: 14 to 16 dB under the own voice, 6 to 7 ms late.
- Remote sessions: two clear pairs of the twelve that could be measured, 29 dB under at 93 ms
  and 39 dB under at 235 ms, probably loudspeakers or open headphones. A third is likely
  (29 dB, 234 ms). The rest was no louder match than chance: a guest's own sounds.
- Subtracting the other track with a linear filter would remove 3 dB on the interface and
  under 2 dB remotely.
- Turning down, bin by bin, what the other track predicts: 12.0 and 7.4 dB off the bleed
  on the interface, 3.0 and 4.2 dB remotely, learned on the first half and measured on the
  second. The own voice changed by 0.01 dB at most (medians), but there were only 2 to 24 s
  of it alone. Unheard. Next: look for prior art (interference reduction, automatic
  mixers), a damage recipe with known truth, then a command that takes all the tracks of a
  session, since an engine gets one track only.

**How to choose** (put to the owner 24 December, not decided): automatic by damage, one
choice a speaker for the whole episode, with the reason shown and a short blind
comparison to overrule it, remembered per speaker.

**Do not run two pools of generative models at once on the 32 GB Mac Studio.** Twelve
workers panicked it on 2026-12-23. `measure_synthetic.py` has a guard; the older
`measure_*.py` do not.

**Candidates found, not tried:** Inworld Voice Isolator v1.5 (Apache-2.0, 48 kHz;
says it keeps the main speaker only, which would be a way at microphone leakage)
and vibr (Apache-2.0, 144M, denoise and dereverberation; eight days old and no
downloads when found). iZotope RX 12 (April 2026) added a learned breath control
and a repair assistant.

Left:
1. The clean microphone, where leaving it alone loses to `chain:dpdfnet+voicetone+deresonate`
   and to dxRevive 50. Waiting for `out/kuuntelu-aamu`.
2. Where to put the detector's threshold, or whether to always denoise.
3. The tests were checked by breaking the source on purpose (2026-12-23): one
   operator or constant at a time in 20 modules, 273 breaks. 170 were noticed at
   first, 192 after `tests/test_promises.py` and 204 after
   `tests/test_tone_promises.py` (2026-12-24: `gate`, `voicetone`, `tonematch`; the 7
   left there cannot be heard). Of the 62 left elsewhere many change nothing that can
   be heard or read (guards against dividing by zero, timing), not all: `degrade`,
   `declip` and `fillgaps` have not been gone through. Found on the way:
   - `assert_engine_contract` passed an engine that was a second late. It now wants
     waveforms aligned to the sample and resynthesised speech within 10 ms
     (Sidon has its own test at 1 ms). Every
     engine passes, so stored results stand. `tests/test_alignment.py` asks the
     models on real speech.
   - `preservation` still marked removing non-speech as worse in its four octave
     rows, against the owner's decision of 2026-10-03. Only the label was wrong.
   - Model tests skipped on any `EngineError`, so a broken engine would have gone
     quiet; and four real-speech tests skipped in every worktree but the first.
   - The test of the band filters that once failed for no reason compared floats
     exactly; it now asks for their frequency response.
   Not run here: `novasr`, `universr`, `deepfilternet` (extras not installed), the
   native bridge, and the Linux-only memory test, which CI runs.
4. `fillgaps:hidden` (2026-12-23) finds gaps by a sudden deep drop and return. After
   a 128 kbit/s MP3, 60 ms gaps 2.60 -> 3.37 PESQ and 20 ms gaps 2.89 -> 3.97 on
   four EARS speakers. Found 11 of 20 when the hole holds noise at -30 dB and none
   at -20 dB; blurred replays are not found at all. Its limits were set after
   looking at all four speakers, so none is held out; 229 minutes of podcast tracks
   gave one detection, not listened to.
   `declip:hidden` (same day) finds the rail where the waveform's peaks pile up:
   6 dB of clipping through the MP3 3.18 -> 4.25, 14 dB 1.73 -> 3.04 with speaker
   similarity 0.84 -> 0.90. It misses one of four speakers at 3 dB. No whole track
   of 16 fired, 4 of 1376 ten-second pieces did. One rail is assumed for the file,
   so clipping before an automatic gain will be missed. DNSMOS does not move.
   Both: `scripts/measure_hidden.py`, `results/2026-12-23-hidden-damage-ears.json`.
   Neither is in `route`: the gate would need to know when to ask for them.
   `desaturate` (same day) undoes soft overdrive: it searches for the curve whose
   inverse leaves the least energy above 4 kHz, and hands the flattest parts to
   `declip`'s rebuild. tanh 6 dB 3.37 -> 4.29, 14 dB 2.01 -> 4.03 with similarity
   0.86 -> 0.98 (`unipase`: 3.02 at 0.81), a two-sided tube curve 2.67 -> 3.12. On
   16 private tracks with overdrive added, 3.37 -> 4.32 and 2.21 -> 3.88. Weak
   spots: an MP3 afterwards (2.00 -> 2.36), noise at -40 dB (1.82 -> 2.32), at
   -20 dB nothing is found. It fires on no real track, so it has never been tried
   on real overdrive. One curve per chunk: gain riding after the overdrive will
   defeat it. `scripts/measure_overdrive.py`, `results/2026-12-23-overdrive-ears.json`.
   `fillgaps:long` (same day) fills exact-zero losses up to 250 ms: 120 ms
   2.93 -> 3.36, 250 ms 2.93 -> 3.13, and on 16 private tracks with losses added
   2.79 -> 3.20 and 2.78 -> 3.06. UniPASE cut into the holes alone scores 3.37 and
   3.21, so a model buys nearly nothing there; Sidon leaves holes empty, and
   filling them first did not help it. Its longer context would also lift 60 ms
   gaps from 3.32 to 3.42; the default was left as it is. No track has such a
   loss in its first 15 minutes, so real ones are untested. Not combined with
   `hidden`. `scripts/measure_long_gaps.py`.
   Waiting for picks on both: `out/kuuntelu-korjaus` (port 8789, private).
   **All repairs without a model as one chain:**
   `chain:desaturate+declip:hidden+fillgaps:long+fillgaps:hidden`. Three of four
   clean files come back bit for bit; in the fourth `fillgaps:hidden` finds one 15 ms
   gap that is not there and moves it by 60 dB under the peak. It does as well on each damage as the repair made for it.
   `desaturate` must come first: heavy overdrive 4.03 against 3.32 when it comes
   last, because `declip:hidden` takes the bent peaks for clipping. Overdrive and
   60 ms gaps together 1.51 -> 3.16. `scripts/measure_repair_chain.py`,
   `results/2026-12-23-repair-chain-ears.json`.
   Next: whether `route` should run that chain ahead of everything else. Not done:
   it changes the default, and nobody has heard these repairs.
5. `measure_denoise.py` lets the speaker and DNSMOS models use every core in
   every worker. Capped from outside for this run; not fixed in the script.

**DPDFNet on a GPU: built for the Mac on 2026-12-29** (`dpdfnet_mlx.py`, the `mlx` extra),
from the graph and the pinned weights, so the PyTorch route below is only of use for CUDA.
Each layer goes through the whole recording before the next one. Output -159 dBFS from
onnxruntime's with the sound at -23.

The older plan (2026-12-23): the ONNX export
takes one 10 ms frame at a time, so a GPU would only wait. The authors'
PyTorch model (github.com/ceva-ip/DPDFNet, commit `9bd9844`,
`model/dpdfnet_48khz_hr.py` and four files beside it, Apache-2.0; checkpoint
`checkpoints/dpdfnet8_48khz_hr.pth`) takes whole pieces in a batch. On one EARS
excerpt with rain its output matches the ONNX one at lag 0, 54 dB down. What is
left: vendor the five files, keep the STFT and the per-frame normalisation on
the CPU, send `_pieces`' equal-length pieces as one batch to `EARSHOT_DEVICE`,
and time it on the Mac before making it anyone's default. On the CPU it is no
faster than the ONNX path.

**dxRevive, once it is on the Mac Studio.** Allowed: rendering the material of
`scripts/measure_denoise.py` with it and scoring the renders beside our own
engines, as blind reference takes and as numbers to beat. Not allowed:
fitting anything to its output.

**Open, for the owner:**
1. Put a clip of *your own* voice through the authors' demo
   (huggingface.co/spaces/sarulab-speech/sidon_demo_beta): if it warbles
   there too, it is Sidon; if not, it is the CPU export used here.
2. The route's rule: follow the ear (Sidon nearly everywhere, clean audio
   processed too) or keep identity-first choices for room and overload.
3. The scoring trap: pp53 "clean" references contain room tone, so
   isolating the voice scores as damage; a voice-only reference would itself
   be model-made.
4. dxRevive 1.2.2 is installed and activated (2026-12-23). Blind picks in
   `out/kuuntelu-dxrevive`: eight comparisons, two of them the real call.
5. Unfinished blind picks: `out/kuuntelu-puhdas-ja-huone` (clean half) and
   `out/kuuntelu-sidon-savy`.

**Open, for a session:** UniverSR/AudioSR on a GPU (Colab refused all of
4 October: free-tier GPU allowance used up, 0 compute units); a speaker
probe that hears above 8 kHz; dereverberation beyond WPE (SGMSE+); a gate
that does not touch clean pp53 audio with real ambience (1 of 5 today).

**Rules that are easy to miss:** dxRevive is studied and specified, used for
evaluation, never trained on (AGENTS.md). Only the owner's own recordings
(`olli-recording-*`) may go to Colab, uploaded directly and deleted after;
other voices stay local. Gemma runs on this Mac 00:00–07:00 Helsinki: no
heavy jobs then. Check the CI run after pushing — local runs have every
model installed and hid a red CI for a day.

**Faster, and less code, 2026-12-25.** One core, old and new by turns: `wpe` 8.4 → 1.7 s
for 10 s of sound and 1.06 GB for a minute (the old one: 11 GB by the size of its arrays);
`dehum` on a minute without hum 15.9 → 6.5 billion processor cycles; `fillgaps`' search
for replays 1.32 → 0.15 s a minute. Outputs agree to -120 dB or better. One resampler and
one way to fit a length instead of a dozen copies, and code that nothing ran is gone.
NovaSR and UniverSR lost their own copies too and have not run since: not installed here.

Not merged: `declip` drawing its 10 s blocks side by side. Same output, but no gain could be
shown on a busy computer (8 s clip: 3.3 to 5.5 s of processor time before, 3.3 to 4.6
after). To measure on more than one block when the computer is quiet.

**Sounds made up in silence, 2026-12-25.** The first whole track restored (a 56-minute
call, `route` → RE-USE → Sidon) had lost twelve short "mm" replies that no 10-second clip
had shown. Cause: `reuse.spoken` put silence 45 dB under the minute's 95th percentile, and
for someone who mostly listens that percentile is silence too. RE-USE got all of it and
made sounds of up to -20 dBFS where the recording had -101. It now measures from the
loudest fifth of a second. In six of that call's minutes, original sounds over -45 dBFS
that the result lacked went from 15 to 1, and made-up sound from 5.1 to 0.7 s, what is
left at -39 dBFS or less. Over the whole call, in the finished file:
lost sounds 20 to 5 (each 0.22 s or less), made-up sound 9.5 to 1.0 s, the loudest at -40 dBFS.
Not yet heard by anyone. Tried and dropped: putting back whatever Sidon left out
(`keepvoice`); after the fix, two of the four sounds it brought back were made up. It came
back on 27 December, now checking the recording too: see "Left here".
Lesson: clips for listening are full of speech, so check whole tracks as well.

**Second security pass, 2026-12-25.** Fixed, each with a test that failed first: another
website could read a served listening page by pointing its own name at this computer (DNS
rebinding); Colab runs left a packed copy of the voices here and, after Ctrl-C, a running
VM with the originals; AudioSR's worker was handed every exported token; two downloads
wrote into one file and a dead connection hung for ever. CI's actions are pinned to
commits. The plug-in's WAV reader took 40,000 damaged files under sanitizers without a
fault. Open: AudioSR itself has not run since its environment was cut down; its libraries
may download on their own whatever `EARSHOT_NO_DOWNLOAD` says; the listening page loads
its fonts from Google; the plug-in leaves a recording in `/tmp` if the DAW crashes.

**Security audit, 2026-12-24.** Fixed: listening pages were served to every network
by default (now this machine only, `--host ADDRESS` for more), another website could
put picks in `votes.jsonl`, a negative Content-Length held a thread for ever, and
the workflows did not limit their token. Clean: no keys or audio in the git history,
93 locked packages with one known hole (Pillow's `ImageMath`, not used here, no fix
out). Podcast guests are now `guest-a` to `guest-e` in every file; `names.json` beside
the recordings (never committed) says who. Git history and the pushed branch of
PR 64 still name them. Open, for the owner: `main` has no branch protection.
Accepted: Sidon's TorchScript and the pinned checkpoints can run code by design, so
their checksums are what protects us.

**Listening pages** (`earshot listen DIR --serve PORT --host ADDRESS` keeps picks):
`out/kuuntelu-versus` (8782), `out/kuuntelu-puhdas-ja-huone` (8783),
`out/kuuntelu-sidon-savy` (8784).

---

## Where it stood, 25 August 2026

The bench works, six engines are wired up and four have been measured on real
podcast material. Every number quoted anywhere in this repo came from that
material on an Apple M2, not from a vendor's claim or a paper.

| engine | what it is | measured |
|---|---|---|
| `passthrough` | control; also `passthrough:6` for a pure gain | yes |
| `vst3:` | any VST3/AU, via pedalboard. The commercial baseline | yes |
| `lavasr` | bandwidth extension, Vocos, Apache-2.0, vendored | yes |
| `deepfilternet` | denoise only, PyTorch, `:N` bounds attenuation | yes |
| `chain:a+b` | engines in series, contract checked between stages | yes |
| `router:e` | the adaptive one: engine only where the input is empty | yes |
| `dehum[:50\|60][@bw]` | mains hum and buzz, all harmonics fitted at once; with `@bw` the first, per-harmonic version | on EARS |
| `deplosive[:corner]` | dynamic low band against the speaker's own balance | on EARS |
| `highpass:N` | the global filter `deplosive` has to beat | on EARS |
| `declip` | clipped samples rebuilt from a sparse spectrogram and a linear predictor (since 2026-12-23; `declip:cubic` is the first version) | on EARS |
| `fillgaps` | lost packets and replayed buffers up to 80 ms, predicted from the voice on both sides | on EARS |
| `declick` | digital ticks under about 0.4 ms, same prediction | on EARS |
| `late` | late reverberation turned down, after `wpe` | on EARS, synthetic rooms |
| `keepzero:e` | puts a gate's digital silence back after `e` | listening only |

Seven result sets in `results/`, summarised by `earshot scoreboard`.

## What is actually known

**LavaSR nearly matches the commercial plug-in and preserves the voice
better.** +3.09 dB recovery on `narrowband-voip` against dxRevive's +3.82,
and it leaves the 1–4 kHz speech band completely untouched (`origin` +1.00
against +0.66) because it crossfades its output in above 4 kHz. It does not
denoise and does more harm than dxRevive on material that needed nothing.
This still holds: the `narrowband-voip` recipe has not changed.

> **The 77× against 7× does not hold.** It was measured by timing a single
> cold call. Speed now has its own pass — repeats back to back, median, with
> the spread beside it — and no figure taken the old way is comparable to one
> taken the new way. On an M1 Max under load LavaSR measures 43.6× at 1.1×
> spread. dxRevive has not been re-measured; it is not installed on that
> machine and cannot be automated there anyway.

**DeepFilterNet is the best denoiser here.** PESQ +1.96 on noise against
dxRevive's +1.01, preserving the speech band better. That part stands — it
was measured on `hiss`, which has not changed.

> **The leash is unverified.** "On reverberant speech it removes 60 dB of
> voice" was measured with a `reverb()` that also applied −28.1 dB of level,
> so the engine was working on a signal twenty times quieter than it should
> have been. Corrected, LavaSR's `room` numbers moved from −6.12 dB to
> +0.13 dB and its apparent +19.67 dB of added floor to +1.56. DeepFilterNet
> was not re-measured — it needs an extra that is not installed — so
> `deepfilternet:12` may be a leash on an artefact. ~~This is the most
> valuable single thing left to re-run in this repo.~~ **Re-run 22 September
> on EARS: it was the artefact.** Unbounded DFN takes 5.0 dB of speech on
> the corrected `room`, not 60; @20 dB takes 4.45 and recovers the most,
> +0.81 dB. Still to repeat on the podcast material.

**The router does what it was built to do, conservatively.** On material that
needs nothing it changes nothing at all — `origin` +1.00 in every band,
non-speech untouched. On `narrowband-voip` it recovers most of what an
always-on engine does (+0.35 against +0.42) while holding `origin` far higher.

> **The threshold is not the open question it looked like.** Measured at 25,
> 40 and 60 dB on real material, the margin barely moves anything: on
> `wideband-voip` all three give +0.00 to +0.02, and on `narrowband-voip` the
> recovery is 0.35 / 0.35 / 0.31 with `origin` high at 0.19 / 0.29 / 0.35.
> `CLIFF_DB` is not the lever. Note also that the margin was silently ignored
> until this was fixed, so the two `router-cliff*` result files cannot be
> told apart by anything they record.

**Chaining unconditionally makes things worse.** dxRevive → LavaSR scored
−6.12 dB on clean against dxRevive's −3.78: the second generative stage
overwrites the first's work with its own guess. Routing the second stage
fixes it exactly.

## 22 September 2026: repairs, EARS, and a listening page

Picked up from a planning spec written without knowledge of this repo. What
was taken from it, and what was not, is in the PR that added this section
(#9). In short: the spec's model-free repairs (hum, plosives, sparse
clipping) were built as engines; its architecture (DAG scheduler, device
workers, remote queue) was not, because nothing measured here needs it yet.

**The DeepFilterNet re-measure is done.** Corrected `room`, unbounded DFN
takes 5.0 dB of speech, not 60; the 20 dB bound recovers most (+0.81 dB).
Numbers in the README under *The denoiser*.

**Second-opinion material.** The session had no podcast audio, so it used
EARS (Meta, CC BY-NC 4.0): anechoic studio speech, 48 kHz, 107 speakers,
fetched from GitHub releases. Three speakers are in `material/local/ears/`
on the machine that ran it and nowhere else. It is English and anechoic,
which makes it good ground truth and a poor stand-in for a Finnish podcast
room. Do not commit it: NC is not compatible with this repo's licence.

**Listening.** `earshot listen DIR` builds the synced, loudness-matched page;
`scripts/listening_set.py` renders ten comparisons into `out/kuuntelu/`.
The set from this session is published as a private artifact for the owner.

**Blocked, not tried.** AP-BWE (Google Drive), FlashSR, Resemble Enhance,
VoiceFixer and ClearerVoice (Hugging Face) all host weights where the cloud
session could not reach. DeepFilterNet's own download URL also returned 403
there; its weights were taken from a sparse git checkout of the upstream
repository instead, which is the same file.

## 3 October 2026: four new candidates, and a first impression

UniverSR, NovaSR, UniPASE and AudioSR are wired as engines (see the README's
candidates table); none is benched yet. Two listening sets exist: `bwe`
(pp53 voices and the real 7.5 kHz call, rendered locally) and `bwe-ears`
(EARS, rendered on Colab via `scripts/colab.py`).

**First impression, not a finding.** The owner's quick listening: UniPASE
was usually the most promising. Not blind, not on headphones, and stated by
the owner as very preliminary. It is recorded so the next session knows
where attention is pointing, not as evidence. What would make it one:

- a blind listen on headphones, the page's *Sokko* mode;
- a speaker-similarity probe, since UniPASE resynthesises everything and
  keeps no sample of the input — `origin` will read near zero by design and
  cannot say whether the voice is still its owner's;
- its known fault measured on real material: it speaks into digital silence
  at −32.8 dBFS (contract kit), so gated audio wants `keepzero:unipase`.

**Blind picks, same day** (`votes.jsonl` beside each set, Sokko on, owner,
15:08–15:14 Helsinki). One best take per comparison, on EARS voices:

| set | comparison | picked |
|---|---|---|
| calls-ears | VoIP call, p001 | UniPASE |
| calls-ears | VoIP call, p008 | UniverSR (4 s chunks) |
| calls-ears | overload | declip → UniPASE |
| calls-ears | overload on a call | UniPASE |
| bwe-ears | telephone band, p001 | UniPASE |
| bwe-ears | telephone band, p002 | UniPASE |
| bwe-ears | wideband call | UniPASE |
| bwe-ears | platform upload | UniPASE |

UniPASE 7 of 8, blind this time, and LavaSR, NovaSR, AudioSR and every
router variant never picked. Still one listener and one voice per damage,
and the speaker-similarity question above is unanswered: the picks say
which sounded best, not which still sounds like its speaker.

**The pp53 set (`out/kuuntelu-bwe`), blind, same day.** Saved picks:
UniPASE behind the router on the guest A call, plain UniPASE on the wideband
call, `keepzero:unipase` on the real call. The owner's spoken notes named
four takes terrible or worst (clean microphone, guest A call, platform, real
call), and all four were the broken UniverSR — heard blind, before anyone
had said it was broken. Everything else on the clean microphone "sounds
pretty much the same", which is what a clean input should do.

Mapping a spoken "Otto E" to a take by recomputing the page's shuffle went
wrong twice: the page shuffles in JavaScript doubles, and an exact Python
copy diverges once the product passes 2^53. The saved picks carry the
real take; trust those, or reproduce the float arithmetic.

**The podcast repairs set (`out/kuuntelu-podcast`), blind.** On the guest A
room the owner's best pick was *the damaged take*: every DeepFilterNet
setting was worse than doing nothing ("all bad"). On hiss, unbounded
DeepFilterNet. Nothing on the bench is built for dereverberation;
UniPASE (trained with reverberation) and VoiceFixer are the next to try.

**The body set (`out/kuuntelu-body`), blind.** Plain UniPASE was picked
over UniPASE → Body on all three comparisons with a pick (guest A call,
landline, real call). The body probe says the repair restores most of the
missing low end (−20 → −5..−8 dB); the ear did not prefer it. Unknown
whether the synthesised harmonics sound artificial, or whether UniPASE's
own low end was already enough — untested.

**Speaker similarity says the opposite of the ear** (`earshot.speaker`,
WeSpeaker ResNet34, cosine to the clean original, each take minus the
damaged input of the same comparison, all rendered sets): plain UniPASE
−0.041 median, worse than the damage it was given in 13 of 16
comparisons (worst −0.179); UniPASE behind the router +0.001, better in 11
of 13; LavaSR −0.026; UniPASE → Body −0.052. The owner's blind favourite
is the take that moves the voice furthest from its owner — the trade the
project's rule is about. The router keeps the speaker's own signal below
the band edge and with it the identity. One embedding model, few
comparisons per engine: a strong lead, not a verdict. The broken UniverSR
scored −0.81, so the probe sees a voice that is gone.

**Correction (2026-10-04): the pp53 bench tables first reported here showed
one excerpt, not six.** Result files hold a row per excerpt and no summary
row; the summary script kept the last row. `scripts/summarise_results.py`
now averages them. True means over six pp53 excerpts (log-spectral gain dB /
speaker change):

| damage | UniPASE | Sidon | LavaSR |
|---|---|---|---|
| clean | −3.47 / −0.167 | −4.46 / −0.226 | −2.71 / −0.139 |
| room (the hall) | +0.94 / −0.194 | +0.27 / −0.070 | +0.11 / −0.109 |
| wideband-voip | +1.36 / −0.111 | +1.55 / −0.164 | −1.63 / −0.126 |
| narrowband-voip | +0.21 / −0.168 | +0.88 / −0.120 | +0.27 / +0.019 |
| voip-call | +0.77 / −0.135 | +1.54 / −0.120 | +0.33 / −0.115 |
| landline | +0.63 / −0.057 | +0.04 / −0.111 | +0.13 / +0.025 |
| overload | −1.46 / −0.142 | −2.58 / −0.196 | −1.15 / −0.129 |
| overload-call | +0.99 / −0.095 | +1.46 / −0.091 | +0.36 / −0.106 |

What survives: Sidon leads on calls, UniPASE on room and landline, both
harm clean audio. What was wrong: the margins, and both move voices further
from their owners than first reported (−0.06 to −0.23, not −0.03 to −0.16).
The route evaluations (`results/2026-10-04-route-*`) averaged directly and
stand. Body after the engine: Sidon brings narrowband to −0.9 dB and
landline to −1.4; UniPASE leaves −15.4 and −19.7.

**UniverSR, properly wired, on the call damages** (three pp53 excerpts,
`results/2026-10-04-*-callband-pp53-m1max.json`): −1.77 to +0.14 dB where
Sidon gives +0.52 to +1.34; speaker unchanged because it changes little;
no low end restored; 0.05× realtime on the CPU. Out of the route.

**Identity loss is not spectral tilt** (2026-10-04, negative result). The
research suggested part of UniPASE's speaker-similarity loss might be
long-term spectrum, since speaker embeddings shift strongly under EQ. Tested
in the best case — each UniPASE take EQ-matched (third-octave, ±12 dB) to the
*original's* own spectrum: median cosine 0.817 → 0.823, change +0.000,
better in 8 of 16. LavaSR +0.003. The drift lives in finer structure than
an EQ reaches, so a per-speaker profile would have to condition the model,
not post-filter its output.

**The `room` recipe was a hall, and WPE is the first thing that helps a
real room** (2026-10-04). `room`'s impulse response measures a direct-to-
reverberant ratio of −12.3 dB at RT60 0.6 s: a distant microphone in a hall,
nothing like a podcast guest — which reframes every "nothing helps on room"
result so far, the owner's "all bad" included. Two realistic recipes now:
`room-laptop` (0 dB) and `room-near` (+6 dB). On five EARS excerpts:

| engine | room-laptop SIG / LSD / speaker | room-near SIG / LSD / speaker |
|---|---|---|
| damaged | 2.36 / — / — | 3.11 / — / — |
| WPE (60 taps) | 2.92 / +1.10 / **+0.011** | 3.36 / **+2.17** / **+0.024** |
| UniPASE | 3.61 / +1.95 / −0.112 | 3.63 / +0.42 / −0.091 |
| Sidon | 3.55 / **+2.80** / −0.101 | 3.51 / +1.23 / −0.103 |
| WPE → UniPASE | 3.63 / +1.97 / −0.078 | 3.63 / +1.26 / −0.052 |

(clean SIG 3.46.) The generative models clean a room further but cost a
tenth of speaker similarity; WPE moves the voice *towards* its owner. The
route now sends rooms to WPE, with WPE → UniPASE the stronger option.

**Every UniverSR take in that first listen was broken** (fixed in ceab298).
The engine handed upstream's `enhance()` 48 kHz audio labelled with the
band's rate; upstream takes an array to be at that rate, so speech came out
stretched six-fold — 1–3 kHz 49.7 dB down, 40–80 Hz 50 dB up. The UniverSR
takes in `out/kuuntelu-bwe` and the first Colab `bwe-ears` are invalid, and
so is the "+7 to +25 dB of low end" once reported for it. The contract kit
checks length and alignment, not content; a test now requires the speech
band through at r > 0.95. The lesson for every new engine: check that it
returns the input where it claims to keep it, not only that it returns
the right number of samples.

## 4 October 2026, night: a route instead of a model

The research survey (`docs/research/`) said no single open model beats
UniPASE outright and that the URGENT winners kept more of the original. The
night's work built that: **`route`**, which measures the input and sends each
damage to the engine that measured best on it, and passes clean audio
through bit for bit.

- **Gate** (`gate:<engine>`, `earshot.engines.gate`): band edge under 10 kHz,
  ≥0.3 % of samples at the peak, ≥1 % exact zero, DNSMOS SIG under 2.45
  (rooms), quiet-frame flatness ≥0.54 (white hiss), and what MossFormer2
  would remove above −12 dB (real backgrounds). Clean audio untouched on
  every held-out EARS excerpt (five — the two EARS sets share them, and an
  earlier count of ten counted each twice); one clean pp53 excerpt of five touched by the
  isolation detector (its speaker cosine after isolation 0.874).
- **Route defaults**, each measured on five EARS excerpts: missing band →
  Sidon; room → WPE then MossFormer2; clipping → declip; hiss and
  backgrounds → MossFormer2; gated silence → keepzero:unipase.
- **New engines**: Sidon, WPE (nara_wpe, 60 taps), MossFormer2 SE 48K
  (vendored), and DNSMOS as `earshot.quality`.
- **New damage**: `room-laptop` and `room-near` (the old `room` is a hall,
  DRR −12.3 dB), and real backgrounds `office`, `kitchen`, `cafeteria` from
  DEMAND.
- **Negative result**: an EQ match does not recover UniPASE's identity drift.

Route against single models (ten damages, EARS, `results/2026-10-04-route-
vs-models-ears-m1max.json`): mean log-spectral gain +2.37 dB against
UniPASE +1.16 and Sidon +1.77; mean speaker change −0.017 against −0.046 and
−0.063. Not yet heard by anyone — the morning `versus` set has it beside
UniPASE and Sidon on the pp53 voices.

**On the podcast voices too** (`results/2026-10-04-route-vs-models-pp53-
m1max.json`, five pp53 excerpts, thirteen damages): route +2.13 dB mean,
speaker −0.049 (worst −0.101); UniPASE +1.26 / −0.119 (worst −0.197); Sidon
+1.34 / −0.104 (worst −0.160). DNSMOS OVRL favours the resynthesisers (+0.71
Sidon, +0.46 route) — the predicted trade.

**A scoring trap found doing it.** The pp53 "clean" tracks have real room
tone. When the route isolates the voice — what the owner asked for — the
bench scores the removed ambience as damage against that reference (clean
−0.79 dB, office −0.49). For the goal "only voices", the reference itself
must be voice-only before it can be the target; until then, recovery on
pp53 under-credits isolation.

**Sidon warbles** (owner, blind listening, 2026-10-04). Sidon won the room
comparisons 4 of 4 but has "a small irritating feature", identified as a
warble. Measured against the originals on twelve pp53 comparisons: a tone
shift (body +2.2, 800–2500 Hz +2.7, top −1.2 to −2.5 dB — `tonematch:sidon`
undoes it) and pitch wobble reduced to 0.65–0.81 of the original's; no
envelope flutter and no 50 Hz frame-rate peak (+0.4 dB), so the warble is
probably phase or pitch behaviour of the vocoder. Unresolved: whether
upstream's CUDA export, which their demo uses, warbles too — it will not
run on a CPU, so the comparison needs a GPU or the authors' Space.

## 23 December 2026, night: repairs without a model

`declip` was rebuilt and `fillgaps` added; numbers and limits are in the
README under *Repairs that need no model*. `route` uses both, also for damage
too light for its thresholds, since neither changes an intact sample. All on
EARS studio speech, by metrics only: **nobody has listened to either yet**,
speaker similarity and DNSMOS were not measured, and no model engine was run.

- **To check on the M1:** `route` on real files, `earshot bench` with
  `overload` and `packet-loss` for speaker similarity, and whether
  `chain:fillgaps+unipase` beats UniPASE's own concealment.
- **`narrowband-voip` has no packet loss in it** (`degrade.dropout` only dips
  at the ends of each hole). Fixing it means running every engine on it again.
- **Clipping behind a codec: repairable, but not safely found.** Opus rounds
  the plateaus off, so `declip` sees nothing. Exploratory, four EARS excerpts
  at 12 dB over, scored against the undamaged speech through the same codec:
  given the true rail and treating everything above 80 % of it as clipped,
  PESQ went 2.63 → 3.50 at 64 kbit/s and 2.53 → 2.80 at 24. Finding the rail
  from the pile-up in the amplitude histogram did not separate: over eight
  excerpts clean speech scored up to 1.22 and clipped speech at 64 kbit/s as
  low as 1.07. Not built. A setting the producer turns on by ear would avoid
  the detector.

## What is not known, in priority order

**1. ~~Whether any of this holds on real VoIP.~~ Answered — see the README's
*What the material actually is*.** Sixteen files were measured. The answer
was neither of the two options this section offered: the platform's "local
uploads" are lossily encoded, cutting at 14.0–15.6 kHz with a stopband ripple
of 0.3 dB that no room produces, and exactly one file is a genuine
codec-limited call at 7.5 kHz. A `.wav` extension proved nothing.

The dominant defect turned out to be one no recipe modelled: the silence is
exact digital zero, 8.0 to 57.8 per cent of every platform file against
nothing at all in the studio tracks. `platform-upload` models it now.

What remains open here is narrower and still matters:

- **The ground truth is two speakers, not sixteen files.** Only `guest-a` and
  `guest-b` are genuinely full-band. Everything else can support unreferenced
  probes only, because damaging an already-encoded file measures recovery
  toward a ceiling that is not there.
- **No clean-and-damaged pair of the same speech exists**, and the owner
  believes none can: every remote platform encodes on the way in. The one
  near-pair found — a Zencastr WAV against its own MP3 backup — is two
  encodings, not clean against damaged, and the WAV cut *lower* than the MP3.
- **`origin`'s `air` band is 14–20 kHz**, which sits inside the stopband of
  every platform file. On that material the column correlates two noise
  floors and means nothing. It has not been guarded against.

  > **Guarded, 20 December 2026 — and the description above was half
  > wrong.** Measured on eight EARS excerpts (four speakers, 10 s each;
  > `results/2026-12-20-origin-band-guard.json`): with everything above
  > 14 kHz removed, the 14–20 kHz band filter still delivers −52.6 to
  > −42.3 dB against the whole signal, where untouched speech gives −45.7 to
  > −35.8 dB. That is not a noise floor. It is the skirt of the band *below*,
  > and the column was reporting 12–14 kHz under the name of air. Only
  > 7–14 per cent of that power is inside the band (untouched: 65–81).
  > `origin` now returns no number for a band that neither the engine's
  > input nor its output holds (`probes.ORIGIN_MIN_SHARE`,
  > `ORIGIN_MIN_LEVEL_DB`); an engine that fills the band is still reported.
  > Across the recipes this blanks six cells for an engine that changes
  > nothing: `air` on `platform-upload`, `wideband-voip`, `voip-call` and
  > `overload-call`, and `high` and `air` on `landline`. Every one of them
  > used to read +1.00.
  >
  > Not measured: the platform files themselves, which are not in the cloud,
  > and any model engine — only `passthrough`, `declip`, `dehum:50` and
  > `body` ran. A cut at 15.6 kHz straddles the threshold (share 0.44–0.60),
  > so the highest-cutting platform files may still report. `stability` uses
  > the same band filters and is not guarded.

**2. ~~The router's threshold.~~ Measured, and it is not the lever.** 25, 40
and 60 dB were compared on real material and barely differ; see the
correction above. What the router does need is a reason to engage on gated,
band-limited platform audio at all, which is a different question from where
its threshold sits.

**3. Whether the numbers match what anyone hears.** Still open, and now the
most useful thing an owner can do that an agent cannot. `out/kuuntelu/` holds
47 takes across 10 comparisons and an `index.html` that plays them in sync so
switching is instant — reload-and-restart A/B cannot answer a timbre question.
Four comparisons carry a specific prediction: LavaSR's +34.54 dB of added
floor on `platform-upload`, whole-file against chunked, the real 7.5 kHz call,
and whether −2.92 dB on untouched material is audible at all.

**4. Whether chunked restoration is good enough.** It is not the same as
whole-file processing and cannot be: LavaSR is deterministic but neither
linear nor local. Chunked against whole-file is −22.0 dB, and that is not the
crossfade — no overlap at all measures −26.1 dB. Only ears can settle which
is better.

## Traps

**Do not edit anything in `src/earshot/vendor/`.** A test fails if the hash
moves, because the results name an unmodified project. Patch at the call site.

**A vendor bump must arrive with new bench results in the same change.**
Different code means different numbers.

**Weights are never committed.** They are fetched and checksummed.
`EARSHOT_NO_DOWNLOAD=1` must keep working; CI sets it.

**CI has no extras and no network.** Anything requiring onnxruntime, torch, a
plug-in or ffmpeg must skip with a stated reason. A test that reaches through
`engines.load()` to check a fetcher message will pass locally and fail in CI —
that happened; ask the fetcher directly instead.

**Two failed experiments are recorded so they are not repeated:** a knee-based
edge detector (`router.py` docstring) and unconditional chaining (README).

**A parameter that is accepted and ignored puts a number in the record that
never reached the code.** This happened twice: `router:<engine>@<margin>` was
parsed, stored and written into the result notes while the edge detector read
the module constant, and `RouterEngine.name` did not carry the margin, so a
run at three thresholds filed 111 rows under one name and averaged three
engines together. Check that a knob moves an output before trusting a result
that names it.

**A degradation can model two damages at once and nobody notices.** `reverb()`
applied −28.1 dB along with the reverberation. Every recipe is now checked by
`test_a_recipe_is_damage_and_not_a_fader`, which asserts no recipe smuggles a
level change past the ones that level on purpose.

**A recipe calibrated on one material can do nothing on another.** The
`platform-upload` gate sits 18 dB under the speech because podcast room tone
sits 22 dB under; EARS pauses sit 18 dB under, and on EARS the gate never
closed. The bench ran, produced a full table, and measured a 15 kHz
low-pass. Check that a damage did what its name says (here: the fraction of
exact zeros) before reading a table about it.

**LSD cannot see hum.** A few narrow bins vanish into a band average: dehum
scored +0.01 dB of `gained` while removing 6.6 dB at the harmonics. The
`tonal` probe measures the lines themselves.

**Synthetic material fools the hum detector.** `probes.default_material` is a
pulse train that dwells near 450 Hz long enough to look like a ninth
harmonic. Tests that need "no hum" use a gliding tone instead.

**Fading a chunk in place rewrites the caller's array.** An engine that
returns its input unchanged returns a *view*. This nearly shipped in
`process_in_chunks` and would have damaged the file being restored, with 0.38
of error at every seam.

**Memory scales with the length of one `process()` call, not with the file.**
LavaSR needs 0.30 GB for 5 s and 1.41 GB for 160 s. `restore` chunks by
default because of it; `--chunk 0` restores the old whole-file behaviour.

## Running it on another machine

Almost nothing needs copying. That is deliberate.

```bash
git clone git@github.com:ollisulopuisto/earshot.git
cd earshot
uv sync --extra dev
uv run pytest -q                 # 110 pass, 1 skipped, no models needed
uv run earshot bench             # synthetic material, works immediately
```

Then, as needed:

```bash
uv pip install -e ".[lavasr]"          # onnxruntime; 58 MB fetched on first use
uv pip install -e ".[deepfilternet]"   # PyTorch, ~2 GB; weights fetched on use
uv pip install -e ".[perceptual]"      # PESQ and STOI
uv pip install -e ".[vst3]"            # pedalboard, for the commercial baseline
```

**Model weights do not need transferring.** `earshot.fetch` downloads them on
first use and verifies every one against a digest recorded in the repo, so a
second machine gets provably identical models. DeepFilterNet fetches its own
into `~/Library/Caches/DeepFilterNet`.

What does need attention on a second machine:

- **ffmpeg**, for the real-codec damage recipe. Without it that recipe skips
  with a reason rather than failing.
- **dxRevive**, if the commercial baseline is wanted. It is licensed
  separately and its models live in `/Users/Shared/Accentize/`.
- **Material.** The podcast audio lives in Dropbox and much of it is
  online-only; it has to be materialised before the bench can read it.
- **Memory, if the machine is loaded.** The bench peaks around 2 GB and
  `restore` around 3.4 GB on a full episode. On a machine with little free
  memory, background runs get killed by jetsam while foreground ones survive
  — that happened twice on the second machine, which had 20.7 GB wired by a
  VM and local models and 600 MB of swap left. Run the bench in the
  foreground there.
- **Never sync `.venv`.** It is 778 MB of platform-specific binaries with
  absolute paths in them, and a venv that syncs between machines half-works in
  ways that waste an afternoon. Both project venvs have been marked
  `com.dropbox.ignored`; undo with `xattr -d com.dropbox.ignored .venv`.
- `out/` is gitignored and holds the owner's audio. It reaches a second
  machine through Dropbox, not through git, and it should not be committed.

## The destination

An RX-Connect-style bridge plugin — issue #8 has the full reasoning. Not a
real-time plugin: everything here is offline by construction, which is the
contract the bench rests on. Not yet, either: the engines are still moving.

Final Cut is already served by the sister project `autoraffkat`, which
processes offline and redirects assets. The bridge is for Logic, Hindenburg
and everything else.

## The one rule worth repeating

Four times in the session that built this, something was valid, accepted and
silently wrong — XML that passed the DTD and did nothing, a metric that
reported an engine losing where it gained, a determinism check that was wrong
twice, a program trim that was normalised away by the next stage. Every one
was found by measuring the output rather than trusting the code.

Measure first. A claim without a number is not a finding.

## Restore batch reliability, 29 October 2026

Source PR prepared from main 08ac7c2: per-file read/process/write/measurement
failures are summarized while later inputs continue; target collisions are
refused before processing; directory discovery excludes generated bracket-suffix
outputs only when a base exists beside them, not in another folder. Regressions
cover a corrupt input, unwritable target, duplicate target names, repeat restore
and cross-directory bracketed source. No resume/skip, model or sample-contract
changes. Independent no-download Linux test pass: 301 passed, 28 skipped; model,
private-material and native/listening acceptance are not implied. Human merge
remains the next gate.

## 2026-10-29: streaming restore PR review

Independent application onto609407a:322passed28skipped with
EARSHOT_NO_DOWNLOAD=1. The first candidate left a valid truncated final output
when an engine failed on chunk2; rejected before publication. Revised candidate
uses sibling temporary output, atomic replace, finally cleanup, and parent
creation. Independently replayed late failure, previous-target preservation and
KeyboardInterrupt: no partial final result, old bytes intact, no partial leaks.
Tests compare gain/filter chunk outputs within PCM24quantization, not real model
quality/listening or Mac performance. Four-minute Linux synthetic VmPeak test
passes;102MB/23MB are worker measurements, not a new native/model claim.
Human merge pending; no weights, new service, workflow, release or model run.

## 25 November 2026: listening shortcut ownership

Branch fix/listening-shortcut-ownership from main d88f943; version26.11.25.1. Central inline registry keeps each generated listening page self-contained. Bare Space/arrows/digits operate the active comparison or first comparison, while modifiers, IME, focused text/controls and visible dialogs retain their keys. Actual listener VM test first reproduced Option-Space playback, now passes the modifier/focus/dialog/IME matrix and visible take bounds. Existing listening-page generation and vote tests:9pass. No DSP/model quality change, native plugin build, audio quality or real browser acceptance claim. Own adversarial review traced active comparison, blind visible-order mapping, seek bounds and generated HTML packaging. PR only.

Review follow-up FIND-earshot-43-1: controls now own only native activation, while arrows and take digits still work after a button/seek-bar click. Focused comparison wins over the active/default comparison, so a focused bar seeks its own audio. Text/select/editable fields still own every key. Focused-button/bar VM acceptance reproduced the blocked-arrow regression, then passes. Existing9listeningtests pass; real-browser acceptance still unverified.

## 2026-12-23: hum and ticks without a model

`dehum` is now a joint fit (`engines/comb.py`); `declick` is new. Numbers in
`results/2026-12-23-dehum-locked-ears.json` and `-declick-ears.json`, from the
scripts of the same names. Tuned on EARS p001-p003, p004 held out. Added hum
and added ticks only: no real recording with either has been heard or measured.

- Open in `dehum`: in 11 of 80 fits under 8 dB was removed, the least 3.4 dB.
  Some are the quietest buzz; the poor fits examined while developing had lost the frequency for part of the file: the best
  starting track was over 0.1 Hz off somewhere, and refinement does not
  recover from that. More starts helped (27 of 72 poor fits down to 1 on a
  separate drift set) and cost time.
- Open in `declick`: ticks over 0.4 ms, and telling a cable from a mouth.
- A held musical note is refused by requiring neighbouring harmonics, not by
  strength; steady tones score as high as hum does.

### Congested streams, low bitrates and rooms

`scripts/measure_stream_room.py`, `results/2026-12-23-stream-room-ears.json`.

- **Skipped samples** (a buffer overrun): the lost time cannot be put back
  without moving everything after it, which the contract forbids. What can go
  is the tick at the joint; `declick` finds 141 of 253, with 15 false.
- **Low bitrate**: nothing was built. An equaliser told the original spectrum
  changes Opus at 12 to 24 kbit/s by 0.03 PESQ or less and makes 6 kbit/s
  worse. What is missing varies from moment to moment; that is a model's job.
- **Concealed loss** (the call software has already stretched or faded over
  it) leaves neither zeros nor an exact replay, so nothing here finds it.
- **Rooms**: `chain:wpe+late` needs a listening round and real rooms before
  `route` may use it.

# Custom TONEX Pedal build (local branch `custom/tonex-pedal`)

Local changes on top of OpenRig v1.6.2 (firmware v1.4.16) for the full-size TONEX Pedal (`ik129`).
The build is loaded into RAM only (`ik129_boot.py`); nothing here installs to flash. A power cycle
returns the pedal to the firmware installed on it, and clears the NAM and IR uploads below.

## Pedal features

- **ALT knobs.** Tap `PARAMETER` to toggle ALT. The printed ALT legends control:
  `REVERB` = reverb mix, `COMPRESSOR` = tremolo mix, `NOISE GATE` = chorus mix,
  `PRESENCE` = ping-pong delay mix, `DEPTH` = shared speed (clockwise: faster tremolo, shorter
  delay). A mix turned fully down bypasses its effect. Explicit knob assignments win
  (`fw/ik125_alt.h`).
- **MODEL browsing.** Main layer: steps NAM 1 through the distinct captures in the pedal without
  changing the preset, NAM 2, gain, cabs, effects or routing (`dsp_step_nam1`,
  `preset_store_step_nam1`). ALT layer: steps the IR reverb favorites.
- **IR Reverb (convolution).** Extended FX sub-model 7 (`fw/conv_rev.c`). Up to 4 s mono or stereo
  impulses, uploaded over SysEx `0x0F` (`fw/ir_reverb_upload.py`, the editor's
  **Reverb > Extended > IR Reverb (Convolution) > Load reverb WAV...**). Ten favorites are kept in
  SDRAM for `ALT + MODEL`. Parameters: Pre-delay, Tone, Level, Mix. New presets use it at Mix 24.
- **USB input 3 (dry DI).** In 24-bit High-Speed USB mode the pedal records stereo wet on inputs 1/2
  and the raw guitar (before input trim, amp and effects) on input 3. The desktop DI looper uses it.
- **Editor.** `cargo build -p tonex-one-software --features custom-pedal-ram` makes Step 1 RAM-boot
  this local image on a TONEX Pedal, and loads `megadsp-favorites/ir-pedal` as the IR favorites.

## Loading

```bash
python tonex-one/nam-a2/fw/build_and_boot.py --board ik129 --build-only
../megadsp-favorites/load_pedal.sh   # RAM-boots, uploads NAM and IR favorites, enables reverb
```

`deps/` (NXP headers, `tone3000-embedded`) and `bench/inline_fmaxf.h` are local build
dependencies and are not committed.

## IR Reverb engine status

The engine is non-uniformly partitioned convolution (five levels, partitions doubling by 4x).
Levels 2-4 (the tail) run in the main loop's idle time between audio blocks; the audio block
catches up a tail job from its last measured cost when idle time falls behind. All spectra and
code live in SDRAM.

Current settings on the pedal (`build_and_boot.py`, `ik129_sources`):

| Setting | Value | Effect |
|---|---|---|
| `CR_D=2` | 24 kHz engine | Wet path flat to 9.3 kHz, -6 dB at 10.5 kHz |
| `CR_FIRST=2` | Levels 0-1 skipped | Wet starts 16 ms after the dry signal (minimum pre-delay) |

Measured on the pedal with one NAM capture, Mix 24, 12-frame blocks:

| Case | Dropped tail jobs | Underruns | CPU avg |
|---|---|---|---|
| Before (zero latency, 3 s impulse) | ~7/s | 0 | 57% |
| 3-4 s impulses, 10 s each | 0 | 0 | 42-45% |
| 4 s impulse, 60 s | 0 | 0 | 48% |
| Switching all 10 favorites every 2.5 s | 0 | 0 | 42% |

IR STATUS (`0x0F 03`) replies are 79 bytes: dropped tail jobs at offset 54, audio blocks started
late at 63, favorites at 66-68 and each tail level's cycles per job / 256 at 69, 72 and 75
(see `docs/sysex-protocol.md`).

Known limit: at 24 kHz the reverb rolls off above ~9 kHz. A 4 s tail job on level 4 costs about
20 M cycles every 128 ms; most of that is waiting on SDRAM.

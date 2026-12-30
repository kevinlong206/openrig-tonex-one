# Custom TONEX Pedal build (local branch `custom/tonex-pedal`)

Local changes on top of OpenRig v1.6.2 (firmware v1.4.16) for the full-size TONEX Pedal (`ik129`).
This build is installed to the pedal's flash (below). Presets, captures and settings saved on it
persist; IR Reverb impulses are SDRAM-only and are reloaded after every boot.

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
- **Looper: stop at the end of the cycle.** In Looper mode, `A+B` stops all loops when the
  cycle (loop 1's length) ends: they fade out over its last 10 ms, so they are silent on the
  downbeat. The display shows `END STOP`; `A+B` again cancels (`STOP OFF`). `B+C` still stops at
  once, and the next tap restarts every loop from the top. SysEx: looper op 16.
- **USB input 3 (dry DI).** In 24-bit High-Speed USB mode the pedal records stereo wet on inputs 1/2
  and the raw guitar (before input trim, amp and effects) on input 3. The desktop DI looper uses it.
- **Editor.** `cargo build -p tonex-one-software --features custom-pedal-ram` makes Step 1 RAM-boot
  this local image on a TONEX Pedal, and loads `megadsp-favorites/ir-pedal` as the IR favorites
  after every boot (RAM or flash). Its Step 3 installs the app's release firmware, not this build.

## Loading

```bash
python tonex-one/nam-a2/fw/build_and_boot.py --board ik129 --build-only
../megadsp-favorites/load_pedal.sh   # RAM-boots unless OpenRig runs from flash; uploads favorites
```

## Installing to flash

`pod-midi`'s `install_firmware` example runs the app's Step 3 installer (`run_install`) with the
local images. It refuses without a verified stock backup of the same pedal, and the pedal must be
running OpenRig (RAM boot) first. The pedal verifies the written image's SHA-256 and keeps running;
SysEx `RUN` (`7F 52 55 4E`) or a power cycle then starts the installed build.

```bash
cd tonex-one/software
cargo run -p pod-midi --example install_firmware -- pedal \
  ../nam-a2/fw/build_ik129/ik129.bin ../nam-a2/fw/build_ik129/ik129.cold.bin \
  assets/firmware/boot_stub.bin assets/firmware/a2lite.namb \
  "$HOME/Library/Application Support/openrig/tonex-one/backups/tonex_pedal_stock_<id>.bin"
```

On a flash boot the cold blob is read from QSPI and `.ext_ocram` (IR Reverb code) is copied into
OCRAM2 from it, as on a RAM boot. Autosave starts off on a fresh install. Back to IK's firmware:
the editor's Restore with the same backup; footswitch B + power always reaches the ROM loader.

`deps/` (NXP headers, `tone3000-embedded`) and `bench/inline_fmaxf.h` are local build
dependencies and are not committed.

## IR Reverb engine status

The engine is non-uniformly partitioned convolution (five levels, partitions growing by 4x). On the
pedal it runs at the full 48 kHz with stereo impulses up to 4 s. Levels 2-4 (the tail) run in the
main loop's idle time between audio blocks; the audio block catches up a tail job from its last
measured cost when idle time falls behind.

Current settings on the pedal (`build_and_boot.py`, `ik129_sources`):

| Setting | Value | Effect |
|---|---|---|
| `CR_D=1` | 48 kHz engine | Full band, no resampling filters (`CONV_REV_D=2` builds the 24 kHz engine) |
| `CR_FIRST=2` | Levels 0-1 skipped | Wet starts 16 ms after the dry signal (minimum pre-delay) |

What makes 48 kHz fit (the first attempt overloaded at 85-115% CPU and dropped every level-4 job):

- **Code and FFT buffers in OCRAM2.** After `sdram_init` copies the cold blob out, its 208 KB
  staging area (`0x20248000`-`0x2027BFFF`) is free. The engine's code (`.ext_ocram`, `OCRAM_TEXT`)
  is copied there from the cold blob, and `ocram_alloc` hands out the rest for each level's FFT work
  buffer (8, 32 and 128 KB). Spectra, rings and twiddles stay in SDRAM.
- **No bit-reversed SDRAM gathers.** The forward FFT copies its input in order and bit-reverses it
  in place in OCRAM2; the multiply-accumulate writes the inverse FFT's input in natural order.
- **Chunk-major spectra.** X (input) and H (impulse) spectra are stored 16 bins at a time for every
  partition, so a chunk's data is contiguous. The sums for four partitions stay in registers.
- **eDMA for the multiply-accumulate.** Channels 5-10 (two per tail level) copy the next chunk from
  SDRAM while the CPU sums the current one: level 4 into DTCM (12 KB), levels 2-3 into OCRAM2.
  Loads are chains of 64-byte minor loops at the lowest channel priorities, and the codec's SAI
  channels are raised above them (`codec_ik129.c`), so audio DMA is never held up. A load that
  never completes turns DMA off for that level and the CPU path takes over. DMA reads SDRAM, not
  the CPU's write-back cache, so each new input or impulse spectrum slot is cleaned from the
  D-cache (`cr_dc_clean_slot`) before a load can read it; without that the reverb was garbled.

Measured on the pedal with one NAM capture, Mix 24, 12-frame blocks (48 kHz stereo):

| Case | Dropped tail jobs | Underruns | CPU avg (audio block) |
|---|---|---|---|
| All 10 favorites (0.6-4 s), 4 s each | 0 | 0 | 36-39% |
| 4 s impulse, 60 s | 0 | 0 | 45% (max 76%) |
| Switching all 10 favorites every 2.5 s, 40 s | 0 | 0 | 38% |

Per-job cost with a 4 s impulse (cycles): level 2 ~0.45 M every 8 ms, level 3 ~2.0 M every 32 ms,
level 4 ~15 M every 128 ms. In total the reverb takes about 39% of the 600 MHz core in idle time,
on top of the audio block's share. Heavier presets leave less idle time; a tail job that still
misses its deadline is dropped (counted in IR STATUS) rather than stalling audio.

IR STATUS (`0x0F 03`) replies are 79 bytes: dropped tail jobs at offset 54, audio blocks started
late at 63, favorites at 66-68 and each tail level's cycles per job / 256 at 69, 72 and 75.
PROFILE (`0x0F 07`) gives each level's per-phase cycles and the DMA state (see
`docs/sysex-protocol.md`).

Known limits: the multiply-accumulate is now limited by the FPU (about 40 cycles per bin and
partition, mostly fp16 conversions); the FFTs take about 18% of the core. DTCM stack headroom is
22.9 KB (minimum 12 KB).

SDRAM: the reverb takes 11.5 MiB (engine 4.2 MiB, 10-favorite bank 7.3 MiB; 6.5 MiB at 24 kHz) before
the looper claims the rest. Measured on the pedal, the looper pool is 3,817,608 stereo frames: about
79.5 s at 48 kHz, shared by the three loops (about 27 s more with the 24 kHz engine).

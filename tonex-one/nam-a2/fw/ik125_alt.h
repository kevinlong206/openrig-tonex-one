#ifndef IK125_ALT_H
#define IK125_ALT_H

#include "dsp.h"
#include "ik125_proto.h"
#include "ptype.h"

/* Printed legends, left to right: Reverb, Compressor,
 * Noise Gate, Presence, Depth. Only the last four have preset knob maps. */
enum {
    IK_ALT_REV = IK125_KNOB_GAIN,
    IK_ALT_TREM = IK125_KNOB_BASS,
    IK_ALT_CHOR = IK125_KNOB_MID,
    IK_ALT_PING = IK125_KNOB_TREBLE,
    IK_ALT_SPEED = IK125_KNOB_VOLUME,
    IK_ALT_NONE = FX_NUM_BLOCKS
};

typedef struct {
    uint8_t block, trem; /* speed: block is the delay, trem is the second target */
    uint8_t cc;
    const char *label;
} ik_alt_target_t;

static inline int ik_alt_builtin(const dsp_state_t *st, unsigned k) {
    if (k == IK_ALT_REV) return st->alt_layer && st->stomp_mode != 3u;
    return st->alt_layer && st->stomp_mode != 3u && st->stomp_mode != 4u &&
           k >= IK125_KNOB_BASS && k <= IK125_KNOB_VOLUME &&
           knob_map_get(&st->knobs, 1u, (uint8_t)(k - 1u)).block == KNOB_BUILTIN;
}

/* Prefer a playing instance over a bypassed one, then the native slot.
 * Resolve by effective type: e.g. a chorus in the Delay slot is still a chorus. */
COLD_TEXT static uint8_t ik_alt_find(const dsp_state_t *st, unsigned job) {
    uint8_t native = job == IK_ALT_REV ? FX_REVERB : job == IK_ALT_TREM ? FX_MOD2 : job == IK_ALT_CHOR ? FX_MOD : FX_DELAY;
    uint8_t best = IK_ALT_NONE;
    for (uint8_t b = 0; b < FX_NUM_BLOCKS; b++) {
        const fx_block_t *f = &st->fx[b];
        uint8_t cat = fx_effective_cat(b, f->model), sub = fx_sub_model(f->model);
        if (cat != fx_default_cat(native) &&
            !(job == IK_ALT_REV && cat == FXCAT_EXT && sub == FXEXT_CONV_REVERB)) continue;
        if (job == IK_ALT_TREM && sub != 3u && sub != 4u) continue;
        if (job == IK_ALT_CHOR && sub > 1u) continue;
        if (job == IK_ALT_PING && sub != 1u) continue;
        if (best == IK_ALT_NONE || f->enabled > st->fx[best].enabled ||
            (f->enabled == st->fx[best].enabled && b == native)) best = b;
    }
    if (best != IK_ALT_NONE) return best;

    /* The factory chain already has chorus and ping-pong, but its second
     * modulation slot is a bypassed Phase 90. Don't take over an edited one. */
    const fx_block_t *f = &st->fx[FX_MOD2];
    if (job == IK_ALT_TREM && !f->enabled && !st->tempo.div[FX_MOD2] &&
        fx_effective_cat(FX_MOD2, f->model) == FXCAT_MOD2 && fx_sub_model(f->model) == 0u &&
        f->p[0] == 34u && f->p[1] == 72u && f->p[2] == 64u && f->p[3] == 56u)
        return FX_MOD2;
    return IK_ALT_NONE;
}

static inline uint8_t ik_alt_mix_param(const dsp_state_t *st, uint8_t block) {
    return fx_effective_cat(block, st->fx[block].model) == FXCAT_EXT ? 3u : 2u;
}

/* Read-only until pickup has caught. Delay anchors the shared knob unless
 * only tremolo is playing, in which case catch its rate instead. */
COLD_TEXT static ik_alt_target_t ik_alt_target(const dsp_state_t *st, unsigned job) {
    ik_alt_target_t t = { IK_ALT_NONE, IK_ALT_NONE, 0u, "SPD " };
    if (job == IK_ALT_SPEED) {
        t.block = ik_alt_find(st, IK_ALT_PING);
        t.trem = ik_alt_find(st, IK_ALT_TREM);
        if (t.block != IK_ALT_NONE && (st->fx[t.block].enabled || t.trem == IK_ALT_NONE ||
                                      !st->fx[t.trem].enabled))
            t.cc = 127u - st->fx[t.block].p[0];
        else if (t.trem != IK_ALT_NONE)
            t.cc = st->fx[t.trem].p[0];
    } else {
        t.label = job == IK_ALT_REV ? "REVB" : job == IK_ALT_TREM ? "TREM" : job == IK_ALT_CHOR ? "CHOR" : "PING";
        t.block = ik_alt_find(st, job);
        /* Catch a bypassed effect's stored mix too, but not a phaser's mix. */
        if (t.block != IK_ALT_NONE && !(job == IK_ALT_TREM && fx_sub_model(st->fx[t.block].model) == 0u))
            t.cc = st->fx[t.block].p[ik_alt_mix_param(st, t.block)];
    }
    return t;
}

COLD_TEXT static int ik_alt_apply(const dsp_state_t *st, unsigned job, ik_alt_target_t t, uint8_t v) {
    uint8_t trem = job == IK_ALT_TREM ? t.block : t.trem;
    int result = PT_SAME;
    if (trem != IK_ALT_NONE && fx_sub_model(st->fx[trem].model) == 0u) {
        if (job == IK_ALT_TREM && v <= 2u) return PT_SAME;
        result = pt_switch_type(trem, 3u, 0u, NULL); /* Optical; remember the phaser */
        if (result != PT_OK) return result;
    }
    if (job == IK_ALT_SPEED) {
        if (t.block != IK_ALT_NONE) dsp_set_fx_param(t.block, 0u, 127u - v);
        if (t.trem != IK_ALT_NONE) dsp_set_fx_param(t.trem, 0u, v);
    } else if (t.block != IK_ALT_NONE) {
        dsp_set_fx_param(t.block, ik_alt_mix_param(st, t.block), v);
        dsp_set_fx_enable(t.block, v > 2u);
    }
    return result;
}

#endif

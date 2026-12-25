//! Element-order pins for the two token-layout helpers the diffusion
//! trainer feeds the MMDiT with (review: this seam was previously covered
//! only by doc comments — `mmdit_parity.rs` feeds pre-built tokens from the
//! golden, and every e2e assertion is invariant under a deterministic-but-
//! wrong permutation, so a scrambled layout would train "successfully" and
//! only diverge from real Krea 2 at interop time).
//!
//! The expected values are derived by independent index arithmetic (the
//! same semantics as `sampling.py`'s einops strings, expressed without
//! reshape/permute), plus hand-computed literals for human-readable spots.

use burn::tensor::{Tensor, TensorData};
use loractl_core::cpu_device;
use loractl_core::mmdit::{Mmdit, MmditConfig, Positions, krea2_positions, patchify};

/// `patchify` must be `sampling.py`'s
/// `rearrange("b c (h ph) (w pw) -> b (h w) (c ph pw)")`: tokens in row-major
/// patch-grid order, each token channel-major (`c`, then `ph`, then `pw`).
#[test]
fn patchify_matches_the_channel_major_rearrange() {
    let device = cpu_device();
    let (b, c, h, w, p) = (2usize, 2usize, 4usize, 6usize, 2usize);
    let (gh, gw) = (h / p, w / p);

    // arange input: value == flat index, so every output element identifies
    // exactly which input element landed there.
    let n = b * c * h * w;
    let input = Tensor::<4>::from_data(
        TensorData::new((0..n).map(|i| i as f32).collect::<Vec<_>>(), [b, c, h, w]),
        &device,
    );

    let out = patchify(input, p);
    assert_eq!(out.dims(), [b, gh * gw, c * p * p]);
    let out: Vec<f32> = out.into_data().convert::<f32>().try_into_vec().unwrap();

    // Independent derivation: out[bi][r*gw + col][ch*p*p + pr*p + pc]
    //   == input[bi][ch][r*p + pr][col*p + pc], with input value = flat index.
    for bi in 0..b {
        for r in 0..gh {
            for col in 0..gw {
                for ch in 0..c {
                    for pr in 0..p {
                        for pc in 0..p {
                            let token = r * gw + col;
                            let k = ch * p * p + pr * p + pc;
                            let got = out[(bi * gh * gw + token) * (c * p * p) + k];
                            let expect =
                                (bi * c * h * w + ch * h * w + (r * p + pr) * w + (col * p + pc))
                                    as f32;
                            assert_eq!(
                                got, expect,
                                "token ({r},{col}) k={k} (ch={ch},pr={pr},pc={pc}) of batch {bi}"
                            );
                        }
                    }
                }
            }
        }
    }

    // Hand-computed literals (batch 0): token 0 = patch (0,0) — channel 0's
    // 2×2 block, then channel 1's; token 3 = patch (1,0), i.e. input rows 2–3.
    assert_eq!(&out[..8], &[0.0, 1.0, 6.0, 7.0, 24.0, 25.0, 30.0, 31.0][..]);
    assert_eq!(
        &out[3 * 8..4 * 8],
        &[12.0, 13.0, 18.0, 19.0, 36.0, 37.0, 42.0, 43.0][..]
    );
}

/// `krea2_positions` must be `sampling.py`'s `prepare()`: text tokens all at
/// the origin `(0, 0, 0)`, image tokens at `(0, row, col)` in row-major
/// patch-grid order, identical across the batch.
#[test]
fn krea2_positions_match_the_prepare_grid() {
    let (txt_len, gh, gw, batch) = (3usize, 2usize, 3usize, 2usize);

    let pos = krea2_positions(txt_len, gh, gw, batch);
    assert_eq!(pos.dims(), [batch, txt_len + gh * gw, 3]);
    let pos = pos.values();

    #[rustfmt::skip]
    let one_batch = [
        0.0, 0.0, 0.0, // text
        0.0, 0.0, 0.0, // text
        0.0, 0.0, 0.0, // text
        0.0, 0.0, 0.0,  0.0, 0.0, 1.0,  0.0, 0.0, 2.0, // image row 0
        0.0, 1.0, 0.0,  0.0, 1.0, 1.0,  0.0, 1.0, 2.0, // image row 1
    ];
    assert_eq!(&pos[..one_batch.len()], &one_batch[..], "batch 0");
    assert_eq!(&pos[one_batch.len()..], &one_batch[..], "batch 1 identical");
}

/// The forward pads the sequence to a multiple of 256 with tokens at the
/// origin. A second batch row must keep its own positions behind the first
/// row's padding: each row of a batch gives what it gives alone.
#[test]
fn padded_positions_stay_with_their_batch_row() {
    let device = cpu_device();
    let cfg = MmditConfig::tiny();
    let model = Mmdit::init(cfg.clone(), &device);
    let (txt_len, gh, gw) = (3usize, 2usize, 2usize);
    let len = txt_len + gh * gw;
    let ramp = |n: usize, phase: f32| -> Vec<f32> {
        (0..n).map(|i| (i as f32 * 0.7 + phase).sin()).collect()
    };
    let img_shape = [1, gh * gw, cfg.channels * cfg.patch * cfg.patch];
    let ctx_shape = [1, txt_len, cfg.txtlayers, cfg.txtdim];
    let img = Tensor::<3>::from_data(
        TensorData::new(ramp(img_shape.iter().product(), 0.1), img_shape),
        &device,
    );
    let ctx = Tensor::<4>::from_data(
        TensorData::new(ramp(ctx_shape.iter().product(), 0.4), ctx_shape),
        &device,
    );

    // Same tokens in both rows, on different grids: only the positions differ.
    let row0 = krea2_positions(txt_len, gh, gw, 1);
    let row1 = Positions::new(row0.values().iter().map(|p| p * 3.0).collect(), [1, len]);
    let both = Positions::new([row0.values(), row1.values()].concat(), [2, len]);

    let run = |b: usize, pos: Positions| -> Vec<f32> {
        model
            .forward(
                img.clone().repeat_dim(0, b),
                ctx.clone().repeat_dim(0, b),
                Tensor::<1>::full([b], 0.5, &device),
                pos,
                Tensor::<2>::ones([b, len], &device),
            )
            .into_data()
            .convert::<f32>()
            .try_into_vec()
            .unwrap()
    };
    let (alone0, alone1) = (run(1, row0), run(1, row1));
    let batched = run(2, both);
    let max_diff = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
    };
    assert!(max_diff(&alone0, &alone1) > 1e-3, "the rows must differ");
    let (b0, b1) = batched.split_at(alone0.len());
    assert!(max_diff(b0, &alone0) < 1e-5, "row 0");
    assert!(max_diff(b1, &alone1) < 1e-5, "row 1");
}

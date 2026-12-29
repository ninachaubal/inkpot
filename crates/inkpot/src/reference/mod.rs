//! M1a: the CPU reference forward pass of Inkling 2 Mini (f32, readable, slow), the ruler every Metal
//! kernel of M1b is checked against. docs/MODEL.md describes what it computes.

pub mod attn_diag;
pub mod cmd;
pub mod config;
// S0: the bundled drafter (mtp.safetensors), forward only, for `inkpot ref --draft`.
pub mod draft;
// S0b: the DFlash2 draft (the only line S0b adds here; S0 adds its own for its drafter).
pub mod dflash2;
pub mod edit;
pub mod forward;
// R2: AVX-512 matrix products, bit-identical to ops::matmul_rows (Linux x86-64; see kernels.rs).
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", not(feature = "ref-portable")))]
pub mod kernels;
pub mod ops;
// K1: KV paste (cartridges), for `inkpot ref --paste`.
pub mod paste;
// S0/S0b: the drafters' taps (visits 5, 23, 41 and the final hidden), copied only when asked.
pub mod taps;
pub mod weights;

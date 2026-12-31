//! M1b: the forward pass of Inkling 2 Mini on the GPU (Metal), checked against the CPU reference.
//! `weights` places the tensors in the no-copy buffers over the file, `engine` plans the arena and
//! encodes a token, `check` compares every kernel with the reference's op on the same inputs, and
//! `cmd` is `inkpot run`. The kernels are `shaders/inkpot.metal`.

pub mod batch;
pub mod c2;
pub mod cartridge;
pub mod check;
pub mod cmd;
pub mod dflash2;
pub mod edit;
// T1's dump format lives in `crate::dist` (W1: `inkpot ref` writes it too, on Linux as well).
pub use crate::dist;
pub mod engine;
pub mod grouped;
pub mod mtp;
pub mod prefill;
pub mod rows;
pub mod verify;
pub mod weights;
pub mod z1;
pub mod z2;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_g2;
#[cfg(test)]
mod tests_b1;
#[cfg(test)]
mod tests_c1;
#[cfg(test)]
mod tests_c2;
#[cfg(test)]
mod tests_z1;
#[cfg(test)]
mod tests_s1a;
#[cfg(test)]
mod tests_cartridge;
#[cfg(test)]
mod tests_mtp;

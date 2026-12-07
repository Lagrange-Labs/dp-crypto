//! The one curve the GPU kernels are generated for (see `build.rs`).
//!
//! Every GPU code path names its types through this module, so switching curve is a change here
//! and in `build.rs`. Other curves still work with the CPU [`super::HyperKZG`]; `batch_poly_msm`
//! falls back to the CPU for them.

pub use ark_bls12_381::{Bls12_381 as GpuPairing, Fq, Fr, G1Affine, G1Projective};
/// The `ec_gpu` wrapper the multiexp kernel is instantiated with.
pub use ec_gpu::arkworks_bls12_381::G1Affine as GpuG1Affine;
/// The host-side layout of a G1 point handed to the kernel.
pub use ec_gpu_gen::Bls12381G1AffineM as G1AffineM;

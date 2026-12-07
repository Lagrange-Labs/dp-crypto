#[cfg(any(feature = "cuda", feature = "opencl"))]
fn main() {
    // One set of kernels per curve implementing `GpuCurve` (`src/arkyper/gpu_curve.rs`). Kernel
    // names are prefixed by their field, so both curves share one program.
    use ec_gpu::{arkworks_bls12_381, arkworks_bn254};
    use ec_gpu_gen::SourceBuilder;

    let source = SourceBuilder::new()
        .add_multiexp::<arkworks_bn254::G1Affine, ark_bn254::Fq, ark_bn254::Fr>()
        .add_poly_ops::<ark_bn254::Fr>()
        .add_multiexp::<arkworks_bls12_381::G1Affine, ark_bls12_381::Fq, ark_bls12_381::Fr>()
        .add_poly_ops::<ark_bls12_381::Fr>();
    ec_gpu_gen::generate(&source);
}

#[cfg(not(any(feature = "cuda", feature = "opencl")))]
fn main() {}

#[cfg(any(feature = "cuda", feature = "opencl"))]
fn main() {
    // Must match `src/arkyper/gpu_curve.rs`.
    use ark_bls12_381::{Fq, Fr};
    use ec_gpu::arkworks_bls12_381::G1Affine;
    use ec_gpu_gen::SourceBuilder;

    let source = SourceBuilder::new()
        .add_multiexp::<G1Affine, Fq, Fr>()
        .add_poly_ops::<Fr>();
    ec_gpu_gen::generate(&source);
}

#[cfg(not(any(feature = "cuda", feature = "opencl")))]
fn main() {}

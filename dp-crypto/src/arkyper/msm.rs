use std::borrow::Borrow;

use ark_ec::{AffineRepr, CurveGroup, scalar_mul::variable_base::VariableBaseMSM};
use ark_ff::PrimeField;
use ark_std::cfg_iter;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::poly::dense::DensePolynomial;

pub fn poly_msm<'a, A: AffineRepr>(
    g1_powers: &[A],
    poly: &impl Borrow<DensePolynomial<'a, A::ScalarField>>,
) -> anyhow::Result<A::Group> {
    let mut r = batch_poly_msm(g1_powers, &[poly.borrow()])?;
    Ok(r.remove(0))
}

#[cfg(not(any(feature = "cuda", feature = "opencl")))]
pub fn batch_poly_msm<'a, A: AffineRepr>(
    g1_powers: &[A],
    polys: &[impl Borrow<DensePolynomial<'a, A::ScalarField>>],
) -> anyhow::Result<Vec<A::Group>> {
    batch_poly_msm_cpu(g1_powers, polys)
}

#[cfg(any(feature = "cuda", feature = "opencl"))]
pub fn batch_poly_msm<'a, A: AffineRepr>(
    g1_powers: &[A],
    polys: &[impl Borrow<DensePolynomial<'a, A::ScalarField>>],
) -> anyhow::Result<Vec<A::Group>> {
    if let Some(r) = try_batch_poly_msm_gpu::<ark_bn254::Bn254, A>(g1_powers, polys) {
        return r;
    }
    if let Some(r) = try_batch_poly_msm_gpu::<ark_bls12_381::Bls12_381, A>(g1_powers, polys) {
        return r;
    }
    batch_poly_msm_cpu(g1_powers, polys)
}

/// [`batch_poly_msm_gpu`] when `A` is the G1 of `P`, `None` otherwise.
#[cfg(any(feature = "cuda", feature = "opencl"))]
fn try_batch_poly_msm_gpu<'a, P: super::gpu_curve::GpuCurve, A: AffineRepr>(
    g1_powers: &[A],
    polys: &[impl Borrow<DensePolynomial<'a, A::ScalarField>>],
) -> Option<anyhow::Result<Vec<A::Group>>> {
    use std::any::TypeId;

    if TypeId::of::<A>() != TypeId::of::<P::G1Affine>() {
        return None;
    }
    // SAFETY: `A` is `P::G1Affine` (checked above), hence `A::ScalarField` is `P::ScalarField`
    // and `A::Group` is `P::G1`: these casts are identities.
    let bases: &[P::G1Affine] =
        unsafe { std::slice::from_raw_parts(g1_powers.as_ptr().cast(), g1_powers.len()) };
    let polys: Vec<&DensePolynomial<'a, P::ScalarField>> = polys
        .iter()
        .map(|p| unsafe {
            &*(p.borrow() as *const DensePolynomial<'a, A::ScalarField>
                as *const DensePolynomial<'a, P::ScalarField>)
        })
        .collect();
    Some(batch_poly_msm_gpu::<P>(bases, &polys).map(|r| {
        r.into_iter()
            .map(|g| unsafe { std::mem::transmute_copy::<P::G1, A::Group>(&g) })
            .collect()
    }))
}

pub fn batch_poly_msm_cpu<'a, A: AffineRepr>(
    g1_powers: &[A],
    polys: &[impl Borrow<DensePolynomial<'a, A::ScalarField>>],
) -> anyhow::Result<Vec<A::Group>> {
    let coeffs = polys
        .iter()
        .map(|p| p.borrow().evals_ref())
        .collect::<Vec<_>>();
    let r = cfg_iter!(coeffs)
        .map(|coeffs| {
            let msm_size = coeffs.len();
            <A::Group as VariableBaseMSM>::msm(&g1_powers[..msm_size], coeffs)
                .map_err(|e| anyhow::anyhow!("MSM error: {e}"))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok(r)
}

#[cfg(any(feature = "cuda", feature = "opencl"))]
/// MSMs on the GPU, with the kernels generated for `P`.
pub fn batch_poly_msm_gpu<'a, P: super::gpu_curve::GpuCurve>(
    g1_powers: &[P::G1Affine],
    polys: &[impl Borrow<DensePolynomial<'a, P::ScalarField>>],
) -> anyhow::Result<Vec<P::G1>> {
    use std::sync::Arc;

    use super::gpu_msm::{convert_bases_to_gpu, convert_scalars_to_bigint};

    let bases_gpu = Arc::new(convert_bases_to_gpu::<P>(g1_powers));

    polys
        .iter()
        .map(|poly| {
            let scalars = poly.borrow().evals_ref();
            let msm_size = scalars.len();
            let scalars_bigint = Arc::new(convert_scalars_to_bigint::<P>(scalars));
            let bases_slice = Arc::new(bases_gpu[..msm_size].to_vec());

            P::gpu_msm()
                .lock()
                .unwrap()
                .msm_arc(bases_slice, scalars_bigint)
                .map_err(|e| anyhow::anyhow!("GPU MSM error: {e}"))
        })
        .collect()
}

pub fn msm<G: CurveGroup<ScalarField = F>, F: PrimeField>(
    g_powers: &[G::Affine],
    coeffs: &[F],
) -> anyhow::Result<G> {
    let r = <G as VariableBaseMSM>::msm(g_powers, coeffs)
        .map_err(|e| anyhow::anyhow!("MSM error: {e}"))?;
    Ok(r)
}

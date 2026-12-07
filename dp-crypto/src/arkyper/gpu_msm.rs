use std::sync::Arc;

use ark_ec::pairing::Pairing;

use ark_ff::PrimeField;
use ec_gpu_gen::{
    MultiexpKernel, PolyOpsKernel, multiexp::GpuAffine, program, rust_gpu_tools::Device,
    threadpool::Worker,
};

use super::gpu_curve::GpuCurve;
use rayon::prelude::*;

/// The host-side layout of a G1 point of `P` handed to the multiexp kernel.
pub type GpuBase<P> = <<P as GpuCurve>::GpuG1 as GpuAffine>::GpuRepr;
/// A scalar of `P` in the canonical (non-Montgomery) form the multiexp kernel reads.
pub type GpuScalar<P> = <<P as Pairing>::ScalarField as PrimeField>::BigInt;

/// The MSM and polynomial kernels of one curve. Each curve has a shared instance,
/// [`GpuCurve::gpu_msm`].
pub struct GpuMsm<P: GpuCurve> {
    kernel: MultiexpKernel<'static, P::GpuG1>,
    poly_ops: PolyOpsKernel<P::ScalarField>,
    pool: Worker,
}

impl<P: GpuCurve> GpuMsm<P> {
    pub fn new() -> anyhow::Result<Self> {
        let devices = Device::all();
        if devices.is_empty() {
            return Err(anyhow::anyhow!("No GPU devices found"));
        }

        // Create programs for MSM kernel
        let msm_programs: Vec<_> = devices
            .iter()
            .map(|device| program!(device))
            .collect::<Result<_, _>>()
            .map_err(|e| anyhow::anyhow!("Failed to create GPU program for MSM: {e}"))?;

        // Create programs for poly_ops kernel
        let poly_ops_programs: Vec<_> = devices
            .iter()
            .map(|device| program!(device))
            .collect::<Result<_, _>>()
            .map_err(|e| anyhow::anyhow!("Failed to create GPU program for poly_ops: {e}"))?;

        let kernel = MultiexpKernel::create(msm_programs, &devices)
            .map_err(|e| anyhow::anyhow!("Failed to create MSM kernel: {e}"))?;

        let poly_ops = PolyOpsKernel::create(poly_ops_programs, &devices)
            .map_err(|e| anyhow::anyhow!("Failed to create poly_ops kernel: {e}"))?;

        let pool = Worker::new();

        Ok(Self {
            kernel,
            poly_ops,
            pool,
        })
    }

    pub fn new_single_device(device_index: usize) -> anyhow::Result<Self> {
        let devices = Device::all();
        if devices.is_empty() {
            return Err(anyhow::anyhow!("No GPU devices found"));
        }
        if device_index >= devices.len() {
            return Err(anyhow::anyhow!(
                "Device index {} out of range (available: {})",
                device_index,
                devices.len()
            ));
        }

        let device = &devices[device_index];
        let msm_program = program!(device)
            .map_err(|e| anyhow::anyhow!("Failed to create GPU program for MSM: {e}"))?;
        let poly_ops_program = program!(device)
            .map_err(|e| anyhow::anyhow!("Failed to create GPU program for poly_ops: {e}"))?;

        let kernel = MultiexpKernel::create(vec![msm_program], std::slice::from_ref(device))
            .map_err(|e| anyhow::anyhow!("Failed to create MSM kernel: {e}"))?;

        let poly_ops = PolyOpsKernel::create(vec![poly_ops_program], &[device])
            .map_err(|e| anyhow::anyhow!("Failed to create poly_ops kernel: {e}"))?;

        let pool = Worker::new();

        Ok(Self {
            kernel,
            poly_ops,
            pool,
        })
    }

    pub fn msm(
        &mut self,
        bases: &[P::G1Affine],
        scalars: &[P::ScalarField],
    ) -> anyhow::Result<P::G1> {
        if bases.len() != scalars.len() {
            return Err(anyhow::anyhow!(
                "bases and scalars must have the same length: {} != {}",
                bases.len(),
                scalars.len()
            ));
        }

        let bases_gpu = convert_bases_to_gpu::<P>(bases);
        let exps = convert_scalars_to_bigint::<P>(scalars);

        let result = self
            .kernel
            .multiexp(&self.pool, Arc::new(bases_gpu), Arc::new(exps), 0)
            .map_err(|e| anyhow::anyhow!("GPU MSM failed: {e}"))?;

        Ok(result)
    }

    pub fn msm_arc(
        &mut self,
        bases: Arc<Vec<GpuBase<P>>>,
        scalars: Arc<Vec<GpuScalar<P>>>,
    ) -> anyhow::Result<P::G1> {
        self.kernel
            .multiexp(&self.pool, bases, scalars, 0)
            .map_err(|e| anyhow::anyhow!("GPU MSM failed: {e}"))
    }

    /// Fix the lowest variable of a multilinear polynomial on GPU.
    ///
    /// Given a polynomial in evaluation form of length 2n, computes a new polynomial
    /// of length n by fixing the lowest variable to value `r`.
    ///
    /// Formula: `out[j] = r * (poly[2j+1] - poly[2j]) + poly[2j]`
    pub fn fix_var(
        &self,
        poly: &[P::ScalarField],
        r: &P::ScalarField,
    ) -> anyhow::Result<Vec<P::ScalarField>> {
        self.poly_ops
            .fix_var(poly, r)
            .map_err(|e| anyhow::anyhow!("GPU fix_var failed: {e}"))
    }

    /// Fix multiple variables iteratively on GPU.
    ///
    /// Starting from a polynomial of length 2^k, fixes k variables to the given
    /// challenge values, returning the final constant value.
    pub fn fix_vars(
        &self,
        poly: &[P::ScalarField],
        challenges: &[P::ScalarField],
    ) -> anyhow::Result<P::ScalarField> {
        self.poly_ops
            .fix_vars(poly, challenges)
            .map_err(|e| anyhow::anyhow!("GPU fix_vars failed: {e}"))
    }

    /// Linear combination of polynomials on GPU: out = sum(coeffs[i] * polys[i])
    ///
    /// All polynomials must have the same length.
    pub fn linear_combine(
        &self,
        polys: &[&[P::ScalarField]],
        coeffs: &[P::ScalarField],
    ) -> anyhow::Result<Vec<P::ScalarField>> {
        self.poly_ops
            .linear_combine(polys, coeffs)
            .map_err(|e| anyhow::anyhow!("GPU linear_combine failed: {e}"))
    }

    /// Compute witness polynomial for KZG opening on GPU.
    ///
    /// Given f(x) and evaluation point u, computes h(x) where:
    /// f(x) = h(x) * (x - u) + f(u)
    pub fn witness_poly(
        &self,
        f: &[P::ScalarField],
        u: &P::ScalarField,
    ) -> anyhow::Result<Vec<P::ScalarField>> {
        self.poly_ops
            .witness_poly(f, u)
            .map_err(|e| anyhow::anyhow!("GPU witness_poly failed: {e}"))
    }
}

impl<P: GpuCurve> Default for GpuMsm<P> {
    fn default() -> Self {
        Self::new().expect("Failed to create GpuMsm")
    }
}

pub fn convert_bases_to_gpu<P: GpuCurve>(bases: &[P::G1Affine]) -> Vec<GpuBase<P>> {
    bases
        .par_iter()
        .map(|b| P::GpuG1::from(*b).to_gpu())
        .collect()
}

pub fn convert_scalars_to_bigint<P: GpuCurve>(scalars: &[P::ScalarField]) -> Vec<GpuScalar<P>> {
    scalars.par_iter().map(|s| s.into_bigint()).collect()
}

//! Metropolis sampler for the Hubbard HS field with equal-time Green's
//! function updates.
//!
//! A local flip changes `B_l` by a diagonal rank-one term. With
//! `B' = B + u v^T`, the determinant ratio is `1 + v^T (I+B)^-1 u`, and the
//! inverse is updated by Sherman-Morrison. Prefix/suffix propagators supply
//! `u` and `v` for every slice without rebuilding the full product per
//! proposal.

use rand::{Rng, RngExt};

use nalgebra::DMatrix;

use super::stabilization::StabilizedProduct;
use crate::capabilities::determinant::{DenseMatrix, InverseMatrix, MatrixError};
use crate::fermion::hubbard::{DqmcObservables, HubbardModel};

const REBUILD_INTERVAL: usize = 64;
const INITIAL_ATTEMPTS: usize = 16;

type FlipUpdate = (f64, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// One sweep report.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DqmcSweepReport {
    /// Accepted local flips.
    pub accepted: u64,
    /// Proposed local flips.
    pub proposed: u64,
    /// Absolute determinant weight after the sweep.
    pub weight: f64,
}

struct SpinState {
    prefix: Vec<DenseMatrix>,
    suffix: Vec<DenseMatrix>,
    green: InverseMatrix,
}

impl SpinState {
    fn build(
        model: &HubbardModel,
        spin: f64,
        fields: &[i8],
        stabilize: bool,
    ) -> Result<Self, MatrixError> {
        let (mut prefix, mut suffix) = spin_products(model, spin, fields);
        let final_product = if stabilize {
            stabilized_final_product(model, spin, fields)?
        } else {
            prefix[model.slices()].clone()
        };
        prefix[model.slices()] = final_product.clone();
        suffix[0] = final_product.clone();
        let green = green_from(final_product, model)?;
        Ok(Self {
            prefix,
            suffix,
            green,
        })
    }

    fn rebuild_products(&mut self, model: &HubbardModel, spin: f64, fields: &[i8]) {
        let (prefix, suffix) = spin_products(model, spin, fields);
        self.prefix = prefix;
        self.suffix = suffix;
    }

    fn rebuild_green(
        &mut self,
        model: &HubbardModel,
        spin: f64,
        fields: &[i8],
        stabilize: bool,
    ) -> Result<(), MatrixError> {
        let final_product = if stabilize {
            stabilized_final_product(model, spin, fields)?
        } else {
            self.prefix[model.slices()].clone()
        };
        self.prefix[model.slices()] = final_product.clone();
        self.suffix[0] = final_product.clone();
        self.green = green_from(final_product, model)?;
        Ok(())
    }
}

fn green_from(mut matrix: DenseMatrix, model: &HubbardModel) -> Result<InverseMatrix, MatrixError> {
    for site in 0..model.site_count() {
        matrix[(site, site)] += 1.0;
    }
    InverseMatrix::new(&matrix)
}

fn stabilized_final_product(
    model: &HubbardModel,
    spin: f64,
    fields: &[i8],
) -> Result<DenseMatrix, MatrixError> {
    let sites = model.site_count();
    let mut product = StabilizedProduct::new(sites, 8)?;
    for slice in 0..model.slices() {
        let slice_matrix = model.slice_matrix(spin, slice, fields);
        let nalgebra = DMatrix::from_fn(sites, sites, |row, column| slice_matrix.get(row, column));
        product.push(&nalgebra)?;
    }
    let product = product.product();
    let mut dense = DenseMatrix::zeros(sites, sites);
    for row in 0..sites {
        for column in 0..sites {
            dense[(row, column)] = product[(row, column)];
        }
    }
    Ok(dense)
}

fn spin_products(
    model: &HubbardModel,
    spin: f64,
    fields: &[i8],
) -> (Vec<DenseMatrix>, Vec<DenseMatrix>) {
    let slices = model.slices();
    let sites = model.site_count();
    let mut prefix = Vec::with_capacity(slices + 1);
    prefix.push(DenseMatrix::identity(sites));
    for slice in 0..slices {
        let slice_matrix = model.slice_matrix(spin, slice, fields);
        let previous = prefix.last().expect("prefix seeded");
        prefix.push(
            slice_matrix
                .multiply(previous)
                .expect("square prefix product"),
        );
    }
    let mut suffix = vec![DenseMatrix::identity(sites); slices + 1];
    for slice in (0..slices).rev() {
        let slice_matrix = model.slice_matrix(spin, slice, fields);
        suffix[slice] = suffix[slice + 1]
            .multiply(&slice_matrix)
            .expect("square suffix product");
    }
    (prefix, suffix)
}

/// HS-field configuration and sampler.
pub struct DqmcSampler {
    model: HubbardModel,
    fields: Vec<i8>,
    up: SpinState,
    down: SpinState,
    accepted: u64,
    proposed: u64,
    updates_since_rebuild: usize,
    stabilize: bool,
}

impl DqmcSampler {
    /// Construct a random HS configuration.
    pub fn new(model: HubbardModel, rng: &mut impl Rng) -> Result<Self, MatrixError> {
        Self::with_stabilization(model, rng, false)
    }

    /// Construct with optional QR-stabilized periodic rebuilds.
    pub fn with_stabilization(
        model: HubbardModel,
        rng: &mut impl Rng,
        stabilize: bool,
    ) -> Result<Self, MatrixError> {
        for _ in 0..INITIAL_ATTEMPTS {
            let fields: Vec<i8> = (0..model.field_count())
                .map(|_| if rng.random::<bool>() { 1 } else { -1 })
                .collect();
            let Ok(up) = SpinState::build(&model, 1.0, &fields, stabilize) else {
                continue;
            };
            let Ok(down) = SpinState::build(&model, -1.0, &fields, stabilize) else {
                continue;
            };
            return Ok(Self {
                model,
                fields,
                up,
                down,
                accepted: 0,
                proposed: 0,
                updates_since_rebuild: 0,
                stabilize,
            });
        }
        Err(MatrixError::Singular)
    }

    /// Model parameters.
    pub fn model(&self) -> &HubbardModel {
        &self.model
    }

    /// Current HS fields, row-major `slice * sites + site`.
    pub fn fields(&self) -> &[i8] {
        &self.fields
    }

    /// Overall acceptance rate.
    pub fn acceptance(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }

    /// Absolute determinant weight of the current configuration.
    pub fn weight(&self) -> f64 {
        (self.up.green.log_abs_det() + self.down.green.log_abs_det()).exp()
    }

    /// One full sweep: attempt every HS field once.
    pub fn sweep(&mut self, rng: &mut impl Rng) -> DqmcSweepReport {
        let fields = self.fields.len();
        let accepted_before = self.accepted;
        for index in 0..fields {
            self.proposed += 1;
            let Ok((ratio, u_up, v_up, u_down, v_down)) = self.flip_ratio(index) else {
                continue;
            };
            if ratio.abs() <= f64::MIN_POSITIVE {
                continue;
            }
            if rng.random::<f64>() >= ratio.abs().min(1.0) {
                continue;
            }
            self.fields[index] = -self.fields[index];
            let up_ok = self.up.green.rank_one_update(&u_up, &v_up).is_ok();
            let down_ok = self.down.green.rank_one_update(&u_down, &v_down).is_ok();
            if !up_ok || !down_ok {
                self.fields[index] = -self.fields[index];
                if self.rebuild_all().is_err() {
                    // The current configuration is singular; leave it for the
                    // next sweep to retry.
                    continue;
                }
                continue;
            }
            self.up.rebuild_products(&self.model, 1.0, &self.fields);
            self.down.rebuild_products(&self.model, -1.0, &self.fields);
            self.accepted += 1;
            self.updates_since_rebuild += 1;
            if self.updates_since_rebuild >= REBUILD_INTERVAL {
                let _ = self
                    .up
                    .rebuild_green(&self.model, 1.0, &self.fields, self.stabilize);
                let _ = self
                    .down
                    .rebuild_green(&self.model, -1.0, &self.fields, self.stabilize);
                self.updates_since_rebuild = 0;
            }
        }
        DqmcSweepReport {
            accepted: self.accepted - accepted_before,
            proposed: fields as u64,
            weight: self.weight(),
        }
    }

    /// Measure the current configuration from the cached Green's functions.
    pub fn measure(&self) -> DqmcObservables {
        let up = self.up.green.inverse();
        let down = self.down.green.inverse();
        let sites = self.model.site_count();
        let mut density = 0.0;
        let mut double_occupancy = 0.0;
        for site in 0..sites {
            let up_density = 1.0 - up[(site, site)];
            let down_density = 1.0 - down[(site, site)];
            density += up_density + down_density;
            double_occupancy += up_density * down_density;
        }
        DqmcObservables {
            density: density / sites as f64,
            double_occupancy: double_occupancy / sites as f64,
            sign: self.up.green.sign() * self.down.green.sign(),
            weight: self.weight(),
        }
    }

    fn flip_ratio(&self, index: usize) -> Result<FlipUpdate, MatrixError> {
        let sites = self.model.site_count();
        let slice = index / sites;
        let site = index % sites;
        let field = f64::from(self.fields[index]);
        let half_hop_column = self.model.half_hop_column(site);
        let u_up = self.up.suffix[slice + 1].matvec(&half_hop_column);
        let u_down = self.down.suffix[slice + 1].matvec(&half_hop_column);
        let p_up = self.up.prefix[slice].transpose_matvec(&half_hop_column);
        let p_down = self.down.prefix[slice].transpose_matvec(&half_hop_column);
        let sinh = (self.model.lambda() * field).sinh();
        let v_up: Vec<f64> = p_up.iter().map(|entry| -2.0 * sinh * entry).collect();
        let v_down: Vec<f64> = p_down.iter().map(|entry| 2.0 * sinh * entry).collect();
        let gu_up = self.up.green.apply(&u_up)?;
        let gu_down = self.down.green.apply(&u_down)?;
        let ratio_up = 1.0 + dot(&v_up, &gu_up);
        let ratio_down = 1.0 + dot(&v_down, &gu_down);
        Ok((ratio_up * ratio_down, u_up, v_up, u_down, v_down))
    }

    fn rebuild_all(&mut self) -> Result<(), MatrixError> {
        self.up = SpinState::build(&self.model, 1.0, &self.fields, self.stabilize)?;
        self.down = SpinState::build(&self.model, -1.0, &self.fields, self.stabilize)?;
        Ok(())
    }
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::CsrGraph;
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

    fn model() -> HubbardModel {
        HubbardModel::new(
            CsrGraph::chain(2, false).expect("graph"),
            1.0,
            1.0,
            0.0,
            1.0,
            4,
        )
        .expect("model")
    }

    #[test]
    fn flip_ratio_matches_full_determinant_ratio() {
        let model = model();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
        let sampler = DqmcSampler::new(model.clone(), &mut rng).expect("sampler");
        let index = 0;
        let old = sampler
            .model
            .weight_and_sign(sampler.fields())
            .expect("old weight")
            .0;
        let (ratio, ..) = sampler.flip_ratio(index).expect("flip ratio");
        let mut fields = sampler.fields().to_vec();
        fields[index] = -fields[index];
        let new = sampler
            .model
            .weight_and_sign(&fields)
            .expect("new weight")
            .0;
        assert!(
            (ratio - new / old).abs() < 1e-10,
            "cached ratio {ratio} vs full {}",
            new / old
        );
    }

    #[test]
    fn cached_green_matches_full_recompute() {
        let model = model();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
        let mut sampler = DqmcSampler::new(model.clone(), &mut rng).expect("sampler");
        for _ in 0..10 {
            sampler.sweep(&mut rng);
        }
        let reference = model
            .green_function(1.0, sampler.fields())
            .expect("reference");
        for row in 0..sampler.model.site_count() {
            for column in 0..sampler.model.site_count() {
                assert!(
                    (sampler.up.green.inverse()[(row, column)]
                        - reference.inverse()[(row, column)])
                        .abs()
                        < 1e-8
                );
            }
        }
    }
}

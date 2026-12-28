//! Export R11 positive-direction bonds for spin_glass_controls.py, without MC.
//! Each line is a seed and site-major signs with axis strides L², L, 1.
use cmc_rs::lattice::spin_glass::EdwardsAnderson;
use cmc_rs::{build_hypercubic, BondType};
use std::error::Error;
use std::io::{self, Write};

fn main() -> Result<(), Box<dyn Error>> {
    let l: usize = std::env::args().nth(1).ok_or("expected L")?.parse()?;
    if !matches!(l, 6 | 8 | 10) {
        return Err("expected R11 size".into());
    }
    let graph = build_hypercubic(
        &[l; 3],
        &[BondType::CubicX, BondType::CubicY, BondType::CubicZ],
        true,
    );
    // Resolve endpoints once, independent of edge storage order or orientation.
    let mut slots = vec![usize::MAX; 3 * graph.n_sites];
    for (index, edge) in graph.edges.iter().enumerate() {
        for (axis, stride) in [l * l, l, 1].into_iter().enumerate() {
            for (u, v) in [(edge.source, edge.target), (edge.target, edge.source)] {
                let wrap = if u / stride % l == l - 1 {
                    l * stride
                } else {
                    0
                };
                if u + stride - wrap == v {
                    let slot = &mut slots[3 * u + axis];
                    if *slot != usize::MAX {
                        return Err("duplicate periodic edge".into());
                    }
                    *slot = index;
                }
            }
        }
    }
    if slots.contains(&usize::MAX) || slots.len() != graph.edges.len() {
        return Err("incomplete periodic cube".into());
    }
    let mut out = io::stdout().lock();
    for i in 0..512 {
        let seed = 1_100_000 + 1000 * l as u64 + i;
        let sample = EdwardsAnderson::random(graph.clone(), 1.0, seed)?;
        let signs: String = slots
            .iter()
            .map(|&k| match sample.lattice().edges[k].weight {
                1.0 => '+',
                -1.0 => '-',
                _ => unreachable!("EdwardsAnderson validates unit signs"),
            })
            .collect();
        writeln!(out, "{seed} {signs}")?;
    }
    Ok(())
}

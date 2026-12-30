use crate::{Fallible, BETA, EDGES, J, SITES};

fn energy(spins: &[i8]) -> Fallible<f64> {
    if spins.len() != SITES || spins.iter().any(|&s| s != -1 && s != 1) {
        return Err("expected one Ising spin per site".into());
    }
    Ok(EDGES
        .iter()
        .map(|&(a, b)| -J * f64::from(spins[a] * spins[b]))
        .sum())
}

pub fn exact_energy() -> Fallible<f64> {
    if energy(&[1; SITES - 1]).is_ok() || energy(&[1, 1, 0, -1]).is_ok() {
        return Err("enumeration accepted an invalid configuration".into());
    }

    let mut counts = [0; 3];
    let mut z = 0.0;
    let mut weighted_energy = 0.0;
    for bits in 0..(1usize << SITES) {
        let spins: [i8; SITES] = std::array::from_fn(|i| if bits & (1 << i) == 0 { -1 } else { 1 });
        let e = energy(&spins)?;
        match e {
            -4.0 => counts[0] += 1,
            0.0 => counts[1] += 1,
            4.0 => counts[2] += 1,
            _ => return Err(format!("unexpected energy {e} for {spins:?}").into()),
        }
        let weight = (-BETA * e).exp();
        z += weight;
        weighted_energy += weight * e;
    }
    if counts != [2, 12, 2] {
        return Err(format!("unexpected degeneracies at -4, 0, 4: {counts:?}").into());
    }

    let mean = weighted_energy / z;
    let x = 4.0 * BETA * J;
    let expected_z = 12.0 + 4.0 * x.cosh();
    let expected_mean = -16.0 * J * x.sinh() / expected_z;
    for (name, actual, expected) in [
        ("Z", z, expected_z),
        ("Energy", mean, expected_mean),
        ("EnergyPerSite", mean / SITES as f64, expected_mean / 4.0),
    ] {
        if !actual.is_finite() || (actual - expected).abs() > 1e-12 {
            return Err(format!("{name}: enumerated {actual}, expected {expected}").into());
        }
    }
    Ok(mean)
}

//! Parameter parsing shared by the Carlo adapters.

use std::str::FromStr;

use carlo_rs::{CarloError, Params};

pub(crate) fn invalid(field: &str, reason: impl Into<String>) -> CarloError {
    CarloError::InvalidConfig {
        field: field.into(),
        reason: reason.into(),
    }
}

pub(crate) fn required<T: FromStr>(params: &Params, field: &str) -> Result<T, CarloError> {
    params
        .get(field)
        .ok_or_else(|| invalid(field, "missing or unparsable"))
}

pub(crate) fn required_named<T: FromStr>(params: &Params, field: &str) -> Result<T, CarloError> {
    params
        .get(field)
        .ok_or_else(|| invalid(field, format!("parameter `{field}` is required")))
}

/// Reject parameter keys the caller does not understand.
///
/// [`Params::get`] returns `None` for an unknown key and every adapter falls
/// back to a default, so `betta=2.0` used to run a perfectly valid simulation
/// with the default coupling. Each adapter knows its own key set; calling this
/// first turns a typo into an `InvalidConfig` naming the key.
pub(crate) fn reject_unknown_keys(params: &Params, known: &[&str]) -> Result<(), CarloError> {
    reject_unknown_keys_matching(params, known, |_| false)
}

/// [`reject_unknown_keys`] for adapters that also accept indexed families.
///
/// `OccupationWorldlineQmc` reads `omega_<i>` / `g_<i>` / `cutoff_<i>` for
/// `i = 0, 1, 2, ...`, so its key set is not a fixed list. `is_family_key`
/// recognises those; everything else still has to be declared.
pub(crate) fn reject_unknown_keys_matching(
    params: &Params,
    known: &[&str],
    is_family_key: impl Fn(&str) -> bool,
) -> Result<(), CarloError> {
    match params
        .keys()
        .find(|key| !known.contains(key) && !is_family_key(key))
    {
        None => Ok(()),
        Some(unknown) => Err(invalid(
            unknown,
            format!(
                "unknown parameter; accepted keys are: {} \
                 (plus indexed `omega_<i>`/`g_<i>`/`cutoff_<i>` where documented)",
                known.join(", ")
            ),
        )),
    }
}

pub(crate) fn csv_f64(raw: &str) -> Result<Vec<f64>, String> {
    raw.split(',')
        .map(str::trim)
        .map(|token| {
            token
                .parse::<f64>()
                .map_err(|_| format!("cannot parse `{token}` as f64"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn required_parameters_keep_the_adapter_error_messages() {
        let mut params = Params::new();
        params.set("beta", "bad");
        for field in ["beta", "missing"] {
            let Err(CarloError::InvalidConfig { field: key, reason }) =
                required::<f64>(&params, field)
            else {
                panic!("expected configuration error for {field}");
            };
            assert_eq!(key, field);
            assert_eq!(reason, "missing or unparsable");
            let Err(CarloError::InvalidConfig { field: key, reason }) =
                required_named::<f64>(&params, field)
            else {
                panic!("expected named configuration error for {field}");
            };
            assert_eq!(key, field);
            assert_eq!(reason, format!("parameter `{field}` is required"));
        }
        params.set("beta", 2.5);
        assert_eq!(required::<f64>(&params, "beta").expect("valid beta"), 2.5);
    }

    #[test]
    fn csv_reports_the_first_invalid_trimmed_token() {
        assert_eq!(csv_f64(" 1.0, 2.5 "), Ok(vec![1.0, 2.5]));
        assert_eq!(
            csv_f64("1,  bad ,3"),
            Err("cannot parse `bad` as f64".into())
        );
        assert_eq!(csv_f64("1, ,3"), Err("cannot parse `` as f64".into()));
    }
}

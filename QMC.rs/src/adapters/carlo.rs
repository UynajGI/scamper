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

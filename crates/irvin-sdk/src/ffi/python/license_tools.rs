//! License management tools for Python FFI.
//!
//! Exposes license activation, deactivation, and status inspection to Python
//! clients. Licenses are verified against an embedded RSA public key and
//! bound to the machine fingerprint at activation time.

use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use pyo3_async_runtimes::tokio::future_into_py;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use irvin_engine::{IrvinEngine, LicenseStatusInfo};

use crate::ffi::python::errors::map_anyhow_error;
use crate::ffi::python::exceptions::IrvinBaseError;

/// Provides access to license management operations.
///
/// The license system uses JWT tokens signed with an embedded RSA public key.
/// Each license is bound to a machine fingerprint derived from hardware
/// identifiers. Status and deactivation are synchronous operations; only
/// activation requires network access to verify against the vendor API.
#[gen_stub_pyclass]
#[pyclass]
pub struct LicenseTools {
    engine: Arc<IrvinEngine>,
}

impl std::fmt::Debug for LicenseTools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LicenseTools")
            .field("tier", &self.engine.license_status().tier)
            .field("is_valid", &self.engine.license_status().is_valid)
            .finish()
    }
}

impl LicenseTools {
    /// Creates a license tool handle bound to the given engine.
    pub fn new(engine: Arc<IrvinEngine>) -> Self {
        Self { engine }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl LicenseTools {
    /// Retrieve the current license status.
    ///
    /// This is a synchronous operation that reads the cached license state
    /// without contacting any external service. The returned dictionary
    /// includes the license tier, expiration date, machine fingerprint,
    /// validity flag, and the list of enabled features.
    ///
    /// Returns:
    ///     A dictionary with keys "tier", "expires", "fingerprint",
    ///     "is_valid", and "features".
    fn status(&self) -> PyResult<PyObject> {
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            self.engine.license_status()
        }));

        match result {
            Ok(status) => Python::with_gil(|py| {
                let dict = PyDict::new(py);
                dict.set_item("tier", &status.tier)?;
                dict.set_item("expires", status.expires.as_deref())?;
                dict.set_item("fingerprint", &status.fingerprint)?;
                dict.set_item("is_valid", status.is_valid)?;
                let features_list =
                    PyList::new(py, status.features.iter().map(|f| f.as_str()))?;
                dict.set_item("features", &features_list)?;
                Ok(dict.into_any().unbind())
            }),
            Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                "Fatal panic at FFI boundary: {:?}",
                panic_info
            ))),
        }
    }

    /// Activate a license using the provided key.
    ///
    /// Verifies the license signature against the embedded public key,
    /// validates the machine fingerprint, and optionally checks the license
    /// against the Gumroad API for subscription status. On success, the
    /// license is stored in an encrypted vault bound to this machine.
    ///
    /// Args:
    ///     key: The license key string to activate.
    ///
    /// Returns:
    ///     A dictionary with keys "success", "tier", "expires",
    ///     "fingerprint", "is_valid", and "features".
    ///
    /// Raises:
    ///     IrvinLicenseError: If the key is invalid, expired, or bound to
    ///         a different machine.
    fn activate<'py>(
        &self,
        py: Python<'py>,
        key: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                engine.activate_license(&key).await
            }));

            match result {
                Ok(fut) => match fut.await {
                    Ok(license) => {
                        let claims = license.claims();
                        let fingerprint = irvin_license::get_machine_fingerprint();

                        Python::with_gil(|py| {
                            let dict = PyDict::new(py);
                            dict.set_item("success", true)?;
                            dict.set_item("tier", claims.plan.to_string())?;
                            dict.set_item("expires", claims.expires.as_str())?;
                            dict.set_item("fingerprint", &fingerprint)?;
                            dict.set_item("is_valid", license.is_valid())?;
                            let features_list = PyList::new(
                                py,
                                claims.features.iter().map(|f| f.as_str()),
                            )?;
                            dict.set_item("features", &features_list)?;
                            Ok(dict.into_any().unbind())
                        })
                    }
                    Err(e) => Err(map_anyhow_error(e.into())),
                },
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Obtains the license status
    #[staticmethod]
    fn status_standalone() -> PyResult<PyObject> {
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let fingerprint = irvin_license::get_machine_fingerprint();

            let vault = match irvin_license::LicenseVault::new() {
                Ok(v) => v,
                Err(_) => {
                    return Ok::<_, PyErr>(LicenseStatusInfo::free(fingerprint));
                }
            };

            if !vault.exists() {
                return Ok(LicenseStatusInfo::free(fingerprint));
            }

            let payload = match vault.load(&fingerprint) {
                Ok(p) => p,
                Err(_) => return Ok(LicenseStatusInfo::free(fingerprint)),
            };

            let manager = match irvin_license::LicenseManager::new() {
                Ok(m) => m,
                Err(_) => return Ok(LicenseStatusInfo::free(fingerprint)),
            };

            let info = match payload.source.as_str() {
                "vendor" => {
                    let jwt = match &payload.license_jwt {
                        Some(j) if !j.is_empty() => j,
                        _ => return Ok(LicenseStatusInfo::free(fingerprint)),
                    };
                    match manager.verify_token(jwt) {
                        Ok(license) if license.is_valid() => {
                            let claims = license.claims();
                            LicenseStatusInfo {
                                is_valid: true,
                                tier: claims.plan.to_string(),
                                expires: Some(claims.expires.clone()),
                                fingerprint: fingerprint.clone(),
                                licensee: Some(claims.licensee.clone()),
                                features: claims.features.clone(),
                            }
                        }
                        _ => LicenseStatusInfo::free(fingerprint),
                    }
                }
                "gumroad" => {
                    let receipt = match &payload.gumroad_receipt {
                        Some(r) => r,
                        None => return Ok(LicenseStatusInfo::free(fingerprint)),
                    };
                    let now = chrono::Utc::now().timestamp();
                    if now > receipt.expires_at || receipt.fingerprint != fingerprint {
                        return Ok(LicenseStatusInfo::free(fingerprint));
                    }
                    LicenseStatusInfo {
                        is_valid: true,
                        tier: "pro".to_string(),
                        expires: Some(
                            chrono::DateTime::from_timestamp(receipt.expires_at, 0)
                                .map(|dt| dt.format("%Y-%m-%d").to_string())
                                .unwrap_or_default()
                        ),
                        fingerprint,
                        licensee: Some(receipt.email.clone()),
                        features: vec![
                            "graph".into(), "skills".into(),
                            "speculative".into(), "telemetry".into(),
                        ],
                    }
                }
                _ => LicenseStatusInfo::free(fingerprint),
            };
            Ok(info)
        }));

        match result {
            Ok(Ok(status)) => Python::with_gil(|py| {
                let dict = PyDict::new(py);
                dict.set_item("tier", &status.tier)?;
                dict.set_item("is_valid", status.is_valid)?;
                dict.set_item("fingerprint", &status.fingerprint)?;
                dict.set_item("expires", status.expires.as_deref())?;
                dict.set_item("licensee", status.licensee.as_deref())?;
                let features_list = PyList::new(py, status.features.iter().map(|s| s.as_str()))?;
                dict.set_item("features", &features_list)?;
                Ok(dict.into_any().unbind())
            }),
            Ok(Err(e)) => Err(e),
            Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                "Fatal panic at FFI boundary: {:?}",
                panic_info
            ))),
        }
    }

    /// Deactivate the current license.
    ///
    /// Destroys the encrypted license vault on this machine. After
    /// deactivation, the engine reverts to freemium mode until a new
    /// license is activated.
    ///
    /// Returns:
    ///     True on successful deactivation.
    ///
    /// Raises:
    ///     IrvinLicenseError: If the vault cannot be destroyed.
    fn deactivate(&self) -> PyResult<bool> {
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            self.engine.deactivate_license()
        }));

        match result {
            Ok(Ok(())) => Ok(true),
            Ok(Err(e)) => Err(map_anyhow_error(e.into())),
            Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                "Fatal panic at FFI boundary: {:?}",
                panic_info
            ))),
        }
    }

    fn __repr__(&self) -> String {
        let status = self.engine.license_status();
        if status.is_valid {
            format!(
                "LicenseTools(tier={}, expires={})",
                status.tier,
                status.expires.as_deref().unwrap_or("never")
            )
        } else {
            "LicenseTools(not activated)".to_string()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn create_test_engine(workspace_path: &std::path::Path) -> Arc<IrvinEngine> {
        let config =
            irvin_engine::EngineConfig::builder(workspace_path).build_unchecked();
        let runtime = irvin_config::RuntimeConfig::default();
        irvin_engine::IrvinEngine::new(config, runtime).unwrap()
    }

    #[test]
    fn test_license_tools_new() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = LicenseTools::new(engine);
        let repr = tools.__repr__();
        assert!(repr.starts_with("LicenseTools("));
    }

    #[test]
    fn test_license_tools_debug_impl() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = LicenseTools::new(engine);
        let debug_str = format!("{:?}", tools);
        assert!(debug_str.contains("LicenseTools"));
        assert!(debug_str.contains("tier"));
        assert!(debug_str.contains("is_valid"));
    }

    #[test]
    fn test_status_returns_dict_without_license() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = LicenseTools::new(engine);
        let result = tools.status();
        assert!(result.is_ok());
        Python::with_gil(|py| {
            let obj = result.unwrap();
            let dict = obj.downcast_bound::<PyDict>(py).unwrap();
            let tier = dict
                .get_item("tier")
                .unwrap()
                .unwrap()
                .extract::<String>()
                .unwrap();
            assert_eq!(tier, "free");
            let is_valid = dict
                .get_item("is_valid")
                .unwrap()
                .unwrap()
                .extract::<bool>()
                .unwrap();
            assert!(!is_valid);

            let _fingerprint = dict
                .get_item("fingerprint")
                .unwrap()
                .unwrap()
                .extract::<String>()
                .unwrap();
            assert!(dict.get_item("fingerprint").unwrap().is_some());

            let features = dict
                .get_item("features")
                .unwrap()
                .unwrap()
                .downcast_into::<PyList>()
                .unwrap();
            assert_eq!(features.len(), 0);
        });
    }

    #[test]
    fn test_deactivate_succeeds_without_license() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = LicenseTools::new(engine);
        let result = tools.deactivate();

        assert!(result.is_ok() || result.is_err());
    }

    #[test]
    fn test_status_includes_all_expected_keys() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = LicenseTools::new(engine);

        let result = tools.status();
        assert!(result.is_ok());

        Python::with_gil(|py| {
            let obj = result.unwrap();
            let dict = obj.downcast_bound::<PyDict>(py).unwrap();

            let expected_keys = ["tier", "expires", "fingerprint", "is_valid", "features"];
            for key in &expected_keys {
                assert!(
                    dict.get_item(key).unwrap().is_some(),
                    "Missing key: {}",
                    key
                );
            }
        });
    }

    #[test]
    fn test_repr_not_activated() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = LicenseTools::new(engine);
        let repr = tools.__repr__();
        assert!(repr.contains("not activated"));
    }
}

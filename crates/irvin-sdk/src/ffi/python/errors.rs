//! Error mapping utilities for Python FFI.
//!
//! Translates domain errors from irvin-core and irvin-engine into PyErr
//! instances using the unified exception hierarchy defined in exceptions.rs.
//! Every public function in this module is pure: it inspects the input error
//! and returns the corresponding PyErr without side effects.

use irvin_core::IrvinError;
use irvin_engine::IrvinEngineError;
use pyo3::{PyErr, PyResult};

use crate::error::SdkError;
use crate::ffi::python::exceptions::map_sdk_error;

/// Convert a core IrvinError into a PyErr.
///
/// Delegates to the `From<IrvinError> for SdkError` implementation and then
/// to the unified exception mapper. Use this function at every FFI boundary
/// where a core operation may fail.
pub fn map_irvin_error(err: IrvinError) -> PyErr {
    map_sdk_error(err.into())
}

/// Convert an engine-level error into a PyErr.
///
/// Engine errors wrap core errors plus additional lifecycle and licensing
/// conditions. Core errors are forwarded to `map_irvin_error` to preserve
/// their specific exception type; every other variant is mapped to the
/// closest SdkError category.
pub fn map_engine_error(err: IrvinEngineError) -> PyErr {
    let sdk_err = match err {
        IrvinEngineError::Core(core_err) => return map_irvin_error(core_err),

        IrvinEngineError::NotInitialized | IrvinEngineError::EngineNotRunning(_) => {
            SdkError::NotInitialized
        }

        IrvinEngineError::Config(e) => SdkError::Config(e.to_string()),

        IrvinEngineError::SubsystemDisabled(name) => {
            SdkError::FeatureDisabled(format!("Subsystem '{}'", name))
        }

        IrvinEngineError::LicenseInvalid(msg) => SdkError::License(msg),

        IrvinEngineError::LicenseFeatureDenied {
            feature,
            required_tier,
        } => SdkError::License(format!(
            "Feature '{}' requires {} tier",
            feature, required_tier
        )),

        IrvinEngineError::LicenseFeatureQuotaExceeded {
            feature,
            limit,
            used,
        } => SdkError::RateLimit(format!(
            "Quota exceeded for '{}': {}/{}",
            feature, used, limit
        )),

        IrvinEngineError::RateLimitExceeded(msg) => SdkError::RateLimit(msg),

        IrvinEngineError::ShutdownTimeout(_) => {
            SdkError::Timeout("Engine shutdown timed out".to_string())
        }

        IrvinEngineError::CriticalSubsystem { name, source } => {
            SdkError::Internal(format!("Critical subsystem '{}': {}", name, source))
        }

        IrvinEngineError::BackgroundTask(msg)
        | IrvinEngineError::TelemetryExport(msg)
        | IrvinEngineError::Initialization(msg)
        | IrvinEngineError::Execution(msg)
        | IrvinEngineError::Cancelled(msg) => SdkError::Internal(msg),
    };
    map_sdk_error(sdk_err)
}

/// Convert an anyhow::Error into a PyErr by attempting typed downcasts.
///
/// Tries IrvinError first, then IrvinEngineError. If neither downcast
/// succeeds, the error is wrapped as an internal SdkError preserving the
/// original message. This function is the recommended entry point when
/// calling code that returns `anyhow::Result`.
pub fn map_anyhow_error(err: anyhow::Error) -> PyErr {
    if let Some(irvin_err) = err.downcast_ref::<IrvinError>() {
        return map_irvin_error(irvin_err.clone());
    }

    if let Some(engine_err) = err.downcast_ref::<IrvinEngineError>() {
        return map_engine_error(engine_err.clone());
    }

    match err.downcast::<IrvinError>() {
        Ok(irvin_err) => map_irvin_error(irvin_err),
        Err(err) => match err.downcast::<IrvinEngineError>() {
            Ok(engine_err) => map_engine_error(engine_err),
            Err(remaining) => map_sdk_error(SdkError::Internal(remaining.to_string())),
        },
    }
}

/// Lift a Rust `Result<T, IrvinError>` into a `PyResult<T>`.
///
/// Convenience adapter for functions that already return a typed IrvinError
/// and need to cross the FFI boundary without writing `.map_err(...)` at
/// every call site.
pub fn into_py_result<T>(result: Result<T, IrvinError>) -> PyResult<T> {
    result.map_err(map_irvin_error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::prelude::*;

    #[test]
    fn map_irvin_error_config_becomes_config_exception() {
        let err = IrvinError::config("invalid workspace path");
        let py_err = map_irvin_error(err);

        Python::with_gil(|py| {
            assert!(py_err.is_instance_of::<crate::ffi::python::exceptions::IrvinConfigError>(py));
            let msg = py_err.value(py).to_string();
            assert!(
                msg.contains("invalid workspace path"),
                "unexpected message: {}",
                msg
            );
        });
    }

    #[test]
    fn map_irvin_error_network_becomes_network_exception() {
        let err = IrvinError::network("connection refused");
        let py_err = map_irvin_error(err);

        Python::with_gil(|py| {
            assert!(py_err.is_instance_of::<crate::ffi::python::exceptions::IrvinNetworkError>(py));
        });
    }

    #[test]
    fn map_irvin_error_model_load_becomes_model_exception() {
        let err = IrvinError::model_load("SSM encoder not found");
        let py_err = map_irvin_error(err);

        Python::with_gil(|py| {
            assert!(py_err.is_instance_of::<crate::ffi::python::exceptions::IrvinModelError>(py));
        });
    }

    #[test]
    fn map_irvin_error_rate_limit_becomes_rate_limit_exception() {
        let err = IrvinError::rate_limit_exceeded("daily quota reached", 0);
        let py_err = map_irvin_error(err);

        Python::with_gil(|py| {
            assert!(py_err
                .is_instance_of::<crate::ffi::python::exceptions::IrvinRateLimitError>(py));
        });
    }

    #[test]
    fn map_engine_error_not_initialized() {
        let err = IrvinEngineError::NotInitialized;
        let py_err = map_engine_error(err);

        Python::with_gil(|py| {
            assert!(py_err
                .is_instance_of::<crate::ffi::python::exceptions::IrvinNotInitializedError>(py));
        });
    }

    #[test]
    fn map_engine_error_engine_not_running() {
        use irvin_engine::EngineStatus;
        let err = IrvinEngineError::EngineNotRunning(EngineStatus::Stopped);
        let py_err = map_engine_error(err);

        Python::with_gil(|py| {
            assert!(py_err
                .is_instance_of::<crate::ffi::python::exceptions::IrvinNotInitializedError>(py));
        });
    }

    #[test]
    fn map_engine_error_subsystem_disabled() {
        let err = IrvinEngineError::SubsystemDisabled("lsp");
        let py_err = map_engine_error(err);

        Python::with_gil(|py| {
            assert!(py_err.is_instance_of::<
                crate::ffi::python::exceptions::IrvinFeatureDisabledError,
            >(py));
            let msg = py_err.value(py).to_string();
            assert!(msg.contains("lsp"), "unexpected message: {}", msg);
        });
    }

    #[test]
    fn map_engine_error_license_invalid() {
        let err = IrvinEngineError::LicenseInvalid("expired key".to_string());
        let py_err = map_engine_error(err);

        Python::with_gil(|py| {
            assert!(py_err.is_instance_of::<crate::ffi::python::exceptions::IrvinLicenseError>(py));
        });
    }

    #[test]
    fn map_engine_error_license_feature_denied() {
        let err = IrvinEngineError::LicenseFeatureDenied {
            feature: "swarm".to_string(),
            required_tier: "Pro".to_string(),
        };
        let py_err = map_engine_error(err);

        Python::with_gil(|py| {
            assert!(py_err.is_instance_of::<crate::ffi::python::exceptions::IrvinLicenseError>(py));
            let msg = py_err.value(py).to_string();
            assert!(msg.contains("swarm"), "unexpected message: {}", msg);
            assert!(msg.contains("Pro"), "unexpected message: {}", msg);
        });
    }

    #[test]
    fn map_engine_error_license_quota_exceeded() {
        let err = IrvinEngineError::LicenseFeatureQuotaExceeded {
            feature: "skill_synthesis".to_string(),
            limit: 10,
            used: 15,
        };
        let py_err = map_engine_error(err);

        Python::with_gil(|py| {
            assert!(py_err
                .is_instance_of::<crate::ffi::python::exceptions::IrvinRateLimitError>(py));
            let msg = py_err.value(py).to_string();
            assert!(msg.contains("15/10"), "unexpected message: {}", msg);
        });
    }

    #[test]
    fn map_engine_error_rate_limit_exceeded() {
        let err = IrvinEngineError::RateLimitExceeded("too many requests".to_string());
        let py_err = map_engine_error(err);

        Python::with_gil(|py| {
            assert!(py_err
                .is_instance_of::<crate::ffi::python::exceptions::IrvinRateLimitError>(py));
        });
    }

    #[test]
    fn map_engine_error_shutdown_timeout() {
        let err =
            IrvinEngineError::ShutdownTimeout(std::time::Duration::from_secs(5));
        let py_err = map_engine_error(err);

        Python::with_gil(|py| {
            assert!(py_err.is_instance_of::<crate::ffi::python::exceptions::IrvinTimeoutError>(py));
        });
    }

    #[test]
    fn map_engine_error_config() {
        let err = IrvinEngineError::Config(irvin_engine::ConfigError::InvalidConfig(
            "bad value".to_string(),
        ));
        let py_err = map_engine_error(err);

        Python::with_gil(|py| {
            assert!(py_err.is_instance_of::<crate::ffi::python::exceptions::IrvinConfigError>(py));
        });
    }

    #[test]
    fn map_engine_error_critical_subsystem() {
        let err = IrvinEngineError::CriticalSubsystem {
            name: "inference",
            source: IrvinError::internal("ONNX load failed"),
        };
        let py_err = map_engine_error(err);

        Python::with_gil(|py| {
            assert!(py_err.is_instance_of::<crate::ffi::python::exceptions::IrvinInternalError>(py));
            let msg = py_err.value(py).to_string();
            assert!(msg.contains("inference"), "unexpected message: {}", msg);
        });
    }

    #[test]
    fn map_engine_error_core_delegates_to_map_irvin_error() {
        let core_err = IrvinError::storage("sqlite write failed");
        let err = IrvinEngineError::Core(core_err);
        let py_err = map_engine_error(err);

        Python::with_gil(|py| {
            assert!(py_err.is_instance_of::<crate::ffi::python::exceptions::IrvinStorageError>(py));
        });
    }

    #[test]
    fn map_engine_error_internal_variants() {
        let variants = vec![
            IrvinEngineError::BackgroundTask("bg failed".to_string()),
            IrvinEngineError::TelemetryExport("export failed".to_string()),
            IrvinEngineError::Initialization("init failed".to_string()),
            IrvinEngineError::Execution("exec failed".to_string()),
            IrvinEngineError::Cancelled("cancelled".to_string()),
        ];

        for err in variants {
            let py_err = map_engine_error(err);
            Python::with_gil(|py| {
                assert!(
                    py_err.is_instance_of::<crate::ffi::python::exceptions::IrvinInternalError>(py),
                    "variant did not map to IrvinInternalError"
                );
            });
        }
    }

    #[test]
    fn map_anyhow_error_downcasts_irvin_error() {
        let anyhow_err: anyhow::Error = IrvinError::inference("tensor shape mismatch").into();
        let py_err = map_anyhow_error(anyhow_err);

        Python::with_gil(|py| {
            assert!(py_err.is_instance_of::<crate::ffi::python::exceptions::IrvinInferenceError>(
                py
            ));
        });
    }

    #[test]
    fn map_anyhow_error_downcasts_engine_error() {
        let anyhow_err: anyhow::Error =
            IrvinEngineError::NotInitialized.into();
        let py_err = map_anyhow_error(anyhow_err);

        Python::with_gil(|py| {
            assert!(py_err
                .is_instance_of::<crate::ffi::python::exceptions::IrvinNotInitializedError>(py));
        });
    }

    #[test]
    fn map_anyhow_error_unknown_becomes_internal() {
        let anyhow_err = anyhow::anyhow!("something went wrong");
        let py_err = map_anyhow_error(anyhow_err);

        Python::with_gil(|py| {
            assert!(py_err.is_instance_of::<crate::ffi::python::exceptions::IrvinInternalError>(py));
            let msg = py_err.value(py).to_string();
            assert!(
                msg.contains("something went wrong"),
                "unexpected message: {}",
                msg
            );
        });
    }

    #[test]
    fn into_py_result_ok_passes_through() {
        let result: Result<i32, IrvinError> = Ok(42);
        let py_result = into_py_result(result);
        assert_eq!(py_result.unwrap(), 42);
    }

    #[test]
    fn into_py_result_err_maps_correctly() {
        let result: Result<i32, IrvinError> =
            Err(IrvinError::validation("missing field"));
        let py_result = into_py_result(result);

        Python::with_gil(|py| {
            let err = py_result.unwrap_err();
            assert!(err
                .is_instance_of::<crate::ffi::python::exceptions::IrvinValidationError>(py));
        });
    }

    #[test]
    fn map_engine_error_preserves_core_error_detail() {
        let core_err = IrvinError::network_with_status("timeout", 504);
        let engine_err = IrvinEngineError::Core(core_err);
        let py_err = map_engine_error(engine_err);

        Python::with_gil(|py| {
            assert!(py_err.is_instance_of::<crate::ffi::python::exceptions::IrvinNetworkError>(py));
            let msg = py_err.value(py).to_string();
            assert!(msg.contains("timeout"), "unexpected message: {}", msg);
        });
    }
}

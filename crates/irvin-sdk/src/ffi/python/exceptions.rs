#![allow(missing_docs)]
//! Python exception definitions and error mapping for the Irvin FFI layer.
//!
//! Every variant of `SdkError` has a dedicated Python exception that inherits
//! from `IrvinBaseError`. The mapping is one to one and implemented in
//! `map_sdk_error`, which is the single entry point used by every FFI tool
//! module to convert Rust errors into PyErr instances.
//!
//! The `irvin_ffi_boundary!` macro wraps any Rust closure executed at the FFI
//! boundary with a panic catcher, preventing unwinding from crossing into
//! Python and causing undefined behavior.

use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::types::PyModuleMethods;
use pyo3::PyErr;

use crate::error::SdkError;

create_exception!(irvin, IrvinBaseError, PyException);
create_exception!(irvin, IrvinConfigError, IrvinBaseError);
create_exception!(irvin, IrvinModelError, IrvinBaseError);
create_exception!(irvin, IrvinNetworkError, IrvinBaseError);
create_exception!(irvin, IrvinStorageError, IrvinBaseError);
create_exception!(irvin, IrvinInferenceError, IrvinBaseError);
create_exception!(irvin, IrvinLspError, IrvinBaseError);
create_exception!(irvin, IrvinGuardianError, IrvinBaseError);
create_exception!(irvin, IrvinLicenseError, IrvinBaseError);
create_exception!(irvin, IrvinSandboxError, IrvinBaseError);
create_exception!(irvin, IrvinProviderError, IrvinBaseError);
create_exception!(irvin, IrvinCompressionError, IrvinBaseError);
create_exception!(irvin, IrvinMemoryError, IrvinBaseError);
create_exception!(irvin, IrvinValidationError, IrvinBaseError);
create_exception!(irvin, IrvinRateLimitError, IrvinBaseError);
create_exception!(irvin, IrvinInternalError, IrvinBaseError);
create_exception!(irvin, IrvinNotInitializedError, IrvinBaseError);
create_exception!(irvin, IrvinFeatureDisabledError, IrvinBaseError);
create_exception!(irvin, IrvinTimeoutError, IrvinBaseError);
create_exception!(irvin, IrvinLlmError, IrvinBaseError);
create_exception!(irvin, IrvinSkillError, IrvinBaseError);
create_exception!(irvin, IrvinStreamError, IrvinBaseError);
create_exception!(irvin, IrvinSwarmError, IrvinBaseError);

create_exception!(irvin, IrvinGitHubError, IrvinBaseError);
create_exception!(irvin, IrvinGitHubAccessError, IrvinGitHubError);
create_exception!(irvin, IrvinGitHubAuthError, IrvinGitHubError);
create_exception!(irvin, IrvinGitHubRateLimitError, IrvinGitHubError);

/// Wrap a Rust expression executed at the FFI boundary with a panic catcher.
///
/// If the expression panics, the panic payload is converted into an
/// `IrvinInternalError` instead of propagating across the FFI boundary.
/// The macro is self-contained: it imports `AssertUnwindSafe` internally so
/// callers do not need to bring it into scope.
#[macro_export]
macro_rules! irvin_ffi_boundary {
    ($body:expr) => {{
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| $body));
        match result {
            Ok(v) => v,
            Err(panic_info) => {
                let msg = match panic_info.downcast_ref::<&str>() {
                    Some(s) => format!("Fatal engine panic at FFI boundary: {}", s),
                    None => match panic_info.downcast_ref::<String>() {
                        Some(s) => format!("Fatal engine panic at FFI boundary: {}", s),
                        None => format!(
                            "Fatal engine panic at FFI boundary: {:?}",
                            panic_info
                        ),
                    },
                };
                return Err($crate::error::SdkError::Internal(msg).into());
            }
        }
    }};
}

/// Convert a typed `SdkError` into the corresponding Python exception.
///
/// This is the single mapping function used by every FFI tool module. Each
/// `SdkError` variant maps to exactly one Python exception type, preserving
/// the error message verbatim. The `NotInitialized` variant uses a fixed
/// message guiding the caller to the correct SDK usage pattern.
pub fn map_sdk_error(err: SdkError) -> PyErr {
    match err {
        SdkError::Config(m) => IrvinConfigError::new_err(m),
        SdkError::ModelLoad(m) => IrvinModelError::new_err(m),
        SdkError::Network(m) => IrvinNetworkError::new_err(m),
        SdkError::Storage(m) => IrvinStorageError::new_err(m),
        SdkError::Inference(m) => IrvinInferenceError::new_err(m),
        SdkError::Lsp(m) => IrvinLspError::new_err(m),
        SdkError::Guardian(m) => IrvinGuardianError::new_err(m),
        SdkError::License(m) => IrvinLicenseError::new_err(m),
        SdkError::Sandbox(m) => IrvinSandboxError::new_err(m),
        SdkError::Provider(m) => IrvinProviderError::new_err(m),
        SdkError::Compression(m) => IrvinCompressionError::new_err(m),
        SdkError::Memory(m) => IrvinMemoryError::new_err(m),
        SdkError::Validation(m) => IrvinValidationError::new_err(m),
        SdkError::RateLimit(m) => IrvinRateLimitError::new_err(m),
        SdkError::Internal(m) => IrvinInternalError::new_err(m),
        SdkError::NotInitialized => IrvinNotInitializedError::new_err(
            "SDK not initialized. Use: async with IrvinSDK(config) as sdk:",
        ),
        SdkError::FeatureDisabled(f) => {
            IrvinFeatureDisabledError::new_err(format!("Feature '{f}' is disabled"))
        }
        SdkError::Timeout(m) => IrvinTimeoutError::new_err(m),
        SdkError::Llm(m) => IrvinLlmError::new_err(m),
        SdkError::Skill(m) => IrvinSkillError::new_err(m),
        SdkError::Stream(m) => IrvinStreamError::new_err(m),
        SdkError::Swarm(m) => IrvinSwarmError::new_err(m),
        SdkError::Stats(m) => IrvinInternalError::new_err(format!("Stats: {}", m)),
    }
}

impl From<SdkError> for pyo3::PyErr {
    fn from(err: SdkError) -> Self {
        map_sdk_error(err)
    }
}

/// Register every Irvin exception class on the given Python module.
///
/// Call this once during `#[pymodule]` initialization so that Python code can
/// catch specific exception types with `except irvin.IrvinConfigError:`.
pub fn register_exceptions(m: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    macro_rules! register {
        ($module:expr, $($name:ident),+ $(,)?) => {
            $(
                $module.add(stringify!($name), $module.py().get_type::<$name>())?;
            )+
        };
    }

    register!(
        m,
        IrvinBaseError,
        IrvinConfigError,
        IrvinModelError,
        IrvinNetworkError,
        IrvinStorageError,
        IrvinInferenceError,
        IrvinLspError,
        IrvinGuardianError,
        IrvinLicenseError,
        IrvinSandboxError,
        IrvinProviderError,
        IrvinCompressionError,
        IrvinMemoryError,
        IrvinValidationError,
        IrvinRateLimitError,
        IrvinInternalError,
        IrvinNotInitializedError,
        IrvinFeatureDisabledError,
        IrvinTimeoutError,
        IrvinLlmError,
        IrvinSkillError,
        IrvinStreamError,
        IrvinSwarmError,
        IrvinGitHubError,
        IrvinGitHubAccessError,
        IrvinGitHubAuthError,
        IrvinGitHubRateLimitError,
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::prelude::*;

    fn with_python<F>(f: F)
    where
        F: FnOnce(Python<'_>),
    {
        Python::with_gil(f);
    }

    #[test]
    fn map_sdk_error_config_maps_to_config_exception() {
        let err = SdkError::Config("bad workspace path".into());
        let py_err = map_sdk_error(err);
        with_python(|py| {
            assert!(py_err.is_instance_of::<IrvinConfigError>(py));
            let msg = py_err.value(py).to_string();
            assert!(msg.contains("bad workspace path"), "got: {msg}");
        });
    }

    #[test]
    fn map_sdk_error_model_load_maps_to_model_exception() {
        let err = SdkError::ModelLoad("ONNX file missing".into());
        let py_err = map_sdk_error(err);
        with_python(|py| {
            assert!(py_err.is_instance_of::<IrvinModelError>(py));
        });
    }

    #[test]
    fn map_sdk_error_network_maps_to_network_exception() {
        let err = SdkError::Network("connection refused".into());
        let py_err = map_sdk_error(err);
        with_python(|py| {
            assert!(py_err.is_instance_of::<IrvinNetworkError>(py));
        });
    }

    #[test]
    fn map_sdk_error_storage_maps_to_storage_exception() {
        let err = SdkError::Storage("sqlite locked".into());
        let py_err = map_sdk_error(err);
        with_python(|py| {
            assert!(py_err.is_instance_of::<IrvinStorageError>(py));
        });
    }

    #[test]
    fn map_sdk_error_inference_maps_to_inference_exception() {
        let err = SdkError::Inference("tensor shape mismatch".into());
        let py_err = map_sdk_error(err);
        with_python(|py| {
            assert!(py_err.is_instance_of::<IrvinInferenceError>(py));
        });
    }

    #[test]
    fn map_sdk_error_lsp_maps_to_lsp_exception() {
        let err = SdkError::Lsp("server crashed".into());
        let py_err = map_sdk_error(err);
        with_python(|py| {
            assert!(py_err.is_instance_of::<IrvinLspError>(py));
        });
    }

    #[test]
    fn map_sdk_error_guardian_maps_to_guardian_exception() {
        let err = SdkError::Guardian("rule violation".into());
        let py_err = map_sdk_error(err);
        with_python(|py| {
            assert!(py_err.is_instance_of::<IrvinGuardianError>(py));
        });
    }

    #[test]
    fn map_sdk_error_license_maps_to_license_exception() {
        let err = SdkError::License("key expired".into());
        let py_err = map_sdk_error(err);
        with_python(|py| {
            assert!(py_err.is_instance_of::<IrvinLicenseError>(py));
        });
    }

    #[test]
    fn map_sdk_error_sandbox_maps_to_sandbox_exception() {
        let err = SdkError::Sandbox("seccomp blocked".into());
        let py_err = map_sdk_error(err);
        with_python(|py| {
            assert!(py_err.is_instance_of::<IrvinSandboxError>(py));
        });
    }

    #[test]
    fn map_sdk_error_provider_maps_to_provider_exception() {
        let err = SdkError::Provider("anthropic unavailable".into());
        let py_err = map_sdk_error(err);
        with_python(|py| {
            assert!(py_err.is_instance_of::<IrvinProviderError>(py));
        });
    }

    #[test]
    fn map_sdk_error_compression_maps_to_compression_exception() {
        let err = SdkError::Compression("integrity below threshold".into());
        let py_err = map_sdk_error(err);
        with_python(|py| {
            assert!(py_err.is_instance_of::<IrvinCompressionError>(py));
        });
    }

    #[test]
    fn map_sdk_error_memory_maps_to_memory_exception() {
        let err = SdkError::Memory("embedding failed".into());
        let py_err = map_sdk_error(err);
        with_python(|py| {
            assert!(py_err.is_instance_of::<IrvinMemoryError>(py));
        });
    }

    #[test]
    fn map_sdk_error_validation_maps_to_validation_exception() {
        let err = SdkError::Validation("missing field".into());
        let py_err = map_sdk_error(err);
        with_python(|py| {
            assert!(py_err.is_instance_of::<IrvinValidationError>(py));
        });
    }

    #[test]
    fn map_sdk_error_rate_limit_maps_to_rate_limit_exception() {
        let err = SdkError::RateLimit("daily quota exceeded".into());
        let py_err = map_sdk_error(err);
        with_python(|py| {
            assert!(py_err.is_instance_of::<IrvinRateLimitError>(py));
        });
    }

    #[test]
    fn map_sdk_error_internal_maps_to_internal_exception() {
        let err = SdkError::Internal("unexpected state".into());
        let py_err = map_sdk_error(err);
        with_python(|py| {
            assert!(py_err.is_instance_of::<IrvinInternalError>(py));
        });
    }

    #[test]
    fn map_sdk_error_not_initialized_uses_fixed_message() {
        let err = SdkError::NotInitialized;
        let py_err = map_sdk_error(err);
        with_python(|py| {
            assert!(py_err.is_instance_of::<IrvinNotInitializedError>(py));
            let msg = py_err.value(py).to_string();
            assert!(
                msg.contains("async with IrvinSDK"),
                "expected usage hint in message, got: {msg}"
            );
        });
    }

    #[test]
    fn map_sdk_error_feature_disabled_includes_feature_name() {
        let err = SdkError::FeatureDisabled("swarm".into());
        let py_err = map_sdk_error(err);
        with_python(|py| {
            assert!(py_err.is_instance_of::<IrvinFeatureDisabledError>(py));
            let msg = py_err.value(py).to_string();
            assert!(msg.contains("swarm"), "got: {msg}");
            assert!(msg.contains("disabled"), "got: {msg}");
        });
    }

    #[test]
    fn map_sdk_error_timeout_maps_to_timeout_exception() {
        let err = SdkError::Timeout("operation took too long".into());
        let py_err = map_sdk_error(err);
        with_python(|py| {
            assert!(py_err.is_instance_of::<IrvinTimeoutError>(py));
        });
    }

    #[test]
    fn map_sdk_error_llm_maps_to_llm_exception() {
        let err = SdkError::Llm("context window exceeded".into());
        let py_err = map_sdk_error(err);
        with_python(|py| {
            assert!(py_err.is_instance_of::<IrvinLlmError>(py));
        });
    }

    #[test]
    fn map_sdk_error_skill_maps_to_skill_exception() {
        let err = SdkError::Skill("synthesis failed".into());
        let py_err = map_sdk_error(err);
        with_python(|py| {
            assert!(py_err.is_instance_of::<IrvinSkillError>(py));
        });
    }

    #[test]
    fn map_sdk_error_stream_maps_to_stream_exception() {
        let err = SdkError::Stream("connection dropped".into());
        let py_err = map_sdk_error(err);
        with_python(|py| {
            assert!(py_err.is_instance_of::<IrvinStreamError>(py));
        });
    }

    #[test]
    fn map_sdk_error_swarm_maps_to_swarm_exception() {
        let err = SdkError::Swarm("agent crashed".into());
        let py_err = map_sdk_error(err);
        with_python(|py| {
            assert!(py_err.is_instance_of::<IrvinSwarmError>(py));
        });
    }

    #[test]
    fn all_exceptions_inherit_from_base() {
        with_python(|py| {
            let base = py.get_type::<IrvinBaseError>();
            assert!(py
                .get_type::<IrvinConfigError>()
                .is_subclass(base.as_any())
                .unwrap());
            assert!(py
                .get_type::<IrvinModelError>()
                .is_subclass(base.as_any())
                .unwrap());
            assert!(py
                .get_type::<IrvinNotInitializedError>()
                .is_subclass(base.as_any())
                .unwrap());
            assert!(py
                .get_type::<IrvinSwarmError>()
                .is_subclass(base.as_any())
                .unwrap());
        });
    }

    #[test]
    fn github_exceptions_inherit_from_github_base() {
        with_python(|py| {
            let github_base = py.get_type::<IrvinGitHubError>();
            assert!(py
                .get_type::<IrvinGitHubAccessError>()
                .is_subclass(github_base.as_any())
                .unwrap());
            assert!(py
                .get_type::<IrvinGitHubAuthError>()
                .is_subclass(github_base.as_any())
                .unwrap());
            assert!(py
                .get_type::<IrvinGitHubRateLimitError>()
                .is_subclass(github_base.as_any())
                .unwrap());
        });
    }

    #[test]
    fn github_base_inherits_from_irvin_base() {
        with_python(|py| {
            let base = py.get_type::<IrvinBaseError>();
            assert!(py
                .get_type::<IrvinGitHubError>()
                .is_subclass(base.as_any())
                .unwrap());
        });
    }

    #[test]
    fn register_exceptions_adds_all_types_to_module() {
        Python::with_gil(|py| {
            let module = PyModule::new(py, "test_irvin").unwrap();
            register_exceptions(&module).unwrap();

            let expected_names = [
                "IrvinBaseError",
                "IrvinConfigError",
                "IrvinModelError",
                "IrvinNetworkError",
                "IrvinStorageError",
                "IrvinInferenceError",
                "IrvinLspError",
                "IrvinGuardianError",
                "IrvinLicenseError",
                "IrvinSandboxError",
                "IrvinProviderError",
                "IrvinCompressionError",
                "IrvinMemoryError",
                "IrvinValidationError",
                "IrvinRateLimitError",
                "IrvinInternalError",
                "IrvinNotInitializedError",
                "IrvinFeatureDisabledError",
                "IrvinTimeoutError",
                "IrvinLlmError",
                "IrvinSkillError",
                "IrvinStreamError",
                "IrvinSwarmError",
                "IrvinGitHubError",
                "IrvinGitHubAccessError",
                "IrvinGitHubAuthError",
                "IrvinGitHubRateLimitError",
            ];

            for name in expected_names {
                assert!(
                    module.getattr(name).is_ok(),
                    "exception '{name}' was not registered"
                );
            }
        });
    }

    #[test]
    fn ffi_boundary_macro_returns_ok_value() {
        fn helper() -> Result<i32, PyErr> {
            let v = irvin_ffi_boundary!(42);
            Ok(v)
        }
        assert_eq!(helper().unwrap(), 42);
    }

    #[test]
    fn ffi_boundary_macro_catches_panic_with_string_message() {
        fn helper() -> Result<(), PyErr> {
            let _v: i32 = irvin_ffi_boundary!(panic!("boom"));
            Ok(())
        }
        let result = helper();
        assert!(result.is_err());
        with_python(|py| {
            let err = result.unwrap_err();
            assert!(err.is_instance_of::<IrvinInternalError>(py));
            let msg = err.value(py).to_string();
            assert!(msg.contains("boom"), "got: {msg}");
            assert!(msg.contains("FFI boundary"), "got: {msg}");
        });
    }

    #[test]
    fn ffi_boundary_macro_catches_panic_with_str_message() {
        fn helper() -> Result<(), PyErr> {
            let _v: i32 = irvin_ffi_boundary!(panic!("static str panic"));
            Ok(())
        }
        let result = helper();
        assert!(result.is_err());
        with_python(|py| {
            let err = result.unwrap_err();
            assert!(err.is_instance_of::<IrvinInternalError>(py));
            let msg = err.value(py).to_string();
            assert!(msg.contains("static str panic"), "got: {msg}");
        });
    }

    #[test]
    fn error_message_is_preserved_verbatim() {
        let original = "specific diagnostic: line 42, column 7";
        let err = SdkError::Validation(original.into());
        let py_err = map_sdk_error(err);
        with_python(|py| {
            let msg = py_err.value(py).to_string();
            assert_eq!(msg, original);
        });
    }
}

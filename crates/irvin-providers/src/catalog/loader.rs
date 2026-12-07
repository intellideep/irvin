//! Catalog loader utilities.
//!
//! This module is the single entry point for materialising a
//! [`RemoteCatalog`] from a JSON source. The catalog can arrive from
//! three places: the embedded `default.json` shipped with the crate,
//! the on-disk cache at `~/.irvin/providers.cache.json`, or a remote
//! URL pointed to by `IRVIN_PROVIDER_CATALOG_URL`. The loader treats
//! all three sources uniformly, parsing the JSON into typed structs
//! and running a comprehensive validation pass before the catalog is
//! handed to the registry.
//!
//! Validation is intentionally strict. A single malformed provider
//! definition (empty id, negative cost, custom protocol without a
//! body template) causes the whole load to fail so the engine never
//! operates on a partially-valid catalog. Callers that want best-
//! effort loading should catch the error and fall back to the
//! embedded catalog, which is guaranteed to pass validation at
//! compile time.

use super::definition::{ProviderDefinition, RemoteCatalog};
use anyhow::{Context, Result};
use std::path::Path;

/// Load and validate a catalog from a JSON file on disk. This is the
/// synchronous entry point used by tests and by the local-cache
/// bootstrap path. The engine's main catalog loading path is async
/// and lives in `ProviderCatalog::bootstrap`, which uses this
/// function only after a remote fetch has already written the file.
pub fn load_from_file(path: &Path) -> Result<RemoteCatalog> {
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read catalog file: {:?}", path))?;
    let catalog: RemoteCatalog = serde_json::from_str(&content)
        .with_context(|| format!("Failed to parse catalog JSON: {:?}", path))?;
    validate_catalog(&catalog)?;
    Ok(catalog)
}

/// Persist a catalog to disk as pretty-printed JSON. The parent
/// directory is created if it does not exist. This function is
/// exposed for tooling and tests; the engine's runtime cache writes
/// happen directly in `ProviderCatalog::fetch_and_merge` to keep the
/// hot path async.
pub fn save_to_file(catalog: &RemoteCatalog, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create cache directory: {:?}", parent))?;
    }
    let content =
        serde_json::to_string_pretty(catalog).context("Failed to serialize catalog")?;
    std::fs::write(path, content)
        .with_context(|| format!("Failed to write catalog file: {:?}", path))
}

/// Run every validation check against a fully-parsed catalog. The
/// embedded `default.json` is validated at compile time by a test in
/// this module; remote catalogs are validated here before being
/// accepted by the registry.
pub fn validate_catalog(catalog: &RemoteCatalog) -> Result<()> {
    if catalog.schema_version != 1 {
        anyhow::bail!(
            "Unsupported catalog schema_version: {} (expected 1)",
            catalog.schema_version
        );
    }
    if catalog.providers.is_empty() {
        anyhow::bail!("Catalog must declare at least one provider");
    }
    let mut seen_ids = std::collections::HashSet::new();
    for provider in &catalog.providers {
        validate_provider(provider)?;
        validate_models(provider)?;
        if !seen_ids.insert(&provider.id) {
            anyhow::bail!("Duplicate provider id in catalog: '{}'", provider.id);
        }
    }
    Ok(())
}

/// Validate that a provider definition carries every required field
/// and that the fields are internally consistent. The checks are
/// ordered from cheapest to most expensive so a malformed catalog
/// fails fast with a clear error message.
pub fn validate_provider(provider: &ProviderDefinition) -> Result<()> {
    if provider.id.is_empty() {
        anyhow::bail!("Provider missing required 'id' field");
    }
    if provider.name.is_empty() {
        anyhow::bail!("Provider '{}' missing required 'name' field", provider.id);
    }
    if provider.base_url.is_empty() && provider.base_url_env.is_none() {
        anyhow::bail!(
            "Provider '{}' must have either 'base_url' or 'base_url_env'",
            provider.id
        );
    }
    if provider.endpoint_path.is_empty() {
        anyhow::bail!("Provider '{}' missing required 'endpoint_path'", provider.id);
    }
    validate_auth(provider)?;
    validate_custom_protocol(provider)?;
    Ok(())
}

/// Validate the authentication configuration for a provider. Every
/// variant except `None` must carry non-empty identifiers so the
/// generic provider can resolve the API key at request time.
fn validate_auth(provider: &ProviderDefinition) -> Result<()> {
    use crate::catalog::AuthConfig;
    match &provider.auth {
        AuthConfig::Bearer {
            env_var,
            keyring_name,
        } => {
            if env_var.is_empty() {
                anyhow::bail!(
                    "Provider '{}' Bearer auth requires non-empty env_var",
                    provider.id
                );
            }
            if keyring_name.is_empty() {
                anyhow::bail!(
                    "Provider '{}' Bearer auth requires non-empty keyring_name",
                    provider.id
                );
            }
        }
        AuthConfig::Header {
            header_name,
            env_var,
            keyring_name,
        } => {
            if header_name.is_empty() {
                anyhow::bail!(
                    "Provider '{}' Header auth requires non-empty header_name",
                    provider.id
                );
            }
            if env_var.is_empty() {
                anyhow::bail!(
                    "Provider '{}' Header auth requires non-empty env_var",
                    provider.id
                );
            }
            if keyring_name.is_empty() {
                anyhow::bail!(
                    "Provider '{}' Header auth requires non-empty keyring_name",
                    provider.id
                );
            }
        }
        AuthConfig::QueryParam {
            param_name,
            env_var,
            keyring_name,
        } => {
            if param_name.is_empty() {
                anyhow::bail!(
                    "Provider '{}' QueryParam auth requires non-empty param_name",
                    provider.id
                );
            }
            if env_var.is_empty() {
                anyhow::bail!(
                    "Provider '{}' QueryParam auth requires non-empty env_var",
                    provider.id
                );
            }
            if keyring_name.is_empty() {
                anyhow::bail!(
                    "Provider '{}' QueryParam auth requires non-empty keyring_name",
                    provider.id
                );
            }
        }
        AuthConfig::None => {}
    }
    Ok(())
}

/// Validate that a `Custom` protocol provider carries the fields the
/// adapter needs to actually build a request. Other protocol kinds
/// ignore these fields, so we only enforce consistency when
/// `protocol == Custom`.
fn validate_custom_protocol(provider: &ProviderDefinition) -> Result<()> {
    use crate::catalog::ProtocolKind;
    if !matches!(provider.protocol, ProtocolKind::Custom) {
        return Ok(());
    }
    if let Some(ref method) = provider.custom_method {
        let upper = method.to_ascii_uppercase();
        if !matches!(
            upper.as_str(),
            "GET" | "POST" | "PUT" | "DELETE" | "PATCH"
        ) {
            anyhow::bail!(
                "Provider '{}' has invalid custom_method '{}': \
                 expected GET, POST, PUT, DELETE or PATCH",
                provider.id,
                method
            );
        }
    }
    if let Some(ref template) = provider.custom_body_template {
        if template.trim().is_empty() {
            anyhow::bail!(
                "Provider '{}' has empty custom_body_template",
                provider.id
            );
        }
    }
    if provider.custom_body_template.is_none() && provider.custom_method.is_none() {
        anyhow::bail!(
            "Provider '{}' uses Custom protocol but declares neither \
             custom_body_template nor custom_method; the custom adapter \
             would have nothing to send",
            provider.id
        );
    }
    Ok(())
}

/// Validate every model definition within a provider. Rejects empty
/// ids, zero context windows, and negative costs. Zero costs are
/// allowed to cover local providers like Ollama.
pub fn validate_models(provider: &ProviderDefinition) -> Result<()> {
    let mut seen_ids = std::collections::HashSet::new();
    for model in &provider.models {
        if model.id.is_empty() {
            anyhow::bail!(
                "Model in provider '{}' missing required 'id' field",
                provider.id
            );
        }
        if !seen_ids.insert(&model.id) {
            anyhow::bail!(
                "Duplicate model id '{}' in provider '{}'",
                model.id,
                provider.id
            );
        }
        if model.max_context == 0 {
            anyhow::bail!(
                "Model '{}/{}' has invalid max_context: 0",
                provider.id,
                model.id
            );
        }
        if model.max_output == 0 {
            anyhow::bail!(
                "Model '{}/{}' has invalid max_output: 0",
                provider.id,
                model.id
            );
        }
        if model.input_cost_per_1m < 0.0 {
            anyhow::bail!(
                "Model '{}/{}' has negative input_cost_per_1m: {}",
                provider.id,
                model.id,
                model.input_cost_per_1m
            );
        }
        if model.output_cost_per_1m < 0.0 {
            anyhow::bail!(
                "Model '{}/{}' has negative output_cost_per_1m: {}",
                provider.id,
                model.id,
                model.output_cost_per_1m
            );
        }
        if let Some(cost) = model.cache_read_cost_per_1m {
            if cost < 0.0 {
                anyhow::bail!(
                    "Model '{}/{}' has negative cache_read_cost_per_1m: {}",
                    provider.id,
                    model.id,
                    cost
                );
            }
        }
        if let Some(cost) = model.cache_write_cost_per_1m {
            if cost < 0.0 {
                anyhow::bail!(
                    "Model '{}/{}' has negative cache_write_cost_per_1m: {}",
                    provider.id,
                    model.id,
                    cost
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::{AuthConfig, ModelDefinition, ProtocolKind};
    use std::collections::HashMap;
    use tempfile::TempDir;

    /// Build a minimal valid provider definition. Tests mutate
    /// specific fields to verify that validation catches the
    /// corresponding malformed input.
    fn valid_provider(id: &str) -> ProviderDefinition {
        ProviderDefinition {
            id: id.to_string(),
            name: format!("Provider {}", id),
            protocol: ProtocolKind::OpenAiCompatible,
            enabled: true,
            priority: 10,
            base_url: "https://api.example.com/v1".to_string(),
            base_url_env: None,
            endpoint_path: "/chat/completions".to_string(),
            stream_endpoint_path: None,
            list_models_endpoint: None,
            auth: AuthConfig::None,
            default_headers: HashMap::new(),
            chat_overrides: crate::catalog::ChatOverrides::default(),
            models: vec![ModelDefinition {
                id: "model-a".to_string(),
                name: "Model A".to_string(),
                aliases: Vec::new(),
                max_context: 8_000,
                max_output: 1_000,
                supports_tools: true,
                supports_streaming: true,
                supports_vision: false,
                supports_web_search: false,
                input_cost_per_1m: 0.5,
                output_cost_per_1m: 1.5,
                cache_read_cost_per_1m: None,
                cache_write_cost_per_1m: None,
                knowledge_cutoff: None,
                release_date: None,
                deprecated: None,
            }],
            dynamic_models: None,
            custom_method: None,
            custom_body_template: None,
            custom_content_type: None,
            custom_headers: Vec::new(),
            custom_timeout_secs: None,
            custom_stream_default: None,
            custom_content_path: None,
            custom_stream_content_path: None,
            custom_raw_text_sse: false,
        }
    }

    #[test]
    fn validate_default_embedded_catalog_passes() {
        let json = include_str!("default.json");
        let catalog: RemoteCatalog = serde_json::from_str(json)
            .expect("embedded default.json must parse");
        validate_catalog(&catalog).expect("embedded default.json must validate");
    }

    #[test]
    fn validate_default_catalog_provider_by_provider() {
        let json = include_str!("default.json");
        let catalog: RemoteCatalog = serde_json::from_str(json).unwrap();
        for provider in &catalog.providers {
            validate_provider(provider)
                .unwrap_or_else(|e| panic!("provider '{}' failed: {}", provider.id, e));
            validate_models(provider)
                .unwrap_or_else(|e| panic!("models for '{}' failed: {}", provider.id, e));
        }
    }

    #[test]
    fn validate_provider_rejects_empty_id() {
        let mut provider = valid_provider("x");
        provider.id = String::new();
        let err = validate_provider(&provider).unwrap_err();
        assert!(
            err.to_string().contains("id"),
            "error must mention the missing field, got: {}",
            err
        );
    }

    #[test]
    fn validate_provider_rejects_empty_name() {
        let mut provider = valid_provider("x");
        provider.name = String::new();
        let err = validate_provider(&provider).unwrap_err();
        assert!(err.to_string().contains("name"));
    }

    #[test]
    fn validate_provider_rejects_missing_base_url_and_env() {
        let mut provider = valid_provider("x");
        provider.base_url = String::new();
        provider.base_url_env = None;
        let err = validate_provider(&provider).unwrap_err();
        assert!(
            err.to_string().contains("base_url"),
            "error must mention base_url, got: {}",
            err
        );
    }

    #[test]
    fn validate_provider_accepts_base_url_env_instead_of_url() {
        let mut provider = valid_provider("x");
        provider.base_url = String::new();
        provider.base_url_env = Some("CUSTOM_PROVIDER_URL".to_string());
        assert!(validate_provider(&provider).is_ok());
    }

    #[test]
    fn validate_provider_rejects_empty_endpoint_path() {
        let mut provider = valid_provider("x");
        provider.endpoint_path = String::new();
        let err = validate_provider(&provider).unwrap_err();
        assert!(err.to_string().contains("endpoint_path"));
    }

    #[test]
    fn validate_auth_rejects_bearer_with_empty_env_var() {
        let mut provider = valid_provider("x");
        provider.auth = AuthConfig::Bearer {
            env_var: String::new(),
            keyring_name: "x".to_string(),
        };
        let err = validate_provider(&provider).unwrap_err();
        assert!(err.to_string().contains("env_var"));
    }

    #[test]
    fn validate_auth_rejects_bearer_with_empty_keyring_name() {
        let mut provider = valid_provider("x");
        provider.auth = AuthConfig::Bearer {
            env_var: "X_API_KEY".to_string(),
            keyring_name: String::new(),
        };
        let err = validate_provider(&provider).unwrap_err();
        assert!(err.to_string().contains("keyring_name"));
    }

    #[test]
    fn validate_auth_rejects_header_with_empty_header_name() {
        let mut provider = valid_provider("x");
        provider.auth = AuthConfig::Header {
            header_name: String::new(),
            env_var: "X_API_KEY".to_string(),
            keyring_name: "x".to_string(),
        };
        let err = validate_provider(&provider).unwrap_err();
        assert!(err.to_string().contains("header_name"));
    }

    #[test]
    fn validate_auth_rejects_query_param_with_empty_param_name() {
        let mut provider = valid_provider("x");
        provider.auth = AuthConfig::QueryParam {
            param_name: String::new(),
            env_var: "X_API_KEY".to_string(),
            keyring_name: "x".to_string(),
        };
        let err = validate_provider(&provider).unwrap_err();
        assert!(err.to_string().contains("param_name"));
    }

    #[test]
    fn validate_custom_protocol_rejects_invalid_http_method() {
        let mut provider = valid_provider("x");
        provider.protocol = ProtocolKind::Custom;
        provider.custom_method = Some("FOOBAR".to_string());
        provider.custom_body_template = Some(r#"{"q":"{{model}}"}"#.to_string());
        let err = validate_provider(&provider).unwrap_err();
        assert!(
            err.to_string().contains("custom_method"),
            "error must mention custom_method, got: {}",
            err
        );
    }

    #[test]
    fn validate_custom_protocol_accepts_valid_methods() {
        for method in ["GET", "POST", "PUT", "DELETE", "PATCH"] {
            let mut provider = valid_provider("x");
            provider.protocol = ProtocolKind::Custom;
            provider.custom_method = Some(method.to_string());
            provider.custom_body_template = Some(r#"{"q":"{{model}}"}"#.to_string());
            assert!(
                validate_provider(&provider).is_ok(),
                "{} must be accepted as custom_method",
                method
            );
        }
    }

    #[test]
    fn validate_custom_protocol_rejects_empty_body_template() {
        let mut provider = valid_provider("x");
        provider.protocol = ProtocolKind::Custom;
        provider.custom_body_template = Some("   ".to_string());
        let err = validate_provider(&provider).unwrap_err();
        assert!(err.to_string().contains("custom_body_template"));
    }

    #[test]
    fn validate_custom_protocol_rejects_completely_empty_custom_config() {
        let mut provider = valid_provider("x");
        provider.protocol = ProtocolKind::Custom;
        let err = validate_provider(&provider).unwrap_err();
        assert!(
            err.to_string().contains("Custom protocol"),
            "error must mention Custom protocol requirements, got: {}",
            err
        );
    }

    #[test]
    fn validate_custom_protocol_ignores_other_protocols() {
        let mut provider = valid_provider("x");
        provider.protocol = ProtocolKind::OpenAiCompatible;
        provider.custom_body_template = Some("   ".to_string());
        assert!(
            validate_provider(&provider).is_ok(),
            "custom_* fields must be ignored for non-Custom protocols"
        );
    }

    #[test]
    fn validate_models_rejects_empty_model_id() {
        let mut provider = valid_provider("x");
        provider.models[0].id = String::new();
        let err = validate_models(&provider).unwrap_err();
        assert!(err.to_string().contains("id"));
    }

    #[test]
    fn validate_models_rejects_zero_max_context() {
        let mut provider = valid_provider("x");
        provider.models[0].max_context = 0;
        let err = validate_models(&provider).unwrap_err();
        assert!(err.to_string().contains("max_context"));
    }

    #[test]
    fn validate_models_rejects_zero_max_output() {
        let mut provider = valid_provider("x");
        provider.models[0].max_output = 0;
        let err = validate_models(&provider).unwrap_err();
        assert!(err.to_string().contains("max_output"));
    }

    #[test]
    fn validate_models_accepts_zero_cost_for_local_providers() {
        let mut provider = valid_provider("ollama-local");
        provider.models[0].input_cost_per_1m = 0.0;
        provider.models[0].output_cost_per_1m = 0.0;
        assert!(validate_models(&provider).is_ok());
    }

    #[test]
    fn validate_models_rejects_negative_input_cost() {
        let mut provider = valid_provider("x");
        provider.models[0].input_cost_per_1m = -5.0;
        let err = validate_models(&provider).unwrap_err();
        assert!(err.to_string().contains("input_cost_per_1m"));
    }

    #[test]
    fn validate_models_rejects_negative_output_cost() {
        let mut provider = valid_provider("x");
        provider.models[0].output_cost_per_1m = -1.0;
        let err = validate_models(&provider).unwrap_err();
        assert!(err.to_string().contains("output_cost_per_1m"));
    }

    #[test]
    fn validate_models_rejects_negative_cache_read_cost() {
        let mut provider = valid_provider("x");
        provider.models[0].cache_read_cost_per_1m = Some(-0.5);
        let err = validate_models(&provider).unwrap_err();
        assert!(err.to_string().contains("cache_read_cost_per_1m"));
    }

    #[test]
    fn validate_models_rejects_negative_cache_write_cost() {
        let mut provider = valid_provider("x");
        provider.models[0].cache_write_cost_per_1m = Some(-1.0);
        let err = validate_models(&provider).unwrap_err();
        assert!(err.to_string().contains("cache_write_cost_per_1m"));
    }

    #[test]
    fn validate_models_rejects_duplicate_model_ids() {
        let mut provider = valid_provider("x");
        let duplicate = provider.models[0].clone();
        provider.models.push(duplicate);
        let err = validate_models(&provider).unwrap_err();
        assert!(
            err.to_string().contains("Duplicate model id"),
            "error must mention duplicate, got: {}",
            err
        );
    }

    #[test]
    fn validate_catalog_rejects_unsupported_schema_version() {
        let mut catalog = RemoteCatalog {
            schema_version: 99,
            updated_at: "2026-10-17T00:00:00Z".to_string(),
            signature: None,
            defaults: crate::catalog::CatalogDefaults {
                refresh_interval_hours: 24,
                request_timeout_secs: 30,
                max_retries: 3,
                stream_done_markers: HashMap::new(),
            },
            providers: vec![valid_provider("x")],
        };
        catalog.schema_version = 99;
        let err = validate_catalog(&catalog).unwrap_err();
        assert!(err.to_string().contains("schema_version"));
    }

    #[test]
    fn validate_catalog_rejects_empty_providers_list() {
        let catalog = RemoteCatalog {
            schema_version: 1,
            updated_at: "2026-10-17T00:00:00Z".to_string(),
            signature: None,
            defaults: crate::catalog::CatalogDefaults {
                refresh_interval_hours: 24,
                request_timeout_secs: 30,
                max_retries: 3,
                stream_done_markers: HashMap::new(),
            },
            providers: Vec::new(),
        };
        let err = validate_catalog(&catalog).unwrap_err();
        assert!(err.to_string().contains("at least one provider"));
    }

    #[test]
    fn validate_catalog_rejects_duplicate_provider_ids() {
        let catalog = RemoteCatalog {
            schema_version: 1,
            updated_at: "2026-10-17T00:00:00Z".to_string(),
            signature: None,
            defaults: crate::catalog::CatalogDefaults {
                refresh_interval_hours: 24,
                request_timeout_secs: 30,
                max_retries: 3,
                stream_done_markers: HashMap::new(),
            },
            providers: vec![valid_provider("openai"), valid_provider("openai")],
        };
        let err = validate_catalog(&catalog).unwrap_err();
        assert!(
            err.to_string().contains("Duplicate provider id"),
            "error must mention duplicate, got: {}",
            err
        );
    }

    #[test]
    fn load_from_file_round_trips_through_save() {
        let json = include_str!("default.json");
        let original: RemoteCatalog = serde_json::from_str(json).unwrap();
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("catalog.json");

        save_to_file(&original, &path).expect("save must succeed");
        let loaded = load_from_file(&path).expect("load must succeed");

        assert_eq!(original.schema_version, loaded.schema_version);
        assert_eq!(original.providers.len(), loaded.providers.len());
        assert_eq!(original.providers[0].id, loaded.providers[0].id);
    }

    #[test]
    fn load_from_file_fails_on_missing_file() {
        let path = Path::new("/nonexistent/path/to/catalog.json");
        let err = load_from_file(path).unwrap_err();
        assert!(err.to_string().contains("Failed to read"));
    }

    #[test]
    fn load_from_file_fails_on_malformed_json() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("bad.json");
        std::fs::write(&path, "{ not valid json").unwrap();
        let err = load_from_file(&path).unwrap_err();
        assert!(
            err.to_string().contains("Failed to parse"),
            "error must mention parse failure, got: {}",
            err
        );
    }

    #[test]
    fn load_from_file_fails_when_validation_fails() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("invalid.json");
        let invalid = r#"{
            "schema_version": 1,
            "updated_at": "2026-10-17T00:00:00Z",
            "signature": null,
            "defaults": {
                "refresh_interval_hours": 24,
                "request_timeout_secs": 30,
                "max_retries": 3,
                "stream_done_markers": {}
            },
            "providers": []
        }"#;
        std::fs::write(&path, invalid).unwrap();
        let err = load_from_file(&path).unwrap_err();
        assert!(
            err.to_string().contains("at least one provider"),
            "validation error must propagate, got: {}",
            err
        );
    }

    #[test]
    fn save_to_file_creates_parent_directories() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("nested").join("deep").join("catalog.json");
        let json = include_str!("default.json");
        let catalog: RemoteCatalog = serde_json::from_str(json).unwrap();
        save_to_file(&catalog, &path).expect("save must succeed and create parents");
        assert!(path.exists());
    }
}

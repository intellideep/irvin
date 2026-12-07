//! JSON-RPC 2.0 wire types, following the specification at
//! <https://www.jsonrpc.org/specification>.
//!
//! These types form the envelope layer between an MCP transport and
//! [`crate::server::McpServer`]. A transport parses an incoming line into a
//! [`Request`] or a [`Notification`], hands the method and params to the
//! server, and serializes the resulting [`Response`] back on the wire.
//!
//! The error codes reproduce the ones defined by JSON-RPC 2.0 exactly, so a
//! conforming client such as Claude Desktop, Cursor or the MCP Inspector can
//! react to a failure using only its own knowledge of the specification.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The identifier of a JSON-RPC request or response.
///
/// The specification permits a number, a string, or null. Most clients send
/// numbers, but all three shapes must survive a round trip unchanged. The
/// untagged representation mirrors the wire format directly: a number on the
/// wire becomes `Number`, a quoted string becomes `String`, and the JSON
/// literal `null` becomes `Null`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Id {
    /// A numeric identifier, the shape most clients send.
    Number(i64),
    /// A string identifier. The specification allows it and it must be
    /// echoed back exactly as received.
    String(String),
    /// The null identifier. Reserved for error responses to requests whose
    /// identifier could not be read.
    Null,
}

/// A JSON-RPC request. Represents a method call that expects a reply.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Request {
    /// The protocol version marker. JSON-RPC 2.0 requires the literal string
    /// `"2.0"` here and a transport must reject any other value.
    pub jsonrpc: String,
    /// The identifier echoed back in the matching response.
    pub id: Id,
    /// The method name to invoke, such as `initialize` or `tools/list`.
    pub method: String,
    /// Method-specific parameters. Absent when the method takes none.
    #[serde(default)]
    pub params: Option<Value>,
}

/// A JSON-RPC notification. Represents a method call that must not be
/// answered. The transport routes these through a different handler than
/// requests and never writes a response for them.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Notification {
    /// The protocol version marker. JSON-RPC 2.0 requires the literal string
    /// `"2.0"` here and a transport must reject any other value.
    pub jsonrpc: String,
    /// The notification name, such as `notifications/initialized`.
    pub method: String,
    /// Notification-specific parameters. Absent when the notification carries
    /// none.
    #[serde(default)]
    pub params: Option<Value>,
}

/// A JSON-RPC response. Exactly one of `result` or `error` is populated.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Response {
    /// The protocol version marker, always `"2.0"`.
    pub jsonrpc: String,
    /// The identifier copied from the originating request. Set to
    /// [`Id::Null`] when the request could not be parsed far enough to read
    /// its identifier, which the specification permits for parse errors and
    /// invalid requests.
    pub id: Id,
    /// The successful result. Omitted from the wire when `error` is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    /// The failure details. Omitted from the wire when `result` is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<ErrorObject>,
}

/// Structured failure information carried inside an error [`Response`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorObject {
    /// The machine-readable error code. See the module-level constants for
    /// the codes defined by JSON-RPC 2.0.
    pub code: i32,
    /// A short, human-readable description of the failure.
    pub message: String,
    /// Optional additional information about the failure, such as the
    /// offending value or a stack trace. The specification leaves the shape
    /// open.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

/// Invalid JSON was received on the wire.
pub const PARSE_ERROR: i32 = -32700;
/// The envelope is valid JSON but not a well-formed JSON-RPC request.
pub const INVALID_REQUEST: i32 = -32600;
/// The requested method does not exist on this server.
pub const METHOD_NOT_FOUND: i32 = -32601;
/// The method exists but the parameters are invalid for it.
pub const INVALID_PARAMS: i32 = -32602;
/// An internal error occurred while handling the request.
pub const INTERNAL_ERROR: i32 = -32603;

impl Response {
    /// Build a success response carrying `result`.
    #[must_use]
    pub fn ok(id: Id, result: Value) -> Self {
        Self {
            jsonrpc: "2.0".into(),
            id,
            result: Some(result),
            error: None,
        }
    }

    /// Build a failure response carrying `code` and `message`.
    #[must_use]
    pub fn err(id: Id, code: i32, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0".into(),
            id,
            result: None,
            error: Some(ErrorObject {
                code,
                message: message.into(),
                data: None,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn request_with_numeric_id_and_no_params_parses() {
        let raw = r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#;
        let request: Request = serde_json::from_str(raw).expect("valid request");
        assert_eq!(request.jsonrpc, "2.0");
        assert_eq!(request.id, Id::Number(1));
        assert_eq!(request.method, "initialize");
        assert!(request.params.is_none());
    }

    #[test]
    fn request_with_string_id_and_object_params_parses() {
        let raw = r#"{"jsonrpc":"2.0","id":"req-42","method":"tools/call","params":{"name":"memory_list"}}"#;
        let request: Request = serde_json::from_str(raw).expect("valid request");
        assert_eq!(request.id, Id::String("req-42".into()));
        assert_eq!(
            request.params,
            Some(json!({ "name": "memory_list" }))
        );
    }

    #[test]
    fn request_with_array_params_parses() {
        let raw = r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":[1,2,3]}"#;
        let request: Request = serde_json::from_str(raw).expect("valid request");
        assert_eq!(request.params, Some(json!([1, 2, 3])));
    }

    #[test]
    fn request_ignores_unknown_fields() {
        let raw = r#"{"jsonrpc":"2.0","id":1,"method":"ping","extra":"ignored"}"#;
        let request: Request = serde_json::from_str(raw).expect("valid request");
        assert_eq!(request.method, "ping");
        assert_eq!(request.id, Id::Number(1));
    }

    #[test]
    fn notification_without_id_parses() {
        let raw = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
        let notification: Notification = serde_json::from_str(raw).expect("valid notification");
        assert_eq!(notification.jsonrpc, "2.0");
        assert_eq!(notification.method, "notifications/initialized");
        assert!(notification.params.is_none());
    }

    #[test]
    fn notification_with_params_parses() {
        let raw = r#"{"jsonrpc":"2.0","method":"notifications/progress","params":{"percent":42}}"#;
        let notification: Notification = serde_json::from_str(raw).expect("valid notification");
        assert_eq!(notification.params, Some(json!({ "percent": 42 })));
    }

    #[test]
    fn ok_response_carries_result_and_omits_error() {
        let response = Response::ok(Id::Number(7), json!({ "value": 42 }));
        let wire: Value = serde_json::to_value(&response).expect("serialize");

        assert_eq!(wire["jsonrpc"], "2.0");
        assert_eq!(wire["id"], 7);
        assert_eq!(wire["result"]["value"], 42);
        assert!(wire.get("error").is_none());
    }

    #[test]
    fn err_response_carries_error_and_omits_result() {
        let response = Response::err(Id::Number(7), METHOD_NOT_FOUND, "Method not found: foo");
        let wire: Value = serde_json::to_value(&response).expect("serialize");

        assert_eq!(wire["jsonrpc"], "2.0");
        assert_eq!(wire["id"], 7);
        assert_eq!(wire["error"]["code"], METHOD_NOT_FOUND);
        assert_eq!(wire["error"]["message"], "Method not found: foo");
        assert!(wire.get("result").is_none());
    }

    #[test]
    fn err_response_with_null_id_serializes_explicit_null() {
        let response = Response::err(Id::Null, PARSE_ERROR, "Parse error");
        let wire: Value = serde_json::to_value(&response).expect("serialize");

        assert!(
            wire.as_object().expect("object").contains_key("id"),
            "the id key must be present on the wire"
        );
        assert!(wire["id"].is_null());
    }

    #[test]
    fn response_roundtrips_through_serde() {
        let ok = Response::ok(Id::String("req-1".into()), json!({ "value": 42 }));
        let text = serde_json::to_string(&ok).expect("serialize");
        let parsed: Response = serde_json::from_str(&text).expect("deserialize");
        assert_eq!(parsed.id, Id::String("req-1".into()));
        assert_eq!(parsed.result, Some(json!({ "value": 42 })));
        assert!(parsed.error.is_none());

        let failed = Response::err(Id::Number(-1), INVALID_PARAMS, "bad input");
        let text = serde_json::to_string(&failed).expect("serialize");
        let parsed: Response = serde_json::from_str(&text).expect("deserialize");
        assert_eq!(parsed.id, Id::Number(-1));
        assert!(parsed.result.is_none());
        let error = parsed.error.expect("error object");
        assert_eq!(error.code, INVALID_PARAMS);
        assert_eq!(error.message, "bad input");
        assert!(error.data.is_none());
    }

    #[test]
    fn id_roundtrips_for_every_variant() {
        let cases = [
            Id::Number(0),
            Id::Number(-7),
            Id::Number(i64::MAX),
            Id::Number(i64::MIN),
            Id::String(String::new()),
            Id::String("req-42".into()),
            Id::Null,
        ];
        for original in cases {
            let wire = serde_json::to_string(&original).expect("serialize");
            let back: Id = serde_json::from_str(&wire).expect("deserialize");
            assert_eq!(back, original, "round trip failed for {:?}", original);
        }
    }

    #[test]
    fn id_rejects_float_values() {
        let result: Result<Id, _> = serde_json::from_str("42.5");
        assert!(
            result.is_err(),
            "JSON-RPC forbids non-integer numeric identifiers"
        );
    }

    #[test]
    fn error_object_omits_data_when_absent() {
        let response = Response::err(Id::Number(1), INVALID_PARAMS, "bad");
        let wire: Value = serde_json::to_value(&response).expect("serialize");
        assert!(wire["error"].get("data").is_none());
    }

    #[test]
    fn error_object_carries_data_when_present() {
        let response = Response {
            jsonrpc: "2.0".into(),
            id: Id::Number(1),
            result: None,
            error: Some(ErrorObject {
                code: INVALID_PARAMS,
                message: "bad argument".into(),
                data: Some(json!({ "field": "top_k", "reason": "above maximum" })),
            }),
        };
        let wire: Value = serde_json::to_value(&response).expect("serialize");
        assert_eq!(wire["error"]["data"]["field"], "top_k");
        assert_eq!(wire["error"]["data"]["reason"], "above maximum");
    }

    #[test]
    fn spec_codes_match_the_jsonrpc_2_0_standard() {
        assert_eq!(PARSE_ERROR, -32700);
        assert_eq!(INVALID_REQUEST, -32600);
        assert_eq!(METHOD_NOT_FOUND, -32601);
        assert_eq!(INVALID_PARAMS, -32602);
        assert_eq!(INTERNAL_ERROR, -32603);
    }

    #[test]
    fn unicode_survives_roundtrip() {
        let original = Request {
            jsonrpc: "2.0".into(),
            id: Id::String("котик-🐱".into()),
            method: "工具/列表".into(),
            params: Some(json!({ "query": "日本語" })),
        };
        let wire = serde_json::to_string(&original).expect("serialize");
        let parsed: Request = serde_json::from_str(&wire).expect("deserialize");

        assert_eq!(parsed.id, original.id);
        assert_eq!(parsed.method, original.method);
        assert_eq!(parsed.params, original.params);
    }
}

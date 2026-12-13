//! Function names for namespace tools.
//!
//! The Responses API groups function tools under a `namespace` tool:
//!
//! ```json
//! {"type": "namespace", "name": "crm", "description": "CRM tools.",
//!  "tools": [{"type": "function", "name": "get_customer", "parameters": {...}}]}
//! ```
//!
//! The model calls such a function by its own name, and the `function_call` item carries the
//! namespace beside it: `{"type": "function_call", "namespace": "crm", "name": "get_customer", ...}`.
//! A client sends the item back with both fields in later turns.
//!
//! Chat Completions has no namespaces, so each function of a namespace is sent to the backend as
//! a plain function named `<namespace>__<name>` (`crm__get_customer`), and a call to that name is
//! returned to the client as `{"namespace": "crm", "name": "get_customer"}`. The table is built from
//! the request's own tools, which clients send with every request, so the proxy stays stateless.
//!
//! Backend names follow the Chat Completions rule for function names, which validating backends
//! enforce: at most 64 characters from `[A-Za-z0-9_-]`. Other characters become `_`, and a longer
//! name is cut to 64 characters.

use crate::models::{ResponseInput, ResponseInputItem, ResponseRequest, Tool};
use std::collections::{HashMap, HashSet};

/// The longest function name Chat Completions accepts.
const MAX_NAME_LEN: usize = 64;

/// `name` with each character that a Chat Completions function name may not hold replaced by
/// `_`, cut to `max` characters.
fn sanitize(name: &str, max: usize) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .take(max)
        .collect()
}

/// A function as the client names it: `namespace` is `None` for a top-level function tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClientToolName {
    pub namespace: Option<String>,
    pub name: String,
}

/// The backend function names of a request's namespaced functions, both ways.
#[derive(Debug, Clone, Default)]
pub struct ToolNames {
    /// (namespace, name) -> backend name
    to_backend: HashMap<(String, String), String>,
    /// backend name -> (namespace, name), for the functions the backend is offered
    to_client: HashMap<String, (String, String)>,
    /// The names of top-level function tools
    top_level: HashSet<String>,
    /// The backend names given so far, top-level function names included
    used: HashSet<String>,
}

/// The prefix of the backend names of a namespace's functions: `<namespace>__`, or the namespace
/// itself when it already ends with `__`, with the characters a function name may not hold
/// replaced.
pub fn backend_prefix(namespace: &str) -> String {
    let namespace = sanitize(namespace, usize::MAX);
    if namespace.ends_with("__") {
        namespace
    } else {
        format!("{namespace}__")
    }
}

impl ToolNames {
    /// Name every function of every namespace in `tools`. A name that is already taken, by a
    /// top-level function or an earlier namespaced one, gets the first free `_2`, `_3`, ...
    /// suffix, so each backend name stands for exactly one function. The same tools always give
    /// the same names.
    pub fn new(tools: &[Tool]) -> Self {
        let mut names = Self::default();
        // Top-level function tools reach the backend under their own names.
        names.top_level = tools
            .iter()
            .filter(|tool| tool.type_() == "function")
            .map(|tool| tool.function_def().name)
            .collect();
        names.used = names.top_level.clone();
        for tool in tools {
            let Tool::Namespace {
                name: namespace,
                tools: members,
                ..
            } = tool
            else {
                continue;
            };
            for member in members.iter().filter(|m| m.type_() == "function") {
                let key = (namespace.clone(), member.function_def().name);
                if names.to_backend.contains_key(&key) {
                    continue;
                }
                let backend_name = names.allocate(&key);
                names.to_client.insert(backend_name.clone(), key.clone());
                names.to_backend.insert(key, backend_name);
            }
        }
        names
    }

    /// The names of a request: its tools', and those of the namespaced functions its input calls
    /// that are not among its tools (a namespace the client no longer sends). Those get names of
    /// their own, so the history of such a call does not read as a call to an offered function.
    pub fn for_request(req: &ResponseRequest) -> Self {
        let mut names = Self::new(req.tools.as_deref().unwrap_or_default());
        let Some(ResponseInput::Array(items)) = &req.input else {
            return names;
        };
        for item in items {
            let (namespace, name) = match item {
                ResponseInputItem::FunctionCall {
                    namespace, name, ..
                } => (namespace, Some(name)),
                ResponseInputItem::FunctionCallOutput {
                    namespace, name, ..
                } => (namespace, name.as_ref()),
                _ => continue,
            };
            let (Some(namespace), Some(name)) = (namespace, name) else {
                continue;
            };
            let key = (namespace.clone(), name.clone());
            if namespace.is_empty() || names.to_backend.contains_key(&key) {
                continue;
            }
            let backend_name = names.allocate(&key);
            names.to_backend.insert(key, backend_name);
        }
        names
    }

    /// A backend name for a namespaced function that no other function has: `<namespace>__<name>`
    /// within the name rules, or else that with the first free `_2`, `_3`, ... suffix.
    fn allocate(&mut self, (namespace, name): &(String, String)) -> String {
        let full = format!("{}{name}", backend_prefix(namespace));
        let mut backend_name = sanitize(&full, MAX_NAME_LEN);
        let mut suffix = 2;
        while self.used.contains(&backend_name) {
            let tail = format!("_{suffix}");
            backend_name = sanitize(&full, MAX_NAME_LEN - tail.len()) + &tail;
            suffix += 1;
        }
        self.used.insert(backend_name.clone());
        backend_name
    }

    /// The backend name of a function the client names, for tools and for `function_call` items
    /// in the input. An empty namespace is none, unless a namespace tool has that name. A
    /// namespaced function that is not in the table gets `<namespace>__<name>`.
    pub fn backend_name(&self, namespace: Option<&str>, name: &str) -> String {
        if let Some(backend_name) = namespace.and_then(|namespace| {
            self.to_backend
                .get(&(namespace.to_string(), name.to_string()))
        }) {
            return backend_name.clone();
        }
        match namespace.filter(|namespace| !namespace.is_empty()) {
            None => name.to_string(),
            Some(namespace) => sanitize(
                &format!("{}{name}", backend_prefix(namespace)),
                MAX_NAME_LEN,
            ),
        }
    }

    /// The backend name of the function a `tool_choice` forces. Without a namespace, the name is
    /// a top-level function's, a backend name, or the own name of exactly one namespaced
    /// function; any other name is passed on as it is.
    pub fn choice_name(&self, namespace: Option<&str>, name: &str) -> String {
        if namespace.is_some_and(|namespace| {
            !namespace.is_empty()
                || self
                    .to_backend
                    .contains_key(&(namespace.to_string(), name.to_string()))
        }) {
            return self.backend_name(namespace, name);
        }
        if self.top_level.contains(name) || self.to_client.contains_key(name) {
            return name.to_string();
        }
        let mut members = self
            .to_client
            .iter()
            .filter(|(_, (_, member))| member == name);
        match (members.next(), members.next()) {
            (Some((backend_name, _)), None) => backend_name.clone(),
            _ => name.to_string(),
        }
    }

    /// The client's name for a function the backend called: the namespaced function whose backend
    /// name it is, or else the name as it is, without a namespace.
    pub fn client_name(&self, backend_name: &str) -> ClientToolName {
        match self.to_client.get(backend_name) {
            Some((namespace, name)) => ClientToolName {
                namespace: Some(namespace.clone()),
                name: name.clone(),
            },
            None => ClientToolName {
                namespace: None,
                name: backend_name.to_string(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn tools(value: Value) -> Vec<Tool> {
        serde_json::from_value(value).expect("tools should deserialize")
    }

    fn function(name: &str) -> Value {
        json!({"type": "function", "name": name, "parameters": {"type": "object", "properties": {}}})
    }

    fn namespace(name: &str, members: &[&str]) -> Value {
        json!({
            "type": "namespace",
            "name": name,
            "description": format!("Tools in the {name} namespace."),
            "tools": members.iter().map(|m| function(m)).collect::<Vec<_>>(),
        })
    }

    fn client(namespace: Option<&str>, name: &str) -> ClientToolName {
        ClientToolName {
            namespace: namespace.map(str::to_string),
            name: name.to_string(),
        }
    }

    #[test]
    fn namespaced_functions_get_namespace_prefixed_names_both_ways() {
        let names = ToolNames::new(&tools(json!([
            function("exec_command"),
            namespace("mcp__docs", &["search", "fetch"]),
        ])));

        assert_eq!(
            names.backend_name(Some("mcp__docs"), "search"),
            "mcp__docs__search"
        );
        assert_eq!(
            names.client_name("mcp__docs__fetch"),
            client(Some("mcp__docs"), "fetch")
        );
        assert_eq!(names.backend_name(None, "exec_command"), "exec_command");
        assert_eq!(
            names.client_name("exec_command"),
            client(None, "exec_command")
        );
    }

    #[test]
    fn a_taken_name_gets_a_suffix_and_still_maps_back() {
        // "a__b__c" arises three ways: a top-level function, namespace "a" with "b__c", and
        // namespace "a__b" with "c".
        let names = ToolNames::new(&tools(json!([
            namespace("a", &["b__c"]),
            function("a__b__c"),
            namespace("a__b", &["c"]),
        ])));

        assert_eq!(names.backend_name(None, "a__b__c"), "a__b__c");
        assert_eq!(names.backend_name(Some("a"), "b__c"), "a__b__c_2");
        assert_eq!(names.backend_name(Some("a__b"), "c"), "a__b__c_3");
        assert_eq!(names.client_name("a__b__c"), client(None, "a__b__c"));
        assert_eq!(names.client_name("a__b__c_2"), client(Some("a"), "b__c"));
        assert_eq!(names.client_name("a__b__c_3"), client(Some("a__b"), "c"));
    }

    #[test]
    fn a_namespace_ending_in_the_separator_is_not_doubled() {
        let names = ToolNames::new(&tools(json!([namespace("mcp__docs__", &["search"])])));
        assert_eq!(
            names.backend_name(Some("mcp__docs__"), "search"),
            "mcp__docs__search"
        );
        assert_eq!(
            names.client_name("mcp__docs__search"),
            client(Some("mcp__docs__"), "search")
        );
    }

    #[test]
    fn only_backend_names_of_this_requests_namespaces_are_split() {
        let names = ToolNames::new(&tools(json!([
            function("list"),
            namespace("one", &["search"]),
        ])));

        // A bare member name, a look-alike of another namespace, and an unknown name stay as
        // they are.
        assert_eq!(names.client_name("search"), client(None, "search"));
        assert_eq!(
            names.client_name("two__search"),
            client(None, "two__search")
        );
        assert_eq!(names.client_name("list"), client(None, "list"));
        assert_eq!(names.client_name("unknown"), client(None, "unknown"));
    }

    #[test]
    fn a_namespace_that_is_not_in_the_tools_still_gets_a_backend_name() {
        let names = ToolNames::new(&[]);
        assert_eq!(
            names.backend_name(Some("mcp__old"), "gone"),
            "mcp__old__gone"
        );
        assert_eq!(names.backend_name(Some(""), "plain"), "plain");
    }

    /// The Chat Completions rule for function names, which validating backends enforce.
    fn valid_backend_name(name: &str) -> bool {
        (1..=64).contains(&name.len())
            && name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    }

    #[test]
    fn backend_names_follow_the_function_name_rules_and_map_back() {
        let long_tool = "query_cloudflare_workers_analytics_engine";
        let names = ToolNames::new(&tools(json!([
            namespace(
                "mcp__cloudflare-observability",
                &[long_tool, &format!("{long_tool}_2")]
            ),
            namespace("crm.prod", &["look up"]),
            namespace(&"n".repeat(40), &[&"a".repeat(30), &"a".repeat(31)]),
        ])));

        for (namespace, name) in [
            ("mcp__cloudflare-observability", long_tool.to_string()),
            ("mcp__cloudflare-observability", format!("{long_tool}_2")),
            ("crm.prod", "look up".to_string()),
            (&"n".repeat(40), "a".repeat(30)),
            (&"n".repeat(40), "a".repeat(31)),
        ] {
            let backend = names.backend_name(Some(namespace), &name);
            assert!(valid_backend_name(&backend), "{backend}");
            assert_eq!(names.client_name(&backend), client(Some(namespace), &name));
        }
        assert_eq!(
            names.backend_name(Some("crm.prod"), "look up"),
            "crm_prod__look_up"
        );
        assert_eq!(backend_prefix("crm.prod"), "crm_prod__");
        // Two names that are the same up to the limit stay apart.
        assert_ne!(
            names.backend_name(Some(&"n".repeat(40)), &"a".repeat(30)),
            names.backend_name(Some(&"n".repeat(40)), &"a".repeat(31))
        );
    }

    fn request(value: Value) -> crate::models::ResponseRequest {
        serde_json::from_value(value).expect("request should deserialize")
    }

    #[test]
    fn a_namespaced_call_in_the_history_does_not_take_an_offered_name() {
        // crm/search was crm__search_2 while namespace crm was offered beside the plain
        // function crm__search; the next request no longer offers the namespace.
        let names = ToolNames::for_request(&request(json!({
            "model": "m",
            "tools": [function("crm__search")],
            "input": [
                {"type": "function_call", "call_id": "c1", "namespace": "crm", "name": "search",
                 "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "namespace": "crm",
                 "name": "search", "output": "found"}
            ]
        })));

        let history = names.backend_name(Some("crm"), "search");
        assert_ne!(history, "crm__search");
        assert!(valid_backend_name(&history), "{history}");
        assert_eq!(names.backend_name(None, "crm__search"), "crm__search");
        // The model is not offered it, so a call to it is not mapped back.
        assert_eq!(names.client_name(&history), client(None, &history));
    }

    #[test]
    fn a_namespace_with_an_empty_name_maps_both_ways() {
        let names = ToolNames::new(&tools(json!([namespace("", &["run"])])));
        let backend = names.backend_name(Some(""), "run");
        assert_eq!(names.client_name(&backend), client(Some(""), "run"));
    }

    #[test]
    fn a_forced_tool_choice_gets_the_backend_name() {
        let names = ToolNames::new(&tools(json!([
            function("exec_command"),
            namespace("mcp__calc", &["add", "echo"]),
            namespace("mcp__other", &["echo"]),
        ])));

        assert_eq!(names.choice_name(None, "exec_command"), "exec_command");
        assert_eq!(
            names.choice_name(Some("mcp__calc"), "add"),
            "mcp__calc__add"
        );
        // A bare name that only one namespace has.
        assert_eq!(names.choice_name(None, "add"), "mcp__calc__add");
        // A backend name, and a bare name two namespaces have, stay as they are.
        assert_eq!(
            names.choice_name(None, "mcp__calc__echo"),
            "mcp__calc__echo"
        );
        assert_eq!(names.choice_name(None, "echo"), "echo");
    }

    #[test]
    fn only_function_members_are_named() {
        let names = ToolNames::new(&tools(json!([{
            "type": "namespace",
            "name": "ns",
            "description": "",
            "tools": [
                function("run"),
                {"type": "custom", "name": "patch", "description": "",
                 "format": {"type": "grammar", "syntax": "lark", "definition": "start: /.+/"}}
            ]
        }])));

        assert_eq!(names.client_name("ns__run"), client(Some("ns"), "run"));
        assert_eq!(names.client_name("ns__patch"), client(None, "ns__patch"));
    }
}

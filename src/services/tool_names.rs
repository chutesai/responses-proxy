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

use crate::models::Tool;
use std::collections::{HashMap, HashSet};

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
    /// backend name -> (namespace, name)
    to_client: HashMap<String, (String, String)>,
}

/// The prefix of the backend names of a namespace's functions: `<namespace>__`, or the namespace
/// itself when it already ends with `__`.
pub fn backend_prefix(namespace: &str) -> String {
    if namespace.ends_with("__") {
        namespace.to_string()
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
        let mut used: HashSet<String> = tools
            .iter()
            .filter(|tool| tool.type_() == "function")
            .map(|tool| tool.function_def().name)
            .collect();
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
                let base = format!("{}{}", backend_prefix(namespace), key.1);
                let mut backend_name = base.clone();
                let mut suffix = 2;
                while used.contains(&backend_name) {
                    backend_name = format!("{base}_{suffix}");
                    suffix += 1;
                }
                used.insert(backend_name.clone());
                names.to_client.insert(backend_name.clone(), key.clone());
                names.to_backend.insert(key, backend_name);
            }
        }
        names
    }

    /// The backend name of a function the client names, for tools and for `function_call` items
    /// in the input. A namespaced function that is not among the request's tools gets the plain
    /// `<namespace>__<name>`.
    pub fn backend_name(&self, namespace: Option<&str>, name: &str) -> String {
        match namespace.filter(|namespace| !namespace.is_empty()) {
            None => name.to_string(),
            Some(namespace) => self
                .to_backend
                .get(&(namespace.to_string(), name.to_string()))
                .cloned()
                .unwrap_or_else(|| format!("{}{name}", backend_prefix(namespace))),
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

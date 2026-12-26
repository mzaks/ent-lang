//! The ent-lang extension for Zed: tells Zed how to start the language
//! server, ent-lsp. The colours and the outline are the grammar's
//! (languages/ent) and need no server.

use zed_extension_api::{self as zed, settings::LspSettings, LanguageServerId, Result};

struct EntExtension;

impl zed::Extension for EntExtension {
    fn new() -> Self {
        EntExtension
    }

    fn get_dap_binary(
        &mut self,
        _adapter: String,
        config: zed::DebugTaskDefinition,
        path: Option<String>,
        worktree: &zed::Worktree,
    ) -> Result<zed::DebugAdapterBinary> {
        let root = worktree.root_path();
        let driver = path
            .or_else(|| {
                worktree
                    .read_text_file("tools/ent")
                    .ok()
                    .map(|_| format!("{root}/tools/ent"))
            })
            .or_else(|| worktree.which("ent"))
            .ok_or("Install the ent-lang SDK or add ent to PATH")?;
        Ok(zed::DebugAdapterBinary {
            command: Some(driver),
            arguments: vec!["dap".into()],
            cwd: Some(root),
            envs: worktree.shell_env(),
            connection: None,
            request_args: zed::StartDebuggingRequestArguments {
                configuration: config.config,
                request: zed::StartDebuggingRequestArgumentsRequest::Launch,
            },
        })
    }

    fn dap_request_kind(
        &mut self,
        _adapter: String,
        config: zed::serde_json::Value,
    ) -> Result<zed::StartDebuggingRequestArgumentsRequest> {
        if config["request"] == "attach" {
            return Err("ent-lang supports launching a program or a test".into());
        }
        Ok(zed::StartDebuggingRequestArgumentsRequest::Launch)
    }

    fn dap_config_to_scenario(&mut self, config: zed::DebugConfig) -> Result<zed::DebugScenario> {
        let zed::DebugRequest::Launch(launch) = config.request else {
            return Err("ent-lang requires a launch request".into());
        };
        let env: std::collections::BTreeMap<_, _> = launch.envs.into_iter().collect();
        let settings = zed::serde_json::json!({
            "request": "launch",
            "program": launch.program,
            "args": launch.args,
            "cwd": launch.cwd,
            "env": env,
            "stopOnEntry": config.stop_on_entry.unwrap_or(false)
        });
        Ok(zed::DebugScenario {
            label: config.label,
            adapter: config.adapter,
            config: settings.to_string(),
            build: None,
            tcp_connection: None,
        })
    }

    /// The server: the one the settings name (`lsp.ent-lsp.binary.path`),
    /// else `ent-lsp` on the PATH, else the one built in the project
    /// (`build/bin/ent-lsp`).
    fn language_server_command(
        &mut self,
        language_server_id: &LanguageServerId,
        worktree: &zed::Worktree,
    ) -> Result<zed::Command> {
        let binary = LspSettings::for_worktree(language_server_id.as_ref(), worktree)
            .ok()
            .and_then(|settings| settings.binary);
        let args = binary
            .as_ref()
            .and_then(|binary| binary.arguments.clone())
            .unwrap_or_default();
        let command = binary
            .and_then(|binary| binary.path)
            .or_else(|| worktree.which("ent-lsp"))
            .unwrap_or_else(|| format!("{}/build/bin/ent-lsp", worktree.root_path()));
        Ok(zed::Command {
            command,
            args,
            env: Default::default(),
        })
    }
}

zed::register_extension!(EntExtension);

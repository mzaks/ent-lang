// The ent-lang extension: starts the language server, ent-lsp, for the
// `.ent` files that are open. The colours are the grammar's
// (syntaxes/ent.tmLanguage.json) and need no server.
const { serverPath, driverPath } = require('./server');
const vscode = require('vscode');
const { LanguageClient } = require('vscode-languageclient/node');

let client;

async function start() {
  const configuration = vscode.workspace.getConfiguration('ent');
  const folders = (vscode.workspace.workspaceFolders || [])
    .filter(folder => folder.uri.scheme === 'file').map(folder => folder.uri.fsPath);
  const command = serverPath(configuration.get('server.path'), folders);
  if (!command) {
    const choice = await vscode.window.showWarningMessage(
      'Install the ent-lang SDK or set ent.server.path to enable language features.',
      'Select server', 'Installation guide');
    if (choice === 'Select server') {
      const files = await vscode.window.showOpenDialog({ canSelectMany: false });
      if (files?.length) await configuration.update('server.path', files[0].fsPath,
        vscode.ConfigurationTarget.Global);
    } else if (choice === 'Installation guide') {
      await vscode.env.openExternal(vscode.Uri.parse(
        'https://github.com/mzaks/ent-lang/blob/main/packaging/QUICKSTART.md'));
    }
    return;
  }
  const next = new LanguageClient(
    'ent',
    'ent-lang',
    { command, args: configuration.get('server.arguments') || [] },
    { documentSelector: [{ scheme: 'file', language: 'ent' }] },
  );
  try {
    await next.start();
    client = next;
  } catch (error) {
    vscode.window.showErrorMessage(`Cannot start ${command}. Run ent doctor or check ent.server.path. ${error.message}`);
  }
}

async function stop() {
  if (client) await client.stop();
  client = undefined;
}

exports.activate = async function (context) {
  const controller = require('./testing').register(context);
  context.subscriptions.push(
    vscode.debug.registerDebugConfigurationProvider('ent', {
      async resolveDebugConfiguration(folder, config) {
        const document = vscode.window.activeTextEditor?.document;
        if (!config.type && document?.languageId === 'ent')
          config = { type: 'ent', request: 'launch', name: 'ent-lang', program: document.uri.fsPath };
        if (!config.program || !await vscode.workspace.saveAll(false)) return undefined;
        return config;
      }
    }),
    vscode.debug.registerDebugAdapterDescriptorFactory('ent', {
      createDebugAdapterDescriptor(session) {
        const root = session.workspaceFolder?.uri;
        const config = vscode.workspace.getConfiguration('ent', root);
        const driver = driverPath(config.get('test.path'), root ? [root.fsPath] : []);
        if (!driver) throw Error('Install the ent-lang SDK or set ent.test.path.');
        return new vscode.DebugAdapterExecutable(driver, ['dap'], { cwd: root?.fsPath });
      }
    }),
    vscode.commands.registerCommand('ent.restartServer', async () => {
      await stop();
      await start();
    }),
    vscode.workspace.onDidChangeConfiguration(async (change) => {
      if (change.affectsConfiguration('ent.server')) {
        await stop();
        await start();
      }
    }),
  );
  await start();
  if (context.extensionMode === vscode.ExtensionMode.Test) return controller;
};

exports.deactivate = stop;

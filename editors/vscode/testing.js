const vscode = require('vscode');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { spawn } = require('node:child_process');
const { driverPath } = require('./server');

// Discover incomplete files without building them. Keep the source spelling
// for --literal so only Ent needs to interpret escape sequences.
function declarations(text) {
  const tokens = /\/\/[^\n]*|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|[{}]|\btest\b|\S/g;
  const cases = [];
  let depth = 0, start, current;
  for (const match of text.matchAll(tokens)) {
    const word = match[0];
    if (word.startsWith('//')) continue;
    if (start !== undefined && word.startsWith('"')) {
      current = { start, literal: word, end: match.index + word.length };
      cases.push(current);
    }
    if (word === '{') depth++;
    if (word === '}') {
      depth = Math.max(0, depth - 1);
      if (!depth && current) {
        current.end = match.index + 1;
        current = undefined;
      }
    }
    start = !depth && word === 'test' ? match.index : undefined;
  }
  return cases;
}

async function execute(items, run, token) {
  const uri = items[0].uri;
  const folder = vscode.workspace.getWorkspaceFolder(uri)?.uri.fsPath;
  const config = vscode.workspace.getConfiguration('ent', uri);
  const driver = driverPath(config.get('test.path'), folder ? [folder] : []);
  if (!driver) throw Error('Install the Ent SDK or set ent.test.path to the ent executable.');
  const tmp = await fs.mkdtemp(path.join(os.tmpdir(), 'ent-vscode-'));
  const report = path.join(tmp, 'results.jsonl');
  try {
    const args = ['test', uri.fsPath, '--report', report];
    for (const item of items) args.push('--literal', item.id);
    const child = spawn(driver, args, {
      cwd: folder || path.dirname(uri.fsPath), detached: process.platform !== 'win32',
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    const cancel = token.onCancellationRequested(() => {
      if (!child.pid) return;
      try {
        if (process.platform === 'win32') child.kill();
        else process.kill(-child.pid, 'SIGTERM');
      } catch { /* The process already exited. */ }
    });
    let tail = '';
    for (const stream of [child.stdout, child.stderr]) {
      stream.setEncoding('utf8');
      stream.on('data', text => {
        tail = (tail + text).slice(-4096);
        run.appendOutput(text.replace(/\r?\n/g, '\r\n'));
      });
    }
    try {
      await new Promise((resolve, reject) => {
        child.once('error', reject);
        child.once('close', resolve);
      });
    } finally { cancel.dispose(); }
    if (token.isCancellationRequested) return;
    const records = new Map();
    const data = await fs.readFile(report, 'utf8').catch(error => {
      if (error.code === 'ENOENT') return '';
      throw error;
    });
    for (const line of data.split('\n').filter(Boolean)) {
      const result = JSON.parse(line);
      records.set(result.literal, result);
    }
    for (const item of items) {
      const result = records.get(item.id);
      if (!result) {
        run.errored(item, new vscode.TestMessage(tail || 'No test result. Check the Ent SDK version.'));
      } else if (result.passed) {
        run.passed(item);
      } else {
        const message = new vscode.TestMessage(result.message);
        if (result.line) {
          const line = result.line - 1;
          // Ent columns count UTF-8 bytes. VS Code positions count UTF-16 units.
          const source = (await vscode.workspace.openTextDocument(uri)).lineAt(line).text;
          const column = Buffer.from(source).subarray(0, result.column - 1).toString().length;
          message.location = new vscode.Location(uri, new vscode.Position(line, column));
        }
        run.failed(item, message);
      }
    }
  } finally {
    await fs.rm(tmp, { recursive: true, force: true });
  }
}

function register(context) {
  const controller = vscode.tests.createTestController('ent', 'Ent');
  const workspace = vscode.workspace;
  const pattern = '**/*_test.ent';
  const watched = workspace.createFileSystemWatcher(pattern);
  const ignored = '**/{.*,build,node_modules,__pycache__}/**';
  const key = uri => uri.toString();

  function update(doc) {
    if (doc.uri.scheme !== 'file' || doc.languageId !== 'ent') return;
    discover(doc.uri, doc.getText(), offset => doc.positionAt(offset));
  }

  function discover(uri, text, positionAt) {
    const id = key(uri);
    const cases = declarations(text);
    if (!cases.length) {
      controller.items.delete(id);
      return;
    }
    const file = controller.items.get(id) ||
      controller.createTestItem(id, workspace.asRelativePath(uri), uri);
    const children = new Map();
    for (const { start, literal, end } of cases) {
      const item = file.children.get(literal) ||
        controller.createTestItem(literal, literal.slice(1, -1), uri);
      item.range = new vscode.Range(positionAt(start), positionAt(end));
      children.set(literal, item);
    }
    file.children.replace([...children.values()]);
    if (!controller.items.get(id)) controller.items.add(file);
  }

  async function load(uri) {
    try {
      const open = workspace.textDocuments.find(doc => key(doc.uri) === key(uri));
      if (open) return update(open);
      const text = Buffer.from(await workspace.fs.readFile(uri)).toString('utf8');
      const starts = [0];
      for (const match of text.matchAll(/\n/g)) starts.push(match.index + 1);
      let line = 0;
      // Declaration ranges are visited in source order.
      discover(uri, text, offset => {
        while (starts[line + 1] <= offset) line++;
        return new vscode.Position(line, offset - starts[line]);
      });
    } catch (error) {
      if (error.code === 'ENOENT') controller.items.delete(key(uri));
      else console.warn('Ent test discovery:', error);
    }
  }

  async function refresh() {
    const files = await workspace.findFiles(pattern, ignored);
    const ids = new Set(files.map(key));
    for (const doc of workspace.textDocuments) {
      if (doc.languageId === 'ent') {
        ids.add(key(doc.uri));
        update(doc);
      }
    }
    controller.items.forEach(file => {
      if (!ids.has(file.id)) controller.items.delete(file.id);
    });
    for (const uri of files) await load(uri);
  }

  controller.refreshHandler = refresh;
  controller.resolveHandler = item => item ? undefined : refresh();
  context.subscriptions.push(controller, watched,
    watched.onDidCreate(load), watched.onDidChange(load),
    watched.onDidDelete(uri => controller.items.delete(key(uri))),
    workspace.onDidOpenTextDocument(update),
    workspace.onDidChangeTextDocument(event => update(event.document)),
    workspace.onDidChangeWorkspaceFolders(refresh),
    controller.createRunProfile('Run Ent tests', vscode.TestRunProfileKind.Run,
      async (request, token) => {
        const run = controller.createTestRun(request);
        try {
          if (!await workspace.saveAll(false)) {
            run.appendOutput('Ent tests cancelled because saving failed.\r\n');
            return;
          }
          const selected = request.include && new Set(request.include);
          const excluded = new Set(request.exclude);
          const batches = [];
          controller.items.forEach(file => {
            if (excluded.has(file)) return;
            const items = [];
            file.children.forEach(item => {
              if (!excluded.has(item) && (!selected || selected.has(file) || selected.has(item)))
                items.push(item);
            });
            if (items.length) batches.push(items);
          });
          for (const items of batches) {
            if (token.isCancellationRequested) break;
            for (const item of items) run.started(item);
            try { await execute(items, run, token); }
            catch (error) {
              for (const item of items) run.errored(item, new vscode.TestMessage(error.message));
            }
          }
        } finally { run.end(); }
      }, true));
  for (const doc of workspace.textDocuments) update(doc);
  return controller;
}

module.exports = { register };

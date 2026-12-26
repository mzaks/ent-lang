const vscode = require('vscode');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { spawn } = require('node:child_process');
const { driverPath } = require('./server');

// Discover incomplete files without building them. Keep the source spelling
// for --literal so only ent-lang needs to interpret escape sequences.
function declarations(text) {
  const tokens = /\/\/[^\n]*|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|[{}]|\b(?:test|property|main)\b|\S/g;
  const cases = [];
  let depth = 0, start, current, property, pendingMain, main;
  for (const match of text.matchAll(tokens)) {
    const word = match[0];
    if (word.startsWith('//')) continue;
    if (start !== undefined && word.startsWith('"')) {
      current = { start, property, literal: word, end: match.index + word.length };
      cases.push(current);
    }
    if (pendingMain !== undefined && word === '{') main = pendingMain;
    pendingMain = !depth && word === 'main' ? match.index : undefined;
    if (word === '{') depth++;
    if (word === '}') {
      depth = Math.max(0, depth - 1);
      if (!depth && current) {
        current.end = match.index + 1;
        current = undefined;
      }
    }
    property = word === 'property';
    start = !depth && (word === 'test' || property) ? match.index : undefined;
  }
  return { cases, main };
}

async function runDriver(uri, args, token, append) {
  const folder = vscode.workspace.getWorkspaceFolder(uri)?.uri.fsPath;
  const config = vscode.workspace.getConfiguration('ent', uri);
  const driver = driverPath(config.get('test.path'), folder ? [folder] : []);
  if (!driver) throw Error('Install the ent-lang SDK or set ent.test.path to the ent executable.');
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
      append(text);
    });
  }
  try {
    const code = await new Promise((resolve, reject) => {
      child.once('error', reject);
      child.once('close', resolve);
    });
    return { code, tail };
  } finally { cancel.dispose(); }
}

async function execute(items, run, token, replay) {
  const uri = items[0].uri;
  const tmp = await fs.mkdtemp(path.join(os.tmpdir(), 'ent-vscode-'));
  const report = path.join(tmp, 'results.jsonl');
  try {
    const args = ['test', uri.fsPath, '--report', report, replay ? '--replay' : '--remember'];
    for (const item of items) args.push('--literal', item.id);
    const { tail } = await runDriver(uri, args, token,
      text => run.appendOutput(text.replace(/\r?\n/g, '\r\n')));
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
        run.errored(item, new vscode.TestMessage(tail || 'No test result. Check the ent-lang SDK version.'));
      } else if (result.passed) {
        run.passed(item);
      } else {
        const hint = result.case && !replay
          ? '\nRun “ent-lang: Replay Last Property Failure at Cursor” to repeat this case.' : '';
        const message = new vscode.TestMessage(result.message + hint);
        if (result.line) {
          const line = result.line - 1;
          // ent-lang columns count UTF-8 bytes. VS Code positions count UTF-16 units.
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

function registerMutations(context) {
  const diagnostics = vscode.languages.createDiagnosticCollection('ent-mutations');
  const output = vscode.window.createOutputChannel('ent-lang mutations');
  let running = false, revision = 0;
  function clear() {
    revision++;
    diagnostics.clear();
  }

  async function mutate(mode) {
    if (running) {
      output.show(true);
      return;
    }
    const uri = vscode.window.activeTextEditor?.document.uri;
    if (!uri || uri.scheme !== 'file' || !uri.fsPath.endsWith('.ent'))
      return vscode.window.showInformationMessage('Open an ent-lang file first.');
    const project = vscode.workspace.getWorkspaceFolder(uri);
    if (!project && mode === 'project')
      return vscode.window.showInformationMessage('Open an ent-lang project folder first.');
    running = true;
    try {
      if (!await vscode.workspace.saveAll(false)) return;
      if (mode !== 'preview') clear();
      const start = revision;
      output.clear();
      output.show(true);
      await vscode.window.withProgress({
        location: vscode.ProgressLocation.Notification, title: 'ent-lang mutation testing', cancellable: true,
      }, async (_, token) => {
        const tmp = await fs.mkdtemp(path.join(os.tmpdir(), 'ent-mutate-'));
        try {
          const report = path.join(tmp, 'report.jsonl');
          const args = ['mutate'];
          if (mode !== 'project') args.push(uri.fsPath);
          if (mode === 'preview') args.push('--list');
          else args.push('--report', report);
          const { code, tail } = await runDriver(uri, args, token, text => output.append(text));
          if (token.isCancellationRequested) return;
          if (mode === 'preview') {
            if (code !== 0) throw Error(tail || 'Mutation preview failed.');
            return;
          }
          const data = await fs.readFile(report, 'utf8').catch(error => {
            if (error.code === 'ENOENT') return '';
            throw error;
          });
          const records = data.split('\n').filter(Boolean).map(line => JSON.parse(line));
          const summary = records.pop();
          if (summary?.type !== 'summary' || ![0, 1].includes(code))
            throw Error(tail || 'Incomplete mutation report. Check your ent-lang SDK.');
          const groups = new Map();
          for (const result of records) {
            if (result.outcome === 'KILLED') continue;
            const source = vscode.Uri.file(result.file);
            const doc = await vscode.workspace.openTextDocument(source);
            const line = result.line - 1;
            const text = doc.lineAt(line).text;
            const column = Buffer.from(text).subarray(0, result.column - 1).toString().length;
            const offset = text.indexOf(result.before, column);
            const from = offset < 0 ? column : offset;
            const range = new vscode.Range(line, from, line, from + result.before.length);
            const label = result.outcome === 'TIMEOUT' ? 'Mutation timed out' : 'Surviving mutation';
            const warning = new vscode.Diagnostic(range,
              label + ': ' + result.before + ' → ' + result.after, vscode.DiagnosticSeverity.Warning);
            warning.source = 'ent-lang mutations';
            if (!groups.has(result.file)) groups.set(result.file, [source, []]);
            groups.get(result.file)[1].push(warning);
          }
          if (start === revision && !token.isCancellationRequested)
            diagnostics.set([...groups.values()]);
          else output.appendLine('Results discarded because the workspace changed or results were cleared.');
        } finally { await fs.rm(tmp, { recursive: true, force: true }); }
      });
    } catch (error) {
      vscode.window.showErrorMessage('ent-lang mutations: ' + error.message.slice(-500));
    } finally { running = false; }
  }

  context.subscriptions.push(output, diagnostics,
    vscode.workspace.onDidChangeTextDocument(event => {
      if (event.document.languageId === 'ent' && event.contentChanges.length) clear();
    }),
    vscode.commands.registerCommand('ent.previewMutations', () => mutate('preview')),
    vscode.commands.registerCommand('ent.mutateFile', () => mutate('file')),
    vscode.commands.registerCommand('ent.mutateProject', () => mutate('project')),
    vscode.commands.registerCommand('ent.clearMutations', clear));
}

function registerCoverage(context) {
  const output = vscode.window.createOutputChannel('ent-lang coverage');
  let running = false;
  async function run(mode) {
    const uri = vscode.window.activeTextEditor?.document.uri;
    if (!uri || uri.scheme !== 'file' || !vscode.workspace.getWorkspaceFolder(uri))
      return vscode.window.showInformationMessage('Open a file in an ent-lang workspace first.');
    if (running) {
      output.show(true);
      return;
    }
    running = true;
    try {
      if (mode !== 'clear' && !await vscode.workspace.saveAll(false)) return;
      const args = mode === 'clear' ? ['test', '--clear-coverage']
        : ['test', '--editor-coverage', '--remember'];
      if (mode === 'file') args.push(uri.fsPath);
      output.clear();
      if (mode !== 'clear') output.show(true);
      await vscode.window.withProgress({
        location: vscode.ProgressLocation.Notification, title: 'ent-lang coverage', cancellable: true,
      }, async (_, token) => {
        const { code, tail } = await runDriver(uri, args, token, text => output.append(text));
        if (code !== 0 && !token.isCancellationRequested)
          throw Error(tail || 'Coverage run failed.');
      });
    } catch (error) {
      vscode.window.showErrorMessage('ent-lang coverage: ' + error.message.slice(-500));
    } finally { running = false; }
  }
  context.subscriptions.push(output,
    vscode.commands.registerCommand('ent.coverageFile', () => run('file')),
    vscode.commands.registerCommand('ent.coverageProject', () => run('project')),
    vscode.commands.registerCommand('ent.clearCoverage', () => run('clear')));
}

function register(context) {
  registerCoverage(context);
  registerMutations(context);
  const controller = vscode.tests.createTestController('ent', 'ent-lang');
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
    const { cases } = declarations(text);
    if (!cases.length) {
      controller.items.delete(id);
      return;
    }
    const file = controller.items.get(id) ||
      controller.createTestItem(id, workspace.asRelativePath(uri), uri);
    const children = new Map();
    for (const { start, literal, end, property } of cases) {
      const item = file.children.get(literal) ||
        controller.createTestItem(literal, literal.slice(1, -1), uri);
      item.description = property ? 'property' : undefined;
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
      else console.warn('ent-lang test discovery:', error);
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

  function atCursor() {
    const editor = vscode.window.activeTextEditor;
    const file = editor && controller.items.get(key(editor.document.uri));
    let target;
    file?.children.forEach(item => {
      if (item.range.contains(editor.selection.active)) target = item;
    });
    return target;
  }

  async function debugTest(mode) {
    if (!await workspace.saveAll(false)) return;
    const target = atCursor();
    if (!target || (mode === 'replay' && target.description !== 'property'))
      return vscode.window.showInformationMessage(mode === 'replay'
        ? 'Place the cursor inside an ent-lang property.' : 'Place the cursor inside an ent-lang test or property.');
    const args = ['test', mode === 'step' ? '--step' : '--debug',
      mode === 'replay' ? '--replay' : '--remember', '--literal', target.id, target.uri.fsPath];
    return terminalTask(target.uri, { type: 'ent-debug', mode }, 'Inspect ' + target.label, args);
  }

  async function runProgram(debug, uri = vscode.window.activeTextEditor?.document.uri, cursor) {
    if (!uri || uri.scheme !== 'file' || !uri.fsPath.endsWith('.ent'))
      return vscode.window.showInformationMessage('Open an ent-lang program with a main block.');
    const doc = await workspace.openTextDocument(uri);
    if (declarations(doc.getText()).main === undefined)
      return vscode.window.showInformationMessage('Run the ent-lang file that declares main.');
    if (!await workspace.saveAll(false)) return;
    const type = debug ? 'ent-debug-program' : 'ent-run';
    const line = cursor ? cursor.selection.active.line + 1 : undefined;
    const flags = line ? ['--break', String(line)] : debug ? ['--debug'] : [];
    const args = ['run', ...flags, uri.fsPath];
    return terminalTask(uri, { type, file: uri.fsPath, line },
      (debug ? 'Debug ' : 'Run ') + path.basename(uri.fsPath), args);
  }

  async function terminalTask(uri, definition, label, args) {
    const folder = workspace.getWorkspaceFolder(uri);
    const cwd = folder?.uri.fsPath || path.dirname(uri.fsPath);
    const config = workspace.getConfiguration('ent', uri);
    const driver = driverPath(config.get('test.path'), folder ? [cwd] : []);
    if (!driver) return vscode.window.showErrorMessage('Install the ent-lang SDK or set ent.test.path.');
    const task = new vscode.Task(definition, folder || vscode.TaskScope.Workspace,
      label, 'ent-lang', new vscode.ProcessExecution(driver, args, { cwd }));
    task.presentationOptions = { reveal: vscode.TaskRevealKind.Always, focus: true,
      panel: vscode.TaskPanelKind.Dedicated, clear: true };
    await vscode.tasks.executeTask(task);
  }

  controller.refreshHandler = refresh;
  controller.resolveHandler = item => item ? undefined : refresh();
  context.subscriptions.push(controller, watched,
    vscode.commands.registerCommand('ent.runProgram', uri => runProgram(false, uri)),
    vscode.commands.registerCommand('ent.debugProgram', uri => runProgram(true, uri)),
    vscode.commands.registerCommand('ent.debugToCursor', () => {
      const editor = vscode.window.activeTextEditor;
      return runProgram(true, editor?.document.uri, editor);
    }),
    vscode.languages.registerCodeLensProvider({ language: 'ent', scheme: 'file' }, {
      provideCodeLenses(doc) {
        const { main } = declarations(doc.getText());
        if (main === undefined) return [];
        const start = doc.positionAt(main);
        const range = new vscode.Range(start, start.translate(0, 4));
        return [
          new vscode.CodeLens(range, { title: 'Run Program', command: 'ent.runProgram', arguments: [doc.uri] }),
          new vscode.CodeLens(range, { title: 'Debug Program', command: 'ent.debugProgram', arguments: [doc.uri] })
        ];
      }
    }),
    watched.onDidCreate(load), watched.onDidChange(load),
    watched.onDidDelete(uri => controller.items.delete(key(uri))),
    workspace.onDidOpenTextDocument(update),
    workspace.onDidChangeTextDocument(event => update(event.document)),
    workspace.onDidChangeWorkspaceFolders(refresh),
    vscode.commands.registerCommand('ent.debugTest', () => debugTest('debug')),
    vscode.commands.registerCommand('ent.stepTest', () => debugTest('step')),
    vscode.commands.registerCommand('ent.debugProperty', () => debugTest('replay')),
    vscode.commands.registerCommand('ent.replayProperty', async () => {
      const target = atCursor();
      if (target?.description !== 'property') {
        vscode.window.showInformationMessage('Place the cursor inside an ent-lang property to replay it.');
        return;
      }
      const source = new vscode.CancellationTokenSource();
      try {
        await runTests(new vscode.TestRunRequest([target]), source.token, true);
      } finally { source.dispose(); }
    }),
    controller.createRunProfile('Run ent-lang tests', vscode.TestRunProfileKind.Run,
      (request, token) => runTests(request, token, false), true));

  async function runTests(request, token, replay) {
    const run = controller.createTestRun(request);
    try {
      if (!await workspace.saveAll(false)) {
        run.appendOutput('ent-lang tests cancelled because saving failed.\r\n');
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
        try { await execute(items, run, token, replay); }
        catch (error) {
          for (const item of items) run.errored(item, new vscode.TestMessage(error.message));
        }
      }
    } finally { run.end(); }
  }
  for (const doc of workspace.textDocuments) update(doc);
  return controller;
}

module.exports = { register };

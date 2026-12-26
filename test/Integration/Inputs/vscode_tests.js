// Run in an isolated Code extension host against the fixture in vscode_tests.sh.
const vscode = require('vscode');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));

exports.run = async function () {
  const controller = await vscode.extensions.getExtension('ent-lang.ent-lang').activate();
  await controller.refreshHandler();
  assert.equal(controller.items.size, 1);
  let file;
  controller.items.forEach(item => { file = item; });
  assert.equal(file.children.size, 3);
  assert.equal(file.children.get('"threshold"').description, 'property');
  assert.equal(file.children.get('"ball moves"').range.end.line, 7);

  const motion = vscode.Uri.joinPath(vscode.workspace.workspaceFolders[0].uri, 'motion.ent');
  await vscode.window.showTextDocument(motion);
  const field = new vscode.Position(0, 21);
  const execute = vscode.commands.executeCommand;
  let symbols;
  for (let n = 0; n < 100; ++n) {
    symbols = await execute('vscode.executeWorkspaceSymbolProvider', 'Position.x');
    if (symbols.some(s => s.name === 'Position.x')) break;
    await delay(100);
  }
  assert.ok(symbols.some(s => s.name === 'Position.x'));
  const refs = await execute('vscode.executeReferenceProvider', motion, field);
  assert.ok(refs.some(r => r.uri.path.endsWith('/client.ent')));
  const systems = await execute('vscode.executeImplementationProvider', motion, field);
  assert.ok(systems.some(r => r.uri.path.endsWith('/client.ent')));
  const rename = await execute('vscode.executeDocumentRenameProvider', motion, field, 'distanceX');
  assert.equal(rename.size, 2);

  const client = vscode.Uri.joinPath(vscode.workspace.workspaceFolders[0].uri, 'client.ent');
  const view = await vscode.window.showTextDocument(client);
  const range = new vscode.Range(new vscode.Position(0, 0), view.document.lineAt(2).range.end);
  const hints = await execute('vscode.executeInlayHintProvider', client, range);
  assert.ok(hints.some(h => h.label === ': f32'), JSON.stringify(hints));
  const tokens = await execute('vscode.provideDocumentSemanticTokens', client);
  assert.ok(tokens?.data.length > 0);
  const actions = await execute('vscode.executeCodeActionProvider', client, range,
    'source.organizeImports', 1);
  assert.ok(actions.some(a => a.title === 'Organize imports' && a.edit), JSON.stringify(actions));

  const hello = vscode.Uri.joinPath(vscode.workspace.workspaceFolders[0].uri, 'hello world.ent');
  const program = await vscode.window.showTextDocument(hello);
  await program.edit(edit => edit.insert(new vscode.Position(0, 0), '// main {}\n'));
  const lenses = await vscode.commands.executeCommand('vscode.executeCodeLensProvider', hello, 10);
  const runs = lenses.filter(lens => lens.command?.command === 'ent.runProgram');
  assert.equal(runs.length, 1);
  assert.equal(program.document.getText(runs[0].range), 'main');
  assert.ok(runs[0].range.start.line > 0);
  let result;
  const listener = vscode.tasks.onDidEndTaskProcess(event => {
    if (event.execution.task.definition.type === 'ent-run') result = event.exitCode;
  });
  const action = runs[0].command;
  await vscode.commands.executeCommand(action.command, ...action.arguments);
  for (let n = 0; n < 300 && result === undefined; n++) await delay(100);
  listener.dispose();
  assert.equal(result, 0);
  assert.equal(program.document.isDirty, false);

  const debug = lenses.filter(lens => lens.command?.command === 'ent.debugProgram');
  assert.equal(debug.length, 1);
  assert.ok(debug[0].range.isEqual(runs[0].range));
  let debugExit;
  const stopped = vscode.tasks.onDidEndTaskProcess(event => {
    if (event.execution.task.definition.type === 'ent-debug-program') debugExit = event.exitCode;
  });
  const inspect = debug[0].command;
  await vscode.commands.executeCommand(inspect.command, ...inspect.arguments);
  for (let n = 0; n < 100 && !vscode.window.activeTerminal?.name.includes('Debug hello'); n++)
    await delay(100);
  const session = vscode.window.activeTerminal;
  assert.ok(session?.name.includes('Debug hello'));
  session.sendText('break 15');
  session.sendText('continue');
  session.sendText('world');
  session.sendText('s');
  session.sendText('locals');
  session.sendText('q');
  for (let n = 0; n < 300 && debugExit === undefined; n++) await delay(100);
  stopped.dispose();
  assert.equal(debugExit, 0);

  const cursorEditor = await vscode.window.showTextDocument(hello);
  cursorEditor.selection = new vscode.Selection(14, 2, 14, 2);
  let cursorExit;
  const cursorListener = vscode.tasks.onDidEndTaskProcess(event => {
    const task = event.execution.task;
    if (task.definition.type === 'ent-debug-program' && task.definition.line === 15)
      cursorExit = event.exitCode;
  });
  await vscode.commands.executeCommand('ent.debugToCursor');
  for (let n = 0; n < 100 && !vscode.window.activeTerminal?.name.includes('Debug hello'); n++)
    await delay(100);
  await delay(500);
  vscode.window.activeTerminal.sendText('q');
  for (let n = 0; n < 300 && cursorExit === undefined; n++) await delay(100);
  cursorListener.dispose();
  assert.equal(cursorExit, 0);

  // Drive the actual editor debugger, including breakpoint relocation after
  // compilation and a watch expression at the suspended statement.
  const bp = new vscode.SourceBreakpoint(new vscode.Location(hello, new vscode.Position(14, 0)),
    true, 'clock.Time.frame == 3');
  vscode.debug.addBreakpoints([bp]);
  let stopEvent, exited;
  const tracker = vscode.debug.registerDebugAdapterTrackerFactory('ent', {
    createDebugAdapterTracker() {
      return { onDidSendMessage(message) {
        if (message.event === 'stopped') stopEvent = message.body;
        if (message.event === 'exited') exited = message.body.exitCode;
      } };
    }
  });
  const launched = await vscode.debug.startDebugging(vscode.workspace.workspaceFolders[0], {
    type: 'ent', name: 'ent-lang DAP', request: 'launch', program: hello.fsPath
  });
  assert.ok(launched);
  for (let n = 0; n < 300 && !stopEvent && exited === undefined; ++n) await delay(100);
  assert.equal(stopEvent?.reason, 'breakpoint');
  const native = vscode.debug.activeDebugSession;
  const trace = await native.customRequest('stackTrace', { threadId: stopEvent.threadId });
  assert.equal(trace.stackFrames[0].name, 'greet');
  assert.equal(trace.stackFrames[0].line, 15);
  const watch = await native.customRequest('evaluate', {
    context: 'watch', expression: 'late', frameId: trace.stackFrames[0].id
  });
  assert.equal(watch.type, 'bool');
  const threadId = stopEvent.threadId;
  stopEvent = undefined;
  await native.customRequest('next', { threadId });
  for (let n = 0; n < 100 && !stopEvent; ++n) await delay(100);
  assert.equal(stopEvent?.reason, 'step');
  const after = await native.customRequest('stackTrace', { threadId });
  const scopes = await native.customRequest('scopes', { frameId: after.stackFrames[0].id });
  let node = scopes.scopes.find(scope => scope.name === 'World');
  for (const name of ['console.Print', null, 'console.Print', 'line']) {
    assert.ok(node.variablesReference);
    const children = await native.customRequest('variables', { variablesReference: node.variablesReference });
    // The print entity is destroyed and recreated every frame.
    node = children.variables.find(child => name === null ? child.type === 'entity' : child.name === name);
    assert.ok(node, JSON.stringify(children));
  }
  assert.equal(node.value, '"hello from frame 3"');
  assert.equal(node.type, 'text');
  vscode.debug.removeBreakpoints([bp]);
  await native.customRequest('setBreakpoints', { source: { path: hello.fsPath }, breakpoints: [] });
  await native.customRequest('continue', { threadId: stopEvent.threadId });
  for (let n = 0; n < 100 && exited === undefined; ++n) await delay(100);
  tracker.dispose();
  assert.equal(exited, 0);

  // Observe the results delivered to the real Test Explorer.
  const seen = [];
  const original = controller.createTestRun.bind(controller);
  controller.createTestRun = (...args) => {
    const run = original(...args);
    for (const key of ['passed', 'failed', 'errored']) {
      const record = run[key].bind(run);
      run[key] = (item, message) => {
        seen.push([key, item.label, message?.location?.range.start.line, message?.message]);
        return record(item, message);
      };
    }
    return run;
  };
  async function check(command, expected) {
    seen.length = 0;
    await vscode.commands.executeCommand(command);
    for (let n = 0; n < 150 && seen.length < expected.length; n++) await delay(100);
    const property = seen.find(entry => entry[1] === 'threshold');
    let seed;
    if (property) {
      assert.match(property[3], /actual: 7/);
      seed = property[3].match(/seed: (\d+), case: 2/)[1];
      property[3] = 'verified';
    }
    assert.deepEqual(seen, expected);
    return seed;
  }
  // Give Code time to publish the newly discovered items to the workbench.
  await delay(1500);
  const pass = ['passed', 'ball', undefined, undefined];
  const fail = ['failed', 'ball moves', 5, 'actual: 4\nexpected: 5'];
  const prop = ['failed', 'threshold', 15, 'verified'];
  await check('testing.runAll', [pass, fail, prop]);
  const editor = await vscode.window.showTextDocument(file.uri);
  await delay(500);
  for (const [line, expected] of [[1, pass], [5, fail]]) {
    editor.selection = new vscode.Selection(line, 6, line, 6);
    await delay(150);
    await check('testing.runAtCursor', [expected]);
  }
  editor.selection = new vscode.Selection(15, 6, 15, 6);
  await delay(150);
  const seed = await check('testing.runAtCursor', [prop]);
  assert.equal(await check('ent.replayProperty', [prop]), seed);
  // The actual terminal task must select only the test at the cursor.
  editor.selection = new vscode.Selection(1, 6, 1, 6);
  let exit;
  const ended = vscode.tasks.onDidEndTaskProcess(event => {
    if (event.execution.task.definition.type === 'ent-debug') exit = event.exitCode;
  });
  await vscode.commands.executeCommand('ent.stepTest');
  for (let n = 0; n < 60 && !vscode.window.activeTerminal?.name.includes('Inspect'); n++) await delay(100);
  const terminal = vscode.window.activeTerminal;
  assert.ok(terminal);
  await delay(500);
  terminal.sendText('world');
  terminal.sendText('locals');
  terminal.sendText('current');
  terminal.sendText('continue');
  for (let n = 0; n < 200 && exit === undefined; n++) await delay(100);
  ended.dispose();
  assert.equal(exit, 0);
  await vscode.window.showTextDocument(file.uri);
  const edit = new vscode.WorkspaceEdit();
  edit.replace(file.uri, new vscode.Range(0, 0, editor.document.lineCount, 0),
    'fn qualifies(n: i32) -> bool { n >= 10 }\ntest "above" { assert qualifies(11) }\n');
  assert.ok(await vscode.workspace.applyEdit(edit));
  await vscode.window.showTextDocument(file.uri);
  await vscode.commands.executeCommand('ent.previewMutations');
  await vscode.commands.executeCommand('ent.mutateFile');
  const warnings = () => vscode.languages.getDiagnostics(file.uri)
    .filter(item => item.source === 'ent-lang mutations');
  for (let n = 0; n < 30 && !warnings().length; n++) await delay(100);
  assert.equal(warnings().length, 1);
  assert.equal(editor.document.getText(warnings()[0].range), '>=');
  assert.match(warnings()[0].message, /Surviving mutation/);
  const fix = new vscode.WorkspaceEdit();
  fix.insert(file.uri, new vscode.Position(0, 0), '// edited\n');
  assert.ok(await vscode.workspace.applyEdit(fix));
  await delay(250);
  assert.equal(warnings().length, 0);
  const extra = new vscode.WorkspaceEdit();
  extra.insert(file.uri, new vscode.Position(0, 0), 'fn unused(n: i32) -> i32 { n + 1 }\n');
  assert.ok(await vscode.workspace.applyEdit(extra));
  await vscode.window.showTextDocument(file.uri);
  const missed = () => vscode.languages.getDiagnostics(file.uri)
    .filter(item => item.source === 'ent-lang coverage');
  async function expectCoverage(count) {
    for (let n = 0; n < 60 && missed().length !== count; n++) await delay(100);
    assert.equal(missed().length, count, JSON.stringify(vscode.languages.getDiagnostics(file.uri)));
    if (count) assert.equal(missed()[0].range.start.line, 0);
  }
  await vscode.commands.executeCommand('ent.coverageFile');
  await expectCoverage(1);
  await vscode.commands.executeCommand('ent.clearCoverage');
  await expectCoverage(0);
  await vscode.commands.executeCommand('ent.coverageProject');
  await expectCoverage(1);
  assert.ok(await vscode.workspace.applyEdit(fix));
  await expectCoverage(0);
  const branch = new vscode.WorkspaceEdit();
  branch.replace(file.uri, new vscode.Range(0, 0, editor.document.lineCount, 0),
    'fn sign(n: i32) -> i32 { if n > 0 { 1 } else { 0 } }\ntest "positive" { assert sign(1) == 1 }\n');
  assert.ok(await vscode.workspace.applyEdit(branch));
  await vscode.commands.executeCommand('ent.coverageFile');
  await expectCoverage(1);
  assert.match(missed()[0].message, /false branch not taken/);
  await vscode.commands.executeCommand('ent.clearCoverage');
  await expectCoverage(0);
  await editor.document.save();
  fs.writeFileSync(vscode.workspace.workspaceFolders[0].uri.fsPath + '/passed', 'ok');
};

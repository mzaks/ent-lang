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
  assert.equal(file.children.size, 2);
  assert.equal(file.children.get('"ball moves"').range.end.line, 7);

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
    assert.deepEqual(seen, expected);
  }
  // Give Code time to publish the newly discovered items to the workbench.
  await delay(1500);
  const pass = ['passed', 'ball', undefined, undefined];
  const fail = ['failed', 'ball moves', 5, 'actual: 4\nexpected: 5'];
  await check('testing.runAll', [pass, fail]);
  const editor = await vscode.window.showTextDocument(file.uri);
  await delay(500);
  for (const [line, expected] of [[1, pass], [5, fail]]) {
    editor.selection = new vscode.Selection(line, 6, line, 6);
    await delay(150);
    await check('testing.runAtCursor', [expected]);
  }
  fs.writeFileSync(vscode.workspace.workspaceFolders[0].uri.fsPath + '/passed', 'ok');
};

const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const read=n=>fs.readFileSync(path.join(__dirname,n),'utf8');
const js=read('Canli-Demo.html').match(/<script>([\s\S]*?)<\/script>/)[1];
const sandbox=vm.createContext({});vm.runInContext(js,sandbox);
const demo=read('demo_girdi.csv');
const expected=read('demo_cevap_anahtari.csv').trim().split(/\r?\n/).slice(1).map(row=>Number(row.split(',').at(-1)));
assert.equal(JSON.stringify(sandbox.predictCSV(demo).map(r=>r.label)),JSON.stringify(expected));
assert.throws(()=>sandbox.predictCSV('age,gender\n36,Male'),/Eksik sütun/);
assert.throws(()=>sandbox.predictCSV(demo.split(/\r?\n/)[0]+'\n36,Male'),/sütun sayısı/);
assert.equal(sandbox.predictCSV(demo.replaceAll(',',';')).length,6);
process.stdout.write('Six browser-model labels match Python. Invalid headers and rows rejected. Semicolon CSV supported.\n');


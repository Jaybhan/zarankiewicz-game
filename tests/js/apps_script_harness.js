// Runs backend/apps_script/Code.gs against in-memory stand-ins for the Google
// services it uses, feeds it the POST bodies given on stdin, and prints the
// replies plus the resulting "sheet" as the CSV that Sheets would export.
const fs = require("fs");
const vm = require("vm");
const code = fs.readFileSync(process.argv[2], "utf8");
const input = JSON.parse(fs.readFileSync(0, "utf8"));

const rows = [];
const props = {};
let sheetExists = false;
let created = 0;
let lockBusy = input.lockBusyFor || 0;
const sheet = {
  getLastRow: () => rows.length,
  appendRow: (row) => { rows.push(row.slice()); },
  setFrozenRows: () => {},
  getParent: () => book,
};
let inserted = 0;
const firstTab = { setName: (name) => { if (name === "records") sheetExists = true; } };
const book = {
  getSheets: () => [firstTab],
  getSheetByName: (name) => (sheetExists && name === "records" ? sheet : null),
  insertSheet: () => { inserted += 1; sheetExists = true; return sheet; },
  getId: () => "SHEET123",
  getUrl: () => "https://docs.google.com/spreadsheets/d/SHEET123",
};
const context = {
  SpreadsheetApp: { openById: () => book, create: () => { created += 1; return book; } },
  PropertiesService: {
    getScriptProperties: () => ({
      getProperty: (k) => (k in props ? props[k] : null),
      setProperty: (k, v) => { props[k] = v; },
    }),
  },
  LockService: {
    getScriptLock: () => ({
      tryLock: () => { if (lockBusy > 0) { lockBusy -= 1; return false; } return true; },
      releaseLock: () => {},
    }),
  },
  ContentService: {
    createTextOutput: (text) => ({ text, setMimeType() { return this; } }),
    MimeType: { JSON: "application/json" },
  },
  Logger: { log: () => {} },
};
vm.createContext(context);
vm.runInContext(code, context);

context.setup();
const replies = input.posts.map((body) =>
  JSON.parse(context.doPost(body === null ? {} : { postData: { contents: body } }).text));
const health = JSON.parse(context.doGet().text);

const width = Math.max(...rows.map((r) => r.length));
const quote = (value) => {
  const s = String(value);
  return /[",\r\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
};
const csv = rows.map((r) => {
  const padded = r.concat(new Array(width - r.length).fill(""));
  return padded.map(quote).join(",");
}).join("\r\n");
process.stdout.write(JSON.stringify({ replies, health, csv, created, inserted, header: rows[0] }));

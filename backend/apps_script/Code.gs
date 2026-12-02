/**
 * Nine's a Crowd: data receiver (Google Apps Script web app).
 *
 * The game page POSTs one small JSON record at a time to this script, which
 * appends it as a row of a Google Sheet that only you can open.
 *
 * SETUP (once, about 3 minutes)
 *   1. Signed in to the Google account that should own the data, open https://script.new
 *   2. Replace everything in the editor with this file and press Save.
 *   3. In the toolbar pick the function "setup" and press Run. Approve the permission
 *      prompt. The Execution log then shows the address of the spreadsheet that will
 *      hold the data.
 *   4. Deploy > New deployment > gear icon > Web app.
 *        Execute as: Me        Who has access: Anyone
 *      Press Deploy and copy the "Web app URL" (it ends in /exec).
 *   5. On your computer:  python scripts/set_endpoint.py "<that URL>"
 *      then               python scripts/check_endpoint.py
 *
 * If you ever edit this file, use Deploy > Manage deployments > Edit > New version,
 * otherwise the live web app keeps running the old code.
 *
 * Sheet layout: received_ms, session_id, kind, record_id, n_chunks, payload_1..k
 * The record's JSON is stored in the payload cells, cut into pieces because a
 * cell holds at most 50,000 characters. Each piece starts with "J:" so that
 * Sheets never mistakes it for a formula, a number or a date.
 */

var SHEET_NAME = 'records';
var CHUNK = 40000;
var MAX_BODY = 200000;
var KINDS = { start: 1, quiz: 1, game: 1, partial: 1, survey: 1, ping: 1 };
var ID_RE = /^[A-Za-z0-9_-]{4,80}$/;
var HEADER = ['received_ms', 'session_id', 'kind', 'record_id', 'n_chunks',
              'payload_1', 'payload_2', 'payload_3', 'payload_4', 'payload_5'];

/** Run once from the editor: creates the spreadsheet and grants permissions. */
function setup() {
  var sheet = getSheet_();
  Logger.log('Data will be stored in: ' + sheet.getParent().getUrl());
}

function getSheet_() {
  var props = PropertiesService.getScriptProperties();
  var id = props.getProperty('SHEET_ID');
  var book;
  if (id) {
    book = SpreadsheetApp.openById(id);
  } else {
    book = SpreadsheetApp.create("Nine's a Crowd - study data");
    props.setProperty('SHEET_ID', book.getId());
    // A new spreadsheet comes with one empty tab. Use it for the data, so that
    // "File > Download > CSV" (which exports the tab being viewed) gets the records.
    book.getSheets()[0].setName(SHEET_NAME);
  }
  var sheet = book.getSheetByName(SHEET_NAME);
  if (!sheet) sheet = book.insertSheet(SHEET_NAME);
  if (sheet.getLastRow() === 0) {
    sheet.appendRow(HEADER);
    sheet.setFrozenRows(1);
  }
  return sheet;
}

function validate_(record) {
  if (!record || typeof record !== 'object' || Array.isArray(record)) return 'record must be a JSON object';
  if (!KINDS[record.kind]) return 'unknown kind';
  if (typeof record.session_id !== 'string' || !ID_RE.test(record.session_id)) return 'bad session_id';
  if (typeof record.record_id !== 'string' || !ID_RE.test(record.record_id)) return 'bad record_id';
  return null;
}

function toRow_(record, nowMs) {
  var text = JSON.stringify(record);
  var chunks = [];
  for (var i = 0; i < text.length; i += CHUNK) chunks.push('J:' + text.substring(i, i + CHUNK));
  return [nowMs, record.session_id, record.kind, record.record_id, chunks.length].concat(chunks);
}

function json_(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}

/** Receives records. Replies {ok:true} on success, {ok:false, retry:true} if the
 *  browser should try again later, {ok:false} if the record is unusable. */
function doPost(e) {
  var lock = LockService.getScriptLock();
  var locked = false;
  try {
    var body = e && e.postData && e.postData.contents;
    if (!body || body.length > MAX_BODY) return json_({ ok: false, error: 'empty or oversized body' });
    var payload;
    try {
      payload = JSON.parse(body);
    } catch (parseError) {
      return json_({ ok: false, error: 'body is not JSON' });
    }
    var records = Array.isArray(payload) ? payload : [payload];
    for (var i = 0; i < records.length; i++) {
      var problem = validate_(records[i]);
      if (problem) return json_({ ok: false, error: problem });
    }
    locked = lock.tryLock(25000);
    if (!locked) return json_({ ok: false, retry: true, error: 'busy' });
    var sheet = getSheet_();
    var nowMs = new Date().getTime();
    for (var j = 0; j < records.length; j++) sheet.appendRow(toRow_(records[j], nowMs));
    return json_({ ok: true, n: records.length });
  } catch (error) {
    return json_({ ok: false, retry: true, error: String(error) });
  } finally {
    if (locked) lock.releaseLock();
  }
}

/** Health check: open the web app URL in a browser to see the row count. */
function doGet() {
  try {
    var sheet = getSheet_();
    return json_({ ok: true, service: 'zgame-apps-script', rows: Math.max(0, sheet.getLastRow() - 1) });
  } catch (error) {
    return json_({ ok: false, error: String(error) });
  }
}

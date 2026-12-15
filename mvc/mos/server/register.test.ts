// Open registration: the consent and the rater's details (name, student ID, e-mail) together, the new code shown once,
// one person once, nothing stored of a refused registration; the same form sent again when the first answer was lost;
// the limits per address and for everybody; the details in the admin's list of people and in no other
// answer, export or log line; a new code for a lost one; the deletion of every detail at the end of the collection, and
// of one person's with a withdrawal (database, write-ahead log and daily copies); a database of version 2.
import { Database } from 'bun:sqlite';
import { afterAll, beforeAll, describe, expect, test } from 'bun:test';
import { readdirSync, readFileSync, rmSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { checkDetails, detailKeys, sha256 } from './core';
import { MIGRATIONS, SCHEMA_VERSION } from './db';
import { answerBody, boot, Client, CONSENT, hpAnswers, makePackage, person, register, setup, tempDir } from './test_util';

type Server = Awaited<ReturnType<typeof boot>>;
const CODE_RE = /^[0-9A-HJKMNP-TV-Z]{12}$/;

// A server that is open for registration.
async function open(opts: Parameters<typeof boot>[0] = {}) {
  const dir = tempDir();
  makePackage(dir);
  const t = await boot({dataDir: dir, ...opts});
  await t.admin.post('/api/admin/package/import', {});
  await t.admin.post('/api/admin/consent', {html: CONSENT});
  return t;
}

const login = (t: Server, code: string, ip = '10.30.9.9') => new Client(t.base, {'CF-Connecting-IP': ip}).post('/api/login', {code});
const rows = (t: Server, table: string) => t.app.store.db.query(`SELECT * FROM ${table}`).all() as any[];
// The bytes of the database, its log and the daily copies, to show that something is in none of them.
const stored = (dir: string) => ['mos.sqlite', 'mos.sqlite-wal', ...readdirSync(join(dir, 'backup')).map((f) => join('backup', f))]
  .map((f) => readFileSync(join(dir, f)).toString('utf8')).join('');

describe('registration', () => {
  let t: Server;
  beforeAll(async () => { t = await open({registerLimit: 1000}); });
  afterAll(() => t.stop());

  test('stores the consent and the details, signs in, and shows the code once; the code resumes like an invite', async () => {
    const r = await register(t.base, '10.30.0.1', {name: '  Nguyễn   Thị\tThử ', student_id: ' test-20 520001 ',
                                                   email: ' Thu.Nguyen@Example.org ', lang: 'en'});
    expect(r.status).toBe(200);
    expect(r.data.code).toMatch(CODE_RE);
    expect([r.data.consented, r.data.completed, r.data.results.route]).toEqual([true, false, 'open']);
    const id = r.data.results.rater_id;
    expect(rows(t, 'people')).toEqual([{rater_id: id, name: 'Nguyễn Thị Thử', student_id: 'TEST-20520001',
                                        email: 'Thu.Nguyen@Example.org', student_key: 'TEST20520001',
                                        email_key: 'thu.nguyen@example.org'}]);
    const s = t.app.store.session(id, r.data.package_id)!;
    expect([s.consent_lang, s.consent_sha, s.half]).toEqual(['en', sha256(CONSENT + '\n'), 'A']);
    expect((await r.c.get('/api/plan')).data.session.raterId).toBe(id);   // signed in, and the consent is recorded

    // after this answer the code is never sent again
    expect((await r.c.get('/api/state')).text).not.toContain(r.data.code);
    for (const p of ['/api/admin/raters', '/api/admin/people', '/api/admin/status']) {
      expect((await t.admin.get(p)).text, p).not.toContain(r.data.code);
    }
    expect(stored(t.dataDir)).not.toContain(r.data.code);
    const again = await login(t, r.data.code.replace(/(.{4})(?=.)/g, '$1-').toLowerCase());
    expect([again.status, again.data.results.rater_id, again.data.code, again.data.consented]).toEqual([200, id, undefined, true]);
  });

  test('someone who is not a student gives null; two of them can register', async () => {
    for (const ip of ['10.30.1.1', '10.30.1.2']) {
      const r = await register(t.base, ip, {student_id: null});
      expect(r.status).toBe(200);
      const p = rows(t, 'people').find((x) => x.rater_id === r.data.results.rater_id);
      expect([p.student_id, p.student_key]).toEqual([null, null]);
    }
  });

  test('missing and malformed details are named field by field, and nothing is stored', async () => {
    const before = [rows(t, 'raters').length, rows(t, 'people').length, t.app.store.codesIssued()];
    const cases: [Record<string, unknown>, string[]][] = [
      [{name: ''}, ['name']], [{name: '   '}, ['name']], [{name: 'X'}, ['name']], [{name: '1234'}, ['name']],
      [{name: 42}, ['name']], [{name: 'a'.repeat(101)}, ['name']],
      [{student_id: ''}, ['student_id']], [{student_id: 'no'}, ['student_id']], [{student_id: 'none'}, ['student_id']],
      [{student_id: undefined}, ['student_id']], [{student_id: 20520001}, ['student_id']],
      [{student_id: '1'.repeat(21)}, ['student_id']], [{student_id: '<b>1234</b>'}, ['student_id']],
      [{email: ''}, ['email']], [{email: 'a@b'}, ['email']], [{email: 'a b@example.org'}, ['email']],
      [{email: 'a@example.org, b@example.org'}, ['email']], [{email: `${'a'.repeat(250)}@example.org`}, ['email']],
      [{name: '', student_id: '', email: ''}, ['name', 'student_id', 'email']],
    ];
    for (const [over, bad] of cases) {
      const r = await register(t.base, '10.30.2.1', over);
      expect([r.status, r.data.error.code, r.data.error.details], JSON.stringify(over)).toEqual([400, 'bad_details', bad]);
      expect(r.c.cookie).toBe('');
    }
    expect([rows(t, 'raters').length, rows(t, 'people').length, t.app.store.codesIssued()]).toEqual(before);
    // invisible characters do not make a name or an address
    expect(checkDetails({name: '​​An\u0000 Bình‮', student_id: '２０５２０００１', email: 'an​@example.org'}))
      .toEqual({details: {name: 'An Bình', student_id: '20520001', email: 'an@example.org'}, bad: []});
  });

  test('the request: no unknown field, a known language, and the consent text that is on screen', async () => {
    const before = rows(t, 'raters').length;
    for (const [over, status, code] of [[{code: 'X'}, 400, 'bad_request'], [{lang: 'fr'}, 400, 'bad_request'],
                                        [{sha256: undefined}, 409, 'consent_changed'],
                                        [{sha256: 'a'.repeat(64)}, 409, 'consent_changed']] as const) {
      const r = await register(t.base, '10.30.3.1', over);
      expect([r.status, r.data.error.code], JSON.stringify(over)).toEqual([status, code]);
    }
    expect((await new Client(t.base, {Origin: 'https://evil.example'}).post('/api/register', person())).status).toBe(403);
    expect(rows(t, 'raters').length).toBe(before);
  });

  test('one person registers once, whatever the case of the e-mail and the separators of the student ID', async () => {
    const p = {name: 'Trần Văn Thử', student_id: 'TEST-777.1', email: 'van.thu@example.org'};
    expect((await register(t.base, '10.30.4.1', p)).status).toBe(200);
    const before = rows(t, 'raters').length;
    for (const [over, what] of [[p, 'the same'], [{email: 'VAN.THU@EXAMPLE.ORG'}, 'the e-mail'],
                                [{student_id: 'test 777-1'}, 'the student ID']] as const) {
      const r = await register(t.base, '10.30.4.2', over);
      expect([r.status, r.data.error.code], what).toEqual([409, 'already_registered']);
      // the answer does not tell which of the two is known, nor whose it is
      expect(r.data.error.message).toBe('someone has registered with this e-mail address or student ID');
      expect(r.c.cookie).toBe('');
    }
    expect(rows(t, 'raters').length).toBe(before);
    expect(detailKeys({name: 'x', student_id: null, email: 'A@B.org'})).toEqual({email: 'a@b.org', student: null});
  });

  test('switched off: 403, and the codes already given out still work', async () => {
    const r = await register(t.base, '10.30.5.1');
    expect((await t.admin.post('/api/admin/settings', {open_registration: false})).status).toBe(200);
    try {
      expect((await r.c.get('/api/info')).data.open_registration).toBe(false);
      const refused = await register(t.base, '10.30.5.2');
      expect([refused.status, refused.data.error.code]).toEqual([403, 'closed']);
      expect((await login(t, r.data.code)).status).toBe(200);
    } finally {
      await t.admin.post('/api/admin/settings', {open_registration: true});
    }
    expect((await r.c.get('/api/info')).data.open_registration).toBe(true);
  });
});

describe('the same form sent again, because the answer to the first was lost', () => {
  let t: Server;
  beforeAll(async () => { t = await open({registerLimit: 1000}); });
  afterAll(() => t.stop());
  const key = (n: number) => sha256('key ' + n).slice(0, 32);
  const send = (over: Record<string, unknown>, ip = '10.37.0.1') => register(t.base, ip, over);
  const state = async (cookie: string) => (await new Client(t.base, {Cookie: cookie}).get('/api/state')).data;

  test('the registration gets a new code and the details as they are now; no second rater, no second code of the cap', async () => {
    const p = person(), other = person();
    const a = await send({...p, key: key(1)});
    const before = t.app.store.rater(a.data.results.rater_id)!;
    const b = await send({...p, email: other.email, lang: 'en', key: key(1)});
    expect([a.status, b.status]).toEqual([200, 200]);
    const id = a.data.results.rater_id;
    expect([b.data.results.rater_id, t.app.store.codesIssued(), rows(t, 'raters').length]).toEqual([id, 1, 1]);
    expect(t.app.store.people()).toEqual([{rater_id: id, ...p, email: other.email, registered_at: before.created_at}]);
    const s = t.app.store.session(id, b.data.package_id)!;
    expect([s.consent_lang, s.half, s.session.raterId]).toEqual(['en', before.half, id]);
    // the first code and the first sign-in are dead, the second ones work
    expect(b.data.code).toMatch(CODE_RE);
    expect([(await login(t, a.data.code)).status, (await login(t, b.data.code)).status]).toEqual([401, 200]);
    expect([(await state(a.c.cookie)).auth, (await state(b.c.cookie)).auth]).toEqual([false, true]);
    expect((await send({email: p.email, key: key(2)})).status).toBe(200);   // the address that was replaced is free again
  });

  test('also when registration has been closed or the cap been reached meanwhile', async () => {
    const p = person();
    await send({...p, key: key(3)});
    for (const s of [{open_registration: false}, {open_registration: true, max_codes: t.app.store.codesIssued()}]) {
      expect((await t.admin.post('/api/admin/settings', s)).status).toBe(200);
      expect((await send({key: key(4)})).data.error.code).toBe('closed');
      expect((await send({...p, key: key(3)})).status, JSON.stringify(s)).toBe(200);
    }
    await t.admin.post('/api/admin/settings', {max_codes: 100});
  });

  test('not without the key, not with another one, and not once the sound check has begun or the admin gave a new code', async () => {
    const p = person();
    const r = await send({...p, key: key(5)});
    const id = r.data.results.rater_id;
    for (const k of [undefined, key(6)]) expect((await send({...p, key: k})).data.error.code).toBe('already_registered');
    for (const k of ['', 'short', 7, null, key(5) + '!', 'x'.repeat(65)]) expect((await send({...p, key: k})).status, String(k)).toBe(400);
    // the key does not take over somebody else's details
    const q = person();
    await send(q);
    expect((await send({...q, key: key(5)})).data.error.code).toBe('already_registered');
    expect(t.app.store.people().find((x) => x.rater_id === id)).toMatchObject(p);
    expect((await r.c.get('/api/state')).data.auth).toBe(true);
    // nor does it sign in, also when "form:" and the key are as long as a sign-in
    const long = sha256('key 8').slice(0, 38);
    expect((await send({key: long})).status).toBe(200);
    for (const k of [key(5), long]) expect((await state('mos_sid=form:' + k)).auth, k).toBe(false);
    await r.c.post('/api/headphone', {attempt: 0, trial: 0, choice: 0});
    expect((await send({...p, key: key(5)})).data.error.code).toBe('already_registered');
    // whatever it holds: free details are refused like taken ones
    const before = t.app.store.codesIssued();
    const free = await send({...person(), key: key(5)});
    expect([free.status, free.data.error.code, t.app.store.codesIssued()]).toEqual([409, 'already_registered', before]);

    const w = person();
    const made = await send({...w, key: key(7)});
    const n = await t.admin.post('/api/admin/raters/newcode', {rater_id: made.data.results.rater_id});
    expect((await send({...w, key: key(7)})).data.error.code).toBe('already_registered');
    expect((await login(t, n.data.code)).status).toBe(200);   // the code sent to the rater stays good
  });

  test('five times only, refused ones included, because each answer tells whether somebody has registered', async () => {
    const p = person(), taken = person();
    await send(taken);
    const id = (await send({...p, key: key(9)})).data.results.rater_id;
    const got: number[] = [];
    for (const who of [taken, person(), taken, person(), p]) got.push((await send({...who, key: key(9)})).status);
    expect(got).toEqual([409, 200, 409, 200, 200]);
    const before = t.app.store.codesIssued();
    for (const who of [taken, person(), p]) {
      const r = await send({...who, key: key(9)});
      expect([r.status, r.data.error.code]).toEqual([409, 'already_registered']);
    }
    expect([t.app.store.codesIssued(), t.app.store.people().find((x) => x.rater_id === id)]).toEqual([before, expect.objectContaining(p)]);
  });

  test('a registration that cannot be stored whole is not stored at all', async () => {
    const p = person(), before = [rows(t, 'raters').length, rows(t, 'people').length, rows(t, 'auth').length, t.app.store.codesIssued()];
    const {store} = t.app;
    store.touch = () => { throw new Error('database or disk is full'); };
    try {
      expect((await send(p)).status).toBe(500);
    } finally {
      delete (store as any).touch;
    }
    expect([rows(t, 'raters').length, rows(t, 'people').length, rows(t, 'auth').length, store.codesIssued()]).toEqual(before);
    expect((await send(p)).status).toBe(200);
  });
});

test('one address can use half of the registrations of a window, and wrong codes do not count for them', async () => {
  const t = await open({registerLimit: 8, loginLimit: 2});
  try {
    const known = person();
    expect((await register(t.base, '10.31.0.1', known)).status).toBe(200);
    // trying out a list of student IDs: every form counts for the address, also the refused ones
    for (let i = 0; i < 4; i++) {
      expect((await register(t.base, '10.31.0.2', {student_id: known.student_id})).data.error.code).toBe('already_registered');
    }
    const refused = await register(t.base, '10.31.0.2');
    expect([refused.status, refused.data.error.code]).toEqual([429, 'rate_limited']);
    expect((await register(t.base, '10.31.0.2', {email: 'x'})).status).toBe(429);
    // someone who floods the server from one address leaves room for the others
    for (let i = 0; i < 4; i++) expect((await register(t.base, '10.31.0.3')).status).toBe(200);
    expect((await register(t.base, '10.31.0.3')).status).toBe(429);
    // an address from which too many wrong codes came can still register, and one that may not register can still sign in
    for (let i = 0; i < 2; i++) expect((await login(t, 'ZZZZZZZZZZZZ', '10.31.0.4')).status).toBe(401);
    expect((await login(t, 'ZZZZZZZZZZZZ', '10.31.0.4')).status).toBe(429);
    const r = await register(t.base, '10.31.0.4');
    expect(r.status).toBe(200);
    expect((await login(t, r.data.code, '10.31.0.3')).status).toBe(200);
    for (let i = 0; i < 2; i++) expect((await register(t.base, `10.31.1.${i}`)).status).toBe(200);
    expect((await register(t.base, '10.31.1.9')).status).toBe(429);   // 8 in all
  } finally {
    await t.stop();
  }
});

test('names, student IDs and e-mails are in the list of people only: no other answer, export or log line holds them', async () => {
  const t = await open();
  try {
    const p = {name: 'Phạm Thị Riêng', student_id: 'TEST999888', email: 'rieng.tu@example.org'};
    const r = await register(t.base, '10.32.0.1', p);
    const id = r.data.results.rater_id;
    const hidden = [p.name, 'Riêng', p.student_id, p.email, p.email.toUpperCase()];
    const clean = (text: string, what: string) => { for (const x of hidden) expect(text.includes(x), `${what}: ${x}`).toBe(false); };
    clean(r.text, 'the answer to the registration');
    const right = hpAnswers(id, 0);
    for (let i = 0; i < 6; i++) await r.c.post('/api/headphone', {attempt: 0, trial: i, choice: right[i]});
    const plan = (await r.c.get('/api/plan')).data;
    for (let i = 0; i < 3; i++) expect((await r.c.post('/api/answer', answerBody(plan, 'practice', i))).status).toBe(200);
    for (const path of ['/api/info', '/api/state', '/api/plan']) clean((await r.c.get(path)).text, path);
    // raters.json and status.json of the final export are these two answers (addendum §12 step 9)
    for (const path of ['/api/admin/status', '/api/admin/raters', `/api/admin/export/rater?rater=${id}`,
                        '/api/admin/export/answers.csv']) {
      const answer = await t.admin.get(path);
      expect(answer.status, path).toBe(200);
      clean(answer.text, path);
    }
    const {dir} = (await t.admin.post('/api/admin/export', {})).data;
    const files = readdirSync(dir, {recursive: true, withFileTypes: true}).filter((f) => f.isFile());
    expect(files.map((f) => f.name).sort()).toEqual(['answers.csv', `listening_${id}.json`]);
    for (const f of files) clean(readFileSync(join(f.parentPath, f.name), 'utf8'), f.name);
    clean(t.logs.join('\n'), 'the log');

    const list = await t.admin.get('/api/admin/people');
    expect(list.data.people).toEqual([{rater_id: id, ...p, registered_at: t.app.store.rater(id)!.created_at}]);
    expect(list.headers.get('cache-control')).toBe('no-store');
    expect((await r.c.get('/api/admin/people')).status).toBe(401);   // not for a rater
  } finally {
    await t.stop();
  }
});

test('a lost code: the admin gives a new one, shown once; the old one and every sign-in end; the cap is not used up', async () => {
  const t = await open();
  try {
    const r = await register(t.base, '10.33.0.1');
    const id = r.data.results.rater_id;
    const n = await t.admin.post('/api/admin/raters/newcode', {rater_id: id});
    expect([n.status, n.data.ok, n.data.rater_id]).toEqual([200, true, id]);
    expect(n.data.code).toMatch(CODE_RE);
    expect(n.data.code).not.toBe(r.data.code);
    expect((await r.c.get('/api/state')).data).toEqual({auth: false});
    expect((await login(t, r.data.code)).status).toBe(401);
    const back = await login(t, n.data.code);
    expect([back.status, back.data.results.rater_id, back.data.consented]).toEqual([200, id, true]);   // the same session
    expect((await t.admin.get('/api/admin/status')).data.codes).toEqual({issued: 1, max: 40, left: 39});
    expect(t.logs.join('\n')).toContain(`rater ${id} got a new code`);
    expect(t.logs.join('\n') + stored(t.dataDir)).not.toContain(n.data.code);
    for (const [b, status] of [[{}, 400], [{rater_id: 'R1'}, 400], [{rater_id: 'R999'}, 404], [{code: n.data.code}, 400],
                               [{rater_id: id, code: 'X'}, 400]] as const) {
      expect((await t.admin.post('/api/admin/raters/newcode', b)).status, JSON.stringify(b)).toBe(status);
    }
  } finally {
    await t.stop();
  }
});

test('the end of the collection: every name, student ID and e-mail is deleted everywhere; codes and answers stay', async () => {
  const t = await open();
  try {
    const p = {name: 'Đỗ Thị Xoá', student_id: 'TEST555444', email: 'xoa.het@example.org'};
    const r = await register(t.base, '10.34.0.1', p);
    await register(t.base, '10.34.0.2');
    const [invite] = await setup(t, 1);
    t.app.store.backupTo(join(t.dataDir, 'backup', 'mos-20261220.sqlite'));
    // a copy made before version 3 of the database, which has no table of people
    const old = new Database(join(t.dataDir, 'backup', 'mos-20261101.sqlite'), {create: true});
    for (const m of MIGRATIONS.slice(0, 2)) typeof m === 'string' ? old.exec(m) : m(old);
    old.close();
    const oldBytes = readFileSync(join(t.dataDir, 'backup', 'mos-20261101.sqlite'));
    t.app.store.backupTo(join(t.dataDir, 'backup', 'mos-20261219.sqlite.tmp'));   // the server was killed while it copied
    expect(stored(t.dataDir)).toContain(p.email);

    const clear = (b: unknown) => t.admin.post('/api/admin/people/clear', b);
    expect((await clear({confirm: true})).data.error.code).toBe('registration_open');
    await t.admin.post('/api/admin/settings', {open_registration: false});
    for (const b of [{}, {confirm: 'yes'}, {confirm: true, rater_id: 'R001'}]) {
      expect((await clear(b)).status, JSON.stringify(b)).toBe(400);
    }
    expect(t.app.store.people().length).toBe(2);
    expect((await clear({confirm: true})).data).toEqual({ok: true, deleted: 2, backup_files: 1, wal_cleared: true});

    expect((await t.admin.get('/api/admin/people')).data).toEqual({people: []});
    const left = stored(t.dataDir);
    for (const x of [p.name, p.student_id, p.email]) expect(left.includes(x), x).toBe(false);
    expect(readFileSync(join(t.dataDir, 'backup', 'mos-20261101.sqlite')).equals(oldBytes)).toBe(true);
    expect(readdirSync(join(t.dataDir, 'backup')).length).toBe(3);   // with the copy made at the start
    const copy = new Database(join(t.dataDir, 'backup', 'mos-20261220.sqlite'), {readonly: true});
    expect((copy.query('SELECT COUNT(*) AS n FROM raters').get() as any).n).toBe(3);
    copy.close();
    for (const code of [r.data.code, invite]) expect((await login(t, code)).status).toBe(200);
    expect((await t.admin.get('/api/admin/raters')).data.raters.length).toBe(3);
  } finally {
    await t.stop();
  }
});

test('a withdrawal takes the person along, and the same person may register again', async () => {
  const t = await open();
  try {
    const p = {name: 'Lê Văn Rút', student_id: 'TEST333222', email: 'rut.lai@example.org'};
    const r = await register(t.base, '10.35.0.1', p);
    await register(t.base, '10.35.0.2');
    t.app.store.backupTo(join(t.dataDir, 'backup', 'mos-20261220.sqlite'));
    t.app.store.backupTo(join(t.dataDir, 'backup', 'mos-20261219.sqlite.tmp'));
    const gone = await t.admin.post('/api/admin/raters/delete', {rater_id: r.data.results.rater_id});
    expect(gone.data).toMatchObject({ok: true, backup_files: 1, wal_cleared: true});
    const left = stored(t.dataDir);
    for (const x of [p.name, p.student_id, p.email]) expect(left.includes(x), x).toBe(false);
    // the database was written anew, without the pages the rater filled
    expect(t.app.store.db.query('PRAGMA freelist_count').get()).toEqual({freelist_count: 0});
    expect(t.app.store.people().length).toBe(1);
    const again = await register(t.base, '10.35.0.3', p);
    expect([again.status, again.data.results.rater_id]).toEqual([200, 'R003']);   // a new rater ID
  } finally {
    await t.stop();
  }
});

test('no room on the disk for writing the database anew: the log is emptied all the same, and the server tries again', async () => {
  const t = await open();
  let back: Server | null = null;
  try {
    const p = person();
    const r = await register(t.base, '10.35.1.1', p);
    const {db} = t.app.store, exec = db.exec.bind(db);
    db.exec = ((sql: string) => {
      if (sql === 'VACUUM') throw new Error('database or disk is full');
      return exec(sql);
    }) as typeof db.exec;
    const gone = await t.admin.post('/api/admin/raters/delete', {rater_id: r.data.results.rater_id});
    expect([gone.status, gone.data.wal_cleared, t.app.store.unclean]).toEqual([200, false, true]);
    expect(statSync(join(t.dataDir, 'mos.sqlite-wal')).size).toBe(0);
    for (const x of [p.name, p.student_id, p.email]) expect(stored(t.dataDir).includes(x), x).toBe(false);
    expect((db.query('PRAGMA freelist_count').get() as any).freelist_count).toBeGreaterThanOrEqual(0);
    await t.stop(true);
    back = await boot({dataDir: t.dataDir});
    expect([back.app.store.unclean, back.app.store.db.query('PRAGMA freelist_count').get()]).toEqual([false, {freelist_count: 0}]);
  } finally {
    await (back ?? t).stop();
  }
});

test('a database of version 2 gets the table of people and keeps its raters', async () => {
  const dir = tempDir();
  try {
    const db = new Database(join(dir, 'mos.sqlite'), {create: true});
    for (const m of MIGRATIONS.slice(0, 2)) typeof m === 'string' ? db.exec(m) : m(db);
    db.exec("PRAGMA user_version = 2; INSERT INTO meta VALUES ('rater_seq', '1'); INSERT INTO raters VALUES " +
            "('R001', 'abc', 'invite', 'A', 'pilot', '2026-11-01T00:00:00Z', 0, NULL, NULL)");
    db.close();
    makePackage(dir);
    const t = await boot({dataDir: dir});
    try {
      expect((t.app.store.db.query('PRAGMA user_version').get() as any).user_version).toBe(SCHEMA_VERSION);
      expect(t.app.store.people()).toEqual([]);
      await t.admin.post('/api/admin/package/import', {});
      await t.admin.post('/api/admin/consent', {html: CONSENT});
      expect((await register(t.base, '10.36.0.1')).data.results.rater_id).toBe('R002');
      expect(t.app.store.raters().map((x) => [x.rater_id, x.route, x.note])).toEqual([['R001', 'invite', 'pilot'], ['R002', 'open', null]]);
    } finally {
      await t.stop(true);
    }
  } finally {
    rmSync(dir, {recursive: true, force: true});
  }
});

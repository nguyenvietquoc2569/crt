// The organiser page: /admin at the public address, with a password that stands in a file of the data directory. It
// runs the collection (counts, the registration switch, a new code for one person at a time) and reaches nothing else
// of the admin page: no list of people, no answer, no deletion.
import { afterEach, describe, expect, setSystemTime, test } from 'bun:test';
import { readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createContext, runInContext } from 'node:vm';
import { answerBody, boot, Client, CONSENT, hpAnswers, makePackage, person, tempDir } from './test_util';
import { C, PUBLIC_DIR, sha256 } from './core';
import { FakeElement } from './fake_page';

const PUBLIC = 'ceai.example.org', PASSWORD = 'only for these tests';

let running: {stop: () => Promise<void>}[] = [];
afterEach(async () => {
  setSystemTime();
  for (const t of running.splice(0)) await t.stop();
});

// The site as it is hosted, open for raters. password: what the file holds (null: no file).
async function open(password: string | null = PASSWORD) {
  const dir = tempDir();
  makePackage(dir);
  if (password !== null) writeFileSync(join(dir, 'admin_password'), password + '\n', {mode: 0o644});
  const t = await boot({dataDir: dir, base: '/listening-test', hosts: [PUBLIC], clientIpHeader: 'x-real-ip'});
  running.push(t);
  const site = t.base + '/listening-test';
  const admin = new Client(site, t.admin.headers);
  expect((await admin.post('/api/admin/package/import', {})).status).toBe(200);
  expect((await admin.post('/api/admin/consent', {html: CONSENT})).status).toBe(200);
  const visitor = (ip = '10.0.0.1', headers = {}) => new Client(site, {Host: PUBLIC, 'X-Real-IP': ip, ...headers});
  const signIn = async (ip = '10.0.0.1') => {
    const c = visitor(ip);
    expect((await c.post('/api/organiser/login', {password: PASSWORD})).status).toBe(200);
    return c;
  };
  const enrol = async (over = {}, ip = '10.0.9.1') => {
    const c = visitor(ip), who = {...person(), ...over};
    const {sha256} = (await c.get('/api/consent')).data;
    return {c, who, ...await c.post('/api/register', {lang: 'vi', sha256, ...who})};
  };
  return {...t, dir, admin, visitor, signIn, enrol};
}

describe('the page', () => {
  test('without a password there is no organiser page, and a short one is as good as none', async () => {
    for (const password of [null, '', 'seven77']) {
      const t = await open(password);
      const c = t.visitor();
      expect((await c.get('/admin')).status).toBe(404);
      expect((await c.post('/api/organiser/login', {password: password ?? ''})).status).toBe(404);
      expect((await c.get('/api/organiser/overview')).status).toBe(404);
      expect((await c.get('/')).status).toBe(200);   // the test itself goes on
      expect(t.logs.filter((l) => l.startsWith('no organiser page')).length).toBe(password === null ? 0 : 1);
    }
  });

  test('it stands at /admin of the public address; the admin page stays on the machine', async () => {
    const t = await open();
    const page = await t.visitor().get('/admin');
    expect([page.status, page.headers.get('content-type')]).toEqual([200, 'text/html; charset=utf-8']);
    expect(page.text).toContain('Listening test: organiser');
    for (const [, url] of page.text.matchAll(/(?:src|href)="([^"]+)"/g)) {
      const [file, stamp] = url.split('?v=');
      expect([file, stamp]).toEqual([file, sha256(readFileSync(join(PUBLIC_DIR, file))).slice(0, 10)]);
      expect((await t.visitor().get('/' + url)).status, url).toBe(200);
    }
    expect((await t.admin.get('/admin')).text).toContain('Listening test: admin');
    // neither the sign-in of the organiser page nor the admin token opens the admin API at the public address
    const c = await t.signIn();
    const both = t.visitor('10.0.0.1', {...t.admin.headers, Cookie: c.cookie});
    for (const path of ['/admin.js', '/api/admin/status', '/api/admin/raters', '/api/admin/people', '/api/admin/consent',
                        '/api/admin/export/answers.csv', '/api/admin/export/rater?rater=R001']) {
      expect((await both.get(path)).status, path).toBe(404);
    }
    for (const path of ['raters/delete', 'raters/newcode', 'people/clear', 'settings', 'codes', 'export', 'consent', 'package/import']) {
      expect((await both.post('/api/admin/' + path, {})).status, path).toBe(404);
    }
    expect((await new Client(t.admin.base).req('GET', '/api/admin/status', undefined, {Cookie: c.cookie})).status).toBe(401);
  });

  test('every element the script asks for is in the page', () => {
    for (const name of ['organiser', 'admin']) {
      const html = readFileSync(join(PUBLIC_DIR, name + '.html'), 'utf8');
      const ids = [...readFileSync(join(PUBLIC_DIR, name + '.js'), 'utf8').matchAll(/(?:\$|say|table)\('([a-z-]+)'/g)].map((m) => m[1]);
      expect(ids.length).toBeGreaterThan(15);
      for (const id of new Set(ids)) expect(html.split(`id="${id}"`).length, `${name}: ${id}`).toBe(2);
    }
  });
});

// The page's own script against the server, with an element for every id of organiser.html.
describe('the page at work', () => {
  async function openPage() {
    const t = await open(), c = await t.signIn();
    const $: Record<string, FakeElement> = {};
    for (const [, tag, attrs] of readFileSync(join(PUBLIC_DIR, 'organiser.html'), 'utf8').matchAll(/<(\w+)([^>]*)>/g)) {
      const id = /\bid="([^"]+)"/.exec(attrs)?.[1];
      if (id) ($[id] = new FakeElement(tag.toUpperCase())).hidden = /\shidden\b/.test(attrs);
    }
    const page = {
      t, c, $, requests: [] as string[], asked: 0, yes: true,   // asked: how often the page asked for a "yes"
      held: null as Promise<unknown> | null,                    // what an answer waits for
      limit: 0,                                                 // how long a request may take, in ms
      async until(cond: () => unknown, what: string) {
        const end = Date.now() + 4000;
        while (!cond()) {
          if (Date.now() > end) throw new Error(`timed out waiting for ${what}`);
          await new Promise((r) => setTimeout(r, 2));
        }
      },
      async find(email: string) {
        $.email.value = email;
        $.find.dispatch('submit');
        await page.until(() => !$.person.hidden || !$['find-msg'].hidden, 'the look-up');
      },
    };
    const ctx: any = {
      document: {getElementById: (id: string) => $[id], createElement: (tag: string) => new FakeElement(tag.toUpperCase())},
      confirm: () => { page.asked++; return page.yes; },
      AbortSignal: {timeout: (ms: number) => AbortSignal.timeout((page.limit = ms) / 200)},   // 20 s pass in 0.1 s
      fetch: async (path: string, {method, body, signal}: any) => {
        page.requests.push(`${method} ${path}`);
        const late = new Promise((_, no) => signal?.addEventListener('abort', () => no(signal.reason)));
        late.catch(() => {});   // of no interest once the answer is there
        const r = await c.req(method, '/' + path, body);
        if (page.held) await Promise.race([page.held, late]);
        return new Response(r.text, {status: r.status, headers: r.headers});
      },
    };
    ctx.window = ctx;
    runInContext(readFileSync(join(PUBLIC_DIR, 'organiser.js'), 'utf8'), createContext(ctx), {filename: 'organiser.js'});
    await page.until(() => !$.main.hidden, 'the page');
    page.requests.length = 0;
    return page;
  }
  // Holds every answer until the function it returns is called.
  const hold = (page: {held: Promise<unknown> | null}) => {
    const {promise, resolve} = Promise.withResolvers<void>();
    page.held = promise;
    return () => { page.held = null; resolve(); };
  };
  const shown = ($: Record<string, FakeElement>) => ['found', 'code', 'code-hint', 'find-msg']
    .map((id) => ($[id].hidden || (id !== 'find-msg' && $.person.hidden) ? '' : $[id].textContent));

  test('a request without an answer is given up after 20 s: the page says so, and its buttons work again', async () => {
    const page = await openPage(), {$} = page;
    const release = hold(page);
    $.refresh.dispatch('click');
    $.signout.dispatch('click');   // one request at a time
    await page.until(() => !$.msg.hidden, 'the message');
    expect($.msg.textContent).toBe('No connection to the server. Try again.');
    expect([page.requests, page.limit]).toEqual([['GET api/organiser/overview'], 20000]);
    release();
    $.signout.dispatch('click');
    await page.until(() => !$.signin.hidden, 'the sign-in form');
    expect([$.main.hidden, $.raters.children.length]).toEqual([true, 0]);
  });

  test('registration: asks first, and a second click on the way does nothing', async () => {
    const page = await openPage(), {$, t} = page;
    const isOpen = async () => (await t.visitor().get('/api/info')).data.open_registration;
    page.yes = false;
    $.switch.dispatch('click');
    await page.until(() => page.asked === 1, 'the question');
    expect([page.requests, $.switch.textContent]).toEqual([[], 'Close registration']);
    page.yes = true;
    for (let i = 0; i < 2; i++) $.switch.dispatch('click');
    await page.until(() => $.switch.textContent === 'Open registration', 'the registration to close');
    await page.until(() => !$.msg.hidden, 'the message');
    expect([$.msg.textContent, await isOpen(), page.asked]).toEqual(['Registration is now closed.', false, 2]);
    expect(page.requests).toEqual(['POST api/organiser/registration', 'GET api/organiser/overview']);
  });

  test('a new code belongs to the person on screen, and goes when the next one is looked up', async () => {
    const page = await openPage(), {$, t} = page;
    const [a, b] = [await t.enrol(), await t.enrol()].map((x) => x.who.email);
    await page.find(a);
    expect(shown($)).toEqual([`${a} has registered. The test is not finished.`, '', '', '']);
    const release = hold(page);
    $.newcode.dispatch('click');
    $.email.value = b;
    $.find.dispatch('submit');       // the answer for the first is still on its way
    release();
    await page.until(() => !$.code.hidden, 'the code');
    const code = $.code.textContent.replace(/ /g, '');
    expect(shown($)).toEqual([`${a} has registered. The test is not finished.`, $.code.textContent,
                              `Shown only now: copy it into your reply to ${a}.`, '']);
    expect((await t.visitor('10.0.0.8').post('/api/login', {code})).data.results.rater_id).toBe('R001');
    await page.find(b);
    expect(shown($)).toEqual([`${b} has registered. The test is not finished.`, '', '', '']);
    await page.find('nobody@example.org');
    expect(shown($).slice(0, 3)).toEqual(['', '', '']);
    expect(shown($)[3]).toContain('Nobody has registered with this address.');
  });

  test('a sign-in that has ended: the form again, with nothing of the last look-up left', async () => {
    const page = await openPage(), {$, t, c} = page;
    const {who} = await t.enrol();
    await page.find(who.email);
    await c.post('/api/organiser/logout', {});
    $.newcode.dispatch('click');
    await page.until(() => !$.signin.hidden, 'the sign-in form');
    expect($['signin-msg'].textContent).toBe('Your sign-in has ended. Please sign in again.');
    expect([$.main.hidden, $.person.hidden, $.email.value, $.found.textContent, $.raters.children.length]).toEqual([true, true, '', '', 0]);
  });
});

describe('signing in', () => {
  test('the password opens it; the cookie is for this API only, and neither password nor address is written down', async () => {
    const t = await open();
    const c = t.visitor('10.1.2.3');
    for (const wrong of ['only for these test', PASSWORD.toUpperCase(), '', null, 7, [PASSWORD]]) {
      const r = await t.visitor('10.1.2.' + Math.floor(Math.random() * 200 + 4)).post('/api/organiser/login', {password: wrong});
      expect([r.status, r.data.error.code]).toEqual([401, 'wrong_password']);
      expect(r.headers.get('set-cookie')).toBeNull();
    }
    const r = await c.post('/api/organiser/login', {password: PASSWORD});
    expect(r.data).toEqual({ok: true});
    expect(r.headers.get('set-cookie')).toMatch(
      /^mos_org=[A-Za-z0-9_-]{43}; Path=\/listening-test\/api\/organiser\/; HttpOnly; SameSite=Strict; Secure$/);
    expect((await c.get('/api/organiser/overview')).status).toBe(200);
    expect(statSync(join(t.dir, 'admin_password')).mode & 0o777).toBe(0o600);
    expect(t.logs.join('\n')).toContain('organiser page: wrong password');
    for (const secret of [PASSWORD, '10.1.2.', c.cookie.split('=')[1]]) expect(t.logs.join('\n')).not.toContain(secret);
  });

  test('five wrong passwords close it to an address for a while, also to the right one; sign-ins go on', async () => {
    const t = await open();
    const inside = await t.signIn('10.2.0.1');
    const c = t.visitor('10.2.0.1');
    for (let i = 0; i < 5; i++) expect((await c.post('/api/organiser/login', {password: 'guess ' + i})).status).toBe(401);
    const r = await c.post('/api/organiser/login', {password: PASSWORD});
    expect([r.status, r.data.error.code]).toEqual([429, 'rate_limited']);
    expect(Number(r.headers.get('retry-after'))).toBeGreaterThan(800);
    expect((await inside.get('/api/organiser/overview')).status).toBe(200);
    await t.signIn('10.2.0.2');   // another address is not held up
    expect((await t.enrol({}, '10.2.0.1')).status).toBe(200);   // nor is a rater at the same address
    setSystemTime(new Date(Date.now() + 16 * 60e3));
    await t.signIn('10.2.0.1');
  });

  test('thirty wrong passwords in an hour close it to everyone', async () => {
    const t = await open();
    for (let i = 0; i < 30; i++) {
      expect((await t.visitor(`10.3.${i}.1`).post('/api/organiser/login', {password: 'guess ' + i})).status, String(i)).toBe(401);
    }
    expect((await t.visitor('10.4.0.1').post('/api/organiser/login', {password: PASSWORD})).status).toBe(429);
    setSystemTime(new Date(Date.now() + 61 * 60e3));
    await t.signIn('10.4.0.1');
  });

  test('guesses sent at the same moment do not pass the limit', async () => {
    const t = await open();
    const c = t.visitor('10.5.0.1');
    const got = await Promise.all(Array.from({length: 40}, (_, i) => c.post('/api/organiser/login', {password: 'guess ' + i})));
    expect(got.filter((r) => r.status === 401).length).toBe(5);
    expect(got.filter((r) => r.status === 429).length).toBe(35);
  });

  test('signing out ends this sign-in and no other; a sign-in ends by itself after 12 hours', async () => {
    const t = await open();
    const a = await t.signIn('10.6.0.1'), b = await t.signIn('10.6.0.2');
    const kept = a.cookie;
    const out = await a.post('/api/organiser/logout', {});
    expect(out.headers.get('set-cookie')).toContain('mos_org=; Path=/listening-test/api/organiser/; HttpOnly; SameSite=Strict; Max-Age=0');
    expect((await t.visitor('10.6.0.1', {Cookie: kept}).get('/api/organiser/overview')).status).toBe(401);
    expect((await b.get('/api/organiser/overview')).status).toBe(200);
    setSystemTime(new Date(Date.now() + 12 * 36e5 + 1000));
    expect((await b.get('/api/organiser/overview')).status).toBe(401);
  });

  test('every action needs the sign-in, and a page of another site cannot use it', async () => {
    const t = await open();
    const rater = await t.enrol();
    const c = await t.signIn();
    const actions: [string, object][] = [['logout', {}], ['registration', {open: false}], ['find', {email: rater.who.email}],
                                         ['newcode', {email: rater.who.email}]];
    for (const cookie of ['', rater.c.cookie, rater.c.cookie.replace('mos_sid', 'mos_org'), 'mos_org=', 'mos_org=' + 'x'.repeat(43)]) {
      const stranger = t.visitor('10.0.0.9', cookie ? {Cookie: cookie} : {});
      expect((await stranger.get('/api/organiser/overview')).status).toBe(401);
      for (const [action, b] of actions) expect((await stranger.post('/api/organiser/' + action, b)).status, action).toBe(401);
    }
    for (const [action, b] of [...actions, ['login', {password: PASSWORD}] as [string, object]]) {
      expect((await c.post('/api/organiser/' + action, b, {Origin: 'https://other.example'})).status, action).toBe(403);
    }
    for (const [action, b] of [['people', {}], ['delete', {}], ['overview', {}], ['', {}]] as [string, object][]) {
      expect((await c.post('/api/organiser/' + action, b)).status, action).toBe(404);
    }
    expect((await c.req('PUT', '/api/organiser/registration', {open: false})).status).toBe(404);
    for (const b of [{}, {open: 'no'}, {open: false, all: true}]) expect((await c.post('/api/organiser/registration', b)).status).toBe(400);
    expect((await c.get('/api/organiser/overview')).data.registration).toBe(true);   // nothing of this changed anything
  });
});

describe('running the collection', () => {
  test('the overview: counts and progress by rater ID, with no name, address, answer or browser', async () => {
    const t = await open();
    const c = await t.signIn();
    expect((await c.get('/api/organiser/overview')).data).toEqual({
      registration: true, accepting: true, codes: {issued: 0, max: 40, left: 40}, raters: [],
      halves: {A: {issued: 0, consented: 0, finished: 0, completed: 0, headphone_failed: 0},
               B: {issued: 0, consented: 0, finished: 0, completed: 0, headphone_failed: 0}}});
    const people = [await t.enrol(), await t.enrol({student_id: null}), await t.enrol()];
    // the first passes the sound check and rates everything; the second fails it twice; the third has only registered
    const [one, two] = people.map((p) => Object.assign(p.c, {id: p.data.results.rater_id as string}));
    for (let i = 0; i < 6; i++) {
      expect((await one.post('/api/headphone', {attempt: 0, trial: i, choice: hpAnswers(one.id, 0)[i]})).status).toBe(200);
    }
    for (const a of [0, 1]) {
      for (let i = 0; i < 6; i++) await two.post('/api/headphone', {attempt: a, trial: i, choice: hpAnswers(two.id, a, true)[i]});
    }
    const plan = (await one.get('/api/plan')).data;
    let total = 0;
    for (const block of ['practice', 'mos', 'smos']) {
      for (let i = 0; i < plan.session[block].length; i++, total++) {
        expect((await one.post('/api/answer', answerBody(plan, block, i))).status).toBe(200);
      }
    }
    const r = await c.get('/api/organiser/overview');
    expect(r.data.codes).toEqual({issued: 3, max: 40, left: 37});
    expect(r.data.halves.A).toEqual({issued: 2, consented: 2, finished: 1, completed: 0, headphone_failed: 0});
    expect(r.data.halves.B).toEqual({issued: 1, consented: 1, finished: 0, completed: 0, headphone_failed: 1});
    const state = ({rater_id, half, sound_check, answered, finished, minutes}: any) => [rater_id, half, sound_check, answered, finished, minutes];
    expect(r.data.raters.map(state)).toEqual([['R001', 'A', 'passed', total, true, 0], ['R002', 'B', 'failed', 0, false, null],
                                              ['R003', 'A', 'not yet', 0, false, null]]);
    expect(Object.keys(r.data.raters[0]).sort()).toEqual(['answered', 'disabled', 'finished', 'half', 'last_seen', 'minutes',
                                                          'rater_id', 'registered', 'sound_check', 'total']);
    for (const {who, data} of people) {
      for (const x of [who.name, who.email, who.student_id, data.code]) if (x) expect(r.text).not.toContain(x);
    }
    // after the last rating there are still six questions: until then someone who lost the code needs a new one
    const ended = async (n: number) => (await c.post('/api/organiser/find', {email: people[n].who.email})).data.ended;
    expect(await ended(0)).toBe(false);
    expect((await one.post('/api/background', Object.fromEntries(C.BACKGROUND.map((q: any) => [q.key, q.options[0]])))).status).toBe(200);
    expect(await ended(0)).toBe(true);   // also if the last message, the end, never arrives
    expect((await one.post('/api/finish', {})).status).toBe(200);
    expect([await ended(0), await ended(1), await ended(2)]).toEqual([true, false, false]);
    expect((await two.post('/api/finish', {})).status).toBe(200);   // the failed sound check ends the test
    expect(await ended(1)).toBe(true);
    // a new code would sign in, and show what they answered: none once the test is over
    for (const n of [0, 1]) {
      const no = await c.post('/api/organiser/newcode', {email: people[n].who.email});
      expect([no.status, no.data.error.code], String(n)).toEqual([409, 'ended']);
      expect((await t.visitor('10.0.0.7').post('/api/login', {code: people[n].data.code})).status).toBe(200);   // theirs stays
    }
    expect((await t.admin.post('/api/admin/raters/disable', {rater_id: 'R003', disabled: true})).status).toBe(200);
    expect(await ended(2)).toBe(true);
    expect((await c.post('/api/organiser/newcode', {email: people[2].who.email})).status).toBe(409);
  });

  test('registration closes and opens for everyone who comes', async () => {
    const t = await open();
    const c = await t.signIn();
    const before = await t.enrol();
    expect((await c.post('/api/organiser/registration', {open: false})).data).toEqual({ok: true, registration: false});
    expect((await t.visitor().get('/api/info')).data.open_registration).toBe(false);
    const refused = await t.enrol();
    expect([refused.status, refused.data.error.code]).toEqual([403, 'closed']);
    expect((await t.visitor('10.0.0.5').post('/api/login', {code: before.data.code})).status).toBe(200);   // a code still works
    expect((await c.get('/api/organiser/overview')).data).toMatchObject({registration: false, accepting: false});
    expect((await t.admin.get('/api/admin/status')).data.open_registration).toBe(false);
    expect((await c.post('/api/organiser/registration', {open: true})).data.registration).toBe(true);
    expect((await t.enrol()).status).toBe(200);
  });

  test('a person is found by the whole e-mail address only, and nothing is told about them', async () => {
    const t = await open();
    const c = await t.signIn();
    await t.enrol({name: 'Nguyễn Văn Thử', student_id: 'ab-2152 0001', email: 'Thu.Nguyen@Example.org'});
    await t.enrol({student_id: null});
    for (const email of ['Thu.Nguyen@Example.org', ' thu.nguyen@example.org ']) {
      const r = await c.post('/api/organiser/find', {email});
      expect([r.status, r.data], email).toEqual([200, {ended: false}]);
    }
    for (const email of ['thu.nguyen@example', '%@example.org', '%', '_', 'AB-21520001', 'Nguyễn Văn Thử', 'R001', '', ' ', null, 7, {}, undefined]) {
      expect((await c.post('/api/organiser/find', {email})).status, String(email)).toBe(404);
    }
    for (const b of [{who: 'Thu.Nguyen@Example.org'}, {email: 'Thu.Nguyen@Example.org', all: true}]) {
      expect((await c.post('/api/organiser/find', b)).status).toBe(400);
    }
    // the log tells which rater was looked up, and nothing about the person; asking for a new code is a look-up too
    const lines = (who: string) => t.logs.filter((l) => l.includes(who + ' found by an e-mail address')).length;
    expect([lines('rater R001'), lines('nobody')]).toEqual([2, 13]);
    for (const email of ['x@example.org', 'Thu.Nguyen@Example.org']) await c.post('/api/organiser/newcode', {email});
    expect([lines('rater R001'), lines('nobody')]).toEqual([3, 14]);
    expect(t.logs.join('\n')).not.toMatch(/example|21520001|Nguyễn/i);
  });

  test('a person who lost the code gets a new one: the old one ends, the answers stay, the cap is not touched', async () => {
    const t = await open();
    const c = await t.signIn();
    const {c: rater, who, data} = await t.enrol();
    const id = data.results.rater_id;
    for (let i = 0; i < 6; i++) await rater.post('/api/headphone', {attempt: 0, trial: i, choice: hpAnswers(id, 0)[i]});
    const plan = (await rater.get('/api/plan')).data;
    expect((await rater.post('/api/answer', answerBody(plan, 'practice', 0))).status).toBe(200);
    expect((await c.post('/api/organiser/newcode', {email: 'nobody@example.org'})).status).toBe(404);
    const r = await c.post('/api/organiser/newcode', {email: who.email.toUpperCase()});
    expect(r.data).toEqual({ok: true, code: expect.stringMatching(/^[0-9A-HJKMNP-TV-Z]{12}$/)});
    expect(r.data.code).not.toBe(data.code);
    expect((await rater.get('/api/plan')).status).toBe(401);
    expect((await t.visitor('10.0.0.6').post('/api/login', {code: data.code})).status).toBe(401);
    const back = await t.visitor('10.0.0.6').post('/api/login', {code: r.data.code});
    expect(back.status).toBe(200);
    expect(back.data.results.rater_id).toBe(id);
    expect(back.data.results.responses.practice.length).toBe(1);
    expect((await c.get('/api/organiser/overview')).data.codes.issued).toBe(1);
    expect(t.logs.join('\n')).toContain(`rater ${id} got a new code`);
    expect(t.logs.join('\n')).not.toContain(r.data.code);
  });

  test('sixty addresses can be looked up in 24 hours, not a whole list', async () => {
    const t = await open();
    const c = await t.signIn('10.7.0.1');
    const {who} = await t.enrol();
    for (let i = 0; i < 60; i++) expect((await c.post('/api/organiser/find', {email: `x${i}@example.org`})).status).toBe(404);
    for (const one of [c, await t.signIn('10.7.0.2')]) {
      for (const action of ['find', 'newcode']) {
        expect((await one.post('/api/organiser/' + action, {email: who.email})).status, action).toBe(429);
      }
    }
    setSystemTime(new Date(Date.now() + 24 * 36e5 + 1000));
    expect((await (await t.signIn('10.7.0.1')).post('/api/organiser/find', {email: who.email})).status).toBe(200);
  });
});

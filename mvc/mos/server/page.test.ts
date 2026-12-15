// The rater page (public/lt_app.js) against the server, in the small browser of fake_page.ts: the access code before
// the consent (nothing stored before the agreement), a consent text changed while it was on screen, a whole session
// (a trial left open for over 24 h, the break screens in the middle of each block, six background questions, then
// nothing of the rater left in the browser), "Use another code" (nothing of the rater left unless answers wait to be
// sent), the 12 characters of a code, the language switch on a trial and on a sound-check trial (the plays and the
// choice stay; the language is stored per answer), a finish whose answer was lost, a server that keeps refusing a
// response (the page stops instead of looping), the error page of another server (the ratings wait), registering (the
// consent and the details, then a code to note; an answer that was lost; a tab closed too early), several raters in one
// browser (nothing of one is shown to the next or stored for them), and a sound check of two tones.
import { afterAll, beforeAll, describe, expect, test } from 'bun:test';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { C, sha256 } from './core';
import { agree, background, Browser, EN, enterCode, fillDetails, newCode, Page, rate, signUp, soundCheck,
         VI } from './fake_page';
import { boot, Client, hpAnswers, makePackage, person, setup, tempDir } from './test_util';

let t: Awaited<ReturnType<typeof boot>>;
let codes: string[];
let pkgId: string;

beforeAll(async () => {
  const dir = tempDir();
  makePackage(dir);
  t = await boot({dataDir: dir, registerLimit: 1000});
  pkgId = (await t.admin.post('/api/admin/package/import', {})).data.package_id;
  codes = await setup(t, 7);
  await t.admin.post('/api/admin/settings', {max_codes: 100});
  await t.admin.post('/api/admin/settings', {contact: 'lab@example.org'});
});
afterAll(() => t.stop());

const idOf = async (code: string) => (await t.admin.post('/api/admin/raters/find', {code})).data.rater_id as string;
const right = (id: string, attempt: number) => (i: number) => hpAnswers(id, attempt)[i];
const wrong = (id: string, attempt: number) => (i: number) => hpAnswers(id, attempt, true)[i];
const N = 3 + 22 + 26;   // practice, MOS and SMOS trials of a rater

describe('the rater page', () => {
  test('the code comes first; a consent text changed while it was on screen is shown again and the new one recorded', async () => {
    const code = codes[0];
    const id = await idOf(code);
    const page = new Page(t.base, new Browser()).open();
    await page.waitFor(() => page.text().includes(EN.codeTitle), 'the code screen');
    expect(page.text()).not.toContain('Information (en)');
    await enterCode(page, code);
    await page.waitFor(() => page.text().includes('Information (en)'), 'the consent text');
    expect(page.text()).toContain(EN.consentTitle);
    expect(page.text()).not.toContain(code);   // the code is not shown back
    expect(t.app.store.session(id, pkgId)).toBeNull();   // nothing stored before the agreement
    // the organiser edits the text while the rater reads it
    const r = await t.admin.post('/api/admin/consent', {html: '<p>Thông tin (vi)</p><hr><p>Information, version 2 (en)</p>'});
    expect(r.status).toBe(200);
    await agree(page);
    await page.waitFor(() => page.text().includes('version 2'), 'the new consent text');
    expect(page.text()).toContain(EN.consentChanged);
    await new Promise((res) => setTimeout(res, 100));   // a loop would keep sending in the meantime
    expect(page.count('POST /api/consent')).toBe(1);
    expect(page.requests.length).toBeLessThan(12);
    expect(t.app.store.session(id, pkgId)).toBeNull();

    await agree(page);
    await page.waitFor(() => page.button(EN.hpStart), 'the sound check');
    expect(page.text()).toContain(EN.hpStep3_3.replace('{n}', '6'));   // three tones: the package sets no options
    const s = t.app.store.session(id, pkgId)!;
    expect(s.consent_lang).toBe('en');
    expect(s.consent_sha).toBe(sha256(readFileSync(join(t.dataDir, 'consent_v1.html'), 'utf8')));
    expect(page.count('POST /api/consent')).toBe(2);
    expect(page.requests.indexOf('GET /api/plan')).toBeGreaterThan(page.requests.lastIndexOf('POST /api/consent'));
  });

  test('an iPhone plays the tones of the sound check in silent mode too', async () => {
    const browser = new Browser();
    browser.audioSession = {type: 'auto'};
    const page = new Page(t.base, browser).open();
    await signUp(page, person());
    await agree(page);
    (await page.waitFor(() => page.buttons().find((b) => b.textContent.includes(EN.playTest)), 'the test sound')).click();
    expect(browser.audioSession.type).toBe('playback');
  });

  test('a whole session: breaks in the middle of each block, a trial open for over 24 h, six questions, then nothing left', async () => {
    const code = codes[1];
    const id = await idOf(code);
    const browser = new Browser();
    const page = new Page(t.base, browser).open();
    await enterCode(page, code);
    await agree(page);
    await soundCheck(page, right(id, 0));
    const plan = await new Client(t.base, {Cookie: browser.cookieHeader()}).get('/api/plan');
    const n = ['practice', 'mos', 'smos', 'cmos'].reduce((s, b) => s + plan.data.session[b].length, 0);
    expect(n).toBe(N);
    // the rater leaves the first practice trial open for 25 hours before rating it
    const breaks = await rate(page, n, 4, (k) => { if (k === 0) page.clock += 25 * 36e5; });
    // MOS: 22 trials, the break after trial 11; SMOS: 26 trials, the break after trial 13; none in the practice
    expect(breaks).toEqual([3 + 11, 3 + 22 + 13]);
    expect(await background(page)).toBe(6);
    await page.waitFor(() => page.text().includes(EN.finishTitle), 'the end screen');
    await page.waitFor(() => t.app.store.session(id, pkgId)!.completed_at, 'the finish on the server');

    const answers = t.app.store.answers(id, pkgId);
    expect(answers.length).toBe(n);
    expect(answers.every((a) => a.lang === 'en')).toBe(true);
    const first = answers.find((a) => a.block === 'practice' && a.pos === 0)!;
    expect(first.t_ms).toBe(864e5);
    expect(first.rt_ms).toBe(864e5);
    expect(Object.keys(t.app.store.session(id, pkgId)!.background!)).toEqual(
      ['age', 'first_language', 'english', 'hearing', 'device', 'previous_test']);
    expect(page.requests.filter((x) => x === 'GET /api/state').length).toBe(2);   // at the start and after the consent
    expect(page.text()).not.toContain(EN.resynced);

    // the sign-in cookie is gone, and so is the local copy (the language choice stays)
    await page.waitFor(() => !browser.cookies.has('mos_sid'), 'the cookie to be cleared');
    await page.waitFor(() => ![...browser.storage.map.keys()].some((k) => k.startsWith(`mos:${id}:`)),
                       'the local copy to be cleared');
    expect([...browser.storage.map.keys()]).toEqual(['mos:lang']);
    // the next person at this computer starts at the code screen
    const next = new Page(t.base, browser).open();
    await next.waitFor(() => next.text().includes(EN.codeTitle), 'the code screen');
    expect(next.text()).not.toContain(code);
  });

  test('"Use another code" leaves nothing of the rater in the browser, unless answers still wait to be sent', async () => {
    const code = codes[5];
    const id = await idOf(code);
    const browser = new Browser();
    const page = new Page(t.base, browser).open();
    // the Continue button needs the 12 characters of a code
    const input = await page.waitFor(() => page.all('INPUT').find((e) => e.type === 'text'), 'the code field');
    for (const [typed, off] of [[code.slice(0, 11), true], [code, false], [' ' + code.slice(0, 11) + ' ', true]] as const) {
      input.value = typed;
      input.dispatch('input');
      expect(page.button(EN.continue)!.disabled, typed).toBe(off);
    }
    await enterCode(page, code);
    await agree(page);
    await soundCheck(page, right(id, 0));
    await rate(page, 2);
    await page.waitFor(() => t.app.store.answers(id, pkgId).length === 2, 'two answers on the server');
    const mine = () => [...browser.storage.map.keys()].filter((k) => k.startsWith(`mos:${id}:`));
    expect(mine().length).toBe(1);
    await page.click(EN.logout);
    await page.waitFor(() => page.text().includes(EN.codeTitle), 'the code screen');
    expect(mine()).toEqual([]);
    expect([...browser.storage.map.keys()]).toEqual(['mos:lang']);

    // again, with the third answer refused by a failing server: it waits in the local copy, which stays
    await enterCode(page, code);
    await page.waitFor(() => page.buttons().some((b) => b.classList.contains('play')), 'the third trial');
    page.intercept = (method, path) => (method === 'POST' && path === '/api/answer'
      ? new Response('{}', {status: 503, headers: {'Content-Type': 'application/json'}}) : null);
    await rate(page, 1);
    await page.waitFor(() => page.text().includes(EN.pending), 'the pending notice');
    await page.click(EN.logout);
    await page.waitFor(() => page.text().includes(EN.codeTitle), 'the code screen');
    expect(mine().length).toBe(1);
    // the server is back: the code is entered again and the waiting answer is sent
    page.intercept = null;
    await enterCode(page, code);
    await page.waitFor(() => t.app.store.answers(id, pkgId).length === 3, 'the third answer on the server');
  });

  test('the language switch on a sound-check trial and on a rating trial keeps what was played and chosen', async () => {
    const code = codes[4];
    const id = await idOf(code);
    const browser = new Browser('en');
    const page = new Page(t.base, browser).open();
    await enterCode(page, code);
    await agree(page);
    // sound-check trial 0: after the tones, switch to Vietnamese and back; the tones need not (and cannot) play again
    await soundCheck(page, right(id, 0), (i) => {
      if (i !== 0) return;
      page.switchLanguage();
      expect(page.text()).toContain(VI.hpQuestion_3);
      const play = page.buttons().find((b) => b.classList.contains('play'))!;
      expect(play.disabled).toBe(true);
      expect(page.buttons().filter((b) => b.classList.contains('rate')).every((b) => !b.disabled)).toBe(true);
      page.switchLanguage();
    });
    // rating trial 5 (a MOS trial): played in English, then switched to Vietnamese; the rest is rated in Vietnamese
    await rate(page, N, 3, (k) => {
      if (k !== 5) return;
      page.switchLanguage();
      expect(page.text()).toContain(VI.q_mos);
      expect(page.text()).toContain(VI.playedBadge);
      expect(page.buttons().filter((b) => b.classList.contains('rate')).every((b) => !b.disabled)).toBe(true);
    });
    expect(await background(page)).toBe(6);
    await page.waitFor(() => page.text().includes(VI.finishTitle), 'the end screen in Vietnamese');
    await page.waitFor(() => t.app.store.session(id, pkgId)?.completed_at, 'the finish on the server');
    const answers = t.app.store.answers(id, pkgId).sort((x, y) => ['practice', 'mos', 'smos'].indexOf(x.block) -
                                                                   ['practice', 'mos', 'smos'].indexOf(y.block) || x.pos - y.pos);
    expect(answers.map((a) => a.lang)).toEqual([...Array(5).fill('en'), ...Array(N - 5).fill('vi')]);
    const fifth = answers[5];
    expect([fifth.block, fifth.pos, fifth.plays, fifth.rating]).toEqual(['mos', 2, 1, 3]);   // one play, not two
    expect(t.app.store.session(id, pkgId)!.headphone.attempts[0].correct).toBe(6);
    expect(browser.storage.getItem('mos:lang')).toBe('vi');
  });

  test('a finish whose answer was lost: the repeat gets 401, and the page still ends the session', async () => {
    const code = codes[3];
    const id = await idOf(code);
    const browser = new Browser();
    const page = new Page(t.base, browser).open();
    await enterCode(page, code);
    await agree(page);
    await soundCheck(page, wrong(id, 0));
    let lost = 0;
    page.intercept = (method, path) => (method === 'POST' && path === '/api/finish' && !lost++ ? 'lose' : null);
    await soundCheck(page, wrong(id, 1));
    await page.waitFor(() => page.count('POST /api/finish') === 2, 'the repeated finish');
    await page.waitFor(() => ![...browser.storage.map.keys()].some((k) => k.startsWith(`mos:${id}:`)),
                       'the local copy to be cleared');
    expect(t.app.store.session(id, pkgId)!.completed_at).not.toBeNull();
    expect(page.text()).toContain(EN.hpFailTitle);
    expect(page.text()).not.toContain(EN.expired);
    expect(page.text()).not.toContain(EN.pending);
    // the cookie the browser kept (it never saw the answer that cleared it) no longer signs in
    expect(browser.cookies.has('mos_sid')).toBe(true);
    expect((await new Client(t.base, {Cookie: browser.cookieHeader()}).get('/api/state')).data).toEqual({auth: false});
  });

  test('a server that keeps refusing a response makes the page stop after 3 resyncs, not loop', async () => {
    const code = codes[2];
    const id = await idOf(code);
    const page = new Page(t.base, new Browser()).open();
    await enterCode(page, code);
    await agree(page);
    await soundCheck(page, wrong(id, 0));
    page.intercept = (method, path) => (method === 'POST' && path === '/api/finish'
      ? new Response(JSON.stringify({error: {code: 'not_finished', message: 'the session is not finished'}}),
                     {status: 409, headers: {'Content-Type': 'application/json'}})
      : null);
    await soundCheck(page, wrong(id, 1));   // two failed attempts: the page sends finish, which is refused every time
    const msg = EN.syncFailed.replace('{contact}', 'lab@example.org');
    await page.waitFor(() => page.text().includes(msg), 'the stop message');
    const sent = page.requests.length;
    await new Promise((res) => setTimeout(res, 150));
    expect(page.requests.length).toBe(sent);
    expect(page.count('POST /api/finish')).toBe(4);   // the first try and 3 after a resync each
  });

  test('the error page of another server, while this one is away, is waited out: no rating is lost', async () => {
    const code = codes[6];
    const id = await idOf(code);
    const browser = new Browser();
    const page = new Page(t.base, browser).open();
    await enterCode(page, code);
    await agree(page);
    await soundCheck(page, right(id, 0));
    const stored = () => t.app.store.answers(id, pkgId).length;
    let n = 0;
    for (const [status, type, text] of [[404, 'text/html', '<html>Not found</html>'], [405, 'text/plain', ''],
                                        [401, 'text/html', 'Sign in'], [200, 'text/html', '<html>Welcome</html>'],
                                        [502, 'text/html', 'Bad gateway']] as const) {
      page.intercept = () => new Response(text, {status, headers: {'Content-Type': type}});
      await rate(page, 1);
      await page.waitFor(() => page.text().includes(EN.pending), `the pending notice after a ${status}`);
      expect(stored(), String(status)).toBe(n);
      page.intercept = null;
      await page.waitFor(() => stored() === n + 1, `the rating after a ${status}`);
      n++;
    }
    expect(page.text()).not.toContain(EN.resynced);
  });
});

describe('several raters in one browser', () => {
  const idNow = () => t.app.store.people().at(-1)!.rater_id;
  const enrol = async (page: Page) => {
    await signUp(page, person());
    const id = idNow();
    await agree(page);
    await soundCheck(page, right(id, 0));
    return id;
  };
  const counts = (id: string) => t.app.store.answerCounts(id, pkgId);

  test('the next person on the same page gets every instruction and break, and none of the answers given before', async () => {
    const page = new Page(t.base, new Browser()).open();
    const screens: string[][] = [];
    const ticked = () => page.all('INPUT').filter((e) => e.type === 'radio' && e.checked).map((e) => e.value);
    for (let k = 0; k < 2; k++) {
      await enrol(page);
      const seen: string[] = [];
      expect((await rate(page, N, 4, undefined, (text) => seen.push(text.replace(/code is [0-9A-Z ]{14}/, '')))).length).toBe(2);
      screens.push(seen);
      await page.waitFor(() => page.all('INPUT').some((e) => e.type === 'radio'), 'the background questions');
      expect(ticked()).toEqual([]);
      page.all('INPUT').find((e) => e.name === 'bg-hearing' && e.value === 'Yes')!.click();
      expect(ticked()).toEqual(['Yes']);
      await page.click(EN.logout);   // leaves without sending them
      await page.waitFor(() => page.text().includes(EN.startTitle), 'the start screen');
    }
    expect(screens[0].length).toBe(5);   // the practice, the two parts and the two breaks
    expect(screens[1]).toEqual(screens[0]);
  });

  test('a tab left open while someone else signs in asks for the code again; nothing is stored for the other rater', async () => {
    const browser = new Browser();
    const one = new Page(t.base, browser).open();
    const a = await enrol(one);
    await rate(one, 5);
    await one.waitFor(() => counts(a).mos === 2, 'the ratings of the first');
    const codeOfA = JSON.parse(browser.tab.getItem('mos:code')!).code;
    browser.tab.map.clear();   // the second tab has a storage of its own
    const two = new Page(t.base, browser).open();
    await two.click(EN.logout);
    const b = await enrol(two);
    await rate(two, 4);
    await two.waitFor(() => counts(b).mos === 1, 'the ratings of the second');

    await rate(one, 1, 2);
    await one.waitFor(() => one.text().includes(EN.expired), 'the question for the code');
    expect([counts(a), counts(b)]).toEqual([{practice: 3, mos: 2}, {practice: 3, mos: 1}]);
    // "Use another code" in the stale tab would have left the second rater signed in too
    expect((await new Client(t.base, {Cookie: browser.cookieHeader()}).get('/api/state')).data.results.rater_id).toBe(b);
    // with the code the waiting rating goes to the right rater, and the second tab is the one that has to ask
    await enterCode(one, codeOfA);
    await one.waitFor(() => counts(a).mos === 3, 'the waiting rating');
    await rate(two, 1, 1);
    await two.waitFor(() => two.text().includes(EN.expired), 'the question for the code in the second tab');
    expect(counts(b)).toEqual({practice: 3, mos: 1});
    expect(t.app.store.answers(b, pkgId).map((x) => x.rating)).toEqual([4, 4, 4, 4]);
  });

  test('a clip loaded ahead after the sign-in had ended does not spoil the trial after the code', async () => {
    const browser = new Browser();
    const page = new Page(t.base, browser).open();
    const id = await enrol(page);
    const code = JSON.parse(browser.tab.getItem('mos:code')!).code;
    await rate(page, 4);
    await page.waitFor(() => counts(id).mos === 1, 'the ratings');
    t.app.store.dropAuthOf(id);   // as after 24 hours
    await rate(page, 1);
    await page.waitFor(() => page.text().includes(EN.expired), 'the question for the code');
    for (const clip of page.clips) clip.error = {code: 4};   // the server refuses a clip to whoever is not signed in
    await enterCode(page, code);
    await page.waitFor(() => !page.text().includes(EN.codeTitle), 'the test to go on');
    const failed = EN.audioError.split('{contact}')[0];
    await rate(page, 3, 4, () => expect(page.text()).not.toContain(failed));
    await page.waitFor(() => counts(id).mos === 5, 'the ratings after the code');
  });

  test('a test whose end was not sent is not taken as ended because someone else signed in: the code sends it', async () => {
    const browser = new Browser();
    const one = new Page(t.base, browser).open(), two = new Page(t.base, browser).open();
    await signUp(one, person());
    const a = idNow(), codeOfA = JSON.parse(browser.tab.getItem('mos:code')!).code;
    await agree(one);
    await soundCheck(one, wrong(a, 0));
    one.intercept = (method, path) => (method === 'POST' && path === '/api/finish' ? new Response('', {status: 502}) : null);
    await soundCheck(one, wrong(a, 1));
    await one.waitFor(() => one.text().includes(EN.pending), 'the pending notice');
    await enrol(two);
    one.intercept = null;
    await one.waitFor(() => one.text().includes(EN.expired), 'the question for the code');
    expect(t.app.store.session(a, pkgId)!.completed_at).toBeNull();
    await enterCode(one, codeOfA);
    await one.waitFor(() => t.app.store.session(a, pkgId)!.completed_at, 'the end of the test on the server');
  });

  test('"Use another code" in a tab left open does not sign out the rater of the other tab', async () => {
    const browser = new Browser();
    const one = new Page(t.base, browser).open();
    await enrol(one);
    const two = new Page(t.base, browser).open();
    await two.click(EN.logout);
    const b = await enrol(two);
    await one.click(EN.logout);
    await one.waitFor(() => one.text().includes(EN.startTitle), 'the start screen');
    await rate(two, 1);
    await two.waitFor(() => counts(b).practice === 1, 'the rating of the second');
  });
});

describe('registering on the page', () => {
  const start = async (browser = new Browser(), query = '') => {
    const page = new Page(t.base, browser).open(query);
    await page.waitFor(() => page.text().includes(EN.startTitle) || page.text().includes(VI.startTitle), 'the start screen');
    return page;
  };
  const count = () => t.app.store.raters().length;
  const personOf = (email: string) => t.app.store.people().find((p) => p.email === email);
  const fields = (page: Page) => Object.fromEntries(['name', 'student_id', 'email'].map((k, i) => [
    k, page.all('INPUT').filter((e) => e.type === 'text' || e.type === 'email')[i]]));

  test('a first visit: information, details, a code to note, the whole test; the code is on every break screen', async () => {
    const browser = new Browser();
    const page = await start(browser);
    const before = count();
    for (const s of [EN.startText, EN.startWho, EN.registerText, EN.codeTitle, EN.lostCode.replace('{contact}', 'lab@example.org')]) {
      expect(page.text()).toContain(s);
    }
    await page.click(EN.register);
    await agree(page);
    await page.waitFor(() => page.text().includes(EN.detailsTitle), 'the details');
    expect(page.button(EN.getCode)!.disabled).toBe(true);
    const p = person();
    await fillDetails(page, {name: p.name, email: p.email});
    expect(page.button(EN.getCode)!.disabled).toBe(true);   // the student ID is still missing
    await fillDetails(page, {student_id: p.student_id});
    expect(page.button(EN.getCode)!.disabled).toBe(false);
    // nothing has left the browser so far, and it keeps nothing of the details
    expect(page.count('POST')).toBe(0);
    expect([...browser.storage.map.keys(), ...browser.tab.map.keys()]).toEqual(['mos:lang']);
    expect(count()).toBe(before);

    await page.click(EN.getCode);
    const code = await newCode(page);
    const id = await idOf(code);
    expect(personOf(p.email)).toMatchObject({rater_id: id, ...p});
    expect([page.count('POST /api/register'), page.count('POST')]).toEqual([1, 1]);
    expect(t.app.store.session(id, pkgId)).toMatchObject({consent_lang: 'en', route: 'open'});

    // the code in groups of four, which can be copied; the test goes on only once the rater has noted it
    const shown = code.replace(/(.{4})(?=.)/g, '$1 ');
    for (const s of [EN.newCodeTitle, shown, EN.newCodeText]) expect(page.text()).toContain(s);
    expect(page.button(EN.logout)).toBeNull();
    await page.click(EN.copyCode);
    await page.waitFor(() => page.text().includes(EN.copied), 'the copy');
    expect(browser.copied).toBe(shown);
    expect(page.button(EN.continue)!.disabled).toBe(true);
    expect(page.count('GET /api/plan')).toBe(0);
    // a reload before that shows the code again
    const again = new Page(t.base, browser).open();
    expect(await newCode(again)).toBe(code);
    again.switchLanguage();
    expect(again.text()).toContain(VI.newCodeText);
    again.switchLanguage();
    await agree(again);
    await soundCheck(again, right(id, 0));
    let seen = 0;
    const line = EN.yourCode.replace('{code}', shown);
    const breaks = await rate(again, N, 4, () => { if (again.text().includes(code.slice(0, 4))) seen++; }, (text) => {
      if (text.includes(EN.midBreakText) || text.includes(EN.smosIntro)) expect(text).toContain(line);
    });
    expect([breaks.length, seen]).toEqual([2, 0]);   // on the break screens, not on the trials
    await background(again);
    await again.waitFor(() => again.text().includes(EN.finishTitle), 'the end screen');
    await again.waitFor(() => !browser.tab.map.size, 'the code to leave the tab');
    expect([...browser.storage.map.keys()]).toEqual(['mos:lang']);
  });

  test('coming back with the code as it was written down, on another device', async () => {
    const page = await start();
    const code = await signUp(page, person());
    const id = await idOf(code);
    await agree(page);
    await soundCheck(page, right(id, 0));
    await rate(page, 2);
    await page.waitFor(() => t.app.store.answers(id, pkgId).length === 2, 'two answers on the server');
    for (const typed of [code.replace(/(.{4})(?=.)/g, '$1 ').toLowerCase(), code.replace(/(.{4})(?=.)/g, '$1-')]) {
      const other = await start();
      await enterCode(other, typed);
      await other.waitFor(() => other.text().includes(EN.welcomeBack.replace('{n}', '2').replace('{total}', String(N))), 'the welcome');
      expect(other.text()).not.toContain(code.slice(0, 4));   // the code is not shown again
    }
  });

  test('"Back" and the language switch keep what was typed; "I am not a student" needs no student ID', async () => {
    const page = await start();
    await page.click(EN.register);
    await agree(page);
    const p = person();
    await fillDetails(page, p);
    await page.click(EN.back);
    await page.waitFor(() => page.text().includes(EN.consentTitle), 'the information');
    expect(page.all('INPUT')[0].checked).toBe(true);   // agreed already
    page.switchLanguage();
    await page.waitFor(() => page.text().includes(VI.consentTitle), 'the information in Vietnamese');
    await page.click(VI.continue);
    await page.waitFor(() => page.text().includes(VI.detailsTitle), 'the details in Vietnamese');
    const values = () => Object.values(fields(page)).map((e) => e.value);
    expect(values()).toEqual([p.name, p.student_id, p.email]);
    const box = () => page.all('INPUT').find((e) => e.type === 'checkbox')!;
    box().click();
    expect(fields(page).student_id.disabled).toBe(true);
    page.switchLanguage();
    expect([box().checked, fields(page).student_id.disabled, ...values()]).toEqual([true, true, p.name, p.student_id, p.email]);
    await page.click(EN.getCode);
    await newCode(page);
    expect(personOf(p.email)!.student_id).toBeNull();
    // back to the start screen: the next person finds an empty form
    const next = await start();
    await next.click(EN.register);
    await agree(next);
    await next.click(EN.back);
    await next.waitFor(() => next.text().includes(EN.consentTitle), 'the information');
    await next.click(EN.back);
    await next.click(EN.register);
    const agreed = await next.waitFor(() => next.all('INPUT').find((e) => e.type === 'checkbox'), 'the information');
    expect(agreed.checked).toBe(false);
  });

  test('fields the server refuses are marked, in both languages, and can be corrected', async () => {
    const page = await start();
    await page.click(EN.register);
    await agree(page);
    const p = person();
    await fillDetails(page, {name: p.name, student_id: 'none', email: 'nobody'});
    await page.click(EN.getCode);
    await page.waitFor(() => page.text().includes(EN.bad_email), 'the messages');
    const marked = () => Object.entries(fields(page)).filter(([, e]) => e.getAttribute('aria-invalid') === 'true').map(([k]) => k);
    expect(marked()).toEqual(['student_id', 'email']);
    expect(page.text()).toContain(EN.bad_student_id);
    expect(page.text()).not.toContain(EN.bad_name);
    page.switchLanguage();
    expect(marked()).toEqual(['student_id', 'email']);
    expect(page.text()).toContain(VI.bad_student_id);
    page.switchLanguage();
    await fillDetails(page, {student_id: p.student_id, email: p.email});
    fields(page).email.dispatch('keydown', {key: 'Enter'});   // Enter sends the form
    await newCode(page);
    expect(personOf(p.email)).toMatchObject(p);
  });

  test('someone who has registered already is told what to do; nothing is stored twice', async () => {
    const p = person();
    await signUp(await start(), p);
    const before = count();
    const page = await start();
    await page.click(EN.register);
    await agree(page);
    await fillDetails(page, {...p, email: person().email});
    await page.click(EN.getCode);
    const msg = (s: Record<string, string>) => s.alreadyRegistered.replace('{contact}', 'lab@example.org');
    await page.waitFor(() => page.text().includes(msg(EN)), 'the message');
    page.switchLanguage();
    expect(page.text()).toContain(msg(VI));
    expect(count()).toBe(before);
  });

  test('a consent text changed meanwhile is shown again, and the details are kept', async () => {
    const page = await start();
    const before = count();
    await page.click(EN.register);
    await agree(page);
    const p = person();
    await fillDetails(page, p);
    expect((await t.admin.post('/api/admin/consent', {html: '<p>Bản 3 (vi)</p><hr><p>Version 3 (en)</p>'})).status).toBe(200);
    await page.click(EN.getCode);
    await page.waitFor(() => page.text().includes('Version 3 (en)'), 'the new text');
    expect(page.text()).toContain(EN.consentChanged);
    expect(page.all('INPUT')[0].checked).toBe(false);
    expect(count()).toBe(before);
    await agree(page);
    await page.waitFor(() => page.text().includes(EN.detailsTitle), 'the details');
    expect(fields(page).name.value).toBe(p.name);
    await page.click(EN.getCode);
    const id = await idOf(await newCode(page));
    expect(t.app.store.session(id, pkgId)!.consent_sha).toBe(sha256(readFileSync(join(t.dataDir, 'consent_v1.html'), 'utf8')));
  });

  test('registration closed while the form was open: nothing is stored, and the page stops offering it', async () => {
    const page = await start();
    const before = count();
    await page.click(EN.register);
    await agree(page);
    await fillDetails(page, person());
    await t.admin.post('/api/admin/settings', {open_registration: false});
    try {
      await page.click(EN.getCode);
      for (const x of [page, await start()]) {
        await x.waitFor(() => x.text().includes(EN.regClosed), 'the closed message');
        expect(x.button(EN.register)).toBeNull();
        expect(x.text()).toContain(EN.codeTitle);   // codes are still taken
      }
      expect(count()).toBe(before);
    } finally {
      await t.admin.post('/api/admin/settings', {open_registration: true});
    }
  });

  test('no connection: the form stays and the same click works later; without a clipboard the code is selected', async () => {
    const browser = new Browser();
    browser.mayCopy = false;
    const page = await start(browser);
    await page.click(EN.register);
    await agree(page);
    const p = person();
    await fillDetails(page, p);
    let down = true;
    page.intercept = (method, path) => {
      if (down && method === 'POST' && path === '/api/register') throw new TypeError('no connection');
      return null;
    };
    await page.click(EN.getCode);
    await page.waitFor(() => page.text().includes(EN.serverDown), 'the message');
    expect(personOf(p.email)).toBeUndefined();
    down = false;
    await page.click(EN.getCode);
    const code = await newCode(page);
    await page.click(EN.copyCode);
    await page.waitFor(() => page.selected, 'the selection');
    expect([page.selected.replace(/ /g, ''), browser.copied]).toEqual([code, null]);
    expect(page.text()).not.toContain(EN.copied);
  });

  // The answer to the registration gets lost on its way: the server has stored it, the browser has neither the code nor
  // the sign-in.
  const losing = async (page: Page, p: ReturnType<typeof person>) => {
    let lost = 0;
    page.intercept = (method, path) => (method === 'POST' && path === '/api/register' && !lost++ ? 'lose' : null);
    await page.click(EN.register);
    await agree(page);
    await fillDetails(page, p);
    await page.click(EN.getCode);
    await page.waitFor(() => page.text().includes(EN.serverDown), 'the message');
    expect(personOf(p.email)).toBeDefined();
    expect(page.browser.cookies.size).toBe(0);
  };

  test('an answer lost on its way: the same click again gives the code, and what was corrected meanwhile counts', async () => {
    const page = await start();
    const p = person(), fixed = person().email;
    await losing(page, p);
    const before = count();
    await fillDetails(page, {email: fixed});
    await page.click(EN.getCode);
    const code = await newCode(page);
    expect(count()).toBe(before);
    expect([personOf(p.email), personOf(fixed)]).toEqual([undefined, expect.objectContaining({...p, email: fixed})]);
    expect(await idOf(code)).toBe(personOf(fixed)!.rater_id);
    expect([...page.browser.tab.map.keys()]).toEqual(['mos:code']);   // the key of the form is gone
    await agree(page);
    await soundCheck(page, right(await idOf(code), 0));
  });

  test('the sign-in arrived but not the code: the start screen, not the sound check, and the same form gives the code', async () => {
    const browser = new Browser();
    const page = await start(browser);
    page.intercept = (method, path) => (path === '/api/register' ? 'lose the body' : null);
    const p = person();
    await page.click(EN.register);
    await agree(page);
    await fillDetails(page, p);
    await page.click(EN.getCode);
    await page.waitFor(() => page.text().includes(EN.serverDown), 'the message');
    const id = personOf(p.email)!.rater_id;
    expect((await new Client(t.base, {Cookie: browser.cookieHeader()}).get('/api/state')).data.results.rater_id).toBe(id);
    const code = await signUp(await start(browser), p);
    expect(await idOf(code)).toBe(id);
    // a sign-in with a code ends the form: the next visit goes on with the test
    browser.tab.setItem('mos:form', 'x'.repeat(32));
    browser.cookies.clear();
    browser.tab.removeItem('mos:code');
    const typed = await start(browser);
    await enterCode(typed, code);
    await typed.waitFor(() => typed.button(EN.hpStart), 'the sound check');
    const back = new Page(t.base, browser).open();
    await back.waitFor(() => back.button(EN.hpStart), 'the sound check');
  });

  test('an answer lost on its way, then a reload: registering again gives the code', async () => {
    const browser = new Browser();
    const p = person();
    await losing(await start(browser), p);
    const before = count();
    expect(JSON.stringify([...browser.tab.map.values(), ...browser.storage.map.values()])).not.toContain(p.name);
    const code = await signUp(await start(browser), p);
    expect(await idOf(code)).toBe(personOf(p.email)!.rater_id);
    expect(count()).toBe(before);
    // somebody else in the same tab gets a registration of their own
    const page = new Page(t.base, browser).open();
    expect(await newCode(page)).toBe(code);
    await agree(page);
    await page.click(EN.logout);
    await signUp(page, person());
    expect(count()).toBe(before + 1);
  });

  test('the tab closed before the code was noted: the link shows the code again, until it is noted', async () => {
    const browser = new Browser();
    const page = await start(browser);
    const code = await signUp(page, person());
    browser.tab.map.clear();
    const again = new Page(t.base, browser).open();
    expect(await newCode(again)).toBe(code);
    await agree(again);
    await again.waitFor(() => again.button(EN.hpStart), 'the sound check');
    expect([...browser.cookies.keys()]).toEqual(['mos_sid']);
    browser.tab.map.clear();
    const later = new Page(t.base, browser).open();
    await later.waitFor(() => later.button(EN.hpStart), 'the sound check');
    expect(later.text()).not.toContain(EN.newCodeTitle);
  });

  test('a code that was not noted is shown again after the sign-in has ended, unless it has been replaced', async () => {
    const browser = new Browser();
    const code = await signUp(await start(browser), person());
    const id = await idOf(code);
    t.app.store.dropAuthOf(id);   // as after 24 hours, on a phone whose browser is never closed
    expect(await newCode(new Page(t.base, browser).open())).toBe(code);
    await t.admin.post('/api/admin/raters/newcode', {rater_id: id});
    await start(browser);
    expect([browser.cookies.has('mos_code'), browser.tab.map.size]).toEqual([false, 0]);
  });

  test('the code screen left open until the sign-in has ended: the page asks for the code just noted', async () => {
    for (const end of ['24 hours later', '"Use another code" in another tab']) {
      const browser = new Browser();
      const page = await start(browser);
      const code = await signUp(page, person());
      if (end === '24 hours later') t.app.store.dropAuthOf(await idOf(code));
      else {
        const other = new Page(t.base, Object.assign(new Browser(), {storage: browser.storage, cookies: browser.cookies})).open();
        await other.click(EN.logout);
        await other.waitFor(() => other.text().includes(EN.startTitle), 'the start screen');
      }
      await agree(page);
      await page.waitFor(() => page.text().includes(EN.expired), 'the question for the code: ' + end);
      await enterCode(page, code);
      await page.waitFor(() => page.button(EN.hpStart), 'the sound check');
    }
  });

  test('the next person at the same computer learns that the code is not theirs, and registers', async () => {
    const browser = new Browser();
    const first = await start(browser);
    const code = await signUp(first, person());
    expect(first.text()).not.toContain(EN.codeNotYours);
    browser.tab.map.clear();   // the tab was closed before the code was noted
    const page = new Page(t.base, browser).open();
    expect(await newCode(page)).toBe(code);
    expect(page.text()).toContain(EN.codeNotYours);
    await page.click(EN.logout);
    await page.waitFor(() => page.text().includes(EN.startTitle), 'the start screen');
    expect(browser.cookies.size).toBe(0);
    const p = person();
    const own = await signUp(page, p);
    expect(page.text()).not.toContain(EN.codeNotYours);
    expect([await idOf(own), await idOf(code)]).toEqual([personOf(p.email)!.rater_id, expect.not.stringMatching(personOf(p.email)!.rater_id)]);
  });

  test('a new code typed into the tab of the registration: the old one is not shown any more', async () => {
    for (const noted of [true, false]) {
      const browser = new Browser();
      const page = await start(browser);
      const old = await signUp(page, person());
      const id = await idOf(old);
      if (noted) await agree(page);
      const {code} = (await t.admin.post('/api/admin/raters/newcode', {rater_id: id})).data;
      const again = await start(browser);   // the sign-in has ended
      await enterCode(again, code);
      const seen: string[] = [];
      await soundCheck(again, right(id, 0), () => seen.push(again.text()));
      await rate(again, 3 + 12, 4, undefined, (text) => seen.push(text));
      expect(seen.length).toBeGreaterThan(6);
      for (const text of seen) for (const c of [old, code]) expect(text).not.toContain(c.slice(0, 4));
      expect([browser.tab.map.size, [...browser.cookies.keys()]]).toEqual([0, ['mos_sid']]);
    }
  });

  test('"Use another code" after registering leaves neither the code nor the details in the tab', async () => {
    const browser = new Browser();
    const page = await start(browser);
    await signUp(page, person());
    await agree(page);
    await page.waitFor(() => page.button(EN.hpStart), 'the sound check');
    expect([...browser.tab.map.keys()]).toEqual(['mos:code']);
    await page.click(EN.logout);
    await page.waitFor(() => page.text().includes(EN.startTitle), 'the start screen');
    expect(browser.tab.map.size).toBe(0);
    expect([...browser.storage.map.keys()]).toEqual(['mos:lang']);
  });

  test('?lang= sets the language of a link and leaves the address bar; an unknown one changes nothing', async () => {
    const browser = new Browser('vi');
    const page = await start(browser, '?lang=en');
    expect(page.text()).toContain(EN.startTitle);
    expect([page.address, browser.storage.getItem('mos:lang')]).toEqual(['/', 'en']);
    expect((await start(browser, '?lang=fr')).text()).toContain(EN.startTitle);
    expect((await start(browser, '?lang=vi')).text()).toContain(VI.startTitle);
  });
});

describe('the rater page with a sound check of two tones (config.headphone_check.options 2)', () => {
  test('two buttons per trial, the two-tone texts in both languages; the server scores the same trials', async () => {
    const dir = tempDir();
    makePackage(dir, {headphone: {trials: 6, pass: 6, attempts: 2, options: 2}});
    const t2 = await boot({dataDir: dir});
    try {
      const pkg2 = (await t2.admin.post('/api/admin/package/import', {})).data.package_id;
      const [code] = await setup(t2, 1);
      const id = (await t2.admin.post('/api/admin/raters/find', {code})).data.rater_id as string;
      const page = new Page(t2.base, new Browser('en')).open();
      await enterCode(page, code);
      await agree(page);
      await page.waitFor(() => page.button(EN.hpStart), 'the sound check');
      expect(page.text()).toContain(EN.hpStep3_2.replace('{n}', '6'));
      page.switchLanguage();
      expect(page.text()).toContain(VI.hpStep3_2.replace('{n}', '6'));
      page.switchLanguage();
      expect(page.text()).not.toMatch(/three/i);
      const right = hpAnswers(id, 0, false, 2);
      await soundCheck(page, (i) => right[i], (i) => {
        expect(page.text()).toContain(EN.hpQuestion_2);
        const labels = page.buttons().filter((b) => b.classList.contains('rate')).map((b) => b.textContent);
        expect(labels).toEqual(['1' + EN.tone1, '2' + EN.tone2]);
        if (i === 0) {
          page.switchLanguage();
          expect(page.text()).toContain(VI.hpQuestion_2);
          page.switchLanguage();
        }
      }, 2);
      await page.waitFor(() => page.text().includes(EN.hpPassed), 'the pass notice');
      await page.waitFor(() => t2.app.store.session(id, pkg2)?.headphone.passed, 'the pass on the server');
      const attempt = t2.app.store.session(id, pkg2)!.headphone.attempts[0];
      expect(attempt.correct).toBe(6);
      expect(attempt.trials.map((x) => x.order))
        .toEqual(C.headphoneTrials(6, C.rng(id + ':headphone:0'), 2).map((x: any) => x.order));
      expect(attempt.trials.every((x) => x.order.length === 2 && x.order[x.choice] === 'quiet')).toBe(true);
    } finally {
      await t2.stop();
    }
  });
});

// The server as it is hosted (ceai.uit.edu.vn/listening-test): under a path of a host name it shares, behind a proxy
// that gives the client address in X-Real-IP, with the admin page and its API for loopback host names only; the page
// under the path; and server/main.ts as a process with its environment.
import { afterAll, beforeAll, describe, expect, test } from 'bun:test';
import { rmSync } from 'node:fs';
import { join } from 'node:path';
import { createApp, fallbackError } from './app';
import { agree, Browser, EN, Page, rate, signUp, soundCheck } from './fake_page';
import { boot, Client, CONSENT, hpAnswers, makePackage, person, tempDir } from './test_util';

const PUBLIC = 'ceai.example.org';

describe('under a path of a shared host name', () => {
  let t: Awaited<ReturnType<typeof boot>>;
  let admin: Client;
  let site: string;

  beforeAll(async () => {
    const dir = tempDir();
    makePackage(dir);
    t = await boot({dataDir: dir, base: '/listening-test', hosts: [PUBLIC], clientIpHeader: 'x-real-ip', loginLimit: 3});
    site = t.base + '/listening-test';
    admin = new Client(site, t.admin.headers);
    expect((await admin.post('/api/admin/package/import', {})).status).toBe(200);
    expect((await admin.post('/api/admin/consent', {html: CONSENT})).status).toBe(200);
  });
  afterAll(() => t.stop());

  const at = (path: string, init: RequestInit = {}, host = PUBLIC) => fetch(t.base + path, {
    redirect: 'manual', ...init, headers: {...(init.headers as Record<string, string> ?? {}), Host: host}});

  test('the path without its slash leads to the page, with the query; nothing is served outside the path', async () => {
    for (const [from, to] of [['/listening-test', '/listening-test/'], ['/listening-test?lang=en', '/listening-test/?lang=en']]) {
      const r = await at(from);
      expect([r.status, r.headers.get('location')], from).toEqual([302, to]);
    }
    const page = await at('/listening-test/');
    expect([page.status, page.headers.get('content-type')]).toEqual([200, 'text/html; charset=utf-8']);
    // every file and address of the page is relative, so that it stays under the path
    for (const [, url] of (await page.text()).matchAll(/(?:src|href)="([^"]+)"/g)) {
      expect(url).toMatch(/^[a-z_0-9]+\.(css|js)\?v=/);
      expect((await at('/listening-test/' + url)).status, url).toBe(200);
    }
    for (const path of ['/', '/api/info', '/style.css', '/admin', '/listening-tests/', '/listening-test2', '/listening-test/nothing',
                        '/listening-test/../api/info', '/listening-test//api/info']) {
      expect((await at(path)).status, path).toBe(404);
    }
    expect((await at('/listening-test/', {}, 'other.example.org')).status).toBe(421);
  });

  test('the cookie belongs to the path, and https for the whole host name is not this site\'s decision', async () => {
    const {sha256} = (await admin.get('/api/consent')).data;
    const r = await at('/listening-test/api/register', {method: 'POST', body: JSON.stringify({lang: 'vi', sha256, ...person()}),
      headers: {'Content-Type': 'application/json', Origin: `https://${PUBLIC}`, 'X-Real-IP': '10.40.0.1'}});
    expect(r.status).toBe(200);
    expect(r.headers.get('set-cookie')).toMatch(/^mos_sid=[A-Za-z0-9_-]{43}; Path=\/listening-test\/; HttpOnly; SameSite=Strict; Secure$/);
    const out = await at('/listening-test/api/logout', {method: 'POST', body: '{}', headers: {'Content-Type': 'application/json'}});
    expect(out.headers.get('set-cookie')).toContain('Path=/listening-test/; HttpOnly; SameSite=Strict; Max-Age=0');
    for (const res of [r, out, await at('/listening-test/'), await at('/'), fallbackError(true)]) {
      expect(res.headers.get('strict-transport-security')).toBeNull();
      expect(res.headers.get('content-security-policy')).toContain("default-src 'self'");
    }
  });

  test('the admin page and its API do not exist at the public address, whatever the token', async () => {
    const paths = ['/admin', '/admin.js', '/api/admin/status', '/api/admin/raters', '/api/admin/people', '/api/admin/export/answers.csv'];
    for (const path of paths) {
      for (const headers of [{}, t.admin.headers]) {
        const r = await at('/listening-test' + path, {headers});
        expect([r.status, (await r.json()).error.code], path).toEqual([404, 'not_found']);
      }
      expect((await at('/listening-test' + path, {headers: t.admin.headers}, '127.0.0.1:8790')).status, path).toBe(200);
      expect((await at('/listening-test' + path, {headers: t.admin.headers}, 'localhost:8790')).status, path).toBe(200);
    }
    const post = await at('/listening-test/api/admin/codes', {method: 'POST', body: '{"n":1}',
                                                              headers: {...t.admin.headers, 'Content-Type': 'application/json'}});
    expect(post.status).toBe(404);
    expect((await at('/listening-test/api/admin/status', {}, '127.0.0.1')).status).toBe(401);   // the token is still needed there
  });

  test('the limits count the address the proxy gives; another header cannot change it', async () => {
    const wrong = (headers: Record<string, string>) => new Client(site, headers).post('/api/login', {code: 'ZZZZZZZZZZZZ'});
    for (let i = 0; i < 3; i++) {
      expect((await wrong({'X-Real-IP': '10.41.0.1', 'CF-Connecting-IP': `10.41.1.${i}`, 'X-Forwarded-For': `10.41.2.${i}`})).status).toBe(401);
    }
    expect((await wrong({'X-Real-IP': '10.41.0.1', 'CF-Connecting-IP': '10.41.1.9'})).status).toBe(429);
    expect((await wrong({'X-Real-IP': '10.41.0.2', 'CF-Connecting-IP': '10.41.1.0'})).status).toBe(401);
  });

  test('the page under the path: registration, the sound check and ratings, with clips that can be fetched', async () => {
    const browser = new Browser();
    const page = new Page(site, browser).open('?lang=en');
    expect(page.address).toBe('/listening-test/');
    await signUp(page, person());
    await agree(page);
    await page.waitFor(() => page.button(EN.hpStart), 'the sound check');
    const id = t.app.store.people().at(-1)!.rater_id;
    const right = hpAnswers(id, 0);
    await soundCheck(page, (i) => right[i]);
    await rate(page, 5);
    const pkg = (await admin.get('/api/admin/status')).data.package.id;
    await page.waitFor(() => t.app.store.answers(id, pkg).length === 5, 'five answers on the server');
    expect(page.played.length).toBe(5);
    for (const src of page.played) {
      const r = await fetch(new URL(src, site + '/'), {headers: {Cookie: browser.cookieHeader()}});
      expect([r.status, r.headers.get('content-type')], src).toEqual([200, 'audio/wav']);
    }
  });
});

test('a path that is none is refused at the start', () => {
  for (const base of ['listening-test', '/', '/listening-test/', '/a b', '/../x', '//x']) {
    const dir = tempDir();
    expect(() => createApp({dataDir: dir, base, log: () => {}, backup: false}), base).toThrow(/not a path like/);
    rmSync(dir, {recursive: true, force: true});
  }
});

describe('server/main.ts', () => {
  async function start(env: Record<string, string>) {
    const dir = tempDir();
    const probe = Bun.serve({hostname: '127.0.0.1', port: 0, fetch: () => new Response('')});
    const port = probe.port!;
    await probe.stop(true);
    const proc = Bun.spawn(['bun', join(import.meta.dir, 'main.ts')], {
      env: {PATH: process.env.PATH!, HOME: dir, MOS_DATA_DIR: dir, MOS_PORT: String(port), ...env}, stdout: 'pipe', stderr: 'pipe'});
    let out = '';
    for await (const chunk of proc.stdout) {
      out += new TextDecoder().decode(chunk);
      if (out.includes('listening test on')) break;
    }
    return {port, out, async stop() {
      const t0 = performance.now();
      proc.kill('SIGTERM');
      const code = await proc.exited;
      rmSync(dir, {recursive: true, force: true});
      return {code, ms: performance.now() - t0};
    }};
  }

  test('by default: 127.0.0.1, no path, loopback host names only', async () => {
    const s = await start({});
    try {
      expect(s.out).toContain(`listening test on http://127.0.0.1:${s.port}/ (data `);
      const url = `http://127.0.0.1:${s.port}/api/info`;
      expect((await fetch(url)).status).toBe(200);
      expect((await fetch(url, {headers: {Host: PUBLIC}})).status).toBe(421);
    } finally {
      expect((await s.stop()).code).toBe(0);
    }
  });

  test('as on the VM: every address, the public host name, the path; SIGTERM ends it soon, an idle connection open', async () => {
    const s = await start({MOS_HOST: '0.0.0.0', MOS_HOSTS: PUBLIC, MOS_BASE: '/listening-test', MOS_CLIENT_IP_HEADER: 'x-real-ip',
                           MOS_REGISTER_LIMIT: '200'});
    expect(s.out).toContain(`listening test on http://0.0.0.0:${s.port}/listening-test/ (data `);
    const at = (path: string, host: string) => fetch(`http://127.0.0.1:${s.port}${path}`, {headers: {Host: host}});
    expect((await at('/listening-test/api/info', PUBLIC)).status).toBe(200);
    expect((await at('/listening-test/api/info', '127.0.0.1')).status).toBe(200);
    expect((await at('/api/info', PUBLIC)).status).toBe(404);
    expect((await at('/listening-test/admin', PUBLIC)).status).toBe(404);
    const {code, ms} = await s.stop();
    expect(code).toBe(0);
    expect(ms).toBeLessThan(5000);
  });
});

/* The organiser page of the listening-test server, reached at the public address with a password: registration on or
   off, progress per half and per rater (by rater ID, without names), and a new code for the person with a given e-mail
   address. The sign-in is a cookie that scripts cannot read. Addresses are relative to the page, which may be served
   under a path. */
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  let open = false;     // registration, as last read
  let person = null;    // the e-mail address of the person on screen
  let busy = false;

  // One request at a time: no second click on the way, and no answer that comes after a newer one. A request without an
  // answer gives up after 20 s, so that the page does not stay blocked (a browser that cannot do this waits longer).
  const once = (f) => async (ev) => {
    ev.preventDefault();
    if (busy) return;
    busy = true;
    try { await f(); } finally { busy = false; }
  };

  async function call(method, path, body) {
    const opt = {method, signal: AbortSignal.timeout?.(20000)};
    if (body !== undefined) {
      opt.headers = {'Content-Type': 'application/json'};
      opt.body = JSON.stringify(body);
    }
    const res = await fetch('api/organiser/' + path, opt);
    let data = null;
    try { data = await res.json(); } catch (e) { /* not JSON */ }
    if (res.ok) return data;
    const err = new Error((data && data.error && data.error.message) || 'HTTP ' + res.status);
    err.status = res.status;
    err.wait = Number(res.headers.get('Retry-After')) || 0;
    throw err;
  }

  const minutes = (s) => Math.max(1, Math.ceil(s / 60));
  const reason = (e) => (e.status === 429 ? 'Too many attempts. Try again in ' + minutes(e.wait) + ' min.'
    : e.status ? e.message : 'No connection to the server. Try again.');

  function say(id, text, cls) {
    const m = $(id);
    m.className = cls || 'error';
    m.textContent = text;
    m.hidden = !text;
  }

  function fail(e) {
    if (e.status === 401) return signedOut('Your sign-in has ended. Please sign in again.');
    say('msg', reason(e));
  }

  function el(tag, text, cls) {
    const e = document.createElement(tag);
    if (text != null) e.textContent = String(text);
    if (cls) e.className = cls;
    return e;
  }

  // A column that holds numbers is set to the right, its heading too.
  function table(id, head, rows) {
    const num = head.map((h, i) => rows.some((r) => typeof r[i] === 'number'));
    const tr = (cells, tag) => {
      const r = el('tr', null, cells.off ? 'disabled' : '');
      cells.forEach((c, i) => r.append(el(tag, c, num[i] ? 'num' : '')));
      return r;
    };
    $(id).replaceChildren(tr(head, 'th'), ...rows.map((r) => tr(r, 'td')));
  }

  const local = (iso) => (iso ? new Date(iso).toLocaleString('en-GB', {dateStyle: 'medium', timeStyle: 'short'}) : '–');

  // ── the page ──────────────────────────────────────────────
  function draw(o) {
    open = o.registration;
    $('registration').textContent = (open ? o.accepting ? 'Open: anyone can register.' :
      'On, but the page takes no one: ' + (o.codes.left ? 'the test is not set up.' : 'every code has been issued.')
      : 'Closed: nobody new can register.') + ' ' + o.codes.issued + ' of at most ' + o.codes.max + ' registered.';
    $('switch').textContent = open ? 'Close registration' : 'Open registration';
    const {A, B} = o.halves;
    table('halves', ['', 'Group A', 'Group B'], [
      ['Registered', A.issued, B.issued], ['Sound check failed', A.headphone_failed, B.headphone_failed],
      ['Finished every rating', A.finished, B.finished]]);
    table('raters', ['rater', 'group', 'registered', 'sound check', 'answers', 'finished', 'minutes', 'last visit'],
          o.raters.map((r) => Object.assign([
            r.rater_id, r.half, local(r.registered), r.sound_check, r.answered + ' of ' + r.total, r.finished ? 'yes' : 'no',
            r.minutes === null ? '–' : r.minutes, local(r.last_seen)], {off: r.disabled})));
    $('updated').textContent = 'As of ' + new Date().toLocaleTimeString('en-GB') + '.';
  }

  async function load() {
    draw(await call('GET', 'overview'));
  }

  // '' takes the code of an earlier click away, which may be dead already.
  function showCode(code) {
    $('code').textContent = code.replace(/(.{4})(?=.)/g, '$1 ');
    $('code-hint').textContent = code && 'Shown only now: copy it into your reply to ' + person + '.';
    $('code').hidden = $('code-hint').hidden = !code;
  }

  function clearPerson() {
    person = null;
    $('person').hidden = true;
    $('found').textContent = '';
    showCode('');
    say('find-msg', '');
  }

  function signedOut(why) {
    clearPerson();
    $('email').value = '';
    $('raters').replaceChildren();
    $('halves').replaceChildren();
    $('main').hidden = $('signout').hidden = true;
    $('signin').hidden = false;
    say('signin-msg', why);
    $('password').focus();
  }

  function signedIn() {
    $('password').value = '';
    $('signin').hidden = true;
    $('main').hidden = $('signout').hidden = false;
    say('msg', '');
  }

  // ── events ────────────────────────────────────────────────
  $('signin').addEventListener('submit', once(async () => {
    try {
      await call('POST', 'login', {password: $('password').value});
      await load();
      signedIn();
    } catch (e) {
      say('signin-msg', e.status === 401 ? 'This password is not right.' : reason(e));
      $('password').select();
    }
  }));

  $('signout').addEventListener('click', once(async () => {
    try {
      await call('POST', 'logout', {});
      signedOut('');
    } catch (e) { fail(e); }
  }));

  $('refresh').addEventListener('click', once(() => load().then(() => say('msg', ''), fail)));

  $('switch').addEventListener('click', once(async () => {
    if (!window.confirm(open ? 'Close registration? Nobody new can register until it is opened again.'
      : 'Open registration to everyone?')) return;
    try {
      await call('POST', 'registration', {open: !open});
      await load();
      say('msg', 'Registration is now ' + (open ? 'open.' : 'closed.'), 'ok');
    } catch (e) { fail(e); }
  }));

  $('find').addEventListener('submit', once(async () => {
    clearPerson();
    const email = $('email').value.trim();
    try {
      const {ended} = await call('POST', 'find', {email});
      person = email;
      $('found').textContent = email + ' has registered. The test is ' + (ended ? 'over for this person: no code is needed.' : 'not finished.');
      $('give').hidden = ended;
      $('person').hidden = false;
    } catch (e) {
      if (e.status === 401) return fail(e);
      say('find-msg', e.status === 404 ? 'Nobody has registered with this address. It may have been mistyped then: the list of people on the admin page tells.'
        : reason(e));
    }
  }));

  $('newcode').addEventListener('click', once(async () => {
    say('find-msg', '');
    showCode('');
    try {
      showCode((await call('POST', 'newcode', {email: person})).code);
    } catch (e) {
      if (e.status === 401) return fail(e);
      say('find-msg', reason(e));
    }
  }));

  load().then(signedIn, (e) => signedOut(e.status === 401 ? '' : reason(e)));
})();

# MOS / SMOS listening test server

Web app for the MOS (naturalness, 5-point ACR, ITU-T P.800/P.808) and SMOS (similarity to the target speaker, 5 points)
listening test of MimiFlow-VC under `mvc/LISTENING_ADDENDUM_mvc_v1.md` (§5 scales and wording, §6 session, §7 raters,
§11 website and data handling). It reuses the journal's tested page (`benchmark/listening/page/`): `lt_core.js` is
copied with five changes (background question 6, the half given by the server, no item on two consecutive main trials,
the break inside a block, an optional sound check of two tones per trial), and `lt_app.js` is adapted so that trials
come from the server and every answer is stored there at once. Bun + bun:sqlite, no dependencies.

Since 15 Dec 2026 the test runs on the CEAI server at UIT, https://ceai.uit.edu.vn/listening-test/ (Hosting, below),
and anyone can register there with a name, a student ID and an e-mail address. Before, it ran on the author's Mac behind
a Cloudflare tunnel (mos.betaschool.edu.vn) with anonymous codes, as the addendum describes; the change is logged in
`mvc/DEVIATIONS_mvc_v1.md`.

The addendum must be frozen before any stimulus is built (`mvc/ANALYSIS_PLAN_mvc_v1.md` §6.4). This server only
collects answers; it never reads the condition key.

| Path | Role |
|---|---|
| `server/main.ts` | entry point (environment below), graceful shutdown on SIGINT/SIGTERM |
| `server/app.ts` | HTTP: rater API with the registration, organiser page, admin API, stimuli, static pages, the base path, the host check, security headers, rate limits, the code cap, start checks, daily backup, withdrawal |
| `server/core.ts` | LT_DATA checks and items, sessions and plans, the results file, codes and their HMAC, the check of the registration details, the address key of the limits (IPv6 by /64), browser family, CSV, sample audio |
| `server/db.ts` | SQLite schema and migrations (WAL, secure_delete), the list of people, deletions from the database, its log and its copies |
| `server/*.test.ts`, `server/test_util.ts`, `server/fake_page.ts` | `bun test`; `fake_page.ts` runs the rater page against the server in a minimal fake browser |
| `public/` | rater page (`index.html`, `i18n.js`, `lt_core.js`, `lt_app.js`, `style.css`), organiser page (`organiser.html`, `organiser.js`), admin page (`admin.html`, `admin.js`), the journal's `sample_lt_data.js`, node tests |
| `analyse_listening.py`, `get_export.sh` | the screening and the analysis of the answers (addendum §8-§9.5), in Python on the Mac, and the script that sends them the answers from the server (below) |
| `consent_template_v1.html` | the consent text with the placeholders [CONTACT_NAME], [CONTACT_EMAIL], [ETHICS_NOTE], [RETENTION_DATE]; the filled copy lives only in the data directory |

## Run

```
cd mvc/mos
bun run start                 # data in ~/mos_data, http://127.0.0.1:8790
MOS_SAMPLE=1 bun run start    # no package yet: the journal's sample data with synthetic tones, shown as TEST DATA
bun run dev                   # as MOS_SAMPLE=1, with the cookie allowed over plain http
bun run test                  # bun test ./server && node --test public/lt_core.test.js public/i18n.test.js
```

The tests of the builder and of the analysis script: `.venv-stats/bin/python -m pytest -q mvc/mos/tests` from the repository
root.
The server reads `public/` from disk at every request, so an edited page file is live at once; a change under `server/`
(or of `lt_core.js`, which the server also loads) takes effect only after a restart. `index.html` loads `style.css`,
`i18n.js`, `lt_core.js` and `lt_app.js` as `<file>?v=<first 10 hex digits of the file's sha256>`, so that browsers fetch a
changed file at once: after editing one of them, set its stamp (`shasum -a 256 public/lt_app.js | cut -c1-10`);
`server/stimuli.test.ts` fails until every stamp matches. The pages use relative addresses only, so that the site also
works under a path (`MOS_BASE`).

| Variable | Default | Meaning |
|---|---|---|
| `MOS_DATA_DIR` | `~/mos_data` | all runtime data (below); set to mode 700 at every start |
| `MOS_HOST`, `MOS_PORT` | `127.0.0.1`, `8790` | the address and port to listen on |
| `MOS_HOSTS` | none | host names served besides 127.0.0.1, localhost and [::1] (comma-separated, any port); a request with another `Host` gets 421. The admin page and its API answer 404 at these names, whatever the token; `/admin` there is the organiser page (below), if it has a password |
| `MOS_BASE` | none | the path the site is served under on a host name it shares, e.g. `/listening-test`; the cookie is limited to it, and no HSTS header is sent |
| `MOS_SAMPLE` | off | `1`: while no package is imported, serve the sample data (TEST DATA banner). Dropped at the next start without it |
| `MOS_COOKIE_SECURE` | on | `0` only for testing over plain http in Safari (Chrome and Firefox accept Secure cookies on 127.0.0.1) |
| `MOS_TRUST_PROXY` | on | take the client address of the limits from the header below; kept in memory only |
| `MOS_CLIENT_IP_HEADER` | `CF-Connecting-IP` | the proxy's header with the client address (Traefik: `X-Real-IP`) |
| `MOS_LOGIN_LIMIT` | `100` | failed logins per IPv4 address or IPv6 /64 per 10 minutes (successful ones do not count, so a lab or campus behind one address is fine); all logins of one address are capped at 10 times this. On the CEAI server 1000 |
| `MOS_REGISTER_LIMIT` | `30` | open registrations per 10 minutes from all clients together; one address gets half of them, and there every form sent counts, also a refused one. On the CEAI server 200 |

## Data directory (never in the repository)

```
$MOS_DATA_DIR/                      mode 700
  mos.sqlite (+ -wal, -shm)         raters (rater ID, HMAC of the code, route, half), people (name, student ID and
                                    e-mail by rater ID), rating sessions (from the consent on), answers, sign-ins,
                                    settings; no IP address and no access code
  admin_token                       admin bearer token, mode 600, created on the first start; read it from the file
  admin_password                    the organiser page's password (Organiser page, below); set to mode 600 at every start
  server_secret                     key of the code HMAC, mode 600, created on the first start; never printed or served
  consent_v1.html                   the filled consent_template_v1.html (Vietnamese and English), shown as it is
  package/lt_data.json              LT_DATA version 1 (or the journal builder's lt_data.js)
  package/stimuli/<sid>.flac        the clips (flac, wav, mp3, ogg, opus, m4a)
  private/                          key.json, items.json, cache/: written by build_stimuli.py; the server never opens it
  export/<package>_<time>/          results/listening_<rater ID>.json and answers.csv
  backup/mos-<YYYYMMDD>.sqlite      the daily copy of the database (mode 600), made at start and once a day
```

The server does not start while `package/` holds a file named `key*.json` (two levels deep), and the import refuses any
file with "key" in its name at the top of `package/`. Stimulus ids are 6-64 and trial and item ids 1-64 letters,
digits, `-` or `_`, starting with a letter or digit. Durations are rounded to 0.1 s at import.

## Admin steps

Open `/admin` on the machine itself (on the CEAI server through ssh, see Hosting) and sign in with the content of
`admin_token` (kept in this browser tab only). At the public address `/admin` is another page, with a password, that does
less: the organiser page, below.

1. Build the stimuli into `$MOS_DATA_DIR/package/` and the key into `$MOS_DATA_DIR/private/`. Press **Import package**.
   The import checks the data (ids, stimuli, attention values, duplicate tids, the items) and every audio file.
   Re-importing the same content changes nothing. Replacing a package that already has answers needs "replace": its
   answers stay in the database and remain exportable (`?package=<id>`). A builder `dry_run` package is shown to
   raters as TEST DATA.
2. Fill `consent_template_v1.html` (contact Quoc Nguyen, UIT, VNU-HCM, nvquoc@uit.edu.vn; the ethics note; the
   retention date), paste it and press **Save**, or write it to `$MOS_DATA_DIR/consent_v1.html`. A text that still
   holds a placeholder, a script, an event handler (also after "/" or a quote, as in `<svg/onload=...>`), a script URL
   (also behind character references, as in `java&#115;cript:`), a frame or a form is refused, also when written to
   the file by hand (the test then shows as not open). Inline styles are not applied. The sha256 of the text each
   rater agreed to is stored. If the text changes while a rater has it on screen, the rater is shown the new text and
   asked to agree again. Set the contact shown in the page footer.
3. **Create codes** (1-500, optional prefix such as `VC`, optional note): the invite route, not used since 15 Dec 2026
   (the consent text in use describes registration only). Codes are 12 Crockford base32 characters
   (60 bits), e.g. `VC-7K3M9QX2TA4B`. Each new code gets the next rater ID (R001, R002, ...) and a half (below). The
   codes are shown once: the server keeps only their HMAC. Copy them, send one code per rater by private message, and
   keep the list of who received which code outside the data directory and the repository.
4. **The code cap** (addendum §7.1): the server issues at most 40 codes in all by default, by both routes together. Every
   code ever issued counts, disabled and withdrawn ones included (test codes too); a new code for a lost one does not.
   The cap is a setting (0-10000; each change is logged). When it is reached, **Create codes** is refused (409
   `code_cap`) and the page offers no registration. The status shows the codes issued, the cap and the codes left.
5. **Open registration**: anyone can register on the start page. The rater reads the information, agrees, gives name,
   student ID (or ticks "I am not a student") and e-mail address, and gets a code, shown until the rater confirms
   having noted it. The consent, the details, the session and the sign-in are stored together, or nothing is. One
   person registers once: a second registration with the same e-mail address (whatever its case) or student ID
   (whatever its separators) is refused with the advice to use the code or write to the contact. If the answer to a
   registration is lost on its way, the rater sends the same form again (or, after a reload, fills it in again in the
   same tab) and gets a new code for the same rater ID, until the sound check begins and at most 5 times in 24 hours.
   Registrations are limited per 10 minutes, per address and from all clients together (`MOS_REGISTER_LIMIT`), and
   stop at the code cap; someone who fills the cap with made-up people is answered by deleting them and raising it.
   The setting is on by default, also in a fresh database; turn it off at the close, and delete `admin_password`
   (Organiser page, below). Each rater's route (`invite` or `open`) is stored and exported.
6. Watch **Raters**: rater ID, route, half, first use, consent (time and page language), browser, sound check,
   answered/total per block, finished (time of the last rating), completed, last seen; and per half the codes issued,
   consented, fully rated, completed and sound checks failed (disabled raters not counted). **Disable** ends a
   rater's sign-ins and blocks the code.
7. **Registered people**: press **Show the list** for the names, student IDs and e-mail addresses. They are in no export,
   no raters list, no status and no log line; use them only for the purposes the consent names.
   - Lost code: when the request comes from the registered e-mail address, press **New code** and send the code, shown
     once, to that address. The old code and every sign-in of the rater end; the answers stay.
   - Within 30 days after the collection closes (the consent promises it): turn open registration off, then press
     **Delete every name**. It empties the list in the database, its write-ahead log and every daily copy; raters, codes
     and answers stay. From then on a rater can be found by the code only.
8. **Withdrawal**: enter the code a rater sends, press **Find**, then **Delete**; or press **Delete** in the list of
   people for a request from the registered e-mail address. The rater, their details, every session, answer and sign-in
   are deleted from the database (the file is written anew without them, and the write-ahead log emptied at once),
   from the export folders (their results file and their rows of answers.csv) and from every daily copy in `backup/`
   (a copy that cannot be cleaned is deleted). The answer says how many export files and copies changed. If the file cannot
   be written anew (a full disk), the page says so; the log is emptied all the same, and the server tries again every hour
   and at every start. Copies of the database taken off the machine are not reached: delete the rater there by hand. The
   rater ID is not given out again.
9. **Export**: "Write export folder" writes one `listening_<rater ID>.json` per rater who consented, in the journal
   page's results format, plus `answers.csv` (one row per answer, opaque ids only). Optionally only completed sessions;
   a session counts as completed only after the background questions and the end screen, so untick "completed
   sessions only" for the final export (addendum §12 step 9).
   Only the screening and analysis script of addendum §9.5 opens an export (addendum §12; below): do not run
   `benchmark/listening_analysis.py` or any other analysis on it, and do not open the key.

## Organiser page

https://ceai.uit.edu.vn/listening-test/admin, for running the collection from any computer or phone. It asks for a
password, which stands in `admin_password` in the data directory: nobody has it from the repository, which is public.
Without that file, or with fewer than 8 characters in it, the page does not exist (404).

- It shows whether registration is open, the codes issued and the cap, per half the raters registered, finished and with a
  failed sound check, and per rater (by rater ID, without names) the progress, the minutes from the registration to the
  last rating, and the last visit.
- It closes and opens registration.
- Lost code: type the e-mail address the request came from. The page says whether somebody has registered with exactly this
  address and whether their test is over, nothing else about them, and gives a new code. The code signs in, so it opens the
  answers given so far and continues the test: send it to that address only. Once the test is over for a person (the six
  questions answered, the end after a failed sound check recorded, or disabled), it gives none. An address that is not
  found may have been mistyped at the registration: the list of people on the admin page tells.
- Everything else stays on the admin page: the list of people, the answers and exports, deletion, the consent text, the
  package, the cap. A page open to the internet must not open these: the consent text limits the use of the names, and the
  answers hold one about hearing.
- Limits, in memory only: 5 wrong passwords per address in 15 minutes and 30 from all addresses in an hour, then nobody
  can sign in for the rest of that time (who is signed in stays so); 60 look-ups in 24 hours, a new code counting as one.
  A sign-in ends after 12 hours and when the server starts again. Wrong passwords sent from several addresses can keep the
  page locked for as long as they go on: the admin page through ssh works all the same.
- The log (`sudo k3s kubectl -n ceai logs deploy/mos`) has a line for each sign-in, wrong password, look-up and new code
  (by rater ID) and for each change of the registration.
- At the close, delete `admin_password` and restart: the page is gone.

Set or change the password on the Mac (it asks for it; at least 8 characters, better a long one); `$CEAI_VM` is the
server's ssh login, see Hosting:
```
ssh -t "$CEAI_VM" 'read -rsp "New password: " p && printf %s "$p" | sudo install -o 1000 -g 1000 -m 600 /dev/stdin /var/lib/ceai-mos/admin_password && sudo k3s kubectl -n ceai rollout restart deploy/mos'
```

## Screening and analysis (addendum §7.1, §8-§9.5)

`analyse_listening.py` runs on the Mac, where the key and `items.json` are. The answers stay on the server, as the
information text says: `get_export.sh` makes an export of all sessions there, saves the raters list and the status in it
(`raters.json`, `status.json`, addendum §12 step 9) and sends it as a stream, and the script writes no copy of it on the Mac.
Then `get_export.sh` deletes the export from the server, also when a later step fails, unless it is called with `keep`. (If
the site makes the export but its answer is lost, the folder stays: after an error, look in `/var/lib/ceai-mos/export/`.)
Both run from the repository root, with `$CEAI_VM` exported (`export CEAI_VM=...`; Hosting, below).

**During the collection**, for the stopping rule:
```
mvc/mos/get_export.sh | .venv-stats/bin/python mvc/mos/analyse_listening.py screen --export -
```
It prints "kept" or "excluded" with the reasons for every rater who has answered every trial, then the kept raters per half.
It shows no rating, mean or difference, and before the close nobody computes or looks at one (addendum §12). If somebody
registers between the export and the raters list, it refuses: run it again.

**At the close** (addendum §7.1, §12 step 9), in this order:
1. Close registration on the organiser page, as soon as the stopping rule is met and at the latest on 31 Jan 2027 at 23:59,
   and log the time, rounded up to the minute. Who agreed before it may go on for three more days.
2. Three days later, take the site off the public address. The admin page and the export still work through ssh.
   ```
   ssh -t "$CEAI_VM" sudo k3s kubectl -n ceai delete ingress mos
   ```
3. Run the analysis, once, with the logged time of the close in place of `<time>`: Vietnam time, as 2027-01-20T18:05. If
   registration was switched off after 31 Jan, 23:59, give 2027-01-31T23:59, the last moment that counts. Without a time
   the command does not run.
   ```
   mvc/mos/get_export.sh keep | .venv-stats/bin/python mvc/mos/analyse_listening.py final --export - --closed <time>
   ```
   The script refuses an export made while registration was on or before the three days were over, a time after which
   somebody registered, and an earlier close without 10 kept raters in each half (codes deleted since are allowed for, and
   the report says so). It leaves out sessions that began after the close. The export stays on the server until the
   paper is published (addendum §11.1, §11.5). A run that was refused leaves its export too: delete that one
   (`ssh -t "$CEAI_VM" sudo rm -r /var/lib/ceai-mos/export/<name>`).
4. Delete the list of names within 30 days of the close (Admin steps, 7). Then stop the server:
   ```
   ssh -t "$CEAI_VM" sudo k3s kubectl -n ceai scale deploy/mos --replicas=0
   ```

The analysis writes four files and overwrites none:
- `mvc/LISTENING_RESULTS_mvc_v1.md` and `.json`, with the sha256 of the inputs, for the repository. They hold counts and means
  over raters, with 2 decimals (p: 4): more of them would give back the ratings of a rater who withdraws after the analysis,
  next to the published ratings of the others. The two sensitivity analyses that use the six answers give decisions only: next to the published ratings, their
  numbers would show who gave which answer. The results files have one checksum together
  (`shasum -a 256 results/* | shasum -a 256` in the export).
- `~/mos_data/LISTENING_RATINGS_mvc_v1.csv`, the ratings for the publication, by rater ID: only of raters who passed the sound
  check and answered every trial, and nothing else about them.
- `~/mos_data/LISTENING_RATINGS_mvc_v1_listeners.md`: session length, plays per trial and the answers to the questions about the
  rater as counts over at least 10 kept raters, without the question about hearing.

Keep the two files in `~/mos_data` out of the repository until the paper is published: a rater can withdraw until then, and a
pushed file cannot be taken back. Two versions of the counts would also show the answers of the rater who withdrew.

**A withdrawal after the analysis:** start the server again if it is stopped (`--replicas=1`; the public address stays off),
delete the rater (Admin steps, 8), delete the two files in `~/mos_data` and every export on the server
(`/var/lib/ceai-mos/export/`; a `raters.json` in it still lists the rater), and run step 3 again with
`--out mvc/LISTENING_RESULTS_mvc_v1_r1`. The paper reports both versions of the results (addendum §11.5).

## Halves (addendum §6.2, §7.1)

The half is set when a code is issued or a rater registers, and stored with the rater: it is never derived from the
code or the rater ID, and a rater keeps it in every package. Each new code goes to the half with fewer consented raters
who can still complete in the current package (disabled raters and raters who failed the sound check not counted),
counting the codes of the same request as if they had consented; on a tie, to the half with fewer codes issued (not
disabled); then to A. It is decided by these counts only, never by a rating.

## Trial order (addendum §6.1)

Per rater and block, the main trials (gold and `gold_src` included; the page and the server never see the kinds) are
shuffled with mulberry32 seeded by FNV-1a of `<rater ID>:<block>`, drawing again from the same stream until no item is
on two consecutive trials (a uniform draw among such orders; a repair moves trials only if 10,000 draws fail). The
attention trials then go into the gaps: never in the first 3 positions, never next to each other. The item of a main
MOS or SMOS trial is its opaque `item` field when the builder gives one; otherwise the SMOS trial's `ref` (the clips of
one item share one reference) and, for MOS, the reference of the SMOS trial that plays the same clip. The import
refuses a main trial whose item cannot be found and an item with more than half of a block's main trials in a half.
Item ids never reach the browser.

## What raters do (addendum §6.1)

1. Open https://ceai.uit.edu.vn/listening-test/ with headphones in a quiet place, on a computer or a phone. The page is
   in Vietnamese, with an English switch on every screen (a trial keeps its plays and rating when the language changes);
   `?lang=en` in a link opens it in English.
2. First visit: press **Đăng ký tham gia** (Register), read the information and tick "Tôi đồng ý" (I agree), then give name,
   student ID and e-mail address. Nothing leaves the browser before "Nhận mã tham gia" (Get my code). The page shows the
   code in three groups of four characters, asks the rater to write it down, and goes on once the rater confirms it. Until
   then the code is shown whenever the page is opened again in that browser, also after the sign-in has ended, with a word
   to somebody else at the same computer, who leaves it with "Use another code" and registers; later the break screens
   show it in the tab of the registration. If registration is closed, the page says so.
3. Later visits: enter the code (capitals, spaces and hyphens between the groups make no difference).
4. Sound check (Woods et al., 2017), as the package's `config.headphone_check` {trials, pass, attempts, options} sets
   it (builder default: 6 trials, pass at 5, 2 attempts, three tones). With `options` 3 (the default) each trial plays
   a normal, a quiet (6 dB down) and an antiphase tone (right channel inverted) and the rater picks the quietest; with
   `options` 2 it plays only the quiet and the antiphase tone, in an order seeded by the rater ID, and the rater picks
   the quieter (over loudspeakers the antiphase tone partly cancels and seems quieter). The server recomputes the
   tones and scores each choice itself. Failing every attempt ends the session. An iPhone in silent mode plays the
   tones too (`navigator.audioSession`, Safari), as it plays the clips.
5. MOS: instructions, 3 practice trials, then the MOS trials with a break screen after half of them; a break; SMOS:
   instructions, then the SMOS trials with a break screen after half of them. Each clip must play to the end before
   the rating buttons work (if the package sets `require_full_play`; the server then also refuses a rating with an
   unplayed clip). Attention trials say which rating to choose.
6. Six background questions (each with "Prefer not to say"), then the thanks.

Every answer is sent at once with the page language. If the network fails, or a proxy answers because the server is
away, answers wait in the browser and are sent again. A rater can close the page and continue later on any device with the same code: the test resumes at the first
unanswered trial (the same trials, in the same order). The sign-in lasts until the browser is closed (at most 24 hours).
"Use another code" signs out and removes the page's local copy of the rater's answers, unless some still wait to be
sent (they are sent once the code is entered again). At the end the sign-in ends on every device and the page removes
its local copy and the code, so the next person at a shared computer finds the start page. A browser holds one sign-in: if
someone else signs in in another tab, a tab left open asks for the code again, and what it holds is never stored for the
other rater. If the page and the server keep disagreeing (more than 3 reloads of the server state in 30 s), the page stops
and asks the rater to reload.

## What is stored (addendum §11.3)

Per rater: the HMAC of the code, the rater ID, the half, the route, the time of issue and of first and last use. Per
registered person: name, student ID (or none) and e-mail address, in a table of their own (`people`) tied to the rest by
the rater ID only, until they are deleted after the close. From the consent on: the time of the consent, its page
language and the sha256 of the text; the browser family and major version (e.g. "Chrome 130"); the sound-check trials and
result; every answer (trial id, stimulus ids, rating, plays per clip, seconds played, response time, time of answer, page
language); the time of the last rating and of the end; the six background answers. Not stored: IP address, the user-agent
string, location, the code itself. Two hashes are kept for up to 24 hours: of the sign-in's token, and of a random value
sent with the registration form, by which the same form is known again. The limits keep the client address (an IPv4
address, or the /64 of an IPv6 address) in memory only, for their time window. The server keeps no access log; it logs
errors with the method and path only (paths never hold a code), changes of the code cap, new codes and withdrawals by
rater ID, and on the organiser page the sign-ins, wrong passwords (neither the password nor the address), look-ups and new
codes by rater ID, and the closing and opening of registration. In the browser, the tab keeps a new code (sessionStorage)
until the end of the test, "Use another code" or a sign-in with a code, and until the rater confirms having noted it a
cookie of the browser session keeps it too (`mos_code`); the answers on their way are kept as described above, the form's
random value until the code has arrived, and the details are not kept.

The results file is the journal page's (version 1), keyed by the rater ID, with: `route`, `completed` (the end),
`consent` (`at`, `lang`, `sha256`), `lang` in every response; `started` is the time of the consent, and `user_agent`
holds the browser family. `answers.csv` columns: `package_id, rater_id, route, parity, half, block, pos, tid, stim, ref,
a, b, rating, attention, lang, plays, plays_ref, plays_stim, plays_a, plays_b, played_s, rt_ms, t_ms, t`.

## API (JSON, errors as `{"error": {"code", "message"}}`)

Every request whose `Host` is not one of `MOS_HOSTS` or a loopback address gets 421 `bad_host`. With `MOS_BASE`, every path
below comes after it, the bare base leads to the page (302), and anything else is 404.

Rater (session cookie `mos_sid`: 32 random bytes, HttpOnly, Secure, SameSite=Strict, no Max-Age; the sign-in expires on
the server after 24 h; the page sends the rater ID it shows as `X-Rater`, and if the cookie signs in another rater, the
request gets 401 `other_rater`, the state `{auth: false}`, and a logout does nothing): `GET /api/info` (`open_registration` is false when registration is off or the cap is reached);
`GET /api/consent` → `{html, sha256}`; `POST /api/login {code}`; `POST /api/register {lang, sha256, name, student_id,
email, key?}` (open registration with the consent to the text with that sha256; `student_id` null: not a student; signs in,
and is the only answer to a rater that holds a code; `key`, 16-64 characters, the form's random value: the same key again
within 24 h and before the sound check replaces the details, the consent and the code of the same rater, 5 times, and is
refused with 409 `already_registered` after that, whatever the form holds; 400 `bad_details` with the refused fields in
`details`, 403 `closed` when it is off or at the cap, 409 `already_registered` or `consent_changed`);
`POST /api/logout {}`; `GET /api/state` (the
results so far; before the consent an empty skeleton with the rater's half); `POST /api/consent {lang, sha256}` (starts
the rating session; 409 `consent_changed` when the text has changed); `GET /api/plan` (the rater's trials and stimuli,
opaque ids only; after the consent); `POST /api/headphone {attempt, trial, choice}` (choice 0 to `options` − 1);
`POST /api/answer {tid, block, value, lang, plays, played_s, rt_ms, t_ms}` (400 `not_played` when the package asks
for full plays and a clip has 0 plays); `POST /api/background {age, first_language, english, hearing, device,
previous_test}`; `POST /api/finish {}`
(records the end, ends every sign-in of the rater and clears the cookie).
Everything after the login needs the consent (409 `consent_required`). Answers are taken only for the rater's next
trial; a repeat of an answered trial returns 200 with `duplicate: true` and keeps the first answer. `rt_ms` and `t_ms`
are non-negative integers, stored capped at 24 h. Bodies are limited to 16 KB, also when sent chunked. Login and
registration answer 429 with `Retry-After` (seconds left) over the limits. Codes travel in POST bodies, in the answer to
the registration and, until the rater has noted the code, in the cookie `mos_code`, which the server does not read; never
in an address.
Stimuli: `GET /s/<sid>.<ext>` (signed in, after the consent, only that rater's clips, Range requests, `private` long
cache).
Organiser page (404 without a password; cookie `mos_org`: 32 random bytes, HttpOnly, Secure, SameSite=Strict, for
`/api/organiser/` only): `POST /api/organiser/login {password}` (401 `wrong_password`, 429), `POST /api/organiser/logout {}`,
`GET /api/organiser/overview` → `{registration, accepting, codes, halves, raters}`, `POST /api/organiser/registration {open}`,
`POST /api/organiser/find {email}` → `{ended}`, `POST /api/organiser/newcode {email}` → `{code}` (409 `ended`); both 404 when
nobody registered with this address.
Admin (loopback host names only, `Authorization: Bearer <admin_token>`): `GET /api/admin/status` (with `codes: {issued, max, left}`),
`GET /api/admin/raters[?package=]` (with `halves`), `POST /api/admin/codes {n, prefix?, note?}` →
`{codes: [{code, rater_id, half}]}` (409 `code_cap` when `n` is over the codes left),
`POST /api/admin/raters/disable {rater_id, disabled}`, `POST /api/admin/raters/find {code}`,
`POST /api/admin/raters/delete {rater_id} | {code}` → `{rater_id, export_files, backup_files, wal_cleared}`,
`POST /api/admin/raters/newcode {rater_id}` → `{rater_id, code}`, `GET /api/admin/people` →
`{people: [{rater_id, name, student_id, email, registered_at}]}`, `POST /api/admin/people/clear {confirm: true}` →
`{deleted, backup_files, wal_cleared}` (409 `registration_open` while registration is on),
`POST /api/admin/package/import {force?}`, `GET|POST /api/admin/consent {html}`,
`POST /api/admin/settings {open_registration?, contact?, max_codes?}`, `POST /api/admin/export {completed_only?, package?}`,
`GET /api/admin/export/rater?rater=R001[&package=]`, `GET /api/admin/export/answers.csv[?completed_only=1][&package=]`.

## Upgrading from the first version of this server

The first version kept its codes in plain text, with 10 characters (50 bits). Version 2 accepts only 12-character
codes and does not carry the first version's raters over: on a first-version database that holds any code the server
does not start and says why, leaving the file as it was. Stop the server, move `mos.sqlite`, `mos.sqlite-wal` and
`mos.sqlite-shm` out of the data directory (or delete them), and start again: an empty database is created, rater IDs
start at R001 and no old code counts against the cap. A first-version database without codes is converted and keeps
its packages and settings. Also: delete the export folders and database copies the first version made (they name
raters by code); save the filled template as `consent_v1.html` (`consent_vi.html` and `consent_en.html` are no longer
read); and import the package again (a package imported by the first version has no item ids).

## Hosting

The test runs in k3s on the CEAI server, namespace `ceai`, next to the CEAI website: Deployment, Service and Ingress
`mos` in `ceai_web/k8s/mos.yaml`, installed from the Mac with `STEPS=mos ceai_web/k8s/install_vm.sh`. `$CEAI_VM` in the
commands here is the server's ssh login (`user@address`), which this public repository leaves out: the default of `VM` in
that script.

- UIT's front server ends TLS and passes ceai.uit.edu.vn on; Traefik sends `/listening-test` to this server. The code is
  in `/opt/mos` (root-owned, mounted read-only), the data directory is `/var/lib/ceai-mos` (uid 1000, mode 700; `/data`
  in the container). One replica: one process owns the database.
- The installer copies the code and, when it is given `MOS_PACKAGE`, the package. It never copies `private/` (the key,
  `items.json`), which stays on the Mac. The admin token and the server secret are created on the server; the organiser
  page's password is written there by hand (above).
- After a change of the code: run the tests, then the installer. Raters notice a few seconds without the server; answers
  given meanwhile wait in the browser.
- Admin page: run on the Mac, and open http://127.0.0.1:8795/listening-test/admin while it runs:
  ```
  ssh -t -L 8795:127.0.0.1:8790 "$CEAI_VM" sudo k3s kubectl -n ceai port-forward deploy/mos 8790:8790
  ```
  The token: `ssh "$CEAI_VM" sudo cat /var/lib/ceai-mos/admin_token`.
- The daily copies are in `/var/lib/ceai-mos/backup/`, on the same disk. They hold the registered people until **Delete
  every name** cleans them; a copy taken elsewhere must be deleted by hand.
- Test on a separate data directory: every code issued on the live database counts against the cap.

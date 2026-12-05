# W4H mail relay (Google Apps Script)

The free relay that pilot installs send mail through (ADR-031 §7). It runs as a web app bound to a Google Sheet in the W4H Gmail account. The Sheet holds the testers, the allowed recipients and the log. Day-to-day operation (issuing and revoking tokens, the Sheet tabs, quotas, reading the Log) and building a **new** relay from scratch: `w4h-docs/dev/pilot-mail-relay-runbook.md`. This page is for the **existing** live relay: it binds clasp to it and ships changes to it. There is one relay Sheet and one deployment. Changes are tested with `npm test`, and may be tried on a throwaway Sheet first (*Try a change on a scratch Sheet*), never on a copy of the relay Sheet, which would accept the testers' live tokens.

The code lives here, next to the API's relay client (`lib/mailer.js`), so one `npm test` covers both sides of the contract:

| File | What it is |
|---|---|
| `Code.gs`, `appsscript.json` | The script and its manifest: the only files clasp pushes (`.claspignore`) |
| `code.test.mjs` | Code.gs against mocked Google services: tokens, recipients, attachments, the tester's daily limit and Gmail's quota, the Log's columns and outcomes, internal errors (500), the manifest, and what happens when the Log, the daily count or the lock fails |
| `contract.test.mjs` | `lib/mailer.js` posting to Code.gs through a fetch stub, and through a local HTTP server that answers like Apps Script (302, then GET): URL, token, attachments, html and reply_to, refusals, a busy relay, a missing Log tab, and answers that are not a sent message |
| `gas-mock.mjs` | The mocks both tests use |

The container relay in `w4h-docker/mail-relay/` takes the same request and answers `{ok:true, message_id}` on success. It answers with real HTTP statuses and `{error}`, sends no `warning`, logs to stdout instead of a Sheet, and keeps the first 5 attachments instead of refusing more.

## How a message travels

1. The API (`lib/mailer.js`) posts JSON once to the kit's `W4H_MAIL_RELAY_URL` (the `/exec` address) with the tester's token and never tries again. Google runs the script, then answers 302; the API follows it with a GET and reads the answer. Without an answer: after 30 s the error says the message may still arrive (504). A DNS failure, or a refused or unreachable host before the 302 (`ENOTFOUND`, `EAI_AGAIN`, `ECONNREFUSED`, `ENETUNREACH`, `EHOSTUNREACH`), says the relay could not be reached (502). Any other failure says the message may still arrive (502), because the script may already have sent: a broken connection, any failure or error page after the 302, and also a connect timeout or TLS error, though nothing was sent then.
2. `Code.gs` checks the token against **Testers** (401 `unauthorized`), then the recipients and the message (400, 403 or 413; more than 5 attachments or bad base64 is a 400), waits up to 10 s for the script lock (503 `busy`), and checks the tester's `daily_limit` (429 `rate_limited`) and Gmail's quota (429 `gmail_quota`). It sends as the W4H account (502 `send_error`, with Gmail's reason), adds the recipients to the daily count (Script Property `usage:<yyyy-mm-dd>:<tester id>`, UTC day), then adds one **Log** row.
3. The Log has 6 columns: `time`, `tester_id`, `outcome`, `recipients`, `domains`, `attachments`. Never subjects, bodies or addresses. For `unauthorized` and `error` rows, `tester_id` is the id the token names (unchecked). Outcomes: `sent`, `unauthorized`, `rejected_400`, `rejected_403`, `rejected_413`, `busy`, `rate_limited`, `gmail_quota`, `send_error`, `error`. Bad JSON leaves a `rejected_400` row. An internal error answers 500 with its message and leaves an `error` row; its stack is in **Executions**. A missing **Testers** or **Allowed** tab is one: `The relay hit an internal error: the relay Sheet has no Testers tab`.
4. The answer is `{ok:true, message_id:null[, warning]}` or `{ok:false, status, error[, warning]}`. If the Log row or the daily count cannot be written after a send, the mail went out and the tester sees it as sent. The relay puts the problem in its answer's `warning`, which the API writes to its log. A missing Log tab gives the warning `the relay Sheet has no Log tab`.
5. Every request also leaves one line in **Executions**, even without a Log tab: `W4H relay: {"tester_id":…,"outcome":…,"recipients":…,"domains":…,"attachments":…}`, plus `status`, `error` and `warning` when present. A clean send is Info; anything else is Error. Google shows this text only for runs it keeps logs for: with the script's default Cloud project, the testers' calls (anonymous web app runs) show in **Executions** with no log, so the **Log** tab is what the team can always read. A standard Cloud project would make these lines readable in Cloud Logging (`clasp tail-logs`); every user who authorized the script must then re-authorize, and it cannot be switched back.

## The relay address must never change

Every tester's kit `.env` holds `W4H_MAIL_RELAY_URL`, the web app address ending in `/exec`. All mail from their install goes through it: invites, sign-in codes, Report an issue and usage logs.

That address belongs to one **deployment**. The long `AKfyc…` part of the URL is the deployment's ID.

- **Never create a deployment** of the live script: no `clasp create-deployment`, no `clasp deploy`, no **Deploy → New deployment**. A new deployment adds a second address. The kits keep calling the old deployment, which stays on the version it had, so their email keeps working but never gets your change.
- **Never remove a deployment.** `clasp delete-deployment` (alias `clasp undeploy`, also with `--all`) and **Deploy → Manage deployments → Archive** end the address. A bare `clasp undeploy` with no ID removes the script's only deployment without asking, and that is the live one. Deleting the Sheet or its script also ends the address. Cleaning up "duplicate" deployments is how the address dies: every kit already sent out then loses its email until it gets a new `.env`.
- **Never run `clasp deploy` at all.** In clasp 3 it is an alias of `create-deployment`. `deploy -i <id>` still updates a deployment, but one forgotten `-i` creates a new one. Use `update-deployment` (alias `redeploy`), always with the deployment ID.
- To ship new code, push it, then update **that** deployment. The address stays the same.

All commands use clasp 3.4.1 (`npx @google/clasp@3.4.1`): `update-deployment` copies its `--description` onto the version it creates, which the rollback below relies on to find each version's commit.

## Connect clasp to the live relay (once per computer)

This binds clasp to the relay that already exists. To build a new relay from scratch, follow "Build a new relay" in `w4h-docs/dev/pilot-mail-relay-runbook.md`.

1. Signed in to the browser as the **W4H Gmail account that owns the Sheet**, turn on the Apps Script API: <https://script.google.com/home/usersettings>. The web app runs as the account that deploys it (`executeAs: USER_DEPLOYING`), so an update from another account can start sending as that account.
2. Sign clasp in as that same account:

   ```bash
   cd apps-script/mail-relay
   npx @google/clasp@3.4.1 login
   npx @google/clasp@3.4.1 show-authorized-user   # You are logged in as <the W4H Gmail account>.
   OWNER=<the W4H Gmail address>                  # the ship and rollback steps check it
   ```

3. Bind this folder to the live script. The script ID is in the Sheet: **Extensions → Apps Script → Project Settings → Script ID**. The deployment ID (`K_ID`) is the `AKfyc…` part of a kit's `W4H_MAIL_RELAY_URL`, or **Deploy → Manage deployments → Deployment ID** in the editor.

   ```bash
   cp .clasp.json.example .clasp.json   # put the script ID in it; .clasp.json is git-ignored
   KIT_ENV=<path to a tester kit's .env>
   K_ID=$(grep ^W4H_MAIL_RELAY_URL= "$KIT_ENV" | cut -d= -f2 | tr -d '\r"' | sed -E 's#.*/s/([^/]+)/exec.*#\1#')
   : "${K_ID:?K_ID is empty: check KIT_ENV}"
   npx @google/clasp@3.4.1 list-deployments | grep -F "$K_ID"   # must print the kits' deployment; stop if it prints nothing
   ```

   `list-deployments` also prints a `@HEAD` line: the editor's test deployment, with another ID. It is not a duplicate. Never use its ID and never remove it.

## Ship a change

Only from a merged commit, so the deployment names the code that is live. Run every command from `apps-script/mail-relay` (`cd apps-script/mail-relay`), with `OWNER` and `K_ID` set as in *Connect clasp* (set them again in a new terminal). `.clasp.json` is git-ignored, so it exists in one checkout only: if you check out the merged commit in a fresh clone or worktree, copy `.clasp.json` into its `apps-script/mail-relay` first.

The 2026-12-04.1 ship has no ship order: the old live relay (w4h-docker `2ac192c`) works with the new API, and the new relay with the old API, because both sides use `{ok:true, message_id}`. Nothing in the Sheet needs changing on ship (the Log header is written only when the Log is empty), and no Script Property needs cleaning up.

1. Bump `RELAY_VERSION` in `Code.gs` (`yyyy-mm-dd.n`) and run `npm test` from the repo root. After the PR is merged, check out the merged commit. `git status --porcelain` must print nothing: `push` sends the files on disk, while the deployment's description names `HEAD`.
2. Find the commit that is live now:

   ```bash
   npx @google/clasp@3.4.1 list-deployments | grep -F "$K_ID"   # - <ID> @<version> - w4h-api@<sha>
   ```

   Note the `<sha>`. The live code is still the one from before clasp when the description reads `w4h-docker@2ac192c` (a rollback to it), or names no commit at all (blank, or typed in the web editor) on a deployment never updated with clasp. That is the case for the first clasp ship, `2026-12-04.1`: use the `SRC` for w4h-docker in step 3.
3. **Check that the live script has no edits that are not in git**, before **every** push. A push replaces the whole script, so an edit made in the web editor would be lost. Pull the live script into a temp folder and compare it with the files of the live code. `SRC` prints one of those files:

   ```bash
   SHA=<sha from step 2>; : "${SHA:?set SHA}"
   SRC() { git show "$SHA:apps-script/mail-relay/$1"; }
   BASE=$(mktemp -d); PULLED=$(mktemp -d)
   for f in Code.gs appsscript.json; do SRC "$f" > "$BASE/$f"; done
   cp .clasp.json "$PULLED/" && (cd "$PULLED" && npx @google/clasp@3.4.1 pull) && test -s "$PULLED/Code.gs" \
     && diff -r -x .clasp.json "$BASE" "$PULLED" && echo NO-DRIFT
   ```

   For the first clasp ship no `w4h-api` commit holds the live code. It is the code the pilot started with, in w4h-docker commit `2ac192c`. Replace the first two lines with `SRC() { git -C <your w4h-docker clone> show "2ac192c:mail-relay/apps-script/$1"; }`. That code was pasted in the web editor, so a difference in whitespace only (`diff -rwB -x .clasp.json "$BASE" "$PULLED"` prints nothing) is not an edit.

   Anything but `NO-DRIFT` stops the push. A changed line is a web-editor edit; so is a changed `appsscript.json`, which can add a permission that every install would wait on. `Only in <PULLED folder>` is a file that exists only in the live script, and the push would delete it. Bring the edit into `Code.gs` through a PR, or agree to drop it, then start again. If the pull itself failed (not signed in, Apps Script API off), `NO-DRIFT` is not printed either.
4. Push and update the live deployment, every step chained: any failure stops the rest, and `SHIPPED` is not printed.

   ```bash
   V=$(sed -nE "s/^var RELAY_VERSION = '([^']+)';/\1/p" Code.gs)
   : "${OWNER:?set OWNER}" "${K_ID:?set K_ID}" "${V:?no RELAY_VERSION in Code.gs}"
   npx @google/clasp@3.4.1 show-authorized-user | grep -qiF "$OWNER" \
     && npx @google/clasp@3.4.1 push -f \
     && npx @google/clasp@3.4.1 update-deployment "$K_ID" --description "w4h-api@$(git rev-parse --short HEAD)" \
     && curl -fsSL "https://script.google.com/macros/s/$K_ID/exec" | grep -F "\"version\":\"$V\"" && echo SHIPPED
   npx @google/clasp@3.4.1 list-deployments | grep -F "$K_ID"   # same ID, higher version number, the new description
   ```

   If `push` worked but `update-deployment` failed, run `update-deployment` again before anything else. Until it works, the script's code is ahead of what the address serves, and the next drift check would report it. If only the `curl` failed, wait 10 s and repeat it.
5. Send one real message from a pilot install that uses W4H mail (Profile → Email → Send test, which is `POST /config/mailer-test` with no SMTP fields). The recipient must be on **Allowed**. The newest **Log** row reads `sent` with that tester's id.

`npx @google/clasp@3.4.1 status` lists what a push sends: only `Code.gs` and `appsscript.json`.

Tester ids issued by the old relay could be stored as numbers (right-aligned in **Testers** column A). Tokens whose id Sheets turned into a different number answer 401: reissue them. The new relay always puts a letter in an id.

## Try a change on a scratch Sheet (optional)

A throwaway Sheet created by clasp has its own script, deployment and URL, and no tester tokens. Creating and deleting its deployment is fine: the rules above are for the live relay. Run this in a temp folder, never in `apps-script/mail-relay`:

```bash
API=<your w4h-api checkout>/apps-script/mail-relay
T=$(mktemp -d) && cd "$T" && mkdir push
npx @google/clasp@3.4.1 create-script --type sheets --title "W4H relay scratch - delete me"   # prints the Sheet URL
ID=$(jq -r .scriptId .clasp.json)
cp "$API"/{Code.gs,appsscript.json,.claspignore} push/ && jq --arg id "$ID" '.scriptId=$id' "$API/.clasp.json.example" > push/.clasp.json
cd push && npx @google/clasp@3.4.1 push -f                         # replaces the new script's default file
cd "$T/push" && npx @google/clasp@3.4.1 create-deployment --description scratch   # scratch only
npx @google/clasp@3.4.1 list-deployments                           # the @1 line's ID gives https://script.google.com/macros/s/<ID>/exec
```

In the scratch Sheet: **W4H relay → Set up sheets** (approve), then **Issue token for a tester…**. Post to its URL with `curl -sSL -H 'content-type: application/json' --data-binary @request.json <URL>` (no `-X POST`: curl must turn the 302 into a GET), and read its **Log**. Trash the Sheet when done; that ends its script and URL.

## Roll back

If installs fail after an update, the deployment can serve an earlier saved version again. The address stays the same. Run every command from `apps-script/mail-relay`, with `OWNER` and `K_ID` set.

1. `curl` the kit URL and check **Executions** in Apps Script. A page that is not JSON, or an error there, confirms the new version is the problem.
2. Find the version before the broken one. `list-versions` shows each version with its `w4h-api@<sha>` description:

   ```bash
   npx @google/clasp@3.4.1 list-deployments | grep -F "$K_ID"   # the version now served, and its commit (the broken one)
   npx @google/clasp@3.4.1 list-versions
   ```

3. Point the same deployment at it, with that version's commit as the description:

   ```bash
   SHA=<sha of that version>; : "${SHA:?set SHA}" "${K_ID:?set K_ID}"
   npx @google/clasp@3.4.1 update-deployment "$K_ID" -V <previous version number> --description "w4h-api@$SHA" \
     && curl -fsSL "https://script.google.com/macros/s/$K_ID/exec"; echo   # the earlier RELAY_VERSION
   ```

   Code from before the first clasp ship (`w4h-docker@2ac192c`) answers `{"ok":true,"service":"w4h-mail-relay"}` with no `version`.
4. Push that commit's files back too. A rollback only changes what the address serves. The script's own code is still the broken version, and that code is what the Sheet's **W4H relay** menu runs (issue and revoke tokens) and what the next drift check pulls. First check that nobody fixed the script in the web editor during the incident: the push would overwrite it.

   ```bash
   BROKEN=<sha of the broken version, from step 2>; : "${BROKEN:?set BROKEN}"
   BASE=$(mktemp -d); PULLED=$(mktemp -d)
   for f in Code.gs appsscript.json; do git show "$BROKEN:apps-script/mail-relay/$f" > "$BASE/$f"; done
   cp .clasp.json "$PULLED/" && (cd "$PULLED" && npx @google/clasp@3.4.1 pull) && test -s "$PULLED/Code.gs" \
     && diff -r -x .clasp.json "$BASE" "$PULLED" && echo NO-DRIFT   # anything else: keep $PULLED and bring the edit into git first

   : "${OWNER:?set OWNER}" "${SHA:?set SHA as in step 3}"
   OLD=$(mktemp -d)   # the files of the version you rolled back to ($SHA from step 3)
   for f in Code.gs appsscript.json; do git show "$SHA:apps-script/mail-relay/$f" > "$OLD/$f"; done
   cp .clasp.json .claspignore "$OLD/" && npx @google/clasp@3.4.1 show-authorized-user | grep -qiF "$OWNER" \
     && (cd "$OLD" && npx @google/clasp@3.4.1 push -f) && echo PUSHED-BACK
   ```

   To roll back to the version from before the first clasp ship, which has no `w4h-api@` description, take the files from w4h-docker commit `2ac192c` (`git -C <your w4h-docker clone> show "2ac192c:mail-relay/apps-script/$f"`) and pass `--description "w4h-docker@2ac192c"` in step 3.

Then fix the code and ship again from step 1.

# W4H mail relay (Google Apps Script)

The free relay that pilot installs send mail through (ADR-031 §7). It runs as a web app bound to a Google Sheet in the W4H Gmail account. The Sheet holds the testers, the allowed recipients and the log. Day-to-day operation (issuing and revoking tokens, the Sheet tabs, quotas) and building a **new** relay from scratch: `w4h-docs/dev/pilot-mail-relay-runbook.md`. This page is for the **existing** live relay: it binds clasp to it and ships changes to it. There is one relay Sheet and one deployment; changes are tested here with `npm test`, never on a second Sheet.

The code lives here, next to the API's relay client (`lib/mailer.js`), so one `npm test` covers both sides of the contract:

| File | What it is |
|---|---|
| `Code.gs`, `appsscript.json` | The script and its manifest: the only files clasp pushes (`.claspignore`) |
| `code.test.mjs` | Code.gs against mocked Google services: tokens, recipients, daily limits, and what happens when the Log, the usage count or the lock fails |
| `contract.test.mjs` | `lib/mailer.js` posting to Code.gs through a fetch stub: URL, token, attachments, refusals, and answers that are not a sent message |
| `gas-mock.mjs` | The mocks both tests use |

The container relay with the same contract is `w4h-docker/mail-relay/`.

## The relay address must never change

Every tester's kit `.env` holds `W4H_MAIL_RELAY_URL`, the web app address ending in `/exec`. All mail from their install goes through it: invites, sign-in codes, Report an issue and usage logs.

That address belongs to one **deployment**. The long `AKfyc…` part of the URL is the deployment's ID.

- **Never create a deployment** of the live script: no `clasp create-deployment`, no `clasp deploy`, no **Deploy → New deployment**. A new deployment adds a second address. The kits keep calling the old deployment, which stays on the version it had, so their email keeps working but never gets your change.
- **Never remove a deployment.** `clasp delete-deployment` (alias `clasp undeploy`, also with `--all`) and **Deploy → Manage deployments → Archive** end the address. A bare `clasp undeploy` with no ID removes the script's only deployment without asking, and that is the live one. Deleting the Sheet or its script also ends the address. Cleaning up "duplicate" deployments is how the address dies: every kit already sent out then loses its email until it gets a new `.env`.
- **Never run `clasp deploy` at all.** In clasp 3 it is an alias of `create-deployment`. `deploy -i <id>` still updates a deployment, but one forgotten `-i` creates a new one. Use `update-deployment` (alias `redeploy`), always with the deployment ID.
- To ship new code, push it, then update **that** deployment. The address stays the same.

## Connect clasp to the live relay (once per computer)

This binds clasp to the relay that already exists. To build a new relay from scratch, follow "Build a new relay" in `w4h-docs/dev/pilot-mail-relay-runbook.md`.

1. Turn on the Apps Script API: <https://script.google.com/home/usersettings>.
2. Sign in as the **W4H Gmail account that owns the Sheet**. The web app runs as the account that deploys it (`executeAs: USER_DEPLOYING`), so an update from another account can start sending as that account.

   ```bash
   cd apps-script/mail-relay
   npx @google/clasp@3 login
   npx @google/clasp@3 show-authorized-user   # must name the W4H Gmail account
   ```

3. Bind this folder to the live script. The script ID is in the Sheet: **Extensions → Apps Script → Project Settings → Script ID**.

   ```bash
   cp .clasp.json.example .clasp.json   # put the script ID in it; .clasp.json is git-ignored
   KIT_ENV=<path to a tester kit's .env>
   K_ID=$(grep ^W4H_MAIL_RELAY_URL= "$KIT_ENV" | cut -d= -f2 | sed -E 's#.*/s/([^/]+)/exec#\1#')
   : "${K_ID:?K_ID is empty: check KIT_ENV}"
   npx @google/clasp@3 list-deployments | grep -F "$K_ID"   # must print the kits' deployment; stop if it prints nothing
   ```

## Ship a change

Only from a merged commit, so the deployment names the code that is live. Run every command from `apps-script/mail-relay` (`cd apps-script/mail-relay`), with `K_ID` set as in step 3 above (set it again in a new terminal). `.clasp.json` is git-ignored, so it exists in one checkout only: if you check out the merged commit in a fresh clone or worktree, copy `.clasp.json` into its `apps-script/mail-relay` first.

1. Bump `RELAY_VERSION` in `Code.gs` (`yyyy-mm-dd.n`) and run `npm test` from the repo root. After the PR is merged, check out the merged commit. `git status --porcelain` must print nothing: `push` sends the files on disk, while the deployment's description names `HEAD`.
2. Find the commit that is live now:

   ```bash
   npx @google/clasp@3 list-deployments   # the line with $K_ID reads: <ID> @<version> - w4h-api@<sha>
   ```

   Note the `<sha>` and the version number. The live code is still the one from before clasp when the description reads `w4h-docker@2ac192c` (a rollback to it), or names no commit at all (blank, or typed in the web editor) on a deployment never updated with clasp. Then use the second block of step 3.
3. **Check that the live script has no edits that are not in git**, before **every** push. A push replaces the whole script, so an edit made in the web editor would be lost. Pull the live script into a temp folder and compare it with the files of the live commit:

   ```bash
   SHA=<sha from step 2>
   BASE=$(mktemp -d); PULLED=$(mktemp -d)
   for f in Code.gs appsscript.json; do git show "$SHA:apps-script/mail-relay/$f" > "$BASE/$f"; done
   cp .clasp.json "$PULLED/" && (cd "$PULLED" && npx @google/clasp@3 pull)
   diff -r -x .clasp.json "$BASE" "$PULLED"   # no output means no drift
   ```

   Any output stops the push. A changed line is a web-editor edit; so is a changed `appsscript.json`, which can add a permission that every install would wait on. `Only in <PULLED folder>` is a file that exists only in the live script, and the push would delete it. `Only in <BASE folder>` is a file the live script lacks, and the push adds it. Bring the edit into `Code.gs` through a PR, or agree to drop it, then start again.

   When the live code is from before clasp, no `w4h-api` commit holds it. It is the code the pilot started with, in w4h-docker commit `2ac192c`:

   ```bash
   BASE=$(mktemp -d); PULLED=$(mktemp -d)
   for f in Code.gs appsscript.json; do git -C <your w4h-docker clone> show "2ac192c:mail-relay/apps-script/$f" > "$BASE/$f"; done
   cp .clasp.json "$PULLED/" && (cd "$PULLED" && npx @google/clasp@3 pull)
   diff -r -x .clasp.json "$BASE" "$PULLED"   # no output means no drift
   ```

4. Push and update the live deployment:

   ```bash
   npx @google/clasp@3 show-authorized-user   # the W4H Gmail account
   npx @google/clasp@3 push -f
   npx @google/clasp@3 update-deployment "$K_ID" --description "w4h-api@$(git rev-parse --short HEAD)"
   npx @google/clasp@3 list-deployments | grep -F "$K_ID"   # same ID, higher version number, the new description
   curl -sL "https://script.google.com/macros/s/$K_ID/exec"   # {"ok":true,"service":"w4h-mail-relay","version":"<new RELAY_VERSION>"}
   ```

   If `push` worked but `update-deployment` failed, run `update-deployment` again before anything else. Until it works, the script's code is ahead of what the address serves, and the next drift check would report it.
5. Send one real message from a pilot install that uses W4H mail (Profile → Email → Send test, which is `POST /config/mailer-test` with no SMTP fields). The newest **Log** row reads `sent` with that tester's id.

`npx @google/clasp@3 status` lists what a push sends: only `Code.gs` and `appsscript.json`.

**Shipping `2026-12-02.1` (the first clasp ship).** It keeps each tester's daily count in one Script Property, `usage:<tester id>` = `<UTC day>:<recipients>`, instead of one new property per tester per day. Every tester's count starts again from 0 that day. The old `usage:<yyyy-mm-dd>:<tester id>` properties are no longer read; delete them under **Project Settings → Script Properties** when convenient.

## Roll back

If installs fail after an update, the deployment can serve an earlier saved version again. The address stays the same.

1. `curl` the kit URL and check **Executions** in Apps Script. A page that is not JSON, or an error there, confirms the new version is the problem.
2. Find the version before the broken one. `list-versions` shows each version with its `w4h-api@<sha>` description:

   ```bash
   npx @google/clasp@3 list-deployments | grep -F "$K_ID"   # the version now served
   npx @google/clasp@3 list-versions
   ```

3. Point the same deployment at it, with that version's commit as the description:

   ```bash
   SHA=<sha of that version>
   npx @google/clasp@3 update-deployment "$K_ID" -V <previous version number> --description "w4h-api@$SHA"
   curl -sL "https://script.google.com/macros/s/$K_ID/exec"   # shows the earlier RELAY_VERSION
   ```

4. Push that commit's files back too. A rollback only changes what the address serves. The script's own code is still the broken version, and that code is what the Sheet's **W4H relay** menu runs (issue and revoke tokens) and what the next drift check pulls:

   ```bash
   OLD=$(mktemp -d)
   for f in Code.gs appsscript.json; do git show "$SHA:apps-script/mail-relay/$f" > "$OLD/$f"; done
   cp .clasp.json .claspignore "$OLD/" && (cd "$OLD" && npx @google/clasp@3 push -f)
   ```

   To roll back to the version from before the first clasp ship, which has no `w4h-api@` description, take the files from w4h-docker commit `2ac192c` (`git -C <your w4h-docker clone> show "2ac192c:mail-relay/apps-script/$f"`) and pass `--description "w4h-docker@2ac192c"` in step 3.

Then fix the code and ship again from step 1.

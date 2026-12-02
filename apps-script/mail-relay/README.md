# W4H mail relay (Google Apps Script)

The free relay that pilot installs send mail through (ADR-031 §7). It runs as a web app bound to a Google Sheet in the W4H Gmail account. The Sheet holds the testers, the allowed recipients and the log. Day-to-day operation (issuing and revoking tokens, the Sheet tabs, quotas) and building a **new** relay from scratch: `w4h-docs/dev/pilot-mail-relay-runbook.md`. This page is for the **existing** live relay: it binds clasp to it and ships changes to it.

The code lives here, next to the API's relay client (`lib/mailer.js`), so one `npm test` covers both sides of the contract:

| File | What it is |
|---|---|
| `Code.gs`, `appsscript.json` | The script and its manifest: the only files clasp pushes (`.claspignore`) |
| `code.test.mjs` | Code.gs against mocked Google services |
| `contract.test.mjs` | `lib/mailer.js` posting to Code.gs through a fetch stub: URL, token, attachments, refusals |
| `gas-mock.mjs` | The mocks both tests use |

The container relay with the same contract is `w4h-docker/mail-relay/`.

## The relay address must never change

Every tester's kit `.env` holds `W4H_MAIL_RELAY_URL`, the web app address ending in `/exec`. All mail from their install goes through it: invites, sign-in codes, Report an issue and usage logs.

That address belongs to one **deployment**. The long `AKfyc…` part of the URL is the deployment's ID.

- **Never create a deployment** of the live script: no `clasp create-deployment`, no `clasp deploy`, no **Deploy → New deployment**. A new deployment adds a second address. The kits keep calling the old deployment, which stays on the version it had, so their email keeps working but never gets your change.
- **Never remove a deployment.** `clasp delete-deployment` (alias `clasp undeploy`, also with `--all`) and **Deploy → Manage deployments → Archive** end the address. So does deleting the Sheet or its script. Cleaning up "duplicate" deployments is how the address dies: every kit already sent out then loses its email until it gets a new `.env`.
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
   npx @google/clasp@3 list-deployments   # must list the AKfyc… ID that is in the kits' W4H_MAIL_RELAY_URL
   ```

## Ship a change

Only from a merged commit, so the deployment names the code that is live. Run every command from `apps-script/mail-relay` (`cd apps-script/mail-relay`). `.clasp.json` is git-ignored, so it exists in one checkout only: if you check out the merged commit in a fresh clone or worktree, copy `.clasp.json` into its `apps-script/mail-relay` first.

1. Bump `RELAY_VERSION` in `Code.gs` (`yyyy-mm-dd.n`) and run `npm test` from the repo root. After the PR is merged, check out the merged commit.
2. Find the commit that is live now:

   ```bash
   npx @google/clasp@3 list-deployments   # the AKfyc… ID from the kit URL; its description reads w4h-api@<sha>
   ```

   Note the `<sha>` and the version number. If no description names a commit yet, this is the very first push: see the second block of step 3.
3. **Check that the live script has no edits that are not in git**, before **every** push. A push replaces the whole script, so an edit made in the web editor would be lost. Pull the live script into a temp folder and compare it with the files of the live commit:

   ```bash
   SHA=<sha from step 2>
   BASE=$(mktemp -d); PULLED=$(mktemp -d)
   for f in Code.gs appsscript.json; do git show "$SHA:apps-script/mail-relay/$f" > "$BASE/$f"; done
   cp .clasp.json "$PULLED/" && (cd "$PULLED" && npx @google/clasp@3 pull)
   diff -r -x .clasp.json "$BASE" "$PULLED"   # no output means no drift
   ```

   Any output stops the push. A changed line is a web-editor edit. `Only in …` marks a file that exists only in the live script, and the push would delete it. Bring the edit into `Code.gs` through a PR, or agree to drop it, then start again.

   For the **very first push** no commit is live yet. The baseline is the current `Code.gs` with `RELAY_VERSION` and doGet's `version` field removed, and the current `appsscript.json`:

   ```bash
   BASE=$(mktemp -d); PULLED=$(mktemp -d)
   sed -e '/^\/\/ Bump on every change/,/^var RELAY_VERSION/d' -e 's/, version: RELAY_VERSION//' Code.gs > "$BASE/Code.gs"
   cp appsscript.json "$BASE/"
   cp .clasp.json "$PULLED/" && (cd "$PULLED" && npx @google/clasp@3 pull)
   diff -r -x .clasp.json "$BASE" "$PULLED"   # no output means no drift
   ```

4. **Rehearse on a copy of the Sheet.** Do this in its own temp folder, never in the folder bound to the live script: `create-deployment` is allowed on the copy only, and a copy's script ID in the live `.clasp.json` is one slip from pushing unmerged code to the live script.
   1. In the Sheet, **File → Make a copy**. Open the copy, **Extensions → Apps Script → Project Settings**, and note its **Script ID**. Reload the copy and run **W4H relay → Set up sheets** once, approving the permissions. Its web app answers only after that. Its sends use the same Gmail quota.
   2. Push the live code to the copy and give it one deployment (`$BASE` is from step 3):

      ```bash
      SRC=$PWD; REHEARSAL=$(mktemp -d)
      cp "$BASE/Code.gs" "$BASE/appsscript.json" .claspignore "$REHEARSAL/"
      echo '{"scriptId": "<the COPY script ID>", "rootDir": ".", "scriptExtensions": [".gs"]}' > "$REHEARSAL/.clasp.json"
      cd "$REHEARSAL"
      npx @google/clasp@3 push -f
      npx @google/clasp@3 create-deployment --description rehearsal   # once; prints the copy's AKfyc… ID
      curl -sL "https://script.google.com/macros/s/<the copy's AKfyc… ID>/exec"   # shows the live code's version
      ```

   3. Push the change and update that deployment:

      ```bash
      cp "$SRC/Code.gs" "$SRC/appsscript.json" .
      npx @google/clasp@3 push -f
      npx @google/clasp@3 update-deployment <the copy's AKfyc… ID> --description rehearsal
      curl -sL "https://script.google.com/macros/s/<the copy's AKfyc… ID>/exec"   # now shows the new RELAY_VERSION
      cd "$SRC"
      ```

   4. Optional: issue a token from the copy's **W4H relay** menu and send one `POST` to the copy's URL.
5. Push and update the live deployment:

   ```bash
   npx @google/clasp@3 show-authorized-user   # the W4H Gmail account
   npx @google/clasp@3 push -f
   npx @google/clasp@3 update-deployment <AKfyc… ID from the kit URL> --description "w4h-api@$(git rev-parse --short HEAD)"
   npx @google/clasp@3 list-deployments   # same ID, higher version number
   curl -sL "<the kit's W4H_MAIL_RELAY_URL>"   # {"ok":true,"service":"w4h-mail-relay","version":"<new RELAY_VERSION>"}
   ```

6. Send one real message from a pilot install that uses W4H mail (Profile → Email → Send test, which is `POST /config/mailer-test` with no SMTP fields), and check for a `sent` row on the Sheet's **Log** tab.

`npx @google/clasp@3 status` lists what a push sends: only `Code.gs` and `appsscript.json`.

## Roll back

If installs fail after an update, the deployment can serve an earlier saved version again. The address stays the same.

1. `curl` the kit URL and check **Executions** in Apps Script. A page that is not JSON, or an error there, confirms the new version is the problem.
2. Find the version before the broken one. `list-versions` shows each version with its `w4h-api@<sha>` description:

   ```bash
   npx @google/clasp@3 list-deployments   # the version now served
   npx @google/clasp@3 list-versions
   ```

3. Point the same deployment at it. Pass the old commit as the description, because `update-deployment` replaces the description and the drift check in "Ship a change" step 3 reads it:

   ```bash
   npx @google/clasp@3 update-deployment <AKfyc… ID from the kit URL> -V <previous version number> --description "w4h-api@<sha of that version>"
   curl -sL "<the kit's W4H_MAIL_RELAY_URL>"   # shows the earlier RELAY_VERSION
   ```

Then fix the code and ship again from step 1.

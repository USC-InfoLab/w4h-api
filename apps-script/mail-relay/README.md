# W4H mail relay (Google Apps Script)

The free relay that pilot installs send mail through (ADR-031 §7). It runs as a web app bound to a Google Sheet in the W4H Gmail account. The Sheet holds the testers, the allowed recipients and the log. Day-to-day operation (issuing and revoking tokens, the Sheet tabs, quotas): `w4h-docs/dev/pilot-mail-relay-runbook.md`.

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

- **Never** run `clasp create-deployment` against the live script, and never use **Deploy → New deployment** in the web editor. Either one makes a new address. Kits already sent out keep calling the old address, so their email stops.
- **Never run `clasp deploy` either.** In clasp 3, `deploy` is another name for `create-deployment`. In clasp 2, `clasp deploy -i <id>` updated a deployment, so old notes and habits mislead. Use `update-deployment` (or its alias `redeploy`), always with the deployment ID.
- To ship new code, push it, then update **that** deployment. The address stays the same.

## One-time setup (W4H Gmail account)

1. Turn on the Apps Script API: <https://script.google.com/home/usersettings>.
2. Log in and bind this folder to the live script. The script ID is in the Sheet: **Extensions → Apps Script → Project Settings → Script ID**.

   ```bash
   cd apps-script/mail-relay
   npx @google/clasp@3 login
   cp .clasp.json.example .clasp.json   # put the script ID in it; .clasp.json is git-ignored
   ```

3. Check the deployment before the first push:

   ```bash
   npx @google/clasp@3 list-deployments   # must list the AKfyc… ID that is in the kits' W4H_MAIL_RELAY_URL
   ```

4. Check that the live code matches this folder, so a push doesn't overwrite edits made in the web editor:

   ```bash
   mkdir -p /tmp/relay-live && cp .clasp.json /tmp/relay-live/ && (cd /tmp/relay-live && npx @google/clasp@3 pull)
   diff /tmp/relay-live/Code.gs Code.gs   # only the RELAY_VERSION line may differ
   ```

## Ship a change

Only from a merged commit, so the deployment names the code that is live:

1. Bump `RELAY_VERSION` in `Code.gs` (`yyyy-mm-dd.n`) and run `npm test` from the repo root. After the PR is merged, check out the merged commit.
2. Push and update the deployment:

   ```bash
   npx @google/clasp@3 push -f
   npx @google/clasp@3 update-deployment <AKfyc… ID from the kit URL> --description "w4h-api@$(git rev-parse --short HEAD)"
   npx @google/clasp@3 list-deployments   # same ID, higher version number
   curl -sL "<the kit's W4H_MAIL_RELAY_URL>"   # {"ok":true,"service":"w4h-mail-relay","version":"<new RELAY_VERSION>"}
   ```

3. Send one real message from a pilot install that uses W4H mail (Profile → Email → Send test, which is `POST /config/mailer-test` with no SMTP fields), and check for a `sent` row on the Sheet's **Log** tab.

To try a change first, run it on a **copy** of the Sheet (**File → Make a copy**; the copy gets its own script ID). On that copy only, `create-deployment` is allowed once, to give it its own address. Then rehearse the steps above against it. `npx @google/clasp@3 status` lists what a push sends: only `Code.gs` and `appsscript.json`.

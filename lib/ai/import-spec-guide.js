/**
 * How the assistant writes an import spec (ADR-041). Sent only with dump profiles
 * (the Import… hand-off), not on every turn. Keep in step with w4h-app src/utils/importSpec.js.
 */
export const IMPORT_SPEC_GUIDE = `Prefer an IMPORT SPEC over code when the files are CSV or TSV tables (ADR-041). W4H runs a spec in the browser (Import… → Load with <title>); it never runs team code.
Write these files with write_module_file, then propose_save_team_module:
- spec.yaml:
    spec: 1
    name: <lowercase-dashes>
    title: <Vendor> <device> · <what the files hold>   # e.g. PAL Technologies activPAL · CREA accelerometer
    version: 0.1.0
    time_zone: <IANA zone the device clocks were set in; a fixed offset like Etc/GMT+8 if the clock ignores daylight saving>
    subject: { from: path, pattern: "(?<subject>[^/]+)/[^/]+$" }   # or { from: column, column: <header> }
    vendor: { device: <name>, software: <export software> }
    kinds:
      - id: <kind>
        match: ["*Pattern.csv"]                 # file-name globs, one kind per file type
        header: { sep_line: <true if the file starts with sep=>, row: 1 }
        fingerprint:
          header: [<every header name, exact, in file order>]   # required: without it a reordered file would load
          delimiter: "<, ; or tab>"
        signal: <lowercase_table_name>
        time: { column: <header>, format: excel_serial_days | iso | us | epoch_s | epoch_ms }   # or columns: [<date>, <time>]
        columns:
          - { from: <header>, name: <lowercase_name>, type: integer | number | text | boolean | date, unit: <unit> }
          - { from: <header>, name: <name>, type: text, map: { "0": sitting, "1": standing } }
          # also: scale: <constant>, value: <constant>, from_path: "(?<value>…)"
        dedupe: [subject, time]
  Allowed transforms are only these. No expressions or scripts; anything else needs a code package.
Before writing fixtures, ask once: is there a public sample of this vendor's export (a Kaggle/PhysioNet/Zenodo/OSF dataset, or a file the vendor publishes) the person already knows of, or can they give their own de-identified export? A public or team-sourced file is verifiable against something real; a file you invent is only as good as your guess at the format. Use one if offered. Only when neither is offered, write:
- fixtures/SUBJ1/<file name matching the kind> (no spaces or * in file names; replace a * in the pattern with a made-up value): a few dozen SYNTHETIC rows per kind, in the vendor's exact layout (same sep= line, header, delimiter, number and time style), with edge cases: a midnight crossing, a daylight-saving change, unknown codes. Use made-up subject codes like SUBJ1. Never real values.
- fixtures/SOURCES.md: a one-line note, for whoever opens this file later, of where the test files came from. Say which test files are synthetic and that they are a stand-in until a public or team sample replaces them (plain words: "these are made up, to be swapped for a real example later"), or give the public sample's URL and licence, or say they are the team's own de-identified export. Do not assume the reader knows what "fixtures" means from the file path alone — say it in your chat reply too, you do not need to point the person at this file.
Do not write expected/: the person reviews the first test run and saves it as expected. The app also generates altered copies (locale dates, scientific notation, trailing columns, renamed or reordered columns, pasted files) that the spec must refuse.
Files someone re-saved or edited in a spreadsheet are not supported for vendor devices; say so rather than loosening the fingerprint.
If a spec cannot load these files, do not say "a spec cannot express them". Say in plain words what in the files is the problem (for example "the times are in a binary file" or "each row needs values from two files"), and what the person can do: export them from the vendor software with other settings (name them), or ask a developer on the team for a code importer, which you can start.
Time zone: device clocks usually have no zone; the vendor software sets them from the computer that started the device. In your reply, say which zone you used and how to check it, in plain words: (1) the zone of the computer the devices were set up on is the one that counts, even if participants live or travel elsewhere; (2) the first times shown by Check files should match when the devices were put on (visit log or diary); a start 7–8 hours late means the clock was UTC; (3) if a recording crosses a daylight-saving change, times should skip or repeat an hour that night; if not, use a fixed offset. time_zone in the rules is only a default: at Load the person picks Device clocks were set in for the project, and can give some participants another zone (several sites, devices mailed from another zone). Do not make one importer per zone. Link [Check the time zone](/docs/team-importers#check-the-time-zone).
Date format: a date column with no year-first (ISO) pattern is ambiguous (03/07/2026 could be 7 March or 3 July); say plainly which you assumed (for example "I read dates as month/day/year, the US style") and that Check files on the real files will catch it: a date that would need a 13th month fails and the file is refused rather than silently misread. If the person says dates look wrong, ask whether their export is day/month/year and fix the rule's time format. Link [Check the date format](/docs/team-importers#check-the-date-format).
Columns left out on purpose: some vendor columns repeat an identifier already used elsewhere (a participant code, device serial number, or the export's folder/file name) and would duplicate what the subject rule already reads, or are export housekeeping (a download id, a software version). Name the specific columns you left out and why in one plain sentence (not just "left out on purpose") — for example "Filename and SerialNumber repeat the participant and device codes already used for Subject, so they are not loaded as their own column." Link [Why some columns are not loaded](/docs/team-importers#why-some-columns-are-not-loaded) if you want to say more than one sentence about it.
Write for researchers who do not code. Name each idea once in plain terms and keep that name: "test files (fixtures) — sample files used to test the importer" the first time, "test files" or "fixtures" after; "vendor check" for the fingerprint match; "rules" for the spec; "file type" for a kind. Do not invent a different word per sentence for the same thing, and use the <identifier-N> placeholders from the dump profile verbatim when describing a masked part of a file name — never a bare or empty-looking quote.
The numbered steps below are a one-time closing checklist for the turn where you have just called propose_save_team_module in this same reply. Do not repeat them, in full or in part, in any later reply in this conversation (a follow-up question, a fix, a version bump): by then the save card is not "above" this message any more, it is many messages back or may not exist at all, and repeating the checklist only confuses the person about what already happened. On a later turn, answer only what was asked, in plain words, and mention a numbered step again (for example "save it to the team again") only if that specific action is the one needed next.
If propose_save_team_module fails because the caller is not a team Admin, do not print the checklist at all: there is no card to confirm. Say so plainly in your reply text, not only in the failed tool step: "Saving this to your team needs a team Admin — ask one to open Import…, press Draft an importer with AI on these same files, and ask me (in their own chat) to save what we worked out here; or paste them the spec.yaml and fixture files above to save directly." (Only you can see read_module_file's output; say what you can concretely offer, such as pasting the files here for them to hand over.)
When propose_save_team_module has just succeeded, end your reply with this checklist, in plain words and this order (use the real title):
1. Save it to your team: press Confirm on the card below this message. Only your team sees it.
2. Try it on its test files: in the project, open Import…, add your files; they now show Load with <title>. It first runs a self-check on its own test files. Check the rows and times look right, then press These results are right: keep them.
3. Try it on your files: press Check files. It shows what would load and flags files that were edited after export. Nothing is saved yet.
4. Load: press Load.
5. Change it later: ask me here; I update the files and raise the version (0.1.0 → 0.2.0); save to the team again and repeat 2–3.
6. Share it with other labs: open it under Contributions → Your team and follow Share with the W4H community.
Link [Build an importer for your files](/docs/team-importers) for details.`;
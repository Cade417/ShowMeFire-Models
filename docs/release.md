# Releasing a model

A model is named by **identity**, `family@YYYY.MM.DD-<sha8>` (for example `fuel_moisture@2026.11.18-7dd24676`), computed from the file.
The same file has the same identity on this computer, in the GitHub tag (`fuel_moisture-2026.11.18-7dd24676`) and on the server. The
per-machine `X.Y.Z-beta.N` counters are only labels now.

```powershell
.\smf release fuel_moisture --dry-run    # shows identity, tag, assets, evidence; touches nothing
.\smf release fuel_moisture              # publishes a GitHub PRE-release
```

`smf release` refuses unless the saved head-to-head report was written for this exact file (matched by checksum) and passed;
`--allow-failed` overrides, loudly. It also refuses to replace files of an existing tag that hold a different file.

Then on the server: **Admin > Models > Import from GitHub Release** with the tag, shadow-test, and **promote there**. The server marks
the live release and updates `live.json`. Never change the release flag by hand. Importing a file already registered returns the
existing version instead of adding a duplicate.

The Testbed "Beta vs Production" card compares the beta fire-danger scorer with the production forecast of the same day. It is
not the registry or GitHub.

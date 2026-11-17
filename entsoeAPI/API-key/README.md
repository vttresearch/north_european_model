# The ENTSO-E key goes here

Save your personal key as `API-key.txt` in this folder: one line, the key and nothing else.

- **It is personal.** It is the "Web API security token" of your account on the ENTSO-E
  transparency platform, and anyone holding it can send requests in your name.
- **Git ignores everything in this folder except this file.** Check it once after saving the
  key, from the repository root:

      git check-ignore -v entsoeAPI/API-key/API-key.txt

  A line of output means the file is ignored. No output means it is not: stop and find out
  why before doing anything else.
- **Never paste the key anywhere else**: not into a script, a config, a notebook or an issue.
  The scripts read it from this file only.

`../README.md` says how to get a key.

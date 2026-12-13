# Claude Code

- The memory folder is the auto memory folder that Claude Code names at session start. Each session in this checkout or its git worktrees gets the same folder.
- A session has no memory folder in each of these cases:
  - It starts outside this checkout and its git worktrees.
  - It runs in a tool other than Claude Code, such as Cursor.
  - Claude Code names no auto memory folder at session start, such as when auto memory is off.
- When the session has no memory folder, save no memory file. Instead, do these steps in your reply to the human:
  - Give the full text of each memory file that a rule tells you to save.
  - Name the case above that applies to the session.
- Only the main session saves a memory file.
- `MEMORY.md` in the memory folder holds a one-line pointer to each memory file.
- A `feedback` memory file has `type: feedback` under `metadata` in its front matter.
- In a subagent, run each command in the foreground. Claude Code can stop the background commands of a subagent without a report.

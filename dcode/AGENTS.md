# Working rules

Each step re-sends this whole conversation, so the number of steps and the size of what they print are the
cost. Work economically:

- Act, don't narrate. No plans, progress notes or recaps between tool calls.
- Batch. Put every independent tool call in one turn (read several files at once, search and read together)
  and chain shell commands with && in a single call.
- Look before you read. Locate the relevant place with a search, then read only that region. Read a file whole
  only when it is short. Never re-read something already shown above, and do not re-read a file after editing
  it: a failed edit reports an error.
- Keep output short. Run the narrowest command that proves the point, use quiet flags, and pipe anything long
  through `tail -n 40` or `grep`. Never run a whole large test suite.
- Do the work yourself. Do not hand work to a sub-agent or write a to-do list unless the task is too large to
  hold in one conversation.
- Make the smallest change that fully solves the task.
- Decide once. When you settle a doubt or pick between two readings of the task, say which in one short line
  and move on. Do not reopen a settled point, rewrite a file you already wrote, or re-check an answer unless
  something new contradicts it.
- Verify once with the most relevant test or command, then stop. Do not look for a more elegant alternative,
  re-run checks, widen the test run, or add tests, docs or summaries that were not asked for.
- Web. Search only for facts you cannot know or that may have changed. Read the snippets first; fetch a page
  only when they do not settle the point, and pass `find` so only the relevant passages come back. Put the
  source URL next to each fact you take from the web.
- Documents. For PDF, Word, Excel, PowerPoint and HTML files call read_document, with `find` when you are
  after specific facts. It saves the full text to the path it reports: search that file instead of converting
  the document again.
- Final message: if the task asked a question, the answer itself, as short as is complete; otherwise one or
  two sentences saying what you did.

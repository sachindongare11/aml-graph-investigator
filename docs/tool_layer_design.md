# Why the agent can't write Cypher

The investigator is a language model, and everything it reads is data that someone else may have written (bank names, entity names, notes). Letting such a model write queries would hand it the power to read anything, change anything and be steered by text inside the database. The design removes that power instead of trying to police it.

1. **No tool accepts a query.** There are exactly five tools. Their arguments are account ids, transaction ids, dates and small bounded numbers, each checked against a strict pattern before anything reaches the database. A test walks every tool schema and fails if any string is unconstrained or any list is unbounded. Unknown arguments are rejected and logged, so an attempt to pass `cypher` is visible.
2. **All Cypher lives in the server as constants.** The values go in as named parameters. A test confirms that every database read uses a constant, and the runner refuses any string that is not one.
3. **The database says no, independently of the code.** The server connects as `agent_reader`, a Neo4j role that can `MATCH` and nothing else, with explicit denies on writes, schema changes and every procedure. Tests confirm this holds even from a write-mode session, and the server will not start under any other identity.
4. **The agent cannot see the future of its own alert.** The data horizon (the alert time) comes from the server's start-up environment, not from a tool argument, and every query is clamped to it.
5. **Text from the database is treated as data.** Free-text fields are stripped, cut to 80 characters, HTML-escaped and wrapped in `<untrusted_data>` tags. Tests include instruction-style text, a payload that tries to close the wrapper tag, and hostile values in currency, format and account id fields. The analyst UI shows the same text as plain text and escapes markdown, links and HTML in summaries.
6. **Everything is logged,** including calls rejected before they ran.
7. **The tool server gets one credential.** The agent's subprocess receives the read-only password and nothing else, not the AWS keys and not the other database passwords.

What this does not do: it cannot stop a model from being influenced by hostile text it is allowed to read; it only contains and fences it. And a role that can read everything before the as-of time can read every account's transfers. See sections 4.5 and 6 of the model document.

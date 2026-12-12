# Spec format

For handing a piece of code to an AI (or anyone else) to write. Always six sections, in this order. Aim for one page.

| Section | What goes in it |
|---|---|
| **1. Goal** | One or two sentences: what it does, and what it's for. |
| **2. Given** | What already exists and must be used: files, functions, data, and the facts about them that matter. |
| **3. Interface** | Each function to write: its name, what it takes, what it returns, what it changes. |
| **4. Rules** | Numbered. What must be true of the result. Each one can be tested. |
| **5. Out of scope** | What not to build. |
| **6. Done when** | The checks that decide it's finished. |

## What to put in, and what to leave out

Write a line only if a good programmer could reasonably get it wrong, or choose differently, **and you would mind**.

- Leave out: "loop over the batches". Nobody gets that wrong.
- Put in: "average over tokens, not batches". Both run and both look fine, but only one is right.

Most of your effort goes into section 4, on mistakes that don't crash.

## Checking a spec

1. For each rule: what test would fail if this were broken? If there isn't one, the rule is too vague.
2. For each choice the code has to make: does the spec decide it, or would you accept either way?
3. Could someone follow every line and still hand you something wrong? Then a rule is missing.

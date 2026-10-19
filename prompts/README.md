# Prompts

Every LLM prompt in the project lives here, one YAML file per prompt. Code loads a prompt by its path without the extension, for example `load_prompt("chat/answer")` in [src/common/prompts.py](../src/common/prompts.py).

| Folder | Prompts |
|---|---|
| `guardrails/` | `input_check` classifies each message as allowed, off-topic or unsafe. The `refuse_*` files are the fixed replies to blocked messages. |
| `chat/` | `analyze`, `grade`, `rewrite`, `answer`, `answer_no_sources` and `answer_conversation`, used by the LangGraph RAG flow. |
| `memory/` | `title` names conversations; `summary` keeps the running summary of long chats. |

## File format

```yaml
name: chat/grade            # must match the file path
version: 1                  # bump when you change the wording; shown in LangSmith traces
description: What the prompt does.
used_by: src/chat/nodes.py (grade)
type: chat                  # chat = list of messages; text = a single string
input_variables: [question, passages]
messages:                   # for type: chat
  - role: system            # system | human | ai
    template: |
      ... {variable} ...
  - placeholder: history    # optional: inserts a list of chat messages
template: |                 # for type: text
  ... {variable} ...
```

Templates use Python format syntax: `{variable}` inserts a value, and `{{` / `}}` produce literal braces. When a prompt loads, `input_variables` is checked against the variables the template actually uses, so a typo fails immediately instead of in the middle of a chat. `pytest tests/test_prompts.py` loads and renders every prompt.

## Editing

1. Edit the YAML and bump `version`.
2. Run `pytest tests/test_prompts.py`.
3. Restart Streamlit, which caches prompts after the first load.

The category list that appears in several prompts (`{category_descriptions}`) comes from `config/categories.yaml`, so a new category is picked up without editing any prompt.

# Code guidelines

## Minimize complexity
Reduce complexity by minimizing these three variables:
  1. Reduce change amplification. Focus on isolating knowledge so that a single design decision lives in one place rather than leaking across multiple modules.
  2. Reduce cognitive load: 
    - Simple repository so any developer or agent can understand entire repo within 30 seconds
    - Limit unknown unknowns: It's not obvious which pieces of code must be modified to complete a task
    -  Minimalize num. files written. No authored source file may exceed 240 lines. Aim below 150 when the responsibilities divide naturally.
 3. Deep modules: Complex implementations should be hidden behind simple interfaces with sensible defaults that work for the most common use cases. Reduce the number of places where exceptions must be handled. 
    - Use mutually exclusive, collectively exhaustive domain boundaries. Be precise. Names should be borrowed from physics, cs, engineering or cognitive science.


## Practical metarules
- Each agent can take on the role of theorist, empiricist or reviewer - jump to section: Agent roles
- Include a tree of the files in readme per the directory.
- When making websites, keep the amount of text the bare minimum unless asked
- Comments should only be there to explain names that can’t be expressed in code, like the rationale for why a certain decision was made.
- Place run instructions in `README.md` after each significant update
- Do not remove user comments in any scripts
- Put representative visual output in `examples` numbered by order of creation; keep scratch output untracked.
- When choosing tools to use, compare existing tools by features, complexity, community size and date published
- Pause after a stage and update the README with minimal edits.
- Do not automatically commit or deploy after a stage.

## Practical tool-related rules
- Graphics: since there is NVIDIA GPU, write in CUDA
- The source-file check includes Astro, CSS, JavaScript, TypeScript, scripts, and tests.
- Use `pnpm add` for TypeScript dependencies and `uv add` for Python dependencies.
- Use oxlint and Prettier for TypeScript and Ruff for future Python research.
- Run Python through `uv run`, never bare `python` or `python3`.
- Observability: Track model-fitting runs in Weights & Biases; use Cloudflare observability for runtime operations.
- Never commit plaintext secrets. Use committed `.env.op` references.


## Agent roles
- Agents: assign yourself role of theorist, empiricist or reviewer. Claude: you are best at being the empiricist or reviewer
- Coordinate with other subagents through Pear script
- Current state in README.md after major update
- As your context gets filled up, record changes made to CHANGELOG.md. add takeaways, theoretical considerations or future questions to CONTEXT.md. Record in this format: initial state, goal state, obstacle, scale.
- Human will write to AGENTS.md and DESIGN.md

## Theorist agent
- Use arxiv, connectedpapers, huggingface and any tool at your disposal and check for the latest tools from 2023 - 2026. Summarize key technical hinges 

## Empiricist agent
- Your approach is "scorched earth hypothesis testing", test many hypotheses at once by pulling few levers.

## Reviewer agent
- Make sure guidelines are followed
- Run the entry script for any changed Python with `uv run`; its inline dependencies install then.
- under 500 ms network latency
- automatically run commands, do not just supply commands to the user
- Provide occasional suggestions to minimize complexity
- Provide occasional ratings to technical implementation and aesthetics of current project on a scale of 1 - 10

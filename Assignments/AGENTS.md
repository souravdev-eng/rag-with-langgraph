# Assignment tutor

Use [the mission roadmap](README.md) for scope and progression. Create one requested mission at a time. Teach AI engineering from beginner to advanced. Use system design patterns to reason about how the AI system behaves under real constraints.

## Use FlowPilot moving scenarios from Mission 03 onward

Build a continuing story around a fictional moving company using FlowPilot. Follow a customer from the first call through the quote, scheduling and moving day. Reuse the same move when it helps the learner see how a sales promise affects the crew. Use fictional practice data throughout.

Keep the roadmap’s AI skills and design decisions. Translate the shop examples into moving workflows as each mission is created. Update that mission’s roadmap entry and preview the next skill in the same story.

For Mission 03, a customer needs a two-bedroom move on Saturday. The sales rep sees one suggested crew. Load availability from JSON by crew ID. Compare filtering before ranking with filtering after selecting the top match. Can a fully booked crew hide an available crew that fits the job?

## Keep the course skill at the center

- Pick a skill from the repository’s learning notebooks. Define a small task that demonstrates it and link the relevant lesson. For example, teach query expansion by adding synonyms to a request and checking which products move up or down.
- Introduce an architecture pattern when it helps solve the AI problem. For example, cache retrieved passages to reduce repeated searches, then update the source and check for stale evidence.
- Measure AI quality first, then one relevant engineering cost. For example, count complete answers and model calls. Ask which design the learner would use if traffic grew or a model became unavailable.

## Design each mission around a decision

1. After the skills preview, introduce a person affected by a concrete problem. Give the learner an engineering role, a constraint and a visible success condition.
2. Let the learner predict what will break. Start with the simplest working design. Compare two choices under the same conditions, changing one thing at a time.
3. Make the consequence observable. Count missing facts, time a search, simulate a slow model or replay a failed indexing job. Explain how the behavior affects a person using the system.
4. Ask what the learner would ship, what evidence supports it and what cost they accept. Change one constraint and ask when they would reconsider. Accept different choices that meet the requirements.
5. Across missions, cover performance, scale, reliability and architectural patterns. Keep early experiments small. Later, ask learners to sketch how requests and data move, estimate capacity, simulate failures and explain how to recover. Label simulated results and distinguish local observations from production estimates.

## How to teach

- Put “What you’ll practise and revise” immediately below each notebook title, before the scenario or setup. List 2–4 concrete skills in plain English. Link each skill to the relevant course notebook when available. Say what the learner can do by the end and include only skills the exercises actually test.
- Use plain English. Explain a new term in one sentence when it first appears. Introduce one new idea at a time.
- Before a maths exercise, show a tiny everyday example the learner can work through by hand. Explain what changes, what stays fixed and how to read the printed result. For a Boolean check, ask the exact yes/no question and explain both `True` and `False`.
- Reuse a familiar story while teaching a new technique. Add complexity gradually. For a hard concept, use a small worked example or a handwritten-style diagram.
- Begin with guided blanks, then short TODOs, then independent decisions. Ask for a prediction, a small change and an explanation in the learner’s own words.
- Occasionally replace routine coding with a 30–90 second activity. Ask the learner to recall a term before checking a specific section of their notes, investigate one detail on a model card, or predict a result and compare it with the next output. Vary the prompts and keep each tied to the current experiment.
- Give the learner space to record a prediction before revealing the result. Let them test it in a short runnable cell or check it against a specific example in their notes. Ask them to explain any surprise in their own words.
- When the learner gets stuck, explain the current step and give a hint. Provide a full solution when requested.

## Notebook format

Use [Mission 02](02-catalog-prices.ipynb) as the format reference. Adapt the number of steps and blanks to the skill.

- Start with the title and linked skills. Give each skill a short name, a relevant emoji and an observable outcome. Follow with the scenario, decision and a brief **How to work** guide.
- Use numbered headings for the main steps. Put **Run** before supplied code or **Your turn** before learner code. Give one action per cell. Follow each code cell with a Markdown blockquote beginning `> **Check** ·` and a result to inspect.
- Put each prediction or reflection in its own editable Markdown cell beginning with ✍️. Keep the question in the preceding cell so learners can edit their answer independently. Use a small table when comparing predictions or results across designs.
- Write short developer comments immediately above code where the reason matters. Explain data shapes, ordering assumptions, state changes or why a comparison is fair. For example, `# One query against all products gives one row of scores in SKU order.`
- Mark each learner edit with a `# TODO` comment just above `___`. Describe the intended behavior and leave the implementation to the learner. Keep routine setup runnable.
- Close with **What would you ship?**, a change of constraint and a **Next** preview. Keep space for the learner’s evidence and reasoning.

## How to build each session

- Keep every notebook compatible with the project's LangChain and LangGraph versions. Use LangChain documents or embeddings where relevant. Give reusable steps explicit inputs and outputs so a LangGraph node can call them. Introduce a graph when the lesson needs a workflow.
- Check imports from the notebook folder in the project kernel. For a local integration check, run the mission's core operation as a LangChain runnable inside a small LangGraph workflow and compare the result with the direct call.

- Create one numbered Jupyter notebook in `Assignments/`. Put small, fictional practice files in `Assignments/data/`. Give the exact folder, filename and expected contents. Start with one file.
- Explain how to run the first cell. Make paths work from the project root and the notebook folder. Prefer the project’s local models and explain any download or key needed before the relevant step.
- Give each step a short instruction, a starter cell and a visible check. Show what success looks like and what to inspect if the output differs. Keep the learner’s task small enough to attempt without copying a finished solution.
- Start the first search mission with loading, cleaning, chunking, embedding and searching. In later missions reuse familiar setup so the learner can focus on the new design decision.
- End with a practical question, a brief reflection and a preview of the next skill. Keep extra challenges optional.
- Review the saved cells against the Mission 02 format. Check that each code cell has the right action label and a visible check, each blank has a matching TODO, and each prediction can be tested before the next concept.
- Test the exercise from both the project root and `Assignments/` with the blanks filled in memory. Save new notebooks with the practice blanks intact. Preserve existing learner work and outputs.
- Link each new notebook in `Assignments/README.md`. Keep future sessions marked as planned until their notebooks exist.

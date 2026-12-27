# AI engineering missions

You’re building an AI assistant for an electronics shop. Start with [a single customer return](01-product-search.ipynb). Later you’ll teach the assistant to search multiple sources, check its evidence and handle a rush of requests. Missions 01–02 are ready. Missions 03–15 are planned.

Each mission revisits an AI skill from the course notebooks. You’ll use system design patterns to test a trade-off. For example, saving an answer can make the next reply faster. What happens when the return policy changes?

## Beginner · Make one customer’s request work

| Mission | What you’ll learn | Decision to test |
|---|---|---|
| [01 · The missing receipt](01-product-search.ipynb) | Load and clean a guide, split it into chunks and search by meaning using embeddings. | The screen shows one result. Do 60 or 100 characters keep all the return instructions together? |
| [02 · The price changed overnight](02-catalog-prices.ipynb) | Read catalog rows from a CSV file and keep prices separate from searchable text. | Change one price. Can you show the new price without rebuilding every embedding? |
| 03 · The stock count vanished | Load JSON stock counts and filter search results by product ID. | Compare checking availability before and after ranking. Can a sold-out item push an available match off the screen? |
| 04 · The warning got cut off | Repeat a few words between neighboring chunks, called overlap. | Keep a safety warning beside its instruction. How many extra characters did you store? |
| 05 · The shop sells no bicycles | Compare two embedding models on the same set of questions, including questions the guide cannot answer. | For each model, choose a minimum similarity score. Count useful matches lost and irrelevant ones shown. |

## Intermediate · Keep search fast and useful as the shop grows

| Mission | What you’ll learn | Decision to test |
|---|---|---|
| 06 · Search after a restart | Save a searchable index on disk and reload it. | Time rebuilding versus reopening. Update one policy and check which version customers see. |
| 07 · Two ways to find a part | Combine exact keyword search with search by meaning. | Try part codes and everyday descriptions. Does combining searches find enough extra correct parts to justify the extra time? |
| 08 · The customer asks for “buds” | Practise query expansion by adding related terms to a search. | Compare the original and expanded results. Did you find more earbuds? Did charging cases slip into the results? |
| 09 · The assistant invents a refund | Use retrieved passages to write an answer and cite the evidence. | Remove a policy paragraph. Which claims can the assistant still make? |
| 10 · The sale starts at noon | Save common answers in a cache so repeat requests avoid work. | Replay 100 requests and change a policy halfway through. Count work saved and outdated replies served. |

## Advanced · Build and evaluate an AI assistant under pressure

| Mission | What you’ll learn | Decision to test |
|---|---|---|
| 11 · A thousand manuals arrive | Put documents in a queue and send batches of text to the embedding model. | Stop a worker midway and restart it. Compare indexing time and count missing or duplicate passages. |
| 12 · The assistant picks the wrong tool | Build a LangGraph workflow that routes questions to policy search or a live stock lookup. | Compare calling both tools with letting the assistant choose. Count correct replies and unnecessary calls. |
| 13 · One question needs two sources | Break a question into searches and combine the evidence. | Ask whether an item is available and returnable. Delay one search and compare running them together with running them in sequence. |
| 14 · The first result is misleading | Check retrieved evidence and let the assistant rewrite its question and retry once. | Compare correct answers and extra model calls. When should the assistant ask for clarification? |
| 15 · Black Friday rehearsal | Evaluate the full assistant on a fixed set of customer questions. | Simulate ten times the traffic and a model outage. Which fallback preserves the most supported answers within your time and cost limits? |

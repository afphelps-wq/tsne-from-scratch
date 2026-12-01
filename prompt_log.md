# Prompt log

Prompts are quoted verbatim, typos included. Lines marked **[AI-written summary]** were written by the AI to note what each answer gave me; they are not my words.

## Tools and models

| Tool | Model | Job |
|---|---|---|
| Claude (claude.ai Projects) | <fill in model> | Project ideation and concept Q&A about t-SNE |
| Claude Code (desktop app, on my Mac) | <fill in model> | Repo skeleton, CI workflow, GitHub Pages setup, writing this log |

No algorithm code has been written by AI. `computeP` and the other t-SNE functions are mine to implement. The helper-function design below came from my own outline, refined by AI.

## Day 1 — Mon 11/30 (times ET)

**2:53pm** (Claude)
> [assignment spec pasted] I first need to decide on a creative idea. so that is what the chat is about for now.

**[AI-written summary]** Brainstormed project ideas that fit the Project 3 requirements.

**5:10pm** (Claude)
> what about a seurat object explorer that uses a sophisticated algorithm to do it

**[AI-written summary]** Discussed the Seurat explorer idea and what algorithm it could be built around.

**5:11pm** (Claude)
> actually scratch that I want to build something off of a cool algorthm

**[AI-written summary]** Suggested algorithm-centered project options.

**5:12pm** (Claude)
> what is t SNE

**[AI-written summary]** Explained t-SNE at a high level.

**5:13pm** (Claude)
> how is t SNE better than UMAP

**[AI-written summary]** Compared t-SNE and UMAP strengths and weaknesses.

**5:14pm** (Claude)
> how does the algorithms differ mathematically

**[AI-written summary]** Walked through the mathematical differences between t-SNE and UMAP.

**5:15pm** (Claude)
> is there a way I could create my own algortithm that is better than both

**[AI-written summary]** Discussed whether a new algorithm was realistic in the project timeframe.

**5:20pm** (Claude) — chose "t-SNE from scratch" from the options offered (button choice).

**5:21pm** (Claude)
> ok whats the first step

**[AI-written summary]** Laid out the first steps, starting with a repo skeleton and CI.

**5:22pm** (Claude, handed to Claude Code)
> set up a repo skeleton and CI

**[AI-written summary]** Claude Code created this repo: placeholder `index.html`, a `computeP` stub with a TODO, one entropy test (expected to fail until I implement `computeP`), a GitHub Actions CI workflow, heading-only README and REFLECTION, this log, and GitHub Pages.

**5:41pm** (Claude)
> ok now I'm going to ask some clarifying questions so I know how to implement this. First of all the definition of tSNE is to take a high dimensional dataset and reduce it into a low dimensional graph. And then preserve clustering through the reduction into lower dimensions. My first question is how the high dimensional dataset is implemeneted? Is it a graph?

**[AI-written summary]** Corrected my framing: the output is an embedding, and t-SNE preserves local neighborhoods rather than clustering. The input is an N×D matrix, usually reduced with PCA to about 50 dimensions first.

**5:44pm** (Claude)
> ok so I have an Nx D matrix show me an example of how I can visualize that

**[AI-written summary]** Showed an example N×D matrix (cells by genes).

**5:45pm** (Claude)
> what does the number mean

**[AI-written summary]** Explained what each entry in the matrix represents.

**5:47pm** (Claude)
> ok so then the next step of t-SNE once I have this input is to determine the similarity of each point. So this would involve measuring the distance between each cell using the distance matrix? And then ploting each cell with another cell on a normal curve then drawing a line from the point to the curve to get the unscaled similarity and then once you've gotten all the similarity scores, scale so it sums up to 1?

**[AI-written summary]** Corrected: each point gets its own σᵢ found by binary search on perplexity, each row is normalized separately, and the matrix is symmetrized afterwards.

**5:52pm** (Claude)
> what is target in the binary search calculation

**[AI-written summary]** Explained that the target is the entropy log2(perplexity).

**5:53pm** (Claude)
> how does a user pick perplexity

**[AI-written summary]** Explained typical perplexity ranges and how it trades local versus broader structure.

**6:00pm** (Claude)
> ok then after caluclating do you randomely project the unscaled similarity scores onto a matrix and recaluclate similarity scores for each point and use a t-distribution to find unscaled similarity scores and scale them and then slowly make moves through attractions and repulsions that were calculated from the similarity score?

**[AI-written summary]** Corrected: Y is randomly initialized (the scores are not projected), P stays fixed, Q is normalized globally, and points move by gradient descent with momentum and early exaggeration.

**6:03pm** (Claude)
> ok so now in order to implement this I'm trying to outline all the helper functions I need. I'm assuming I need something that passes in the high dimensional matrix NxD and the calculates the similarity of all the points in it which should end up with a matrix of similarityies and maybe a seperate helper function that implements the binary search approach? ANd then a seperate function that intitializes Y as a Nx2 matrix with random positions and then allows for the repeated calcualation of similarity scores using a t-distribution?

**[AI-written summary]** Refined my outline into a list of helper functions.

**6:04pm** (Claude)
> for each helper function add a lot more detail for the parameters and what the function does and the out put

**[AI-written summary]** Expanded each helper with its parameters, behavior and output.

**6:08pm** (Claude)
> what is a Float64Array(N) and what does it mean to have H be the entropy of it

**[AI-written summary]** Explained JavaScript typed arrays and the entropy of a probability row.

**6:09pm** (Claude)
> what if I did this all in C instead of javascript

**[AI-written summary]** Advised against it because of the WebAssembly toolchain cost; noted it as a possible stretch goal.

**6:23pm** (Claude)
> could I do this all in python?

**[AI-written summary]** Gave options (Pyodide, Streamlit, Flask). I chose to stay in JavaScript.

**6:28pm** (Claude, handed to Claude Code)
> add these prompts so far into a prompt log

> add to the project directory

**[AI-written summary]** Claude Code wrote this file.


**8:10pm**(Claude)
>so now how that I have this written should I add these function: Metrics (test 5 and the stretch slider) 14. knnIndices(Dsq, k)In: any distance matrix and k.Does: finds the k nearest neighbors of each point, excluding the point itself.Out: N arrays of k indices.15. trustworthiness(Dhigh, Dlow, k = 10)In: high-D and 2D distances.Does: penalizes 2D neighbors that aren't high-D neighbors, by their high-D rank. It's the same formula as scikit-learn's.Out: a number in [0, 1].16. knnPreservation(Dhigh, Dlow, k = 10)In: the same two distance matrices.Does: the average share of each point's k neighbors that are kept in 2D.

**[AI-written summary]** Explained how to implement functions
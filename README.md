# Cellscape
Cellscape is a browser implementation of multiple different machine learning algoirthms, most notabily tSNE, that animates the embedding as it optimizes. The webpage is made to model dimensionality reduction on single cell RNA-seq. The default run is on PBMC3k (2, 638 human blood cells, 10x genomics). The user can also upload a data set. The site is at https://afphelps-wq.github.io/tsne-from-scratch/

## Features 
-It runs t-SNE step by step in the browser and animates each iteration
-It lets you change the perplexity, learning rate, and early exaggeration and watch how the map responds. 
-It scores each embedding with KL divergence and trustworthiness and kNN preservation. 
-It allows you to compare embeddings with UMAP, sciVIS, and SIFA algorithms side by side. 
-A WebGL rendered with pan and zoom

## Algorithms 
-t-SNE: a Gaussian P with σᵢ found by binary search on perplexity, a Student-t Q, KL gradient descent, and early exaggeration.
- U-MAP: fuzzy kNN graph, spectral initialization, and attraction and repulsion with negative sampling.
-scvis a variational autoencoder with a t-SNE-style loss on its 2D latent space.
- ZIFA zero-inflated factor analysis fit with EM.
## Compare tab 
- Runs the four methods on the same data side-by-side 
- Scores each embedding KL divergence, trustworthiness, and kNN preservation 
- Shows wherre each method may distort local neighborhoods

## Ellie
- Ellie is an optional addition which is an Electron app for macOS. 
- It knows hte site's live stats including the dataset, cell count, KL and trusworthiness and can comment on your runs
- It can also read your active Chrome tab, including the page content, so she can talk about the paper you're reading and point you to its data set
- It can look in /Download for datasests you've downloaded 
- You can tell her to go away and she walks off screen. You can bring her back from the menu bar icon
- There are 6 poses that she can do: walking, sitting, peeking from screen edges, sleeping. I also tried to make her personality kind of fun. 
- There is a wake Ellie button on the site
- You have to run it on your own Claude API key, which is stored int eh macOS keychain

## How to run it

## How t-SNE works
- I hand wrote a lot of the t-SNE algorithm with the help of AI but here are some basics of how it works: 
- each cell gets a Gaussian of width σᵢ, chosen so the row's entropy equals log₂(perplexity). The rows are normalized, then symmetrized.
- points start as a tiny random 2D scatter (std 1e-4), and similarities between them use a heavy-tailed Student-t kernel.
- gradient descent minimizes KL(P‖Q). Neighbors attract and everything else repels.
- Early exaggeration scales up P at first, so clusters form before the fine structure settles.

## Run locally
```bash
git clone https://github.com/afphelps-wq/tsne-from-scratch.git
cd tsne-from-scratch
npx serve .            # static site, no build step
npm install && npm test
```
```bash
cd pet && npm install && npm start
```
Go to 🐘 > Set API key…, then 🐘 > Open visualizer once so Chrome remembers her.
## Testing
- I conducted 453 site unit tests and 21 Ellie test, and a Playwrite end-toend suite. CI runs on every PR, and Github Pages deploys from main

## References
- van der Maaten & Hinton, *Visualizing Data using t-SNE*, JMLR 2008.
- McInnes et al., *UMAP*, 2018.
- Ding et al., *scvis*, Nature Communications 2018.
- Pierson & Yau, *ZIFA*, Genome Biology 2015.
## What I learned
- I learned a lot about different algorithms and what their tradoff were 
- I found it surprisingly maneagable to implement t-SNE and really enjoyed the process of trying to understand the math behind it as well as breaking down each component of the algorithm into helper functions. 
- I wanted to create a web page the challenged myself from a science/ math perspective but also had a fun element to it which is where Ellie came in. I thought it would be fun to include a buddy to walk around and guide you throughout your experience laerning about different algorithms and trying out your own datasets. 
- I learned that designing a UI that I like is probably my least favorite part because I can be pretty picky with designs I like, AI isn't very good at designing, and I always have the least time to do it. 


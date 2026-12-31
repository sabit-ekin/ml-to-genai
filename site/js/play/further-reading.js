/* Playgrounds: "Further reading" under each lab, after "Things to try" (instructor, Dec 2026).
   window.PG_READING[slug] = 2 to 6 entries [kind, title, authors and place, link or '', why read it], the easiest first.
   kind: 'web' (an article or interactive page), 'book', 'paper', 'docs' (a manual or code).
   app.js (addReading) puts the list on the page. Every link is checked by tools/check_links.py. Cite only works that exist,
   and name a book's chapters by number only when checked. */
(function () {
  const DL = 'https://www.deeplearningbook.org/', BB = 'https://www.bishopbook.com/', ISL = 'https://www.statlearning.com/', ESL = 'https://hastie.su.domains/ElemStatLearn/', AIMA = 'https://aima.cs.berkeley.edu/', SLP = 'https://web.stanford.edu/~jurafsky/slp3/';
  const ax = id => 'https://arxiv.org/abs/' + id;
  const GBC = 'I. Goodfellow, Y. Bengio, A. Courville, MIT Press, 2016', BI = 'C. M. Bishop, H. Bishop, Springer, 2024', JWHT = 'G. James, D. Witten, T. Hastie, R. Tibshirani, Springer, 2nd ed., 2021', HTF = 'T. Hastie, R. Tibshirani, J. Friedman, Springer, 2nd ed., 2009', RN = 'S. Russell, P. Norvig, Pearson, 4th ed., 2020';

  window.PG_READING = {
    classify: [
      ['web', 'A visual introduction to machine learning', 'S. Yee, T. Chu, R2D3', 'https://r2d3.us/visual-intro-to-machine-learning-part-1/', 'A decision tree grows on real data as you scroll. A good first read.'],
      ['docs', 'Classifier comparison', 'scikit-learn examples', 'https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html', 'Many of the lab’s classifiers side by side on three small datasets, with the code.'],
      ['book', 'An Introduction to Statistical Learning', `${JWHT}. Chapters 4, 8 and 9`, ISL, 'Logistic regression, discriminant analysis, trees, boosting and support vector machines with little math. Free online.'],
      ['book', 'The Elements of Statistical Learning', `${HTF}. Chapters 4, 9, 10, 12 and 15`, ESL, 'The same methods with their full derivations. Free online.'],
      ['paper', 'Why do tree-based models still outperform deep learning on typical tabular data?', 'L. Grinsztajn, E. Oyallon, G. Varoquaux, NeurIPS 2022', ax('2207.08815'), 'Which method to try first on a table, tested on 45 datasets.']
    ],
    optimize: [
      ['web', 'Why momentum really works', 'G. Goh, Distill, 2017', 'https://distill.pub/2017/momentum/', 'Interactive pictures of how the learning rate and momentum decide between slow, fast and unstable.'],
      ['web', 'An overview of gradient descent optimization algorithms', 'S. Ruder, 2016', 'https://www.ruder.io/optimizing-gradient-descent/', 'The optimizers of this lab in one article, each with its update rule and the reason it was invented.'],
      ['book', 'Deep Learning', `${GBC}. Chapter 8`, DL, 'Why training a deep network is harder than walking down a simple valley. Free online.'],
      ['paper', 'Adam: a method for stochastic optimization', 'D. P. Kingma, J. Ba, ICLR 2015', ax('1412.6980'), 'The original paper: short, with the algorithm on its second page.'],
      ['book', 'Convex Optimization', 'S. Boyd, L. Vandenberghe, Cambridge University Press, 2004. Chapter 9', 'https://web.stanford.edu/~boyd/cvxbook/', 'Gradient descent and Newton’s method with proofs of how fast they converge. Free online.']
    ],
    world: [
      ['web', 'But what is a neural network?', 'G. Sanderson, 3Blue1Brown', 'https://www.3blue1brown.com/lessons/neural-networks', 'The same idea as this world, a network that reads digits, told as an animated story.'],
      ['web', 'Neural Networks and Deep Learning', 'M. Nielsen, 2015. Chapters 1 and 2', 'http://neuralnetworksanddeeplearning.com/chap1.html', 'Builds a digit reader from nothing, with the code and a calm explanation of backpropagation.'],
      ['web', 'Zoom in: an introduction to circuits', 'C. Olah et al., Distill, 2020', 'https://distill.pub/2020/circuits/zoom-in/', 'Researchers look inside a large vision network, neuron by neuron and connection by connection.'],
      ['book', 'Deep Learning', `${GBC}. Chapter 6`, DL, 'Layers, activations and backpropagation in one careful chapter. Free online.']
    ],
    neural: [
      ['web', 'Neural networks', 'G. Sanderson, 3Blue1Brown', 'https://www.3blue1brown.com/topics/neural-networks', 'Animated lessons on what a network computes, gradient descent and backpropagation.'],
      ['web', 'Calculus on computational graphs: backpropagation', 'C. Olah, 2015', 'https://colah.github.io/posts/2015-08-Backprop/', 'The chain rule drawn as a graph. It shows why going backward is so much cheaper than going forward.'],
      ['book', 'Deep Learning', `${GBC}. Chapter 6`, DL, 'Layers, activations and backpropagation in one careful chapter. Free online.'],
      ['paper', 'Understanding the difficulty of training deep feedforward neural networks', 'X. Glorot, Y. Bengio, AISTATS 2010', 'https://proceedings.mlr.press/v9/glorot10a.html', 'Why signals fade in deep networks, and the starting weights that prevent it.'],
      ['paper', 'Dropout: a simple way to prevent neural networks from overfitting', 'N. Srivastava et al., Journal of Machine Learning Research, 2014', 'https://www.jmlr.org/papers/v15/srivastava14a.html', 'The full story of the dropout switch in this lab, with many experiments.']
    ],
    activation: [
      ['web', 'A visual proof that neural nets can compute any function', 'M. Nielsen, Neural Networks and Deep Learning, 2015. Chapter 4', 'http://neuralnetworksanddeeplearning.com/chap4.html', 'Build curves from sigmoid neurons by hand, with small interactive figures. The best next step after “Neurons added up”.'],
      ['web', 'Neural networks, part 1: commonly used activation functions', 'Stanford course CS231n, notes', 'https://cs231n.github.io/neural-networks-1/#actfun', 'One short paragraph with the good and the bad side of each function.'],
      ['book', 'Deep Learning', `${GBC}. Sections 6.2 and 6.3`, DL, 'Which output units fit which question, and why ReLU became the usual hidden unit. Free online.'],
      ['paper', 'Gaussian error linear units (GELUs)', 'D. Hendrycks, K. Gimpel, 2016', ax('1606.08415'), 'The short paper behind the function in most transformers.'],
      ['paper', 'Activation functions in deep learning: a comprehensive survey and benchmark', 'S. R. Dubey, S. K. Singh, B. B. Chaudhuri, Neurocomputing, 2022', ax('2109.14545'), 'Many more functions in one family tree, compared on images, text and speech.']
    ],
    loss: [
      ['web', 'Improving the way neural networks learn', 'M. Nielsen, Neural Networks and Deep Learning, 2015. Chapter 3', 'http://neuralnetworksanddeeplearning.com/chap3.html', 'Why squared error learns slowly from a sure mistake and cross-entropy does not, with small animations.'],
      ['web', 'Linear classification: support vector machine and softmax', 'Stanford course CS231n, notes', 'https://cs231n.github.io/linear-classify/', 'Hinge loss and cross-entropy side by side, with worked numbers.'],
      ['docs', 'Quantile regression', 'scikit-learn examples', 'https://scikit-learn.org/stable/auto_examples/linear_model/plot_quantile_regression.html', 'Low, middle and high lines on data with outliers, with the Python code.'],
      ['paper', 'When does label smoothing help?', 'R. Müller, S. Kornblith, G. Hinton, NeurIPS 2019', ax('1906.02629'), 'What a softer target does inside a network, with clear pictures.'],
      ['paper', 'A survey and taxonomy of loss functions in machine learning', 'L. Ciampiconi, A. Elwood, M. Leonardi, A. Mohamed, A. Rozza, 2023', ax('2301.05579'), '43 losses sorted by task. Good for looking one up.']
    ],
    designer: [
      ['web', 'A recipe for training neural networks', 'A. Karpathy, 2019', 'https://karpathy.github.io/2019/04/25/recipe/', 'What to do first, second and third in a real project. It starts with the data and a simple baseline, as this lab does.'],
      ['docs', 'Build the neural network', 'PyTorch tutorials', 'https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html', 'How to read and change the code that this lab gives you.'],
      ['web', 'Deep learning tuning playbook', 'V. Godbole, G. E. Dahl, J. Gilmer, C. J. Shallue, Z. Nado, 2023', 'https://github.com/google-research/tuning_playbook', 'What to change next when the first design works, and how to compare runs fairly.'],
      ['book', 'Deep Learning', `${GBC}. Chapter 11`, DL, 'Practical method: metrics, baselines, more data or a better model, and debugging. Free online.'],
      ['paper', 'Why do tree-based models still outperform deep learning on typical tabular data?', 'L. Grinsztajn, E. Oyallon, G. Varoquaux, NeurIPS 2022', ax('2207.08815'), 'The evidence behind the advice to try boosted trees first on a table.']
    ],
    cluster: [
      ['web', 'Visualizing k-means clustering', 'N. Harris', 'https://www.naftaliharris.com/blog/visualizing-k-means-clustering/', 'Place the first centers yourself and step through the algorithm. A second page does the same for DBSCAN.'],
      ['book', 'An Introduction to Statistical Learning', `${JWHT}. Section 12.4`, ISL, 'k-means and hierarchical clustering with worked pictures, and advice on what to trust. Free online.'],
      ['docs', 'Clustering', 'scikit-learn user guide', 'https://scikit-learn.org/stable/modules/clustering.html', 'A table of when each method fits, and how to run all of them in Python.'],
      ['paper', 'A tutorial on spectral clustering', 'U. von Luxburg, Statistics and Computing, 2007', ax('0711.0189'), 'The clearest explanation of why eigenvectors of a graph reveal its groups.'],
      ['paper', 'DBSCAN revisited, revisited: why and how you should (still) use DBSCAN', 'E. Schubert et al., ACM Transactions on Database Systems, 2017', 'https://doi.org/10.1145/3068335', 'How to choose ε and the minimum number of points, by a team that includes its inventors.'],
      ['book', 'Deep Learning: Foundations and Concepts', `${BI}. Chapter 15`, BB, 'Gaussian mixtures and the expectation–maximization steps, derived in full.']
    ],
    dimred: [
      ['web', 'Principal component analysis explained visually', 'V. Powell, L. Lehe, Setosa', 'https://setosa.io/ev/principal-component-analysis/', 'Drag points and watch the axes turn. Five minutes.'],
      ['web', 'How to use t-SNE effectively', 'M. Wattenberg, F. Viégas, I. Johnson, Distill, 2016', 'https://distill.pub/2016/misread-tsne/', 'What cluster sizes and gaps in a t-SNE picture do not mean. Read this before you show one to anybody.'],
      ['docs', 'Manifold learning', 'scikit-learn user guide', 'https://scikit-learn.org/stable/modules/manifold.html', 'Isomap, multidimensional scaling and t-SNE compared, with code and practical tips.'],
      ['paper', 'Principal component analysis: a review and recent developments', 'I. T. Jolliffe, J. Cadima, Philosophical Transactions of the Royal Society A, 2016', 'https://doi.org/10.1098/rsta.2015.0202', 'A readable review of the method and its newer variants.'],
      ['paper', 'A global geometric framework for nonlinear dimensionality reduction', 'J. B. Tenenbaum, V. de Silva, J. C. Langford, Science, 2000', 'https://doi.org/10.1126/science.290.5500.2319', 'The Isomap paper, with the Swiss roll you unrolled in the lab.'],
      ['paper', 'Visualizing data using t-SNE', 'L. van der Maaten, G. Hinton, Journal of Machine Learning Research, 2008', 'https://www.jmlr.org/papers/v9/vandermaaten08a.html', 'The original paper. It explains why earlier methods crowd the points in the middle.']
    ],
    rl: [
      ['web', 'Gridworld with dynamic programming', 'A. Karpathy, REINFORCEjs', 'https://cs.stanford.edu/people/karpathy/reinforcejs/gridworld_dp.html', 'Another grid world to play with, next to the few lines of code that solve it.'],
      ['book', 'Reinforcement Learning: An Introduction', 'R. S. Sutton, A. G. Barto, MIT Press, 2nd ed., 2018. Chapters 3 to 6 and 8', 'http://incompleteideas.net/book/the-book-2nd.html', 'The standard book. The cliff, the windy grid and Dyna-Q in this lab come from it. Free online.'],
      ['book', 'Artificial Intelligence: A Modern Approach', `${RN}. Chapters 17 and 22`, AIMA, 'The 4 × 3 world of this lab, worked out step by step.'],
      ['paper', 'Q-learning', 'C. J. C. H. Watkins, P. Dayan, Machine Learning, 1992', 'https://doi.org/10.1007/BF00992698', 'The proof that Q-learning finds the best policy, and what it assumes.'],
      ['docs', 'Spinning Up in Deep RL', 'OpenAI', 'https://spinningup.openai.com/', 'The next step: replace the table by a neural network. Explanations and code.']
    ],
    search: [
      ['web', 'Introduction to the A* algorithm', 'A. Patel, Red Blob Games', 'https://www.redblobgames.com/pathfinding/a-star/introduction.html', 'Breadth-first search, uniform-cost search and A* built up in small interactive steps.'],
      ['web', 'Amit’s A* pages', 'A. Patel', 'https://theory.stanford.edu/~amitp/GameProgramming/', 'Practical advice from games: heuristics, ties and maps that change.'],
      ['book', 'Artificial Intelligence: A Modern Approach', `${RN}. The chapters on solving problems by searching and on adversarial search and games`, AIMA, 'Every search in this lab, with proofs of when it finds the best path or move.'],
      ['paper', 'A formal basis for the heuristic determination of minimum cost paths', 'P. E. Hart, N. J. Nilsson, B. Raphael, IEEE Transactions on Systems Science and Cybernetics, 1968', 'https://doi.org/10.1109/TSSC.1968.300136', 'The paper that introduced A*.'],
      ['paper', 'An analysis of alpha-beta pruning', 'D. E. Knuth, R. W. Moore, Artificial Intelligence, 1975', 'https://doi.org/10.1016/0004-3702(75)90019-3', 'How many leaves alpha-beta must look at when the moves are ordered well or badly.']
    ],
    generative: [
      ['web', 'Diffusion Explainer', 'Polo Club of Data Science, Georgia Tech', 'https://poloclub.github.io/diffusion-explainer/', 'Watch a text-to-image model remove noise step by step.'],
      ['web', 'Generative modeling by estimating gradients of the data distribution', 'Y. Song, 2021', 'https://yang-song.net/blog/2021/score/', 'The score function, from the idea to working samplers, by one of its inventors.'],
      ['web', 'What are diffusion models?', 'L. Weng, 2021', 'https://lilianweng.github.io/posts/2021-07-11-diffusion-models/', 'The derivations in one place, for when you want the algebra.'],
      ['book', 'Deep Learning: Foundations and Concepts', `${BI}. Chapters 17, 19 and 20`, BB, 'Adversarial networks, variational autoencoders and diffusion in the same notation.'],
      ['paper', 'Denoising diffusion probabilistic models', 'J. Ho, A. Jain, P. Abbeel, NeurIPS 2020', ax('2006.11239'), 'The paper behind the diffusion part of this lab. Its two algorithms fit in half a page.'],
      ['paper', 'Score-based generative modeling through stochastic differential equations', 'Y. Song et al., ICLR 2021', ax('2011.13456'), 'Why the random sampler and the smooth one (the probability-flow equation) lead to the same distribution.']
    ],
    cnn: [
      ['web', 'Image kernels explained visually', 'V. Powell, Setosa', 'https://setosa.io/ev/image-kernels/', 'Blur, sharpen and find edges on your own photo.'],
      ['web', 'CNN Explainer', 'Polo Club of Data Science, Georgia Tech', 'https://poloclub.github.io/cnn-explainer/', 'A trained network opened up, layer by layer.'],
      ['web', 'Convolutional networks', 'Stanford course CS231n, notes', 'https://cs231n.github.io/convolutional-networks/', 'Stride, padding, pooling and how real networks combine them.'],
      ['paper', 'A guide to convolution arithmetic for deep learning', 'V. Dumoulin, F. Visin, 2016', ax('1603.07285'), 'Output sizes for every mix of stride, padding and dilation, each with a drawing.'],
      ['web', 'Computing receptive fields of convolutional neural networks', 'A. Araujo, W. Norris, J. Sim, Distill, 2019', 'https://distill.pub/2019/computing-receptive-fields/', 'The formula behind the receptive-field view of this lab, for any stack of layers.'],
      ['book', 'Deep Learning', `${GBC}. Chapter 9`, DL, 'Why sharing weights works, and what pooling buys. Free online.']
    ],
    language: [
      ['web', 'Byte-pair encoding tokenization', 'Hugging Face LLM course', 'https://huggingface.co/learn/llm-course/chapter6/5', 'The merges of this lab worked by hand on five words, then in Python.'],
      ['web', 'How to generate text', 'P. von Platen, Hugging Face, 2020', 'https://huggingface.co/blog/how-to-generate', 'Greedy, beam search, top-k and top-p on a real model, with its actual output.'],
      ['book', 'Speech and Language Processing', 'D. Jurafsky, J. H. Martin, 3rd ed. draft. The chapters on tokens and on n-gram language models', SLP, 'Smoothing and perplexity, with counts from real text. Free online.'],
      ['paper', 'The curious case of neural text degeneration', 'A. Holtzman et al., ICLR 2020', ax('1904.09751'), 'Why the most likely text is dull and repeats itself, and the top-p rule that answers it.'],
      ['paper', 'Neural machine translation of rare words with subword units', 'R. Sennrich, B. Haddow, A. Birch, ACL 2016', ax('1508.07909'), 'The paper that brought byte-pair encoding to neural translation, and from there to language models.'],
      ['paper', 'Turning up the heat: min-p sampling for creative and coherent LLM outputs', 'M. N. Nguyen et al., ICLR 2025', ax('2407.01082'), 'The case for the min-p rule at high temperature.']
    ],
    attention: [
      ['web', 'The illustrated transformer', 'J. Alammar', 'https://jalammar.github.io/illustrated-transformer/', 'Queries, keys and values as colored boxes. The usual place to start.'],
      ['web', 'The annotated transformer', 'Harvard NLP', 'https://nlp.seas.harvard.edu/annotated-transformer/', 'The original paper next to working code, line by line.'],
      ['paper', 'Attention is all you need', 'A. Vaswani et al., NeurIPS 2017', ax('1706.03762'), 'The paper itself. After this lab, Section 3 should read easily.'],
      ['paper', 'What does BERT look at? An analysis of BERT’s attention', 'K. Clark et al., 2019', ax('1906.04341'), 'What single heads learn in a real model, and how much of it is grammar.'],
      ['book', 'Deep Learning: Foundations and Concepts', `${BI}. Chapter 12`, BB, 'Attention, several heads and position codes, derived from the start.']
    ],
    gpt: [
      ['web', 'LLM Visualization', 'B. Bycroft', 'https://bbycroft.net/llm', 'A walk through a small GPT in 3-D, one operation at a time.'],
      ['web', 'Transformer Explainer', 'Polo Club of Data Science, Georgia Tech', 'https://poloclub.github.io/transformer-explainer/', 'A flat picture like the one in this lab, with the real GPT-2 running in your browser. Type your own prompt.'],
      ['web', 'The illustrated GPT-2', 'J. Alammar, 2019', 'https://jalammar.github.io/illustrated-gpt2/', 'How a model that only looks back writes one token after another.'],
      ['docs', 'nanoGPT', 'A. Karpathy, GitHub', 'https://github.com/karpathy/nanoGPT', 'A complete GPT in about 300 lines of Python that you can train yourself.'],
      ['paper', 'Language models are unsupervised multitask learners', 'A. Radford et al., OpenAI, 2019', 'https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf', 'The GPT-2 paper: the same parts as in this lab, much larger.'],
      ['paper', 'A mathematical framework for transformer circuits', 'N. Elhage et al., Anthropic, 2021', 'https://transformer-circuits.pub/2021/framework/index.html', 'How to read the residual stream as a shared notebook. Harder, and worth it.']
    ],
    regression: [
      ['web', 'Linear regression', 'MLU-Explain, Amazon', 'https://mlu-explain.github.io/linear-regression/', 'Fit a line by hand, then see what the coefficients say.'],
      ['web', 'Model tuning and the bias-variance tradeoff', 'S. Yee, T. Chu, R2D3', 'https://r2d3.us/visual-intro-to-machine-learning-part-2/', 'Too simple against too flexible, told in pictures.'],
      ['book', 'An Introduction to Statistical Learning', `${JWHT}. Chapters 3, 6 and 7`, ISL, 'Least squares, ridge, lasso and curved fits, with examples to run. Free online.'],
      ['docs', 'Linear models', 'scikit-learn user guide', 'https://scikit-learn.org/stable/modules/linear_model.html', 'Every linear method of this lab, Huber included, and when to use it.'],
      ['paper', 'Regression shrinkage and selection via the lasso', 'R. Tibshirani, Journal of the Royal Statistical Society B, 1996', 'https://doi.org/10.1111/j.2517-6161.1996.tb02080.x', 'The original lasso paper, with the diamond picture that explains why weights become exactly zero.']
    ],
    bayes: [
      ['web', 'A visual exploration of Gaussian processes', 'J. Görtler, R. Kehlbeck, O. Deussen, Distill, 2019', 'https://distill.pub/2019/visual-exploration-gaussian-processes/', 'Add points and watch the uncertainty shrink. Try each kernel.'],
      ['web', 'The Markov-chain Monte Carlo interactive gallery', 'C. Feng', 'https://chi-feng.github.io/mcmc-demo/', 'More samplers on more target shapes than this lab has.'],
      ['book', 'Information Theory, Inference, and Learning Algorithms', 'D. J. C. MacKay, Cambridge University Press, 2003', 'https://www.inference.org.uk/mackay/itila/', 'A lively book with short chapters on Bayes’ rule and Monte Carlo methods. Free online.'],
      ['book', 'Gaussian Processes for Machine Learning', 'C. E. Rasmussen, C. K. I. Williams, MIT Press, 2006. Chapter 2', 'https://gaussianprocess.org/gpml/', 'The regression formulas of this lab, derived in two ways. Free online.'],
      ['paper', 'A conceptual introduction to Hamiltonian Monte Carlo', 'M. Betancourt, 2017', ax('1701.02434'), 'Why the sampler moves like a sliding puck. Pictures first, equations later.']
    ],
    pinn: [
      ['paper', 'Physics-informed machine learning', 'G. E. Karniadakis et al., Nature Reviews Physics, 2021', 'https://doi.org/10.1038/s42254-021-00314-5', 'An overview of the whole field: what works, where, and what is still open.'],
      ['paper', 'Physics informed deep learning (part I)', 'M. Raissi, P. Perdikaris, G. E. Karniadakis, 2017', ax('1711.10561'), 'The paper that made the method popular. Part II treats unknown constants, like the damping in this lab.'],
      ['docs', 'DeepXDE', 'L. Lu et al.', 'https://deepxde.readthedocs.io/', 'A Python library for these networks, with many solved examples.'],
      ['paper', 'Characterizing possible failure modes in physics-informed neural networks', 'A. S. Krishnapriyan et al., NeurIPS 2021', ax('2109.01050'), 'When the method gives a wrong answer, and why training is to blame.'],
      ['paper', 'Understanding and mitigating gradient pathologies in physics-informed neural networks', 'S. Wang, Y. Teng, P. Perdikaris, 2020', ax('2001.04536'), 'How to choose the weight λ automatically instead of with a slider.']
    ],
    explain: [
      ['book', 'Interpretable Machine Learning', 'C. Molnar, online book, 3rd ed.', 'https://christophm.github.io/interpretable-ml-book/', 'A short chapter for every method in this lab, each with its strengths and weaknesses. Free online.'],
      ['docs', 'SHAP documentation', 'S. Lundberg and contributors', 'https://shap.readthedocs.io/', 'The library used in practice, with example notebooks.'],
      ['paper', '“Why should I trust you?” Explaining the predictions of any classifier', 'M. T. Ribeiro, S. Singh, C. Guestrin, KDD 2016', ax('1602.04938'), 'The LIME paper. Its husky example shows a model that is right for the wrong reason.'],
      ['paper', 'A unified approach to interpreting model predictions', 'S. M. Lundberg, S.-I. Lee, NeurIPS 2017', ax('1705.07874'), 'How Shapley values connect several explanation methods.'],
      ['paper', 'Fooling LIME and SHAP: adversarial attacks on post hoc explanation methods', 'D. Slack et al., AIES 2020', ax('1911.02508'), 'A biased model that hides from both methods. Read it before you rely on an explanation.']
    ],
    calibrate: [
      ['docs', 'Probability calibration', 'scikit-learn user guide', 'https://scikit-learn.org/stable/modules/calibration.html', 'Reliability diagrams and the two classic fixes, with pictures and code.'],
      ['paper', 'A gentle introduction to conformal prediction and distribution-free uncertainty quantification', 'A. N. Angelopoulos, S. Bates, 2021', ax('2107.07511'), 'The best place to learn conformal prediction. It starts with a few lines of Python.'],
      ['paper', 'On calibration of modern neural networks', 'C. Guo et al., ICML 2017', ax('1706.04599'), 'Why deep networks are too sure of themselves, and how one number, the temperature, helps.'],
      ['paper', 'Predicting good probabilities with supervised learning', 'A. Niculescu-Mizil, R. Caruana, ICML 2005', 'https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf', 'Which kinds of model are badly calibrated from the start: ten methods compared.']
    ],
    evaluate: [
      ['web', 'ROC and AUC', 'MLU-Explain, Amazon', 'https://mlu-explain.github.io/roc-auc/', 'Slide the threshold and watch the curve being drawn.'],
      ['web', 'Cross-validation', 'MLU-Explain, Amazon', 'https://mlu-explain.github.io/cross-validation/', 'Folds in motion, with a clear picture of why one split is not enough.'],
      ['paper', 'An introduction to ROC analysis', 'T. Fawcett, Pattern Recognition Letters, 2006', 'https://doi.org/10.1016/j.patrec.2005.10.010', 'The standard tutorial: how to read, average and compare the curves.'],
      ['paper', 'Model evaluation, model selection, and algorithm selection in machine learning', 'S. Raschka, 2018', ax('1811.12808'), 'A practical guide to which kind of split answers which question.'],
      ['book', 'The Elements of Statistical Learning', `${HTF}. Chapter 7`, ESL, 'Bias, variance and cross-validation with the math, and the wrong way to do it. Free online.'],
      ['paper', 'On over-fitting in model selection and subsequent selection bias in performance evaluation', 'G. C. Cawley, N. L. C. Talbot, Journal of Machine Learning Research, 2010', 'https://www.jmlr.org/papers/v11/cawley10a.html', 'How choosing the best setting makes a score too good to be true.']
    ],
    privacy: [
      ['web', 'How federated learning protects privacy', 'Google PAIR', 'https://pair.withgoogle.com/explorables/federated-learning/', 'A short interactive story: what leaves your phone, and what does not.'],
      ['book', 'Programming Differential Privacy', 'J. P. Near, C. Abuah, online book', 'https://programming-dp.com/', 'Every idea as a few lines of Python. The best first book for programmers. Free online.'],
      ['paper', 'Communication-efficient learning of deep networks from decentralized data', 'H. B. McMahan et al., AISTATS 2017', ax('1602.05629'), 'The paper that introduced federated averaging.'],
      ['paper', 'Deep learning with differential privacy', 'M. Abadi et al., ACM CCS 2016', ax('1607.00133'), 'Clip, add noise, count the budget: the training method of Part C.'],
      ['paper', 'Membership inference attacks against machine learning models', 'R. Shokri et al., IEEE Symposium on Security and Privacy, 2017', ax('1610.05820'), 'How to tell whether a record was used for training.'],
      ['book', 'The Algorithmic Foundations of Differential Privacy', 'C. Dwork, A. Roth, Now Publishers, 2014. Chapters 2 and 3', 'https://www.cis.upenn.edu/~aaroth/Papers/privacybook.pdf', 'The definitions and proofs, by people who built the field. Free online.']
    ],
    federated: [
      ['web', 'How federated learning protects privacy', 'Google PAIR', 'https://pair.withgoogle.com/explorables/federated-learning/', 'A short interactive story: what the server sees, and what it does not.'],
      ['web', 'Federated Learning Playground', 'B. Shan, A. Z. Tan, H. Yu', 'https://oseltamivir.github.io/playground', 'Another playground in the browser: up to 54 clients, more network settings, clustering of clients.'],
      ['paper', 'Communication-efficient learning of deep networks from decentralized data', 'H. B. McMahan et al., AISTATS 2017', ax('1602.05629'), 'The paper that introduced federated averaging.'],
      ['paper', 'SCAFFOLD: stochastic controlled averaging for federated learning', 'S. P. Karimireddy et al., ICML 2020', ax('1910.06378'), 'Why clients drift, and the correction used in Parts A and B.'],
      ['paper', 'Practical secure aggregation for federated learning on user-held data', 'K. Bonawitz et al., 2016', ax('1611.04482'), 'Masks that cancel in the sum, also when phones drop out.'],
      ['paper', 'Advances and open problems in federated learning', 'P. Kairouz, H. B. McMahan et al., Foundations and Trends in Machine Learning, 2021', ax('1912.04977'), 'The long survey: phones and hospitals, efficiency, privacy, attacks and fairness.']
    ],
    rag: [
      ['web', 'Contextual retrieval in AI systems', 'Anthropic, 2024', 'https://www.anthropic.com/engineering/contextual-retrieval', 'How word search and embeddings are combined in practice, with measured gains.'],
      ['book', 'Introduction to Information Retrieval', 'C. D. Manning, P. Raghavan, H. Schütze, Cambridge University Press, 2008. Chapters 6, 8, 11 and 18', '', 'Word weights, measures of ranking, BM25 and latent semantic analysis: the background of this lab.'],
      ['paper', 'Retrieval-augmented generation for knowledge-intensive NLP tasks', 'P. Lewis et al., NeurIPS 2020', ax('2005.11401'), 'The paper that gave the method its name.'],
      ['paper', 'Lost in the middle: how language models use long contexts', 'N. F. Liu et al., 2023', ax('2307.03172'), 'Why the place of a chunk in the prompt matters.'],
      ['paper', 'The probabilistic relevance framework: BM25 and beyond', 'S. Robertson, H. Zaragoza, Foundations and Trends in Information Retrieval, 2009', 'https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf', 'Where the BM25 formula comes from, by its authors.'],
      ['paper', 'Ragas: automated evaluation of retrieval augmented generation', 'S. Es et al., 2023', ax('2309.15217'), 'How to score the answer as well as the search.']
    ],
    sequence: [
      ['web', 'Understanding LSTM networks', 'C. Olah, 2015', 'https://colah.github.io/posts/2015-08-Understanding-LSTMs/', 'The gates in clear diagrams, one at a time.'],
      ['web', 'The unreasonable effectiveness of recurrent neural networks', 'A. Karpathy, 2015', 'https://karpathy.github.io/2015/05/21/rnn-effectiveness/', 'Small networks that write text and code letter by letter, and what their units learn.'],
      ['book', 'Deep Learning', `${GBC}. Chapter 10`, DL, 'Backpropagation through time and long memories, in full. Free online.'],
      ['paper', 'On the difficulty of training recurrent neural networks', 'R. Pascanu, T. Mikolov, Y. Bengio, ICML 2013', 'https://proceedings.mlr.press/v28/pascanu13.html', 'Why gradients vanish or explode, and the clipping rule used in this lab.'],
      ['book', 'Forecasting: Principles and Practice', 'R. J. Hyndman, G. Athanasopoulos, OTexts, 3rd ed., 2021', 'https://otexts.com/fpp3/', 'Simple forecasts, honest tests and seasonality. Read it before you use a network on a time series. Free online.'],
      ['paper', 'Are transformers effective for time series forecasting?', 'A. Zeng et al., 2022', ax('2205.13504'), 'A one-layer linear model that beats much larger ones. A good lesson about baselines.']
    ],
    agents: [
      ['web', 'Building effective AI agents', 'Anthropic, 2024', 'https://www.anthropic.com/engineering/building-effective-agents', 'When an agent is worth it, and the simpler patterns to try first.'],
      ['web', 'LLM powered autonomous agents', 'L. Weng, 2023', 'https://lilianweng.github.io/posts/2023-06-23-agent/', 'Planning, memory and tools in one overview.'],
      ['paper', 'ReAct: synergizing reasoning and acting in language models', 'S. Yao et al., ICLR 2023', ax('2210.03629'), 'The think, act, observe loop you stepped through in this lab.'],
      ['paper', 'τ-bench: a benchmark for tool-agent-user interaction in real-world domains', 'S. Yao et al., 2024', ax('2406.12045'), 'How often an agent succeeds every time, not just once.'],
      ['web', 'The lethal trifecta for AI agents', 'S. Willison, 2025', 'https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/', 'Private data, untrusted text and a way to send things out: why the three together are dangerous.'],
      ['paper', 'Not what you’ve signed up for: compromising real-world LLM-integrated applications with indirect prompt injection', 'K. Greshake et al., 2023', ax('2302.12173'), 'The attack of Part C on real products.']
    ],
    fairness: [
      ['web', 'Measuring fairness', 'Google PAIR', 'https://pair.withgoogle.com/explorables/measuring-fairness/', 'A short interactive story of why two fair rules can disagree.'],
      ['web', 'Equality of odds', 'MLU-Explain, Amazon', 'https://mlu-explain.github.io/equality-of-odds/', 'One of the rules of this lab, with thresholds you can move.'],
      ['book', 'Fairness and Machine Learning: Limitations and Opportunities', 'S. Barocas, M. Hardt, A. Narayanan, MIT Press, 2023', 'https://fairmlbook.org/', 'The standard book, about the numbers and about what they leave out. Free online.'],
      ['paper', 'Equality of opportunity in supervised learning', 'M. Hardt, E. Price, N. Srebro, NeurIPS 2016', ax('1610.02413'), 'Where equal opportunity and equalized odds were defined, with a credit-score example.'],
      ['paper', 'Inherent trade-offs in the fair determination of risk scores', 'J. Kleinberg, S. Mullainathan, M. Raghavan, 2016', ax('1609.05807'), 'The proof that you cannot have everything at once, except in special cases.'],
      ['paper', 'Dissecting racial bias in an algorithm used to manage the health of populations', 'Z. Obermeyer et al., Science, 2019', 'https://doi.org/10.1126/science.aax2342', 'A real system in which the wrong label, cost instead of illness, caused the harm.']
    ],
    graph: [
      ['web', 'A gentle introduction to graph neural networks', 'B. Sanchez-Lengeling et al., Distill, 2021', 'https://distill.pub/2021/gnn-intro/', 'What graphs are good for, with a small network you can change on the page.'],
      ['web', 'Understanding convolutions on graphs', 'A. Daigavane, B. Ravindran, G. Aggarwal, Distill, 2021', 'https://distill.pub/2021/understanding-gnns/', 'The step from images to graphs, with the message passing worked out in numbers.'],
      ['book', 'Graph Representation Learning', 'W. L. Hamilton, Morgan & Claypool, 2020', 'https://www.cs.mcgill.ca/~wlh/grl_book/', 'A short textbook that starts from the basics. Free draft online.'],
      ['paper', 'Semi-supervised classification with graph convolutional networks', 'T. N. Kipf, M. Welling, ICLR 2017', ax('1609.02907'), 'The layer used in this lab, and the small citation graphs everyone tests on.'],
      ['paper', 'Deeper insights into graph convolutional networks for semi-supervised learning', 'Q. Li, Z. Han, X.-M. Wu, AAAI 2018', ax('1801.07606'), 'Why many layers make all nodes look alike: the over-smoothing of Part C.']
    ],
    vaegan: [
      ['web', 'GAN Lab', 'Polo Club of Data Science, Georgia Tech', 'https://poloclub.github.io/ganlab/', 'Draw a distribution and train a small adversarial network on it in your browser.'],
      ['web', 'From autoencoder to beta-VAE', 'L. Weng, 2018', 'https://lilianweng.github.io/posts/2018-08-12-vae/', 'The whole family in one article, with the loss derived step by step.'],
      ['paper', 'An introduction to variational autoencoders', 'D. P. Kingma, M. Welling, Foundations and Trends in Machine Learning, 2019', ax('1906.02691'), 'A calm, complete tutorial by the inventors.'],
      ['paper', 'NIPS 2016 tutorial: generative adversarial networks', 'I. Goodfellow, 2016', ax('1701.00160'), 'How the game works, which loss to use and why modes collapse, in question-and-answer style.'],
      ['paper', 'beta-VAE: learning basic visual concepts with a constrained variational framework', 'I. Higgins et al., ICLR 2017', 'https://openreview.net/forum?id=Sy2fzU9gl', 'What the β slider was invented for.'],
      ['paper', 'PacGAN: the power of two samples in generative adversarial networks', 'Z. Lin et al., NeurIPS 2018', ax('1712.04086'), 'A simple cure for mode collapse: let the judge see several samples at once.']
    ]
  };
})();

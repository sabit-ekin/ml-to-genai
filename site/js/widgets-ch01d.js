/* Chapter 1 widgets (fourth file).
   c1atlas  the AI landscape on one map. Nested regions carry the hierarchy (AI > machine learning >
            deep learning > generative AI, with symbolic AI and other approaches beside machine learning);
            columns inside them say how a model learns, which model it is, how it is trained and what it
            makes; two strips below show where AI is used and what lies underneath. The map covers the
            whole field, beyond the course. Guided paths light up flows across it. Click any box for a
            short card with links to its course sections and AI Atlas concepts.
            Used in Section 1.1 and as the first tab of the AI Atlas (atlas.html).
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   The finished map is drawn at once; the "Build the map" path plays when the widget is first seen
   (not with reduced motion). The section links are looked up in COURSE_PLAN by slug, so they follow
   the plan when sections move. Pure data and geometry live in W.c1alib so node can test them. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ---------------- the map ---------------- */
  // The map covers the whole field, not only what this course teaches: a card links to the course sections that
  // teach its box (by slug) and to the matching concepts of the AI Atlas (by id).
  const VB = [0, 0, 1200, 570];
  // Nested regions: [x, y, w, h, color]
  const REG = {
    ai: [6, 6, 1188, 494, 'p-maroon'], ml: [160, 42, 1029, 452, 'p-blue'],
    dl: [496, 72, 688, 416, 'p-teal'], gen: [770, 98, 408, 384, 'p-orange']
  };
  // Nodes. k: title (region name), cap (column title), hub (two lines + icon), leaf (one line + icon), chip (small, text only)
  const N = {};
  const add = (id, k, x, y, w, h, c, ic, label, sub) => { N[id] = { id, k, x, y, w, h, c, ic, label, sub: sub || '' }; };
  // Columns of boxes, top to bottom. Each item: 'id:icon:Label' or 'id:icon:Label:second line'.
  const col = (k, x, y, w, h, pitch, c, items) => items.forEach((s, i) => { const [id, ic, l, sub] = s.split(':'); add(id, k, x, y + pitch * i, w, h, c, ic, l, sub); });
  // Rows of chips: each row is a list of 'id:Label' or 'id:Label:width share'.
  const chips = (x, y, w, pitch, c, rows) => rows.forEach((row, r) => {
    const it = row.map(s => s.split(':')), sum = it.reduce((a, b) => a + (+b[2] || 1), 0), room = w - 4 * (row.length - 1);
    let at = x;
    it.forEach(([id, l, share]) => { const cw = room * (+share || 1) / sum; add(id, 'chip', at, y + pitch * r, cw, 19, c, '', l); at += cw + 4; });
  });
  const HUB = 36, STEP = 41;       // height of a two-line box, and the distance from one to the next
  add('ai', 'title', 18, 11, 230, 26, 'p-maroon', 'ai', 'Artificial intelligence');
  add('sym', 'hub', 16, 52, 134, HUB, 'p-slate', 'eng', 'Symbolic AI', 'rules by people');
  col('leaf', 16, 95, 134, 25, 30.5, 'p-slate', ['rules:flow:Rules & logic', 'search:fan:Search', 'plan:path:Planning', 'csp:split:Constraints', 'expert:book:Expert systems', 'kg:graph:Knowledge graph']);
  col('leaf', 16, 305, 134, 25, 30.5, 'p-slate', ['bayes:prob:Bayesian nets', 'fuzzy:temp:Fuzzy logic', 'evo:iter:Evolutionary', 'swarm:people:Swarms', 'game:dice:Game theory']);
  add('ml', 'title', 172, 47, 176, 24, 'p-blue', 'ml', 'Machine learning');
  add('sup', 'hub', 172, 92, 168, HUB, 'p-rose', 'sup', 'Supervised', 'labeled examples');
  chips(172, 132, 168, 21, 'p-rose', [['cls:Classification', 'reg:Regression'], ['fcst:Forecasting', 'rank:Ranking']]);
  add('unsup', 'hub', 172, 180, 168, HUB, 'p-green', 'unsup', 'Unsupervised', 'no labels');
  chips(172, 220, 168, 21, 'p-green', [['clu:Clustering', 'dimr:Dim. reduction:1.3'], ['anom:Anomalies', 'assoc:Associations:1.15']]);
  add('self', 'hub', 172, 268, 168, HUB, 'p-gold', 'self', 'Self-supervised', 'labels from the data');
  chips(172, 308, 168, 21, 'p-gold', [['fill:Hide & predict:1.15', 'contr:Contrastive']]);
  add('rl', 'hub', 172, 335, 168, HUB, 'p-purple', 'rl', 'Reinforcement', 'rewards');
  chips(172, 375, 168, 21, 'p-purple', [['ctrl:Decisions & control:1.9', 'bandit:Bandits']]);
  chips(172, 419, 168, 22, 'p-blue', [['semi:Semi-supervised:1.75', 'active:Active'], ['transfer:Transfer', 'online:Online'], ['fed:Federated', 'meta:Meta-learning:1.2']]);
  add('classic', 'cap', 352, 73, 132, 16, 'p-blue', '', 'Classical models');
  col('leaf', 352, 108, 132, 23, 25.4, 'p-blue', ['lin:reg:Linear models', 'tree:forest:Trees & forests', 'gbm:lcurve:Boosting', 'svm:svm:SVM', 'knn:knn:k-NN', 'nb:prob:Naive Bayes', 'gp:unc:Gaussian process']);
  col('leaf', 352, 303, 132, 23, 25.4, 'p-blue', ['km:kmeans:k-means', 'hier:tree:Hierarchical', 'dbscan:unsup:DBSCAN', 'gmm:wave:Mixtures (GMM)', 'pca:pca:PCA', 'tsne:map:t-SNE & UMAP', 'iso:anom:Isolation forest']);
  add('dl', 'title', 506, 77, 160, 26, 'p-teal', 'dl', 'Deep learning');
  col('hub', 506, 110, 125, HUB, STEP, 'p-teal', ['mlp:nn:Neural network:layers of neurons', 'cnn:cnn:CNN:images', 'rnn:rnn:RNN · LSTM:sequences', 'gnn:graph:GNN:graphs', 'tf:tf:Transformer:attention', 'ssm:ssm:SSM · Mamba:long sequences']);
  col('hub', 636, 110, 125, HUB, STEP, 'p-teal', ['ae:vae:Autoencoder:compress, rebuild', 'unet:seg:U-Net:image to image', 'vit:img:ViT:image patches', 'moe:moe:MoE:many experts', 'pinn:pinn:PINN:physics in the loss', 'drl:rl:Deep RL:learns to act']);
  chips(506, 381, 255, 23, 'p-teal', [['bp:Backprop', 'opt:Optimizers', 'drop:Dropout'], ['norm:Normalization', 'resid:Residuals', 'aug:Augmentation'], ['ft:Fine-tuning', 'distil:Distillation', 'quant:Quantization'], ['attn:Attention', 'init:Initialization', 'dist:Many GPUs']]);
  add('gen', 'title', 780, 103, 170, 26, 'p-orange', 'gen', 'Generative AI');
  col('hub', 780, 150, 126, HUB, STEP, 'p-orange', ['vae:vae:VAE:sample a code', 'gan:gan:GAN:forger vs. critic', 'flow:map:Flows:reversible steps', 'diff:diff:Diffusion:remove noise', 'ar:token:Autoregressive:one piece at a time']);
  chips(780, 376, 126, 24, 'p-orange', [['prompt:Prompting'], ['align:Alignment (RLHF)'], ['lora:LoRA'], ['tool:Tools & MCP']]);
  col('hub', 911, 150, 126, HUB, STEP, 'p-orange', ['llm:llm:LLM:next-word model', 'reason:time:Reasoning:think first', 'mm:multi:Multimodal:see and hear', 'embed:emb:Embeddings:text as numbers', 'slm:edge:Small models:run on a phone', 'world:world:World models:predict what is next', 'vla:eng:Robot models:see, read, move']);
  col('hub', 1042, 150, 126, HUB, STEP, 'p-orange', ['chat:chat:Chatbots:assistants', 'rag:rag:RAG:look it up', 'agent:agent:Agents:use tools', 'code:py:Coding:write and fix code', 'imgv:img:Image & video:from a prompt', 'voice:bars:Voice & music:speak, compose', 'mol:graph:Molecules:proteins, drugs']);
  const strip = (y, c, items) => items.forEach((s, i) => { const [id, ic, l] = s.split(':'); add(id, 'leaf', 160 + 130 * i, y, 124, 25, c, ic, l); });
  strip(507, 'p-gold', ['vision:det:Vision', 'lang:token:Language', 'speech:bars:Speech', 'robot:eng:Robotics', 'recsys:funnel:Recommenders', 'health:calib:Healthcare', 'science:pinn:Science', 'industry:pipe:Industry']);
  strip(538, 'p-slate', ['math:sigma:Mathematics', 'data:data:Data', 'optim:gd:Optimization', 'gpu:gpu:Compute', 'eval:eval:Evaluation', 'deploy:serve:Deployment', 'resp:fair:Responsible AI', 'law:law:Policy & law']);
  // Small headings that are not clickable: [node whose reveal shows them, x, baseline, text]
  const HEADS = [
    ['bayes', 18, 298, 'Other approaches'], ['sup', 174, 85, 'How it learns'], ['semi', 174, 412, 'Ways to train'],
    ['lin', 354, 101, 'With labels', 1], ['km', 354, 296, 'Without labels', 1], ['bp', 508, 374, 'Parts and training'],
    ['vae', 782, 143, 'Model families'], ['prompt', 782, 369, 'Steering them'], ['llm', 913, 143, 'Foundation models'], ['chat', 1044, 143, 'What people build'],
    ['vision', 20, 524, 'Where it is used'], ['data', 20, 555, 'Underneath it all']
  ];

  // Card text for each node: full name, one or two sentences, course sections (slugs in COURSE_PLAN), AI Atlas concepts (ids).
  const INFO = {
    ai: ['Artificial intelligence (AI)', 'The broad goal: machines that perceive, reason, decide or create. Two main ways to build it: write the rules by hand, or learn them from data.', ['what-is-ai', 'history'], ['artificial-intelligence']],
    sym: ['Symbolic AI', 'People write the knowledge down as symbols and rules, and the program reasons with them. It led AI research from the 1950s to the 1980s.', ['history'], ['symbolic-ai']],
    rules: ['Rules and logic', 'If-then rules and formal logic, written by hand. Clear and checkable, but every case has to be foreseen by a person.', ['what-is-ai'], ['logic-knowledge']],
    search: ['Search', 'Look ahead through possible moves or states and pick the best path. Chess programs and route finders work this way.', ['history'], ['state-space-search', 'a-star', 'adversarial-search']],
    plan: ['Automated planning', 'Given what each action needs and changes, find a sequence of actions that reaches a goal: logistics, spacecraft, robots.', [], ['automated-planning']],
    csp: ['Constraint satisfaction', 'State the variables and the rules they must obey, and let a solver find values that break none: timetables, scheduling, Sudoku.', [], ['constraint-satisfaction']],
    expert: ['Expert systems', 'Hundreds or thousands of rules collected from human experts, for example to diagnose infections or configure computers. The boom of the 1980s.', ['history'], ['expert-system']],
    kg: ['Knowledge graphs', 'Facts stored as things and the relations between them, such as Paris, capital of, France. Search engines use them to answer questions about people and places.', ['rag'], ['knowledge-graph']],
    bayes: ['Bayesian networks', 'A graph of causes and effects with probabilities on it. It reasons under uncertainty: given the symptoms, how likely is each disease? Hidden Markov models are a chain-shaped case.', ['probability'], ['graphical-model', 'hmm']],
    fuzzy: ['Fuzzy logic', 'Rules with degrees instead of true or false: a room can be 70% warm. Used in simple controllers, such as those in washing machines and rice cookers.', [], []],
    evo: ['Evolutionary algorithms', 'Keep a population of candidate solutions, change and combine the best ones, and repeat. Useful when there is no slope to follow, as in antenna or layout design.', [], []],
    swarm: ['Swarm intelligence', 'Many simple agents following local rules solve a problem together, like ants finding a short path. Used for routing and for groups of drones.', [], []],
    game: ['Game theory and multi-agent systems', 'What should you do when others are choosing too? The mathematics behind auctions, negotiation and self-play.', ['multi-agent'], ['adversarial-search', 'self-play']],
    ml: ['Machine learning (ML)', 'Instead of writing the rules, fit a model to examples. The model\'s behavior comes from data.', ['what-is-ml', 'types-of-ml', 'pipeline'], ['machine-learning']],
    sup: ['Supervised learning', 'Every training example comes with the right answer (a label). The model learns to map inputs to answers.', ['types-of-ml', 'linear-regression', 'logistic-regression'], ['supervised-learning']],
    cls: ['Classification', 'Predict a category: spam or not, which digit, which disease.', ['logistic-regression', 'classification-metrics'], ['logistic-regression']],
    reg: ['Regression', 'Predict a number: a price, a temperature, a time to failure.', ['linear-regression'], ['linear-regression']],
    fcst: ['Forecasting', 'Predict the next values of a series from its past: demand, load on a power grid, sensor readings.', ['time-series'], ['time-series-forecasting']],
    rank: ['Ranking', 'Learn to put items in the best order: search results, products, news.', [], ['recommender-system']],
    unsup: ['Unsupervised learning', 'No answers are given. The model looks for structure: groups, simpler descriptions, unusual points.', ['types-of-ml', 'kmeans', 'pca'], ['unsupervised-learning']],
    clu: ['Clustering', 'Put similar items into groups without being told what the groups are.', ['kmeans', 'hierarchical', 'dbscan'], ['clustering']],
    dimr: ['Dimensionality reduction', 'Describe each item with fewer numbers while keeping what matters, for plotting or as input to another model.', ['pca', 'manifold'], ['dimensionality-reduction']],
    anom: ['Anomaly detection', 'Flag the points that do not look like the rest: fraud, faults, intrusions.', ['anomaly-detection'], ['anomaly-detection']],
    assoc: ['Association rules', 'Find things that occur together, such as products bought in the same basket.', ['association-rules'], ['association-rules']],
    self: ['Self-supervised learning', 'The labels are made from the data itself: hide part of the input and predict it. No person labels anything, so the training set can be huge.', ['self-supervised', 'pretraining'], ['self-supervised-learning']],
    fill: ['Hide and predict', 'Predict the next word, a masked word, or the noise added to an image. This is how language models and many image generators are trained.', ['pretraining', 'diffusion'], ['pretraining']],
    contr: ['Contrastive learning', 'Pull two views of the same thing together and push different things apart. An image and its caption, for example.', ['self-supervised', 'vit-clip'], ['contrastive-learning', 'clip']],
    rl: ['Reinforcement learning (RL)', 'An agent acts, the environment answers with a reward, and the agent learns which actions pay off over time.', ['mdp', 'bellman', 'q-learning'], ['reinforcement-learning']],
    ctrl: ['Decisions and control', 'Choose actions over time: play a game, balance a robot, cool a building.', ['mdp', 'rl-practice'], ['mdp', 'policy']],
    bandit: ['Multi-armed bandits', 'The simplest decision problem: try the options, and balance testing new ones against using the best so far. Used to choose ads and headlines.', ['q-learning'], ['multi-armed-bandit', 'exploration-exploitation']],
    semi: ['Semi-supervised learning', 'A few labeled examples plus many unlabeled ones. Helpful when labels are expensive, as in medical images.', [], ['semi-supervised-learning']],
    active: ['Active learning', 'The model picks the examples it is least sure about and asks a person to label those first.', [], ['active-learning']],
    transfer: ['Transfer learning', 'Start from a model trained on a large dataset and adapt it to your smaller one.', ['transfer-learning'], ['transfer-learning']],
    online: ['Online learning', 'Update the model as each new example arrives, instead of training once on a fixed dataset.', [], ['online-learning']],
    fed: ['Federated learning', 'Train one shared model across many phones or hospitals. The data stay where they are; only model updates travel.', ['private-learning'], ['federated-learning']],
    meta: ['Meta-learning', 'Learning to learn: train on many small tasks so that a new one takes only a few examples.', [], []],
    classic: ['Classical machine learning', 'Models that are not deep networks. Usually small, fast and easier to inspect, and often the best choice for tables of numbers.', ['linear-regression', 'decision-trees', 'model-comparison'], ['model-comparison']],
    lin: ['Linear models', 'Linear regression predicts a number from a weighted sum of the inputs; logistic regression turns that sum into a probability.', ['linear-regression', 'logistic-regression', 'regularization'], ['linear-regression']],
    tree: ['Decision trees and random forests', 'A tree asks yes/no questions about the inputs. A random forest averages many trees, which makes it far steadier than one.', ['decision-trees', 'ensembles'], ['decision-tree', 'random-forest']],
    gbm: ['Gradient boosting', 'Add small trees one after another, each correcting the errors left so far. XGBoost and its relatives are hard to beat on tables.', ['ensembles'], ['gradient-boosting']],
    svm: ['Support vector machine (SVM)', 'Finds the boundary between classes with the widest margin; kernels let it bend.', ['svm'], ['svm', 'kernel-trick']],
    knn: ['k-nearest neighbors (k-NN)', 'Predict from the k most similar training examples. No training, just memory.', ['knn'], ['knn']],
    nb: ['Naive Bayes', 'A probability model that treats the inputs as independent given the class. Fast, and a classic for spam filters.', ['naive-bayes'], ['naive-bayes']],
    gp: ['Gaussian process', 'Predicts a whole curve together with how unsure it is at each point. A good fit for small, expensive experiments.', [], ['gaussian-process', 'bayesian-optimization']],
    km: ['k-means', 'Split the data into k clusters, each around its mean.', ['kmeans'], ['kmeans']],
    hier: ['Hierarchical clustering', 'Merge the closest groups again and again, and read the result as a tree.', ['hierarchical'], ['hierarchical-clustering']],
    dbscan: ['DBSCAN: density-based clustering', 'Density-based spatial clustering of applications with noise: clusters are crowded regions of any shape, and lonely points are noise.', ['dbscan'], ['dbscan']],
    gmm: ['Gaussian mixture model (GMM)', 'Describes the data as several bell-shaped clouds and gives each point a probability of belonging to each.', ['gmm'], ['gmm', 'em-algorithm']],
    pca: ['Principal component analysis (PCA)', 'Rotate the data onto the directions of largest spread and keep the first few.', ['pca'], ['pca']],
    tsne: ['t-SNE and UMAP', 't-distributed stochastic neighbor embedding (t-SNE) and uniform manifold approximation and projection (UMAP) draw many-column data in two dimensions, keeping neighbors close.', ['manifold'], ['tsne', 'umap']],
    iso: ['Isolation forest', 'Cut the data at random. Unusual points end up alone after few cuts, which gives them away.', ['anomaly-detection'], ['isolation-forest']],
    dl: ['Deep learning (DL)', 'Neural networks with many layers, trained by backpropagation. Each architecture builds a structure of the data into the network.', ['perceptron', 'mlp', 'backpropagation'], ['deep-learning']],
    mlp: ['Neural network: multi-layer perceptron (MLP)', 'Layers of artificial neurons, each a weighted sum followed by a nonlinear activation. The building block of the architectures here.', ['perceptron', 'mlp', 'activations'], ['mlp']],
    cnn: ['Convolutional neural network (CNN)', 'Slides small learned filters across an image, finding edges, then textures, then parts and objects.', ['cnn', 'detection-segmentation'], ['cnn']],
    rnn: ['Recurrent neural network (RNN) and long short-term memory (LSTM)', 'Reads a sequence one step at a time and carries a memory forward: text, speech, sensor signals.', ['rnn'], ['rnn', 'lstm']],
    gnn: ['Graph neural network (GNN)', 'Passes messages along the links of a graph: molecules, road networks, social networks.', ['gnn'], ['gnn']],
    tf: ['Transformer', 'Attention lets each token look directly at the other tokens (in a chatbot, the ones before it). The architecture behind most language models, and now many image and audio models.', ['self-attention', 'transformer-block', 'encoder-decoder'], ['transformer']],
    ssm: ['State-space models (SSM) and Mamba', 'Read a sequence with a compact running memory, so the cost grows only in step with the length. An alternative to attention for very long inputs.', ['moe-ssm'], ['state-space-model']],
    ae: ['Autoencoder', 'Squeezes the input through a narrow middle layer and rebuilds it. The middle becomes a compact description, useful for denoising and spotting anomalies.', ['autoencoders-vae'], ['autoencoder']],
    unet: ['U-Net', 'Shrinks an image to see the whole, then grows it back, with shortcuts that keep the detail. Made to outline cells in microscope images, and later used inside image generators.', ['detection-segmentation', 'diffusion'], ['unet']],
    vit: ['Vision transformer (ViT)', 'Cuts an image into patches and treats them as the words of a sentence.', ['vit-clip'], ['vision-transformer']],
    moe: ['Mixture of experts (MoE)', 'Many expert sub-networks, with a router that sends each token to only a few. A large model at the running cost of a smaller one.', ['moe-ssm'], ['mixture-of-experts']],
    pinn: ['Physics-informed neural network (PINN)', 'Puts a physical law in the loss, so the network must fit the data and obey the equation.', ['pinns'], ['pinn']],
    drl: ['Deep reinforcement learning', 'A neural network chooses the actions or scores them. Deep Q-networks and proximal policy optimization (PPO) are the best-known methods.', ['dqn', 'policy-gradients'], ['dqn', 'ppo']],
    bp: ['Backpropagation', 'Works out how much each weight contributed to the error, from the last layer back to the first.', ['backpropagation'], ['backpropagation']],
    opt: ['Optimizers', 'Rules for turning gradients into weight updates: mini-batch gradient descent, momentum, Adam, and learning-rate schedules.', ['minibatch-sgd', 'optimizers', 'lr-schedules'], ['adam', 'sgd']],
    drop: ['Dropout and early stopping', 'Switch off random neurons during training, or stop before the network memorizes. Both help on new data.', ['regularizing-networks'], ['dropout', 'early-stopping']],
    norm: ['Normalization', 'Keep the numbers inside a network in a steady range, so deep ones train faster and more reliably.', ['initialization'], ['batch-norm', 'layer-norm']],
    resid: ['Residual connections', 'Let the signal skip around a layer. They made networks with hundreds of layers trainable.', ['vanishing-gradients', 'transformer-block'], ['residual-connection', 'resnet']],
    aug: ['Data augmentation', 'Make more training examples by flipping, cropping or adding noise to the ones you have.', ['regularizing-networks'], ['data-augmentation']],
    ft: ['Fine-tuning', 'Continue training a pretrained network on your own task, usually with little data.', ['transfer-learning', 'fine-tuning'], ['fine-tuning']],
    distil: ['Distillation', 'Train a small network to copy the answers of a large one.', ['fine-tuning'], ['distillation']],
    quant: ['Quantization', 'Store the weights with fewer bits, so the model is smaller and faster and loses little accuracy.', ['efficient-inference', 'deployment'], ['quantization']],
    attn: ['Attention', 'Each part of the input decides how much to look at every other part. The key operation of the transformer.', ['self-attention', 'multi-head-attention'], ['attention', 'self-attention']],
    init: ['Weight initialization', 'Start the weights at the right size, so signals neither fade nor explode on the way through.', ['initialization', 'vanishing-gradients'], ['weight-init']],
    dist: ['Distributed training', 'Split the data or the model across many graphics processing units (GPUs). Large models are too big for one.', [], ['distributed-training']],
    gen: ['Generative AI', 'Models that learn what data looks like well enough to produce new examples: text, images, audio, code. Today\'s are deep networks, which is why the box sits here.', ['what-is-ai', 'genai-today', 'generative-modeling'], ['generative-ai']],
    vae: ['Variational autoencoder (VAE)', 'An autoencoder whose middle layer is a smooth space of codes. Pick a new code, decode it, and you get a new example.', ['autoencoders-vae'], ['vae']],
    gan: ['Generative adversarial network (GAN)', 'A generator makes fakes and a discriminator tries to catch them. Each improves by competing with the other.', ['gans'], ['gan']],
    flow: ['Normalizing flows and flow matching', 'Turn simple noise into data. Normalizing flows use steps that can be undone exactly; flow matching learns the direction to move in, and drives several recent image generators.', ['diffusion', 'text-to-image'], ['normalizing-flow']],
    diff: ['Diffusion model', 'Learns to remove noise from images. To generate, it starts from pure noise and cleans it up step by step.', ['diffusion'], ['diffusion-model', 'latent-diffusion']],
    ar: ['Autoregressive model', 'Makes the output one piece at a time, each piece based on all the earlier ones. Language models write this way.', ['pretraining', 'decoding'], ['autoregressive-model']],
    prompt: ['Prompting', 'Steer a finished model with instructions and examples instead of more training.', ['prompting'], ['prompting', 'in-context-learning']],
    align: ['Alignment and human feedback', 'Tune a model toward answers people prefer, with reinforcement learning from human feedback (RLHF) or direct preference optimization (DPO).', ['fine-tuning'], ['rlhf', 'dpo', 'ai-alignment']],
    lora: ['Low-rank adaptation (LoRA)', 'Fine-tune a large model by training only small add-on matrices. Far less memory, and easy to swap.', ['fine-tuning'], ['peft-lora']],
    tool: ['Tools and the Model Context Protocol (MCP)', 'Let a model call a calculator, a search engine or your own program. MCP is a common way to plug tools in.', ['tools-mcp'], ['tool-use', 'mcp']],
    llm: ['Large language model (LLM)', 'Usually a transformer, pretrained to predict the next token on a huge amount of text. Chat versions are then tuned to follow instructions.', ['genai-today', 'pretraining', 'fine-tuning'], ['large-language-model']],
    reason: ['Reasoning models', 'Language models trained to work through a problem in many steps before they answer. Better at mathematics and code, but slower and more costly.', ['reasoning-models'], ['reasoning-model', 'chain-of-thought']],
    mm: ['Multimodal models', 'One model that takes or makes several kinds of data: text, images, audio, video.', ['vlm-audio', 'vit-clip'], ['multimodal-model']],
    embed: ['Embedding models', 'Turn a text or an image into a list of numbers, so that similar meanings land close together. The basis of semantic search.', ['tokens-embeddings', 'vector-search'], ['embedding', 'vector-database']],
    slm: ['Small and on-device models', 'Compact models that run on a laptop or phone: private, cheap and usable offline, but less capable.', ['efficient-inference', 'deployment'], ['local-llm', 'edge-ai']],
    world: ['World models', 'Learn how a scene or a game changes after each action, so an agent can plan in its own simulation. An active research area.', [], ['model-based-rl']],
    vla: ['Robot foundation models', 'Vision-language-action models: look through a camera, read an instruction, and output the robot\'s movements. An active research area.', [], ['robotics']],
    chat: ['Chat assistants', 'An LLM tuned for conversation with instruction tuning and human feedback.', ['genai-today', 'prompting', 'building-apis'], ['chatbot']],
    rag: ['Retrieval-augmented generation (RAG)', 'Before answering, look up relevant documents and put them in the prompt, so the answer can point to its sources.', ['rag', 'vector-search'], ['rag']],
    agent: ['AI agents', 'An LLM that plans, calls tools (search, code, files) and repeats until the task is done. Several can work as a team.', ['agent-platforms', 'agent-patterns', 'multi-agent'], ['llm-agent', 'multi-agent']],
    code: ['Coding assistants', 'Write, explain and fix code, from finishing a line to carrying out a whole task in a project.', ['vibe-coding', 'github'], ['coding-agent']],
    imgv: ['Image and video generation', 'Pictures and clips made or edited from a written description.', ['text-to-image', 'evaluating-generative'], ['text-to-image', 'video-generation']],
    voice: ['Voice and music', 'Natural-sounding speech, voice assistants and composed music.', ['vlm-audio'], ['text-to-speech']],
    mol: ['Molecules and materials', 'Models that propose new proteins, drugs or materials, which are then tested in the lab.', [], ['ai-for-science']],
    vision: ['Computer vision', 'Understand images and video: recognize, find and outline objects, read text, inspect parts.', ['cnn', 'detection-segmentation'], ['image-classification', 'object-detection']],
    lang: ['Language', 'Natural language processing (NLP): translate, summarize, search, classify and answer in human language.', ['tokens-embeddings', 'encoder-decoder'], ['machine-translation', 'sentiment-analysis']],
    speech: ['Speech and audio', 'Turn speech into text and text into speech, and recognize sounds.', ['vlm-audio'], ['speech-recognition', 'text-to-speech']],
    robot: ['Robotics and self-driving', 'Machines that sense, decide and move: robot arms, drones, warehouse robots, cars.', ['rl-practice'], ['robotics', 'autonomous-driving']],
    recsys: ['Recommender systems', 'Suggest what to watch, buy or read from what you and similar people chose before.', [], ['recommender-system']],
    health: ['Healthcare', 'Read medical images, flag patients at risk, help design drugs. Errors are costly, so testing and oversight matter most here.', ['applications'], ['medical-imaging']],
    science: ['Science', 'Predict protein structures, forecast the weather, speed up simulations, search for materials.', ['applications', 'pinns'], ['ai-for-science']],
    industry: ['Industry, energy and finance', 'Predict machine failures, inspect products, balance a power grid, detect fraud.', ['applications', 'time-series'], ['time-series-forecasting', 'anomaly-detection']],
    math: ['Mathematics', 'Linear algebra to compute, probability to handle uncertainty, calculus to learn.', ['vectors-matrices', 'calculus', 'probability'], ['matrix', 'probability-basics', 'gradient']],
    data: ['Data', 'Every learned box depends on examples: how many, how clean, and how well they match the real use.', ['data', 'pipeline', 'messy-data'], ['features-labels', 'data-cleaning']],
    optim: ['Optimization', 'Learning means making a loss as small as possible. Gradient descent takes small steps downhill until it stops improving.', ['gradient-descent', 'optimizers'], ['gradient-descent', 'loss-function']],
    gpu: ['Compute: graphics processing units (GPUs)', 'Training is huge amounts of parallel arithmetic. GPUs do thousands of multiplications at once.', ['what-is-ai', 'tools'], ['gpu-acceleration']],
    eval: ['Evaluation', 'Measure on data the model never saw. Without an honest test, every model looks good.', ['generalization', 'cross-validation', 'leaderboards'], ['generalization', 'benchmark']],
    deploy: ['Deployment and monitoring', 'Put the model where people use it, a server, a phone or a sensor, and watch for data that drift away from the training set.', ['deployment'], ['model-serving', 'data-drift']],
    resp: ['Responsible AI', 'Bias, fairness, privacy, security, explanations and hallucination: what can go wrong, and for whom.', ['responsible-ai', 'explainability', 'calibration'], ['algorithmic-bias', 'explainability', 'privacy']],
    law: ['Policy and law', 'Regulation, copyright and licenses: what you may build, train on and share.', ['ai-policy-law'], ['ai-governance', 'copyright-data']]
  };
  // Names of the AI Atlas concepts used above (the course pages do not load the atlas data).
  const ATLAS_NAMES = {'artificial-intelligence': "Artificial intelligence (AI)", 'symbolic-ai': "Symbolic AI", 'logic-knowledge': "Logic and knowledge representation", 'state-space-search': "State-space search (BFS and DFS)", 'a-star': "A* search and heuristics", 'adversarial-search': "Game-tree search (minimax, alpha-beta)", 'automated-planning': "Automated planning", 'constraint-satisfaction': "Constraint satisfaction", 'expert-system': "Expert systems", 'knowledge-graph': "Knowledge graphs", 'graphical-model': "Probabilistic graphical models (Bayesian networks)", 'hmm': "Hidden Markov model (HMM)", 'self-play': "Self-play (AlphaGo, AlphaZero)", 'machine-learning': "Machine learning (ML)", 'supervised-learning': "Supervised learning", 'logistic-regression': "Logistic regression", 'linear-regression': "Linear regression", 'time-series-forecasting': "Time-series forecasting", 'recommender-system': "Recommender systems", 'unsupervised-learning': "Unsupervised learning", 'clustering': "Clustering", 'dimensionality-reduction': "Dimensionality reduction", 'anomaly-detection': "Anomaly detection", 'association-rules': "Association rules", 'self-supervised-learning': "Self-supervised learning", 'pretraining': "Pretraining", 'contrastive-learning': "Contrastive learning", 'clip': "CLIP (contrastive image-text model)", 'reinforcement-learning': "Reinforcement learning", 'mdp': "Markov decision process (MDP)", 'policy': "Policy", 'multi-armed-bandit': "Multi-armed bandits", 'exploration-exploitation': "Exploration vs exploitation", 'semi-supervised-learning': "Semi-supervised learning", 'active-learning': "Active learning", 'transfer-learning': "Transfer learning", 'online-learning': "Online learning", 'federated-learning': "Federated learning", 'model-comparison': "Comparing models fairly", 'decision-tree': "Decision tree", 'random-forest': "Random forest", 'gradient-boosting': "Gradient boosting (XGBoost, LightGBM)", 'svm': "Support vector machine (SVM)", 'kernel-trick': "Kernels and the kernel trick", 'knn': "k-nearest neighbors (k-NN)", 'naive-bayes': "Naive Bayes", 'gaussian-process': "Gaussian processes", 'bayesian-optimization': "Bayesian optimization", 'kmeans': "k-means", 'hierarchical-clustering': "Hierarchical clustering", 'dbscan': "DBSCAN", 'gmm': "Gaussian mixture models (GMM)", 'em-algorithm': "Expectation-maximization (EM)", 'pca': "Principal component analysis (PCA)", 'tsne': "t-SNE", 'umap': "UMAP", 'isolation-forest': "Isolation forest", 'deep-learning': "Deep learning", 'mlp': "Multilayer perceptron (MLP)", 'cnn': "Convolutional neural network (CNN)", 'rnn': "Recurrent neural network (RNN)", 'lstm': "LSTM and GRU", 'gnn': "Graph neural network (GNN)", 'transformer': "Transformer", 'state-space-model': "State-space models (Mamba)", 'autoencoder': "Autoencoder", 'unet': "U-Net", 'vision-transformer': "Vision transformer (ViT)", 'mixture-of-experts': "Mixture of experts (MoE)", 'pinn': "Physics-informed neural network (PINN)", 'dqn': "Deep Q-network (DQN)", 'ppo': "Proximal policy optimization (PPO)", 'backpropagation': "Backpropagation", 'adam': "Adam and adaptive optimizers", 'sgd': "Stochastic and mini-batch gradient descent", 'dropout': "Dropout", 'early-stopping': "Early stopping", 'batch-norm': "Batch normalization", 'layer-norm': "Layer normalization", 'residual-connection': "Residual (skip) connections", 'resnet': "ResNet", 'data-augmentation': "Data augmentation", 'fine-tuning': "Fine-tuning", 'distillation': "Knowledge distillation", 'quantization': "Quantization and pruning", 'attention': "Attention mechanism", 'self-attention': "Self-attention", 'weight-init': "Weight initialization", 'distributed-training': "Distributed training", 'generative-ai': "Generative AI", 'vae': "Variational autoencoder (VAE)", 'gan': "Generative adversarial network (GAN)", 'normalizing-flow': "Normalizing flows", 'diffusion-model': "Diffusion models", 'latent-diffusion': "Latent diffusion (Stable Diffusion)", 'autoregressive-model': "Autoregressive models", 'prompting': "Prompt engineering", 'in-context-learning': "In-context (few-shot) learning", 'rlhf': "Reinforcement learning from human feedback (RLHF)", 'dpo': "Direct preference optimization (DPO)", 'ai-alignment': "AI alignment", 'peft-lora': "Parameter-efficient fine-tuning (LoRA)", 'tool-use': "Tool use and function calling", 'mcp': "Model Context Protocol (MCP)", 'large-language-model': "Large language model (LLM)", 'reasoning-model': "Reasoning models and test-time compute", 'chain-of-thought': "Chain-of-thought prompting", 'multimodal-model': "Multimodal models (vision and language)", 'embedding': "Embeddings", 'vector-database': "Embedding search and vector databases", 'local-llm': "Running models locally", 'edge-ai': "Edge and on-device AI", 'model-based-rl': "Model-based RL", 'robotics': "Robotics and control", 'chatbot': "Chatbots and assistants", 'rag': "Retrieval-augmented generation (RAG)", 'llm-agent': "LLM agents (the agent loop)", 'multi-agent': "Multi-agent systems", 'coding-agent': "Coding agents", 'text-to-image': "Text-to-image generation", 'video-generation': "Video and audio generation", 'text-to-speech': "Text-to-speech (TTS)", 'ai-for-science': "AI for science (protein folding)", 'image-classification': "Image classification", 'object-detection': "Object detection", 'machine-translation': "Machine translation", 'sentiment-analysis': "Sentiment analysis", 'speech-recognition': "Speech recognition (ASR)", 'autonomous-driving': "Autonomous driving", 'medical-imaging': "Medical imaging", 'matrix': "Matrices", 'probability-basics': "Probability and random variables", 'gradient': "Gradient", 'features-labels': "Features and labels", 'data-cleaning': "Cleaning and missing values", 'gradient-descent': "Gradient descent", 'loss-function': "Loss function", 'gpu-acceleration': "GPUs and accelerators", 'generalization': "Generalization", 'benchmark': "Benchmarks and leaderboards", 'model-serving': "Serving and inference", 'data-drift': "Monitoring and data drift", 'algorithmic-bias': "Algorithmic bias", 'explainability': "Explainable AI (XAI)", 'privacy': "Privacy and personal data", 'ai-governance': "AI governance and regulation", 'copyright-data': "Copyright and training data"};

  // What a box belongs to: clicking a box also lights its group (the parent and the parent's other members are not lit; its own members are).
  const KIDS = {
    ai: ['sym', 'bayes', 'fuzzy', 'evo', 'swarm', 'game', 'ml'], sym: ['rules', 'search', 'plan', 'csp', 'expert', 'kg'],
    ml: ['sup', 'unsup', 'self', 'rl', 'semi', 'active', 'transfer', 'online', 'fed', 'meta', 'classic', 'dl'],
    sup: ['cls', 'reg', 'fcst', 'rank'], unsup: ['clu', 'dimr', 'anom', 'assoc'], self: ['fill', 'contr'], rl: ['ctrl', 'bandit'],
    classic: ['lin', 'tree', 'gbm', 'svm', 'knn', 'nb', 'gp', 'km', 'hier', 'dbscan', 'gmm', 'pca', 'tsne', 'iso'],
    dl: ['mlp', 'cnn', 'rnn', 'gnn', 'tf', 'ssm', 'ae', 'unet', 'vit', 'moe', 'pinn', 'drl', 'bp', 'opt', 'drop', 'norm', 'resid', 'aug', 'ft', 'distil', 'quant', 'attn', 'init', 'dist', 'gen'],
    gen: ['vae', 'gan', 'flow', 'diff', 'ar', 'prompt', 'align', 'lora', 'tool', 'llm', 'reason', 'mm', 'embed', 'slm', 'world', 'vla', 'chat', 'rag', 'agent', 'code', 'imgv', 'voice', 'mol']
  };
  const PARENT = {}; Object.entries(KIDS).forEach(([p, ks]) => ks.forEach(k => { PARENT[k] = p; }));
  // The two strips under the map belong to every region, so they have no parent.
  const USED = ['vision', 'lang', 'speech', 'robot', 'recsys', 'health', 'science', 'industry'], UNDER = ['math', 'data', 'optim', 'gpu', 'eval', 'deploy', 'resp', 'law'];
  // General connections shown when a box is clicked: [from, to, arrow label ('' = none), one sentence for the card].
  // Only links that hold in general; links that belong to one story (AlphaGo, a photo classifier) stay in the paths.
  const REL = [
    ['unsup', 'self', 'makes its own labels', 'Self-supervised learning is often seen as unsupervised learning that turns the data into its own labels.'],
    ['self', 'llm', 'pretraining', 'LLMs are pretrained by predicting the next token, which is self-supervised.'],
    ['tf', 'llm', 'architecture', 'Most of today\'s LLMs are transformers.'],
    ['sup', 'chat', 'instruction tuning', 'Fine-tuning on example conversations written by people is supervised learning.'],
    ['rl', 'align', 'RLHF', 'Reinforcement learning from human feedback (RLHF) rewards the answers people prefer.'],
    ['align', 'chat', '', 'Alignment turns a raw language model into a helpful assistant.'],
    ['rl', 'drl', 'with a network', 'Deep reinforcement learning uses a neural network to choose or score the actions.'],
    ['rl', 'reason', 'rewards right answers', 'Many reasoning models are trained with rewards for correct final answers.'],
    ['search', 'rl', 'plan ahead', 'Search plans moves ahead; reinforcement learning learns which moves pay off. Game players such as AlphaGo use both.'],
    ['search', 'plan', '', 'Most planners search through possible sequences of actions.'],
    ['self', 'diff', 'denoising', 'Diffusion models learn by predicting the noise added to images, so the data supply the answers.'],
    ['ae', 'vae', 'adds sampling', 'A VAE is an autoencoder whose codes you can sample.'],
    ['ae', 'anom', 'poor rebuild = unusual', 'An autoencoder trained on normal data rebuilds unusual points badly.'],
    ['unet', 'diff', 'the denoiser', 'Many diffusion models use a U-Net to predict the noise.'],
    ['vae', 'diff', 'latent diffusion', 'Latent diffusion runs the denoising in an autoencoder\'s compressed space, which makes it far cheaper.'],
    ['diff', 'imgv', '', 'Many image and video generators use diffusion.'],
    ['diff', 'mol', '', 'Diffusion models can also build three-dimensional structures, such as proteins.'],
    ['game', 'gan', 'a two-player game', 'GAN training is a game between two networks.'],
    ['ar', 'llm', '', 'A language model writes one token at a time.'],
    ['ar', 'voice', '', 'Many speech and music generators predict audio tokens one after another.'],
    ['tf', 'mm', 'mixed inputs', 'Multimodal models use transformers to read text, image patches and audio together.'],
    ['tf', 'vit', 'on image patches', 'A vision transformer is a transformer that reads image patches.'],
    ['tf', 'moe', 'experts inside', 'Many large transformers replace the feed-forward part of a block with a mixture of experts.'],
    ['attn', 'tf', '', 'Attention is the key operation of the transformer.'],
    ['rnn', 'tf', 'replaced for text', 'Transformers replaced RNNs for most language tasks because they train in parallel.'],
    ['rnn', 'fcst', '', 'RNNs are one way to forecast a series.'],
    ['contr', 'embed', 'meaning as distance', 'Contrastive training is a common way to make embeddings.'],
    ['embed', 'rag', 'finds the passages', 'RAG usually finds passages by comparing embeddings.'],
    ['kg', 'rag', 'facts to look up', 'Some RAG systems also look facts up in a knowledge graph.'],
    ['cnn', 'cls', 'images', 'CNNs are the classic model for classifying images.'],
    ['cnn', 'vision', '', 'CNNs started the deep-learning era of computer vision.'],
    ['llm', 'chat', '', 'A chat assistant is an LLM tuned for conversation.'],
    ['llm', 'rag', '', 'RAG puts retrieved documents into an LLM\'s prompt.'],
    ['llm', 'agent', '', 'An agent is an LLM that calls tools in a loop.'],
    ['tool', 'agent', '', 'Tools are how an agent acts.'],
    ['agent', 'code', '', 'Many coding assistants are agents that edit files and run tests.'],
    ['transfer', 'ft', '', 'Fine-tuning is the usual way to transfer what a network has learned.'],
    ['distil', 'slm', '', 'Distillation teaches a small model to imitate a large one.'],
    ['quant', 'slm', '', 'Quantization makes a model small enough for a phone or laptop.'],
    ['vla', 'robot', '', 'Vision-language-action models drive robots from a camera and an instruction.'],
    ['drl', 'robot', '', 'Robots can learn to walk or grasp by trial and error, often in simulation first.'],
    ['pinn', 'science', '', 'PINNs solve and fit the differential equations of physics.'],
    ['gnn', 'science', '', 'Molecules are graphs, so GNNs predict their properties.'],
    ['bandit', 'recsys', '', 'Bandits decide when to try a new suggestion instead of a safe one.'],
    ['rank', 'recsys', '', 'A recommender usually ends by ranking the candidates.'],
    ['bayes', 'nb', '', 'Naive Bayes is the simplest Bayesian network.'],
    ['lin', 'reg', '', 'Linear regression predicts numbers.'],
    ['lin', 'cls', '', 'Logistic regression classifies.'],
    ['tree', 'cls', '', 'Trees and forests classify.'],
    ['tree', 'reg', '', 'Trees and forests also predict numbers.'],
    ['tree', 'gbm', '', 'Boosting adds up many small trees.'],
    ['svm', 'cls', '', 'Support vector machines classify.'],
    ['knn', 'cls', '', 'k-NN classifies (and can predict numbers).'],
    ['nb', 'cls', '', 'Naive Bayes classifies.'],
    ['gp', 'reg', '', 'A Gaussian process predicts numbers with an uncertainty.'],
    ['km', 'clu', '', 'k-means is the classic clustering method.'],
    ['hier', 'clu', '', 'Hierarchical clustering builds a tree of groups.'],
    ['dbscan', 'clu', '', 'DBSCAN finds crowded regions of any shape.'],
    ['gmm', 'clu', '', 'A mixture model gives soft clusters.'],
    ['pca', 'dimr', '', 'PCA is the classic way to reduce dimensions.'],
    ['tsne', 'dimr', '', 't-SNE and UMAP make two-dimensional pictures of the data.'],
    ['iso', 'anom', '', 'Isolation forests flag anomalies.'],
    ['data', 'sup', 'labeled examples', 'Supervised learning needs examples with answers, often labeled by people.'],
    ['optim', 'opt', '', 'Network optimizers are refinements of gradient descent.'],
    ['gpu', 'dl', 'made it practical', 'GPUs made training deep networks practical.'],
    ['resp', 'llm', 'bias, errors', 'LLMs can repeat biases from their data and state false things confidently.'],
    ['law', 'resp', '', 'Laws turn some of these concerns into requirements.']
  ];

  // Guided paths. Step: on = nodes in focus, e = flow arrows [from, to, label], add = nodes revealed (build path only),
  // cam = 'all' or the nodes to frame (default: the nodes in focus and on the arrows), t = caption.
  const LEARN = [...KIDS.sup, ...KIDS.unsup, ...KIDS.self, ...KIDS.rl], SETTINGS = ['semi', 'active', 'transfer', 'online', 'fed', 'meta'];
  const ARCH = ['mlp', 'cnn', 'rnn', 'gnn', 'tf', 'ssm', 'ae', 'unet', 'vit', 'moe', 'pinn', 'drl'], TRAIN = ['bp', 'opt', 'drop', 'norm', 'resid', 'aug', 'ft', 'distil', 'quant', 'attn', 'init', 'dist'];
  const FAMILIES = ['vae', 'gan', 'flow', 'diff', 'ar'], FOUND = ['llm', 'reason', 'mm', 'embed', 'slm', 'world', 'vla'], STEER = ['prompt', 'align', 'lora', 'tool'], APPS = ['chat', 'rag', 'agent', 'code', 'imgv', 'voice', 'mol'];
  const OTHER = ['bayes', 'fuzzy', 'evo', 'swarm', 'game'];
  const TOURS = [
    { key: 'build', name: 'Build the map', steps: [
      { add: ['ai'], on: ['ai'], cam: 'all', t: 'Artificial intelligence is the goal: machines that perceive, reason, decide or create. There are several ways to get there.' },
      { add: ['sym', ...KIDS.sym], on: ['sym', ...KIDS.sym], cam: ['ai', 'sym', 'kg'], t: 'The first way: people write the knowledge. Symbolic AI reasons with logic, search, planning and expert knowledge typed in by hand.' },
      { add: OTHER, on: OTHER, cam: ['kg', ...OTHER], t: 'Other approaches grew beside it: reasoning with probabilities, rules with degrees, and ideas borrowed from evolution, swarms and games.' },
      { add: ['ml'], on: ['ml'], cam: 'all', t: 'The way behind most of today\'s AI: learn from data. Machine learning fits a model to examples instead of following hand-written steps.' },
      { add: ['sup', 'unsup', 'self', 'rl', ...LEARN, ...SETTINGS], on: ['sup', 'unsup', 'self', 'rl'], cam: ['ml', 'sup', 'fed'], t: 'How a model learns depends on the signal: answers (supervised), no answers (unsupervised), answers hidden in the data itself (self-supervised), or rewards (reinforcement).' },
      { add: ['classic', ...KIDS.classic], on: ['classic', ...KIDS.classic], cam: ['ml', 'classic', 'iso'], t: 'Classical models: usually small, fast and easier to inspect. For a table of numbers they are often all you need.' },
      { add: ['dl', ...ARCH], on: ARCH, cam: ['dl', ...ARCH], t: 'Deep learning stacks layers of artificial neurons. Each architecture builds in a structure: grids for images, order for sequences, links for graphs, attention for everything.' },
      { add: TRAIN, on: TRAIN, cam: ['mlp', 'ssm', ...TRAIN], t: 'Shared parts and training techniques make deep networks work: they learn faster, do better on new data, and can be shrunk for use.' },
      { add: ['gen', ...FAMILIES], on: FAMILIES, cam: ['gen', ...FAMILIES], t: 'Generative AI learns what data looks like well enough to make new examples. There are several families of methods.' },
      { add: [...FOUND, ...STEER], on: [...FOUND, ...STEER], cam: ['gen', ...FOUND, ...STEER], t: 'Foundation models are trained once on huge data and reused for many tasks. Prompts, feedback, small add-ons and tools steer them.' },
      { add: APPS, on: APPS, cam: ['gen', ...APPS], t: 'What people build with them: assistants, search over documents, agents, code, pictures, voices, even new molecules.' },
      { add: USED, on: USED, cam: 'all', t: 'Where AI is used: the fields that every part of the map serves, classical models included.' },
      { add: UNDER, on: UNDER, cam: 'all', t: 'Underneath every box: mathematics, data, compute, honest evaluation, careful deployment and responsible use.' },
      { on: [], cam: 'all', t: 'That is the whole map. Click any box to read about it, or pick a path to see how the pieces work together.' }
    ] },
    { key: 'chat', name: 'How a chatbot is made', steps: [
      { on: ['tf', 'attn'], t: 'Start with an architecture: the transformer. Attention lets each word look directly at the words before it.' },
      { on: ['self', 'fill', 'tf', 'llm'], e: [['self', 'llm', 'pretraining'], ['tf', 'llm', '']], t: 'Pretraining is self-supervised: hide the next word and predict it, over trillions of words of text. The result is a large language model (LLM).' },
      { on: ['sup', 'llm', 'chat'], e: [['llm', 'chat', ''], ['sup', 'chat', 'instruction tuning']], t: 'Supervised fine-tuning: train on example conversations written by people, so the model follows instructions.' },
      { on: ['rl', 'align', 'chat'], e: [['rl', 'align', 'human feedback'], ['align', 'chat', '']], t: 'Reinforcement learning from human feedback (RLHF): people rank answers, and the model is rewarded for the ones they prefer.' },
      { on: ['chat', 'rag', 'agent', 'tool'], e: [['chat', 'rag', ''], ['tool', 'agent', '']], t: 'Add retrieval and tools: retrieval-augmented generation (RAG) looks facts up before answering, and an agent calls tools in a loop until a task is done.' },
      { on: ['self', 'sup', 'rl', 'chat', 'data', 'gpu', 'resp'], cam: 'all', e: [['self', 'chat', ''], ['sup', 'chat', ''], ['rl', 'chat', '']], t: 'One chatbot, three kinds of learning, plus enormous amounts of data and compute. Responsible AI asks what can go wrong.' }
    ] },
    { key: 'docs', name: 'Answer from your documents', steps: [
      { on: ['data', 'embed'], e: [['data', 'embed', 'your documents']], t: 'Cut your documents into short passages and turn each into an embedding: a list of numbers that stands for its meaning.' },
      { on: ['embed', 'rag'], e: [['embed', 'rag', '']], t: 'A question becomes an embedding too. The passages closest to it are the ones worth reading.' },
      { on: ['llm', 'rag', 'prompt'], e: [['prompt', 'llm', ''], ['llm', 'rag', '']], t: 'Put the question and those passages into the prompt. The language model answers from them and can name its sources.' },
      { on: ['kg', 'rag'], e: [['kg', 'rag', 'exact facts']], t: 'An older idea helps here: a knowledge graph can supply exact facts and links that passages miss.' },
      { on: ['rag', 'eval'], e: [['rag', 'eval', '']], t: 'Check two things separately: did it find the right passages, and does the answer say only what they say?' }
    ] },
    { key: 'img', name: 'Recognize a photo', steps: [
      { on: ['data', 'sup'], e: [['data', 'sup', 'labeled photos']], t: 'Collect photos with labels: cat, dog, car. Examples with answers mean supervised learning.' },
      { on: ['sup', 'cls'], t: 'The task is classification: pick one label from a fixed list.' },
      { on: ['cls', 'cnn', 'transfer'], e: [['cls', 'cnn', 'model']], t: 'The model: a convolutional neural network (CNN) slides small filters over the image and finds edges, then textures, then parts. With few photos, start from a pretrained one: transfer learning.' },
      { on: ['cnn', 'vit'], e: [['cnn', 'vit', '']], t: 'Vision transformers now compete with CNNs when there is plenty of data. Same task, different architecture.' },
      { on: ['cls', 'eval'], e: [['cls', 'eval', 'test accuracy']], t: 'Measure accuracy on photos the model never saw in training. That is the only honest score.' }
    ] },
    { key: 'table', name: 'Predict a machine failure', steps: [
      { on: ['data', 'sup'], e: [['data', 'sup', 'past failures']], t: 'Start with a table: temperature, vibration and age of each machine, and whether it failed within a month. Known outcomes mean supervised learning.' },
      { on: ['sup', 'cls', 'lin'], e: [['cls', 'lin', '']], t: 'Will it fail, yes or no? That is classification. Begin with logistic regression: simple, quick, and a score to beat.' },
      { on: ['lin', 'tree', 'gbm'], e: [['lin', 'tree', ''], ['tree', 'gbm', '']], t: 'Then try a random forest and gradient boosting. On tables like this they often beat deep networks.' },
      { on: ['gbm', 'eval'], e: [['gbm', 'eval', 'missed failures']], t: 'Failures are rare, so accuracy misleads: always saying "no failure" scores high. Count the failures you miss and the false alarms.' },
      { on: ['deploy', 'industry', 'resp'], e: [['deploy', 'industry', '']], t: 'Put it to work, explain its warnings to the technicians, and watch for new machines that do not look like the old data.' }
    ] },
    { key: 'cust', name: 'Find customer groups', steps: [
      { on: ['data', 'unsup'], e: [['data', 'unsup', 'purchase records']], t: 'Records of what customers bought, with no labels: nobody says which group anyone belongs to.' },
      { on: ['unsup', 'clu', 'km'], e: [['clu', 'km', '']], t: 'Clustering with k-means puts similar customers together in k groups.' },
      { on: ['dimr', 'pca'], e: [['dimr', 'pca', '']], t: 'Principal component analysis (PCA) squeezes many columns into two, so you can plot the groups and check that they make sense.' },
      { on: ['anom', 'unsup', 'iso'], e: [['anom', 'iso', '']], t: 'The same data can flag customers unlike anyone else: anomaly detection, for example to catch fraud.' }
    ] },
    { key: 't2i', name: 'Text to image', steps: [
      { on: ['tf', 'embed'], e: [['tf', 'embed', 'reads the prompt']], t: 'A transformer turns the text prompt into vectors that the image model can use.' },
      { on: ['self', 'fill', 'diff'], e: [['self', 'diff', 'learn to denoise']], t: 'A diffusion model is trained on images with noise added, to predict that noise. The noisy images supply their own answers, and captions paired with the images teach it to follow a prompt.' },
      { on: ['prompt', 'diff', 'imgv'], e: [['prompt', 'diff', ''], ['diff', 'imgv', '']], t: 'To generate, start from pure noise and remove it step by step, steered by the prompt.' },
      { on: FAMILIES, t: 'Other routes to new images: variational autoencoders (VAEs), generative adversarial networks (GANs), flows and autoregressive models. Many image generators use diffusion or its close relative, flow matching.' },
      { on: ['imgv', 'resp', 'law'], e: [['imgv', 'resp', '']], t: 'Generated images raise questions of consent, copyright and deepfakes: responsible AI again.' }
    ] },
    { key: 'game', name: 'Play a board game', steps: [
      { on: ['sym', 'search'], t: 'Game programs began as pure search: look ahead through possible moves. Deep Blue beat the world chess champion in 1997 with search and hand-tuned rules.' },
      { on: ['sup', 'cnn'], e: [['sup', 'cnn', 'expert games']], t: 'AlphaGo (2016) first trained convolutional networks to predict the moves of human experts: supervised learning.' },
      { on: ['rl', 'ctrl', 'cnn', 'drl'], e: [['rl', 'cnn', 'self-play']], t: 'Then it improved by playing against itself, rewarded for wins: deep reinforcement learning.' },
      { on: ['cnn', 'search', 'sup', 'rl'], cam: 'all', e: [['cnn', 'search', 'guides the search']], t: 'During a game the networks guide a tree search. Hand-built search and learned networks together beat one of the world\'s best Go players.' }
    ] }
  ];

  // Short step names for the step bar, and the box each path is building toward (tagged "goal" on the map from the first step).
  const STEP_NAMES = {
    build: ['AI', 'Symbolic', 'Others', 'Learning', 'How it learns', 'Classical', 'Networks', 'Training', 'Generative', 'Foundation', 'Built with it', 'Used', 'Underneath', 'Whole map'],
    chat: ['Transformer', 'Pretraining', 'Instruction tuning', 'RLHF', 'Tools', 'All together'],
    docs: ['Embed', 'Find passages', 'Answer', 'Add facts', 'Check'],
    img: ['Labeled photos', 'Classification', 'CNN', 'Transformers', 'Test accuracy'],
    table: ['Past failures', 'Baseline', 'Trees and boosting', 'Honest test', 'Deploy'],
    cust: ['Unlabeled data', 'k-means', 'PCA', 'Anomalies'],
    t2i: ['Read the prompt', 'Learn to denoise', 'Generate', 'Other routes', 'Responsible use'],
    game: ['Search', 'Expert games', 'Self-play', 'Search + networks']
  };
  const GOAL = { chat: 'chat', docs: 'rag', img: 'cnn', table: 'industry', cust: 'clu', t2i: 'imgv' };
  TOURS.forEach(T => { T.goal = GOAL[T.key] || null; T.steps.forEach((st, i) => { st.s = STEP_NAMES[T.key][i]; }); });

  /* ---------------- two layouts of the same map ----------------
     The coordinates above are the compact layout, made for a slide. In the notes and in the AI Atlas the map has the
     whole width of the page, so it is drawn roomier: columns and rows spread out, boxes grow a little, text keeps its size.
     mode: 'slide' (as above), 'tall' (rows spread, for narrower pages), 'wide' (rows and columns spread). */
  const BASE_N = JSON.parse(JSON.stringify(N)), BASE_REG = JSON.parse(JSON.stringify(REG)), BASE_HEADS = JSON.parse(JSON.stringify(HEADS)), BASE_VB = VB.slice();
  const SCALE = { slide: [1, 1], tall: [1, 1.2], wide: [1300 / 1200, 1.2] };
  const TALLER = { 36: 40, 25: 28, 23: 25, 19: 21 };                 // box heights in the roomy layouts
  const NUDGE = { 636: 3, 911: 1.5, 913: 1.5, 1042: 3, 1044: 3 };    // wider gaps between the columns of two-line boxes, outer edges kept
  let mode = 'slide';
  function setLayout(m) {
    if (m === mode) return;
    mode = m;
    const [sx, sy] = SCALE[m], big = m !== 'slide', wide = m === 'wide', nx = x => x * sx + (wide ? NUDGE[x] || 0 : 0);
    VB[2] = BASE_VB[2] * sx; VB[3] = BASE_VB[3] * sy;
    Object.entries(BASE_REG).forEach(([k, [x, y, w, h, c]]) => { REG[k] = [x * sx, y * sy, w * sx, h * sy, c]; });
    Object.values(BASE_N).forEach(b => {
      const n = N[b.id], named = b.k === 'title' || b.k === 'cap';
      n.x = nx(b.x); n.w = b.w * sx - (wide && (b.w === 125 || b.w === 126) ? 3 : 0);
      n.y = b.k === 'cap' ? (b.y + 12) * sy - 12 : b.y * sy; n.h = big && !named ? TALLER[b.h] : b.h;
    });
    HEADS.forEach((h, i) => { const b = BASE_HEADS[i]; h[1] = nx(b[1]); h[2] = b[2] * sy; });
  }

  /* ---------------- geometry (pure) ---------------- */
  const cx = n => n.x + n.w / 2, cy = n => n.y + n.h / 2;
  function overlaps(a, b, pad) { pad = pad || 0; return a.x < b.x + b.w + pad && b.x < a.x + a.w + pad && a.y < b.y + b.h + pad && b.y < a.y + a.h + pad; }
  // Flow arrow from node a to node b: leaves and enters through the sides facing each other.
  function edgePath(a, b) {
    const dx = cx(b) - cx(a), dy = cy(b) - cy(a);
    if (Math.abs(dx) > (a.w + b.w) / 2 + 6) {
      const s = Math.sign(dx), x0 = s > 0 ? a.x + a.w : a.x, x1 = s > 0 ? b.x - 4 : b.x + b.w + 4, y0 = cy(a), y1 = cy(b), k = Math.max(40, Math.abs(x1 - x0) * 0.45);
      return `M${x0},${y0} C${x0 + s * k},${y0} ${x1 - s * k},${y1} ${x1},${y1}`;
    }
    // same column: bow out to the right of both boxes, or to the left when there is no room on the right
    const y0 = cy(a), y1 = cy(b), bow = 26 + Math.min(40, Math.abs(dy) * 0.25), xr = Math.max(a.x + a.w, b.x + b.w) + bow;
    if (xr <= VB[2] - 4) return `M${a.x + a.w},${y0} C${xr},${y0} ${xr},${y1} ${b.x + b.w + 4},${y1}`;
    const xl = Math.min(a.x, b.x) - bow;
    return `M${a.x},${y0} C${xl},${y0} ${xl},${y1} ${b.x - 4},${y1}`;
  }
  // Camera: smallest box with the page's aspect that holds the nodes, at most 2 times zoomed in.
  function camFor(ids) {
    if (!ids || !ids.length) return VB.slice();
    const ns = ids.map(i => N[i]).filter(Boolean);
    if (!ns.length) return VB.slice();
    let x0 = Math.min(...ns.map(n => n.x)) - 40, x1 = Math.max(...ns.map(n => n.x + n.w)) + 40;
    let y0 = Math.min(...ns.map(n => n.y)) - 46, y1 = Math.max(...ns.map(n => n.y + n.h)) + 34;
    const ar = VB[2] / VB[3];
    let w = Math.max(x1 - x0, (y1 - y0) * ar, VB[2] / 2), h = w / ar;
    if (w >= VB[2] * 0.92) return VB.slice();
    let x = (x0 + x1) / 2 - w / 2, y = (y0 + y1) / 2 - h / 2;
    x = Math.max(0, Math.min(VB[2] - w, x)); y = Math.max(0, Math.min(VB[3] - h, y));
    return [x, y, w, h];
  }
  // Section number, title and link for a slug, from the course plan.
  function secInfo(plan, slug) {
    if (!plan) return null;
    for (const ch of plan.chapters) {
      if (!ch.sections) continue;
      const i = ch.sections.findIndex(s => s.slug === slug);
      if (i >= 0) { const num = ch.n + '.' + (i + 1); return { num, title: ch.sections[i].title, href: '#lecture-' + ch.n + '-' + (i + 1), ready: (plan.ready || []).includes(num) }; }
    }
    return null;
  }
  W.c1alib = { setLayout, VB, REG, N, HEADS, INFO, ATLAS_NAMES, USED, UNDER, TOURS, STEP_NAMES, GOAL, KIDS, PARENT, REL, overlaps, edgePath, camFor, secInfo };
  if (typeof document === 'undefined') return;

  const G = () => root.GD;
  const reduced = () => (G() && G().reducedMotion) ? G().reducedMotion() : matchMedia('(prefers-reduced-motion: reduce)').matches;
  const BASE = document.getElementById('chap') ? '' : 'index.html';   // the map is also a tab of the AI Atlas (atlas.html): section links go back to the course
  const ATLAS_BASE = BASE ? '' : 'atlas.html';
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.3 });
    io.observe(el);
    return io;
  }
  let ICON = null;
  function icons() {
    if (ICON) return ICON;
    ICON = {};
    const I = root.COURSE_ICONS;
    if (I && I.groups) I.groups.forEach(g => g[2].forEach(e => { if (!(e[0] in ICON)) ICON[e[0]] = e[2]; }));
    return ICON;
  }

  if (!document.getElementById('c1d-style')) {
    const st = document.createElement('style'); st.id = 'c1d-style';
    st.textContent = `
/* notes and Atlas: the steps, the text and the buttons stand above the map, so they are in view when a path plays */
.c1d-wrap { container: c1dw / inline-size; padding: .6em .7em .7em; display: grid; gap: .5em; grid-template-columns: minmax(0, 1fr); grid-template-areas: "tours" "steps" "bar" "map"; }
.c1d-tours { grid-area: tours; } .c1d-mapwrap { grid-area: map; } .c1d-bar { grid-area: bar; }
.c1d-steps { grid-area: steps; height: 2.1em; display: flex; align-items: center; gap: .5em; font: 600 .78em var(--ui); color: var(--ink-2); }
.c1d-steps .cnt { flex: none; color: var(--ink); white-space: nowrap; }
.c1d-steps .hint { font-weight: 500; }
.c1d-steps ol { list-style: none; margin: 0; padding: 0; display: flex; align-items: center; flex: 1; min-width: 0; overflow: hidden; }
.c1d .c1d-steps ol, .c1d .c1d-steps ol li { font: inherit; line-height: 1.2; }   /* beats the page's .unit li reading font */
.c1d-steps li { display: flex; align-items: center; flex: 0 0 auto; margin: 0; }
.c1d-steps li + li::before { content: ""; flex: 0 0 auto; width: 1.1em; min-width: .5em; height: 2px; margin: 0 .25em; background: var(--line); }
.c1d-steps li.done + li::before, .c1d-steps li.cur::before { background: var(--iv); }
.c1d-steps button { display: flex; align-items: center; gap: .3em; border: 0; background: none; padding: .15em .1em; cursor: pointer; color: var(--ink-2); font: inherit; border-radius: 6px; }
.c1d-steps button i { flex: none; width: 1.7em; height: 1.7em; border-radius: 50%; border: 1.5px solid var(--line); display: grid; place-items: center; font-style: normal; background: var(--surface); }
.c1d-steps button span { white-space: nowrap; }
.c1d-steps .done i { background: var(--iv-soft); border-color: var(--iv); color: var(--iv); }
.c1d-steps .cur i { background: var(--iv-fill); border-color: var(--iv-fill); color: var(--on-maroon); }
.c1d-steps .cur span { color: var(--ink); }
.c1d-steps li.last i { border-color: var(--iv); border-width: 2px; }
.c1d-steps button:hover span, .c1d-steps button:focus-visible span { text-decoration: underline; }
.c1d-steps.tight li:not(.cur):not(.last) span, .c1d-steps.tighter li:not(.cur) span { display: none; }
.c1d-steps.tight li + li::before { width: .7em; }
.c1d-steps .mini { display: none; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-width: 0; }
.c1d-steps.tiny ol { display: none; } .c1d-steps.tiny .mini { display: block; }
.c1d-map .gl rect { fill: var(--maroon-ink); }
.c1d-map .gl text { font: 700 9.5px var(--ui); fill: var(--surface); letter-spacing: .04em; text-transform: uppercase; }
.c1d-mapwrap { overflow-x: auto; border-radius: 8px; }
.c1d-map { width: 100%; height: auto; display: block; user-select: none; -webkit-user-select: none; }
@media (max-width: 760px) { .c1d-map { min-width: 50em; } }
@media screen { html:not(.slides) .unit > .bench.c1d { margin-left: calc(-1 * var(--c1d-out, 0px)); margin-right: calc(-1 * var(--c1d-out, 0px)); } }
html.slides .c1d-map { max-height: 31em; }
.c1d .p-maroon { --pc: var(--maroon-ink); --ps: var(--maroon-soft); }
.c1d-map .rg { fill: var(--surface); stroke: var(--pc); stroke-width: 1.6; transition: opacity .45s; }
.c1d-map .nd { cursor: pointer; transition: opacity .35s; outline: none; }
.c1d-map .nd .bx { fill: var(--surface); stroke: var(--pc); stroke-width: 1.5; transition: stroke-width .2s; }
.c1d-map .nd.chip .bx { stroke-width: 1.1; }
.c1d-map .nd .hit { fill: transparent; }
.c1d-map .nd text { fill: var(--ink); font-family: var(--ui); pointer-events: none; }
.c1d-map .nd .l { font-weight: 700; font-size: 12.5px; }
.c1d-map .nd.leaf .l { font-size: 12px; }
.c1d-map .nd.chip .l { font-weight: 600; font-size: 10.5px; fill: var(--ink-2); }
.c1d-map .nd .s { font-size: 10.3px; fill: var(--ink-2); }
.c1d-map .nd.title .l { font: 600 15px var(--head); letter-spacing: .07em; text-transform: uppercase; fill: var(--pc); }
.c1d-map .nd.cap .l { font: 600 11px var(--head); letter-spacing: .08em; text-transform: uppercase; fill: var(--pc); }
.c1d-map .colcap { font: 600 11px var(--head); letter-spacing: .08em; text-transform: uppercase; fill: var(--ink-2); }
.c1d-map .colcap.small { font: 600 10.5px var(--ui); letter-spacing: 0; text-transform: none; }
.c1d-map .ic { fill: none; stroke: var(--pc); stroke-width: 1.9; stroke-linecap: round; stroke-linejoin: round; overflow: visible; pointer-events: none; }
.c1d-map .ic .i-f { fill: var(--pc); stroke: none; }
.c1d-map .ic .i-s { fill: color-mix(in srgb, var(--pc) 22%, transparent); }
.c1d-map .ic .i-d { stroke-dasharray: 2 2.2; }
.c1d-map .nd:hover .bx, .c1d-map .nd:focus-visible .bx { stroke-width: 2.6; }
.c1d-map .nd:focus-visible .hit { stroke: var(--ink); stroke-width: 1.5; stroke-dasharray: 3 2; }
.c1d-map.focus .nd { opacity: .2; }
.c1d-map.focus .nd.on { opacity: 1; }
.c1d-map .colcap { transition: opacity .35s; }
.c1d-map.focus .colcap:not(.hid) { opacity: .5; }
.c1d-map .nd.on .bx { stroke-width: 3; }
.c1d-map .nd.sel .bx { stroke-width: 3.4; fill: color-mix(in srgb, var(--pc) 30%, var(--surface)); }
.c1d-map .nd.hid, .c1d-map .rg.hid, .c1d-map .colcap.hid { opacity: 0; pointer-events: none; }
.c1d-map .fl path { fill: none; stroke: var(--maroon-ink); stroke-width: 2.6; stroke-dasharray: 7 5; animation: c1d-march .9s linear infinite; }
.c1d-map .fl text { font: 700 11px var(--ui); fill: var(--maroon-ink); }
.c1d-map .fl rect { fill: var(--surface); stroke: var(--maroon-ink); stroke-width: 1; }
@keyframes c1d-march { to { stroke-dashoffset: -24; } }
@media (prefers-reduced-motion: reduce) { .c1d-map .fl path { animation: none; } .c1d-map .rg, .c1d-map .nd { transition: none; } }
.c1d-tours { display: flex; flex-wrap: wrap; gap: .35em; }
.c1d-tours button { font: 600 .8em var(--ui); padding: .35em .7em; border-radius: 999px; border: 1.5px solid var(--line); background: var(--surface); color: var(--ink); cursor: pointer; }
.c1d-tours button.on { background: var(--iv-fill); border-color: var(--iv-fill); color: var(--on-maroon); }
.c1d-bar { display: grid; grid-template-columns: 1fr; gap: .45em; }
.c1d-cap { font: 400 .88em/1.45 var(--ui); background: var(--sunk); border-radius: 8px; padding: .5em .75em; height: 10.6em; overflow-y: auto; }
.c1d-cap .lks { list-style: none; margin: .25em 0 0; padding: 0; display: grid; gap: .2em; align-content: start; font: 400 .94em/1.4 var(--ui); }
.c1d-bar { container-type: inline-size; position: relative; }
@container (min-width: 46em) {   /* room for it: the buttons share the line of the steps, and the text takes the whole width under them */
  html:not(.slides) .c1d-cap { height: 8.7em; }
  html:not(.slides) .c1d-bar .btns { position: absolute; right: 0; bottom: calc(100% + .35em); flex-wrap: nowrap; }
}
@container (min-width: 46em) { .c1d-cap .cd { display: grid; grid-template-columns: 1fr 1.1fr; gap: .4em 1.1em; } .c1d-cap .cd .lks { margin-top: 0; } }
@container c1dw (min-width: 46em) { html:not(.slides) .c1d-steps { height: 2.9em; padding-right: 26em; } }
@container (min-width: 60em) { html:not(.slides) .c1d-cap .cd { grid-template-columns: 1fr 1.4fr; } html:not(.slides) .c1d-cap .cd .lks { grid-template-columns: 1fr 1fr; gap: .35em 1em; } }
.c1d-cap .lks li { padding-left: .7em; border-left: 3px solid var(--maroon-ink); font: inherit; margin: 0; }
.c1d-cap .lks b { color: var(--maroon-ink); margin-right: .3em; }
.c1d-cap b { color: var(--ink); }
.c1d-cap .k { font: 700 .78em var(--ui); color: var(--iv); letter-spacing: .04em; margin-right: .5em; }
.c1d-cap a { color: var(--iv); }
.c1d-cap .secs { display: block; margin-top: .2em; font-size: .92em; }
.c1d-cap .soon { color: var(--ink-2); }
.c1d-bar .btns { margin: 0; flex-wrap: wrap; justify-content: flex-end; }
html.slides .c1d-wrap { grid-template-columns: minmax(0, 1fr) 13.5em; grid-template-rows: auto 1fr auto; grid-template-areas: "map tours" "map bar" "steps bar"; align-items: start; }
html.slides .c1d-tours { flex-direction: column; align-items: stretch; }
html.slides .c1d-tours button { text-align: left; font-size: .74em; }
html.slides .c1d-bar { grid-template-columns: 1fr; }
.c1d-cap .sl + .sl::before { content: " · "; }
html.slides .c1d-cap { height: 14em; font-size: .74em; line-height: 1.38; }
/* on a slide the card is short: the text, one section, and the names of the connected boxes (the arrows show the rest) */
html.slides .c1d-cap .atl, html.slides .c1d-cap .sl + .sl, html.slides .c1d-cap .lks li > span { display: none; }
html.slides .c1d-cap .lks { display: flex; flex-wrap: wrap; gap: .1em .5em; }
html.slides .c1d .c1d-cap .lks, html.slides .c1d .c1d-cap .lks li { font: inherit; line-height: 1.38; }
html.slides .c1d-cap .lks li { padding: 0; border: 0; }
html.slides .c1d-cap .lks b { margin: 0; }
html.slides .c1d-bar .btns { display: grid; grid-template-columns: 1fr 1fr; gap: .3em; }
html.slides .c1d-bar .btns .btn { font-size: .78em; }
@media (max-width: 640px) { .c1d-cap { height: 11em; } }`;
    document.head.appendChild(st);
  }

  /* ====================================================================
     c1atlas: the AI landscape on one map
     ==================================================================== */
  W.c1atlas = function (el) {
    const id = 'c1d' + (++uid), I = icons();
    const regSvg = () => Object.entries(REG).map(([k, [x, y, w, h, c]]) => `<rect class="rg ${c}" data-r="${k}" x="${x}" y="${y}" width="${w}" height="${h}" rx="${k === 'ai' ? 18 : 16}"/>`).join('');
    const icon = (key, x, y, s) => I[key] ? `<svg class="ic" x="${x}" y="${y}" width="${s}" height="${s}" viewBox="0 0 24 24" aria-hidden="true">${I[key]}</svg>` : '';
    const nodeSvg = () => Object.values(N).map(n => {
      const lab = esc(n.label), aria = esc((INFO[n.id] || [n.label])[0]);
      let body = '';
      if (n.k === 'title') body = `${icon(n.ic, n.x, n.y + 2, 22)}<text class="l" x="${n.x + 28}" y="${n.y + 19}">${lab}</text>`;
      else if (n.k === 'cap') body = `<text class="l" x="${n.x + 2}" y="${n.y + 12}">${lab}</text>`;
      else if (n.k === 'chip') body = `<rect class="bx" x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="${n.h / 2}"/><text class="l" x="${cx(n)}" y="${n.y + n.h / 2 + 3.7}" text-anchor="middle">${lab}</text>`;
      else if (n.k === 'leaf') body = `<rect class="bx" x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="7"/>${icon(n.ic, n.x + 6, n.y + n.h / 2 - 8, 16)}<text class="l" x="${n.x + 27}" y="${n.y + n.h / 2 + 4.3}">${lab}</text>`;
      else body = `<rect class="bx" x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="9"/>${icon(n.ic, n.x + 5, n.y + n.h / 2 - 9, 18)}<text class="l" x="${n.x + 26}" y="${n.y + n.h / 2 - 2.5}">${lab}</text><text class="s" x="${n.x + 26}" y="${n.y + n.h / 2 + 11}">${esc(n.sub)}</text>`;
      return `<g class="nd ${n.k} ${n.c}" data-n="${n.id}" tabindex="0" role="button" aria-label="${aria}"><rect class="hit" x="${n.x - 2}" y="${n.y - 2}" width="${n.w + 4}" height="${n.h + 4}" rx="8"/>${body}</g>`;
    }).join('');
    el.classList.add('c1d');
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'The AI landscape on one map')}</b><span class="mini">pick a path, or click any box</span></div>
      <div class="c1d-wrap">
        <div class="c1d-tours" role="group" aria-label="Guided paths">${TOURS.map((t, i) => `<button type="button" data-t="${i}">${esc(t.name)}</button>`).join('')}</div>
        <div class="c1d-steps"></div>
        <div class="c1d-bar"><div class="c1d-cap" aria-live="polite"></div>
          <div class="btns"><button class="btn" data-a="prev" aria-label="Previous step">Back</button><button class="btn" data-a="next">Next</button><button class="btn primary" data-a="play">Play</button><button class="btn" data-a="all">Whole map</button></div></div>
        <div class="c1d-mapwrap"><svg class="c1d-map" viewBox="${VB.join(' ')}" role="group" aria-label="Map of artificial intelligence. Symbolic AI, other approaches and machine learning sit inside AI; inside machine learning are the kinds of learning, classical models and deep learning; inside deep learning are the architectures, how networks are trained, and generative AI with its model families, foundation models and what people build. Below the map are the fields where AI is used and what lies underneath it all, from mathematics and data to responsible AI and law.">
          <defs><marker id="${id}ar" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--maroon-ink)"/></marker></defs>
          <g class="base"></g>
          <g class="gls"></g>
          <g class="fls"></g>
        </svg></div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('.c1d-map'), cap = $('.c1d-cap'), fls = $('.fls'), gls = $('.gls'), stepsEl = $('.c1d-steps');
    let nodes = {}, regs = {}, caps = [], drawn = '', paper = false;
    function draw() {        // the regions, headings and boxes, in the layout set by setLayout()
      drawn = mode;
      $('.base').innerHTML = `<g class="rgs">${regSvg()}</g>` + HEADS.map(([k, x, y, t, small]) => `<text class="colcap${small ? ' small' : ''}" data-c="${k}" x="${x}" y="${y}">${esc(t)}</text>`).join('') + `<g class="nds">${nodeSvg()}</g>`;
      nodes = {}; regs = {}; caps = [...el.querySelectorAll('.colcap')];
      el.querySelectorAll('.rg').forEach(r => { regs[r.dataset.r] = r; });
      el.querySelectorAll('.nd').forEach(g => {
        const k = g.dataset.n; nodes[k] = g;
        g.addEventListener('click', () => choose(k));
        g.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); e.stopPropagation(); choose(k); } });   // stop: Space would also turn the slide
      });
    }
    // The page the map is on: compact on a slide; in the notes and the Atlas roomy, and in the notes wider than the text column.
    function fitPage() {
      const slides = document.documentElement.classList.contains('slides'), lec = el.closest('.lec'), col = el.parentElement;
      if (!el.offsetParent || !col) return;
      let out = 0;
      if (!slides && lec) {
        const c = col.getBoundingClientRect(), l = lec.getBoundingClientRect(), pad = 44;     // 44px: clear of the Contents tab on the left edge
        out = Math.max(0, Math.floor(Math.min(c.left - Math.max(l.left, pad), Math.min(l.right, document.documentElement.clientWidth - pad) - c.right)));
      }
      el.style.setProperty('--c1d-out', out + 'px');
      setLayout(slides ? 'slide' : !paper && $('.c1d-mapwrap').clientWidth >= 1120 ? 'wide' : 'tall');
      if (drawn === mode) return;
      const first = !drawn;
      draw(); cam = VB.slice(); camTo = VB.slice(); svg.setAttribute('viewBox', VB.join(' '));
      if (first) return;
      if (sel) pick(sel); else if (step >= 0 && step < TOURS[tour].steps.length) showStep(step); else wholeMap();
    }
    let tour = 0, step = -1, timer = 0, seen = null, vis = null, camRaf = 0, cam = VB.slice(), camTo = VB.slice(), sel = null, shownNow = null;

    function setCam(box, instant) {
      cancelAnimationFrame(camRaf);
      camTo = box.slice(); focusable();
      const from = cam.slice(), to = box.slice(), t0 = performance.now(), dur = instant || reduced() ? 0 : 750;
      const ease = u => u < .5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
      const f = ts => {
        const u = dur ? Math.min(1, (ts - t0) / dur) : 1, e = ease(u);
        cam = from.map((v, i) => v + (to[i] - v) * e);
        svg.setAttribute('viewBox', cam.map(v => v.toFixed(1)).join(' '));
        if (u < 1) camRaf = requestAnimationFrame(f);
      };
      if (!dur) f(t0); else camRaf = requestAnimationFrame(f);
    }
    // On a narrow screen the map scrolls sideways: bring the boxes in focus into view.
    function reveal(ids, box) {
      const wrap = $('.c1d-mapwrap');
      if (!ids.length || wrap.scrollWidth <= wrap.clientWidth + 2) return;
      const ns = ids.map(k => N[k]).filter(Boolean), mid = (Math.min(...ns.map(n => n.x)) + Math.max(...ns.map(n => n.x + n.w))) / 2;
      const px = (mid - box[0]) / box[2] * svg.clientWidth;
      wrap.scrollTo({ left: Math.max(0, px - wrap.clientWidth / 2), behavior: reduced() ? 'auto' : 'smooth' });
    }
    // Only boxes that are revealed and inside the camera's frame take keyboard focus; unrevealed ones are hidden from screen readers.
    function focusable() {
      const [bx, by, bw, bh] = camTo;
      Object.entries(nodes).forEach(([k, g]) => {
        const n = N[k], hid = shownNow ? !shownNow.has(k) : false, out = n.x + n.w < bx || n.x > bx + bw || n.y + n.h < by || n.y > by + bh;
        g.setAttribute('tabindex', hid || out ? '-1' : '0');
        if (hid) g.setAttribute('aria-hidden', 'true'); else g.removeAttribute('aria-hidden');
      });
    }
    function drawFlows(list) {
      fls.innerHTML = (list || []).map(([a, b, l]) => {
        const d = edgePath(N[a], N[b]);
        return `<g class="fl"><path d="${d}" marker-end="url(#${id}ar)"/>${l ? `<g class="fll" data-l="${esc(l)}"><rect rx="6"/><text text-anchor="middle">${esc(l)}</text></g>` : ''}</g>`;
      }).join('');
      fls.querySelectorAll('.fl').forEach(g => {     // put each label at the middle of its arrow
        const p = g.querySelector('path'), lab = g.querySelector('.fll');
        if (!lab) return;
        const L = p.getTotalLength ? p.getTotalLength() : 0;
        if (L < 110) { lab.remove(); return; }    // too short for a label: it would cover the boxes (the card explains it)
        const q = L ? p.getPointAtLength(L / 2) : { x: 0, y: 0 }, t = lab.querySelector('text');
        const w = esc(lab.dataset.l).length * 6.3 + 14;
        t.setAttribute('x', q.x); t.setAttribute('y', q.y + 4);
        const r = lab.querySelector('rect'); r.setAttribute('x', q.x - w / 2); r.setAttribute('y', q.y - 9); r.setAttribute('width', w); r.setAttribute('height', 18);
      });
    }
    function shownSet(t, s) {          // nodes visible at step s of path t (the build path reveals; the others show all)
      if (TOURS[t].key !== 'build' || s < 0) return null;
      const set = new Set();
      TOURS[t].steps.slice(0, s + 1).forEach(st => (st.add || []).forEach(k => set.add(k)));
      return set;
    }
    function paint(on, flows, shown) {
      const onSet = new Set(on || []);
      svg.classList.toggle('focus', onSet.size > 0);
      Object.entries(nodes).forEach(([k, g]) => {
        g.classList.toggle('on', onSet.has(k));
        g.classList.toggle('sel', k === sel);
        g.classList.toggle('hid', shown ? !shown.has(k) : false);
      });
      shownNow = shown; focusable();
      Object.entries(regs).forEach(([k, r]) => r.classList.toggle('hid', shown ? !shown.has(k) : false));
      caps.forEach(c => c.classList.toggle('hid', shown ? !shown.has(c.dataset.c) : false));
      drawFlows(flows);
    }
    function secLinks(slugs) {
      const out = slugs.map(s => secInfo(root.COURSE_PLAN, s)).filter(Boolean);
      if (!out.length) return '';
      return '<span class="secs">In the course: ' + out.map(s => s.ready ? `<span class="sl"><a href="${BASE}${s.href}">${s.num} ${esc(s.title)}</a></span>` : `<span class="sl soon">${s.num} ${esc(s.title)} (coming soon)</span>`).join('') + '</span>';
    }
    function atlasLinks(ids) {
      return ids && ids.length ? '<span class="secs atl">In the AI Atlas: ' + ids.map(a => `<span class="sl"><a href="${ATLAS_BASE}#/c/${a}">${esc(ATLAS_NAMES[a])}</a></span>`).join('') + '</span>' : '';
    }
    function showStep(s) {
      const T = TOURS[tour];
      step = Math.max(-1, Math.min(T.steps.length - 1, s)); sel = null;
      el.querySelectorAll('.c1d-tours button').forEach((b, i) => { b.classList.toggle('on', i === tour); b.setAttribute('aria-pressed', i === tour); });
      stepBar(); goalTag(T.goal);
      if (step < 0) { paint([], [], shownSet(tour, 0)); cap.innerHTML = `<span class="k">${esc(T.name)}</span>${T.steps.length} steps, ending at ${esc(T.steps[T.steps.length - 1].s)}. Press Next or Play.`; setCam(VB); syncBtns(); return; }
      const st = T.steps[step];
      paint(st.on, st.e, shownSet(tour, step));
      cap.innerHTML = `<span class="k">${esc(T.name)} · ${step + 1}/${T.steps.length}</span>${esc(st.t)}`;
      const focus = Array.isArray(st.cam) ? st.cam : [...(st.on || []), ...(st.e || []).flatMap(e => [e[0], e[1]])], box = st.cam === 'all' ? VB : camFor(focus);
      setCam(box); reveal(st.on && st.on.length ? st.on : focus, box);
      syncBtns();
    }
    // The step bar: every step of the path by name, done / current / to come; click a step to jump to it.
    function stepBar() {
      const T = TOURS[tour], n = T.steps.length;
      const mini = `<span class="mini">${step >= 0 ? esc(T.steps[step].s) + ' · ' : ''}last: ${esc(T.steps[n - 1].s)}</span>`;
      stepsEl.innerHTML = `<span class="cnt">${step >= 0 ? `Step ${step + 1} of ${n}` : `${n} steps`}</span>${mini}<ol>` + T.steps.map((st, i) =>
        `<li class="${i < step ? 'done' : i === step ? 'cur' : ''}${i === n - 1 ? ' last' : ''}"><button type="button" data-s="${i}" title="${i === n - 1 ? 'Last step: ' : ''}${esc(st.s)}"${i === step ? ' aria-current="step"' : ''}><i>${i + 1}</i><span>${esc(st.s)}</span></button></li>`).join('') + '</ol>';
      stepsEl.querySelectorAll('button').forEach(b => b.addEventListener('click', () => { stop(); showStep(+b.dataset.s); }));
      fitSteps();
    }
    // when the names do not all fit, show only the current and last step names (then only the current one)
    function fitSteps() {
      const ol = stepsEl.querySelector('ol');
      if (!ol || !el.offsetParent) return;
      const over = () => ol.scrollWidth > ol.clientWidth + 1;
      stepsEl.classList.remove('tight', 'tighter', 'tiny');
      if (over()) { stepsEl.classList.add('tight'); if (over()) { stepsEl.classList.add('tighter'); if (over()) stepsEl.classList.add('tiny'); } }
    }
    function stepHint() { stepsEl.classList.remove('tight', 'tighter', 'tiny'); stepsEl.innerHTML = '<span class="hint">Pick a path above to follow it step by step.</span>'; goalTag(null); }
    // "Goal" tag on the box a path is building toward
    function goalTag(k) {
      if (!k || !N[k]) { gls.innerHTML = ''; return; }
      const n = N[k], w = 40, x = n.x + n.w - w - 6, y = n.y - 8;
      gls.innerHTML = `<g class="gl"><rect x="${x}" y="${y}" width="${w}" height="15" rx="7.5"/><text x="${x + w / 2}" y="${y + 11}" text-anchor="middle">goal</text></g>`;
    }
    function syncBtns() {
      const T = TOURS[tour];
      $('[data-a=prev]').disabled = step <= 0;
      $('[data-a=next]').disabled = step >= T.steps.length - 1;
      $('[data-a=play]').textContent = timer ? 'Pause' : (step >= T.steps.length - 1 ? 'Replay' : 'Play');
    }
    function stop() { clearInterval(timer); timer = 0; syncBtns(); }
    // Notes and Atlas: are the steps, the buttons and most of the map on screen together? (a slide always shows them all)
    const BARS = 112;      // the bars that stay at the top of the page
    function together() {
      if (document.documentElement.classList.contains('slides')) return true;
      const s = stepsEl.getBoundingClientRect(), m = $('.c1d-mapwrap').getBoundingClientRect();
      return s.top >= BARS - 12 && Math.min(m.bottom, innerHeight) - m.top >= 0.6 * m.height;
    }
    // after a click on a path, Next or Play: bring them on screen together
    function bring() { if (!together()) window.scrollBy({ top: stepsEl.getBoundingClientRect().top - BARS, behavior: reduced() ? 'auto' : 'smooth' }); }
    // a box low on the map: its explanation stands above the map, so bring that on screen
    function choose(k) {
      pick(k);
      if (document.documentElement.classList.contains('slides')) return;
      const c = cap.getBoundingClientRect();
      if (c.top < BARS - 12 || c.bottom > innerHeight) window.scrollBy({ top: stepsEl.getBoundingClientRect().top - BARS, behavior: reduced() ? 'auto' : 'smooth' });
    }
    function play() {
      if (timer) { stop(); return; }
      const T = TOURS[tour];
      if (reduced()) { showStep(T.steps.length - 1); return; }
      if (step >= T.steps.length - 1) step = -1;
      const resume = step >= 0;        // after Pause, wait a full beat before the next step
      timer = setInterval(() => {
        if (!el.offsetParent || document.hidden) { stop(); return; }
        if (step >= TOURS[tour].steps.length - 1) stop(); else showStep(step + 1);
      }, TOURS[tour].key === 'build' ? 3200 : 4200);
      if (resume) syncBtns(); else showStep(step + 1);
    }
    function wholeMap() {
      stop(); sel = null; step = TOURS[tour].steps.length;
      paint([], [], null); setCam(VB); $('.c1d-mapwrap').scrollLeft = 0; stepHint();
      el.querySelectorAll('.c1d-tours button').forEach(b => { b.classList.remove('on'); b.setAttribute('aria-pressed', 'false'); });
      cap.innerHTML = '<span class="k">The whole map</span>Click any box to see what it is, what it connects to, and where to learn more. Or pick a path above.';
      $('[data-a=prev]').disabled = true; $('[data-a=next]').disabled = true; $('[data-a=play]').textContent = 'Play';
    }
    function pick(k) {
      stop(); sel = k;
      const info = INFO[k] || [N[k].label, '', []];
      // light the box, its parent, its own members, and the boxes it is linked to; draw and explain those links
      const rels = REL.filter(r => r[0] === k || r[1] === k);
      const on = new Set([k, ...(KIDS[k] || []), ...rels.flatMap(r => [r[0], r[1]])]);
      if (PARENT[k]) on.add(PARENT[k]);
      paint([...on], rels.map(r => [r[0], r[1], r[2]]), null); stepHint();
      nodes[k].classList.add('sel');
      const box = camFor([...on]); setCam(box); reveal([k], box);      // come closer when the lit boxes are near each other
      const name = i => esc(N[i].label);
      const links = rels.length ? '<ul class="lks">' + rels.map(r => `<li><b>${r[0] === k ? '→ ' + name(r[1]) : '← ' + name(r[0])}</b><span>${esc(r[3])}</span></li>`).join('') + '</ul>' : '';
      cap.innerHTML = `<div class="cd"><div><b>${esc(info[0])}</b>. ${esc(info[1])}${secLinks(info[2])}${atlasLinks(info[3])}</div>${links}</div>`;
      cap.scrollTop = 0;
      el.querySelectorAll('.c1d-tours button').forEach(b => { b.classList.remove('on'); b.setAttribute('aria-pressed', 'false'); });
      step = TOURS[tour].steps.length; $('[data-a=prev]').disabled = true; $('[data-a=next]').disabled = true; $('[data-a=play]').textContent = 'Play';
    }
    el.querySelectorAll('.c1d-tours button').forEach(b => b.addEventListener('click', () => {
      stop(); tour = +b.dataset.t;
      if (reduced()) showStep(0); else { showStep(-1); play(); }    // reduced motion: start at step 1 and let Next step through
      bring();
    }));
    // In slides Space turns the page; on this widget's buttons let it press the button instead.
    el.addEventListener('keydown', e => { if (e.key === ' ' && e.target.closest && e.target.closest('button')) e.stopPropagation(); });
    $('[data-a=prev]').onclick = () => { stop(); showStep(step - 1); };
    $('[data-a=next]').onclick = () => { stop(); if (step >= TOURS[tour].steps.length) step = -1; showStep(step + 1); bring(); };
    $('[data-a=play]').onclick = () => { if (step >= TOURS[tour].steps.length) step = -1; play(); if (timer) bring(); };
    $('[data-a=all]').onclick = wholeMap;
    fitPage(); if (!drawn) draw();
    wholeMap();
    const ro = 'ResizeObserver' in root ? new ResizeObserver(() => { fitPage(); fitSteps(); }) : null;
    if (ro) { ro.observe(el); if (el.closest('.lec')) ro.observe(el.closest('.lec')); }
    const mo = new MutationObserver(fitPage);      // notes to slides and back
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
    let touched = false;                     // the reader already used the map: do not start the build path over it
    el.addEventListener('pointerdown', () => { touched = true; }, true); el.addEventListener('keydown', () => { touched = true; }, true);
    // First show the whole map for a few seconds, then play the build path (unless the reader has used the map by then).
    // It waits until the text, the Pause button and most of the map are on screen together.
    let inView = !('IntersectionObserver' in root), hold = 0;
    const auto = () => {
      hold = 0;
      if (touched || reduced()) return;
      if (inView && el.offsetParent && !document.hidden && together()) { tour = 0; showStep(-1); play(); }
      else hold = setTimeout(auto, 1000);
    };
    seen = whenSeen(el, () => { if (!reduced() && !touched) hold = setTimeout(auto, 5000); });
    if ('IntersectionObserver' in root) {     // pause a playing path when it scrolls out of view
      vis = new IntersectionObserver(es => { inView = es.some(e => e.isIntersecting); if (timer && !inView) stop(); }, { threshold: 0 });
      vis.observe(el);
    }
    return {
      redraw() { fitPage(); fitSteps(); }, onSlide() { fitPage(); fitSteps(); },
      show(k) { if (N[k]) { touched = true; clearTimeout(hold); fitPage(); choose(k); } },   // the search box of the AI Atlas opens a box
      beforePrint() { paper = true; fitPage(); clearTimeout(hold); hold = 0; if (timer || shownNow) wholeMap(); },    // on paper: the whole map, not a half-built one
      afterPrint() { paper = false; fitPage(); },
      destroy() { stop(); ro && ro.disconnect(); mo.disconnect(); clearTimeout(hold); cancelAnimationFrame(camRaf); seen && seen.disconnect(); vis && vis.disconnect(); }
    };
  };
})();
